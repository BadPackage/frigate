//! `frigate-detector` reads its config as one line of JSON on stdin, hosts all
//! configured object detection runners plus the optional ONNX enrichment RPC
//! server, and tracks the cameras the commands after it give it, until stdin
//! closes.
//!
//! `frigate-detector bench [runs] [key=value ...]` times inference instead,
//! with the same config keys given on the command line (see `usage`).

use std::collections::HashMap;
use std::io::BufRead;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use frigate_detector::config::{Config, ServerConfig};
use frigate_detector::engine::{Engine, init_runtime};
use frigate_detector::enrichment::{EnrichmentRegistry, EnrichmentServer};
use frigate_detector::host::{
    Command, DetectorFactory, EngineDetector, Host, RunnerMetrics, write_stats,
};
use frigate_detector::maintainer::MaintainerHandle;
use frigate_detector::shm::Stats;
use frigate_detector::state::coordinator::{StateCoordinatorHandle, StateRegistry};
use frigate_detector::{error, info};

/// How often the camera stats file is written. Frigate's camera watchdog
/// counts a stall when a camera's tracked frame time lags 2 seconds.
const STATS_INTERVAL: Duration = Duration::from_millis(250);

const USAGE: &str = "usage: frigate-detector < config.json
       frigate-detector bench [runs] [key=value ...]

bench loads a model and times inference on the selected device (device=AUTO
unless given). The keys are the model config keys. Without path it times
Frigate's default model. With path the other keys default as in Frigate's
model config (model_type=ssd width=320 height=320 input_tensor=nhwc
input_dtype=int), so give the ones the model's config sets.
For example, a custom YOLO model on the first GPU:
  frigate-detector bench 1000 device=0 path=/config/model_cache/yolov9-t.onnx \\
    model_type=yolo-generic width=320 height=320 input_tensor=nchw input_dtype=float";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let result = match args.first().map(String::as_str) {
        None => run(),
        Some("bench") => bench(&args[1..]),
        Some(_) => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut line = String::new();
    let mut stdin = std::io::stdin().lock();
    stdin
        .read_line(&mut line)
        .map_err(|e| format!("can't read the config: {e}"))?;
    let config = ServerConfig::from_json(&line)?;
    drop(stdin);

    // The supervisor holds stdin open while it wants the detector, so EOF means
    // it closed it or is gone. Commands queue while detection runners load; if
    // stdin closes before startup completes we exit immediately so slow GPU
    // compilation cannot orphan the process.
    let (tx, rx) = channel::<String>();
    let ready = Arc::new(AtomicBool::new(false));
    let stdin_ready = ready.clone();
    let stdin_socket = config.enrichment_socket.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else {
                break;
            };

            if tx.send(line).is_err() {
                break;
            }
        }

        drop(tx);
        if !stdin_ready.load(Ordering::Acquire) {
            if let Some(path) = stdin_socket {
                let _ = std::fs::remove_file(path);
            }
            std::process::exit(0);
        }
    });

    let env = init_runtime()?;

    // Start the enrichment RPC server and/or Rust embeddings maintainer
    // immediately so enrichment startup does not wait on detector runner warm-up.
    let registry = if config.enrichment_socket.is_some() || config.embeddings.is_some() {
        Some(Arc::new(EnrichmentRegistry::new(
            env.clone(),
            config.provider_options(),
        )))
    } else {
        None
    };

    let mut enrichment_server = if let (Some(socket_path), Some(reg)) =
        (config.enrichment_socket.clone(), registry.clone())
    {
        let server = EnrichmentServer::start(socket_path.clone(), reg)?;
        info!(
            "Enrichment RPC server listening on {}",
            socket_path.display()
        );
        Some(server)
    } else {
        None
    };

    let mut maintainer =
        if let (Some(emb_cfg), Some(reg)) = (config.embeddings.clone(), registry.clone()) {
            Some(MaintainerHandle::start(emb_cfg, reg)?)
        } else {
            None
        };

    // Load and warm up each detection runner sequentially so TensorRT and cuDNN
    // caches are never built concurrently.
    let mut factories: HashMap<String, DetectorFactory> =
        HashMap::with_capacity(config.runners.len());
    let mut runners = HashMap::new();
    for runner in &config.runners {
        let runner_config = config.runner_as_config(runner);
        info!(
            "Loading {} for {}",
            runner_config.path.display(),
            runner_config.name
        );
        let mut engine = Engine::load(&env, &runner_config)?;
        engine.warm_up()?;
        info!(
            "Detecting objects with {} for {} on {}",
            runner_config.path.display(),
            runner_config.name,
            engine.provider
        );

        let stats = Stats::open(runner_config.stats_path.as_deref())?;
        let metrics = Arc::new(RunnerMetrics::default());
        runners.insert(
            runner.name.clone(),
            (engine.provider.clone(), metrics.clone()),
        );
        let shared = Arc::new(Mutex::new((engine, stats)));
        let factory: DetectorFactory = Arc::new(move |setup| {
            Box::new(EngineDetector::new(shared.clone(), metrics.clone(), setup))
        });
        factories.insert(runner.name.clone(), factory);
    }

    let state_registry = registry
        .as_ref()
        .map(|r| r.state_registry())
        .unwrap_or_else(|| Arc::new(StateRegistry::new()));

    let state_coordinator = if let Some(ipc_cfg) = &config.state_ipc {
        Some(Arc::new(StateCoordinatorHandle::spawn(
            ipc_cfg.to_endpoints(),
            state_registry.clone(),
        )?))
    } else {
        None
    };

    let mut host = Host::with_state(
        factories,
        &config.output_endpoint,
        &config.shm_dir,
        Some(state_registry),
        state_coordinator.clone(),
    );

    if let Some(path) = config.camera_stats_path.clone() {
        let stats = host.stats.clone();
        std::thread::spawn(move || {
            loop {
                let snapshot = stats.lock().unwrap_or_else(|p| p.into_inner()).clone();

                if let Err(e) = write_stats(&path, &snapshot, &runners) {
                    error!("Failed to write the camera stats {}: {e}", path.display());
                }

                std::thread::sleep(STATS_INTERVAL);
            }
        });
    }

    ready.store(true, Ordering::Release);

    for line in rx {
        if line.trim().is_empty() {
            continue;
        }

        let command: Command = match serde_json::from_str(&line) {
            Ok(c) => c,
            Err(e) => {
                error!("Invalid command: {e}");
                continue;
            }
        };

        match command {
            Command::EmbeddingsUpdate(upd) => {
                if let Some(m) = &maintainer {
                    m.send_update(*upd);
                }
            }
            other => {
                if let Err(e) = host.handle(other) {
                    error!("{e}");
                }
            }
        }
    }

    host.shutdown();
    drop(host);
    if let Some(coord) = state_coordinator
        && let Ok(mut c) = Arc::try_unwrap(coord)
    {
        c.stop();
    }
    if let Some(mut m) = maintainer.take() {
        m.stop();
    }
    if let Some(mut server) = enrichment_server.take() {
        server.shutdown();
    }
    Ok(())
}

fn bench_config(overrides: &[String]) -> Result<Config, String> {
    let custom = overrides.iter().any(|arg| arg.starts_with("path="));

    // A custom model inherits nothing from the default model, whose input
    // settings would not fit it, but starts from the defaults of Frigate's
    // model config, as it would there.
    let mut config = if custom {
        serde_json::json!({ "model_type": "ssd", "width": 320, "height": 320 })
    } else {
        serde_json::json!({
            "path": "/yolox_nano.onnx",
            "model_type": "yolox",
            "width": 416,
            "height": 416,
            "input_tensor": "nchw",
            "input_dtype": "float_denorm",
        })
    };
    config["name"] = "bench".into();
    config["tensorrt_fp16"] = std::env::var("USE_FP16")
        .is_ok_and(|v| v.eq_ignore_ascii_case("true"))
        .into();

    for arg in overrides {
        let (key, value) = arg
            .split_once('=')
            .ok_or_else(|| format!("expected key=value, got {arg:?}\n{USAGE}"))?;
        config[key] = match key {
            "width" | "height" | "tensorrt_fp16" => {
                serde_json::from_str(value).map_err(|e| format!("invalid {key} {value:?}: {e}"))?
            }
            _ => serde_json::Value::from(value),
        };
    }

    Config::from_json(&config.to_string())
}

fn bench(args: &[String]) -> Result<(), String> {
    let (runs, overrides) = match args.first().map(|a| a.parse::<usize>()) {
        Some(Ok(runs)) => (runs, &args[1..]),
        _ => (500, args),
    };

    let config = bench_config(overrides)?;
    let env = init_runtime()?;

    let started = Instant::now();
    let mut engine = Engine::load(&env, &config)?;
    println!(
        "loaded {} on {} in {:.0} ms",
        config.path.display(),
        engine.provider,
        started.elapsed().as_secs_f64() * 1e3
    );

    // a gradient rather than a blank frame, so decoding has candidates to sort
    let frame: Vec<u8> = (0..config.width * config.height * 3)
        .map(|i| (i % 251) as u8)
        .collect();

    let started = Instant::now();
    engine.detect(&frame)?;
    println!(
        "first inference (warm up) took {:.1} ms",
        started.elapsed().as_secs_f64() * 1e3
    );

    let mut times: Vec<f64> = Vec::with_capacity(runs);

    for _ in 0..runs.max(1) {
        let started = Instant::now();
        engine.detect(&frame)?;
        times.push(started.elapsed().as_secs_f64() * 1e3);
    }

    let mean = times.iter().sum::<f64>() / times.len() as f64;
    times.sort_by(f64::total_cmp);
    let pct = |p: f64| times[((times.len() - 1) as f64 * p).round() as usize];
    println!(
        "{} runs on {}: mean {mean:.2} ms, p50 {:.2} ms, p90 {:.2} ms, p99 {:.2} ms, min {:.2} ms, max {:.2} ms",
        times.len(),
        engine.provider,
        pct(0.5),
        pct(0.9),
        pct(0.99),
        times[0],
        times[times.len() - 1],
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use frigate_detector::config::{InputDType, InputTensor};

    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn without_a_path_bench_runs_the_default_model() {
        let config = bench_config(&args(&["device=0"])).unwrap();

        assert_eq!(config.path, std::path::Path::new("/yolox_nano.onnx"));
        assert_eq!(config.input_dtype, InputDType::FloatDenorm);
        assert_eq!(config.device, "0");
    }

    #[test]
    fn a_custom_model_gets_frigates_model_defaults() {
        let config = bench_config(&args(&[
            "path=/config/model.onnx",
            "model_type=yolo-generic",
            "width=640",
            "height=640",
            "input_tensor=nchw",
        ]))
        .unwrap();

        assert_eq!(config.width, 640);
        assert_eq!(config.input_tensor, InputTensor::Nchw);
        assert_eq!(config.input_dtype, InputDType::Int);
    }
}
