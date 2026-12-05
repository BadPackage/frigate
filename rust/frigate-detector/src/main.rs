//! `frigate-detector` reads its config as one line of JSON on stdin and serves
//! detection requests until stdin closes.
//!
//! `frigate-detector bench [runs] [key=value ...]` times inference instead,
//! with the same config keys given on the command line (see `usage`).

use std::io::{BufRead, Read};
use std::process::ExitCode;
use std::time::Instant;

use frigate_detector::config::Config;
use frigate_detector::engine::{Engine, init_runtime};
use frigate_detector::{error, info, server};

const USAGE: &str = "usage: frigate-detector < config.json
       frigate-detector bench [runs] [key=value ...]

bench loads a model and times inference on the selected device. The keys are
the detector config keys, defaulting to Frigate's default model:
  path=/yolox_nano.onnx model_type=yolox width=416 height=416
  input_tensor=nchw input_dtype=float_denorm device=AUTO
For example, TensorRT with a custom YOLO model:
  frigate-detector bench 1000 device=Tensorrt path=/config/model_cache/yolov9-t.onnx \\
    model_type=yolo-generic width=320 height=320 input_dtype=float";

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
    let config = Config::from_json(&line)?;
    drop(stdin);

    // the supervisor holds stdin open while it wants the detector, so EOF
    // means it closed it or is gone
    std::thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin().lock().by_ref(), &mut std::io::sink());
        std::process::exit(0);
    });

    info!("Loading {} for {}", config.path.display(), config.name);
    let env = init_runtime()?;
    let mut engine = Engine::load(&env, &config)?;
    engine.warm_up()?;
    server::serve(&config, &mut engine)
}

fn bench(args: &[String]) -> Result<(), String> {
    let (runs, overrides) = match args.first().map(|a| a.parse::<usize>()) {
        Some(Ok(runs)) => (runs, &args[1..]),
        _ => (500, args),
    };

    let mut config = serde_json::json!({
        "name": "bench",
        "path": "/yolox_nano.onnx",
        "model_type": "yolox",
        "width": 416,
        "height": 416,
        "input_tensor": "nchw",
        "input_dtype": "float_denorm",
        "tensorrt_fp16": std::env::var("USE_FP16").is_ok_and(|v| v.eq_ignore_ascii_case("true")),
    });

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

    let config = Config::from_json(&config.to_string())?;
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
