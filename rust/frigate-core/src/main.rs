//! `frigate-core` control-plane binary.
//!
//! Subcommands:
//! - `frigate-core` (default): runs the full Rust control plane (config +
//!   migrations, SQLite + bookkeeping, MQTT/WebSocket/WebPush, HTTP API on
//!   `127.0.0.1:5003`, ZMQ IPC on `ipc:///tmp/cache/core_comms`, GenAI, ONVIF,
//!   and `frigate-detector` + `frigate-stream` supervision + watchdogs).
//! - `frigate-core http-settings`: emits HTTP front-door JSON settings for
//!   `frigate-stream serve` (replaces `get_http_settings.py`).
//! - `frigate-core safe-sentinel <read PATH | write PATH CONTENT>`: root-safe
//!   sentinel file helper for `prepare/run` (replaces `/usr/local/bin/safe-sentinel`).
//! - `frigate-core openapi-spec [--check] [PATH]`: validates or emits the
//!   OpenAPI auth spec from the canonical Rust route table.
//! - `frigate-core config-translations [--check] [DIR]`: generates or checks
//!   `web/public/locales/en/config/{global,cameras}.json` from the Rust schema.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, RwLock};

use frigate_config::{FrigateConfig, migrate_config_file};
use frigate_core::api::{ApiState, openapi, serve_api};
use frigate_core::bookkeeping::BookkeepingManager;
use frigate_core::config::CoreConfig;
use frigate_core::dispatcher::CoreDispatcher;
use frigate_core::ipc::{CoreIpcServer, PythonCommsClient};
use frigate_core::supervision::{SupervisionManager, core_config_from_frigate};
use frigate_core::{error, info, warning};

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(cmd) = args.first().map(String::as_str) {
        match cmd {
            "http-settings" => return run_http_settings(),
            "safe-sentinel" => return run_safe_sentinel(&args[1..]),
            "openapi-spec" => return run_openapi_spec(&args[1..]),
            "config-translations" => return run_config_translations(&args[1..]),
            _ => {}
        }
    }

    if let Err(e) = run_daemon().await {
        error!("{e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn config_dir_from_env() -> PathBuf {
    std::env::var("CONFIG_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/config"))
}

fn run_http_settings() -> ExitCode {
    let dir = config_dir_from_env();
    match frigate_config::http_settings::build_http_settings(&dir) {
        Ok(val) => {
            println!("{val}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("http-settings error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_safe_sentinel(args: &[String]) -> ExitCode {
    match frigate_core::safe_sentinel::run_cli(args) {
        Ok(Some(text)) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Ok(None) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run_openapi_spec(args: &[String]) -> ExitCode {
    let check = args.iter().any(|a| a == "--check");
    let path = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/static/frigate-api.yaml"));

    if check {
        match std::fs::read_to_string(&path) {
            Ok(yaml) => match openapi::verify_against_yaml(&yaml) {
                Ok(()) => {
                    println!(
                        "{} is up to date ({} operations verified)",
                        path.display(),
                        openapi::ROUTE_SPECS.len()
                    );
                    ExitCode::SUCCESS
                }
                Err(diffs) => {
                    for d in diffs {
                        eprintln!("{d}");
                    }
                    ExitCode::FAILURE
                }
            },
            Err(e) => {
                eprintln!("Failed reading {}: {e}", path.display());
                ExitCode::FAILURE
            }
        }
    } else {
        let yaml = openapi::generate_minimal_openapi_yaml();
        if let Err(e) = std::fs::write(&path, yaml) {
            eprintln!("Failed writing {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        println!("Wrote {}", path.display());
        ExitCode::SUCCESS
    }
}

fn run_config_translations(args: &[String]) -> ExitCode {
    let check = args.iter().any(|a| a == "--check");
    let out_dir = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("web/public/locales/en/config"));
    let (global, cameras) = frigate_config::translations::extract_config_translations();
    let global_str = serde_json::to_string_pretty(&global).unwrap_or_default() + "\n";
    let cameras_str = serde_json::to_string_pretty(&cameras).unwrap_or_default() + "\n";

    let g_path = out_dir.join("global.json");
    let c_path = out_dir.join("cameras.json");
    if check {
        let g_cur = std::fs::read_to_string(&g_path).unwrap_or_default();
        let c_cur = std::fs::read_to_string(&c_path).unwrap_or_default();
        if g_cur == global_str && c_cur == cameras_str {
            println!("Config translations are up to date");
            ExitCode::SUCCESS
        } else {
            eprintln!("Config translations out of date in {}", out_dir.display());
            ExitCode::FAILURE
        }
    } else {
        let _ = std::fs::create_dir_all(&out_dir);
        if let Err(e) = std::fs::write(&g_path, global_str) {
            eprintln!("Failed writing {}: {e}", g_path.display());
            return ExitCode::FAILURE;
        }
        if let Err(e) = std::fs::write(&c_path, cameras_str) {
            eprintln!("Failed writing {}: {e}", c_path.display());
            return ExitCode::FAILURE;
        }
        println!("Wrote {} and {}", g_path.display(), c_path.display());
        ExitCode::SUCCESS
    }
}

async fn run_daemon() -> Result<(), String> {
    let standalone = std::env::var("FRIGATE_STANDALONE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);

    let config_dir = config_dir_from_env();
    let (full_cfg, mut cfg) = if standalone {
        let cfg_file = frigate_config::types::find_config_file(&config_dir);
        if cfg_file.exists() {
            if let Err(e) = migrate_config_file(&cfg_file) {
                warning!("Config migration warning for {}: {e}", cfg_file.display());
            }
            match FrigateConfig::parse_file(&cfg_file) {
                Ok(parsed) => {
                    let core = core_config_from_frigate(&parsed, &config_dir);
                    (Some(parsed), core)
                }
                Err(e) => {
                    warning!(
                        "Failed loading {}: {e}; using default config",
                        cfg_file.display()
                    );
                    let default_fc = FrigateConfig::default();
                    let core = core_config_from_frigate(&default_fc, &config_dir);
                    (Some(default_fc), core)
                }
            }
        } else {
            let default_fc = FrigateConfig::default();
            let core = core_config_from_frigate(&default_fc, &config_dir);
            (Some(default_fc), core)
        }
    } else {
        (None, CoreConfig::default())
    };

    if let Ok(ws_bind) = std::env::var("FRIGATE_CORE_WS_BIND")
        && !ws_bind.is_empty()
    {
        cfg.ws_bind = ws_bind;
    }
    if let Ok(api_bind) = std::env::var("FRIGATE_CORE_API_BIND") {
        cfg.api_bind = api_bind;
    }
    if let Ok(ep) = std::env::var("FRIGATE_CORE_COMMS")
        && !ep.is_empty()
    {
        cfg.ipc.core_comms = ep;
    }
    if let Ok(ep) = std::env::var("FRIGATE_PYTHON_COMMS")
        && !ep.is_empty()
    {
        cfg.ipc.python_comms = ep;
    }

    let ws_bind = cfg.ws_bind.clone();
    let api_bind = cfg.api_bind.clone();
    let core_comms = cfg.ipc.core_comms.clone();
    let python_comms = cfg.ipc.python_comms.clone();

    let shared_cfg = Arc::new(RwLock::new(cfg));
    let dispatcher = CoreDispatcher::new(shared_cfg.clone());
    let bookkeeping = BookkeepingManager::new(shared_cfg.clone(), dispatcher.clone());
    let api_state = ApiState::new(shared_cfg.clone(), dispatcher.clone(), bookkeeping.clone());

    if let Some(ref fc) = full_cfg {
        api_state.swap_frigate_config(fc.clone());
    }

    if !standalone {
        let py_client = PythonCommsClient::new(python_comms);
        dispatcher.set_python_forwarder(Arc::new(move |topic, payload| {
            py_client.send(topic, payload);
        }));
    } else {
        // Wire native Rust PTZ, profile, and WebPush token expiry handlers
        let onvif = api_state.onvif.clone();
        dispatcher.set_ptz_handler(Arc::new(move |cam, cmd| {
            let onvif = onvif.clone();
            std::thread::spawn(move || {
                if let Err(e) = onvif.handle_command(&cam, &cmd) {
                    warning!("ONVIF PTZ command '{cmd}' failed for {cam}: {e}");
                }
            });
        }));

        let profile_state = api_state.clone();
        dispatcher.set_profile_handler(Arc::new(move |profile_name| {
            let mut updated_cfg = profile_state
                .full_config
                .read()
                .map(|c| c.clone())
                .unwrap_or_default();
            let res = profile_state
                .profile_manager
                .lock()
                .map_err(|_| "profile lock poisoned".to_string())
                .and_then(|mut pm| pm.activate(&mut updated_cfg, profile_name.as_deref()));
            match res {
                Ok(()) => {
                    let state_str = updated_cfg
                        .active_profile
                        .clone()
                        .unwrap_or_else(|| "none".to_string());
                    profile_state.swap_frigate_config(updated_cfg);
                    profile_state.dispatcher.publish(
                        "profile/state",
                        serde_json::Value::String(state_str),
                        true,
                        false,
                        false,
                    );
                }
                Err(e) => {
                    warning!("Profile activation via MQTT/WS failed: {e}");
                }
            }
        }));

        let expire_bk = bookkeeping.clone();
        dispatcher.set_expire_push_handler(Arc::new(move |username, endpoint| {
            if let Some(db) = expire_bk.db() {
                let _ = db.query(|conn| {
                    let raw: Option<String> = conn
                        .query_row(
                            "SELECT notification_tokens FROM user WHERE username = ?1",
                            rusqlite::params![username],
                            |r| r.get(0),
                        )
                        .ok()
                        .flatten();
                    if let Some(json_str) = raw
                        && let Ok(mut tokens) =
                            serde_json::from_str::<Vec<serde_json::Value>>(&json_str)
                    {
                        let before = tokens.len();
                        tokens.retain(|t| {
                            t.get("endpoint").and_then(|v| v.as_str()) != Some(endpoint.as_str())
                        });
                        if tokens.len() != before
                            && let Ok(serialized) = serde_json::to_string(&tokens)
                        {
                            let _ = conn.execute(
                                "UPDATE user SET notification_tokens = ?1 WHERE username = ?2",
                                rusqlite::params![serialized, username],
                            );
                        }
                    }
                    Ok(())
                });
            }
        }));
    }

    dispatcher.start_transports();

    let mut ipc_server = CoreIpcServer::start_with_api(
        core_comms,
        dispatcher.clone(),
        bookkeeping.clone(),
        Some(api_state.clone()),
    )?;

    // In standalone mode, initialize SQLite + migrations + auth + bookkeeping + supervisors
    let supervision = if let Some(ref fc) = full_cfg {
        if let Err(e) = bookkeeping.start(true) {
            warning!("Standalone bookkeeping start warning: {e}");
        }
        api_state.on_db_ready();

        let spawn_workers = std::env::var("FRIGATE_SUPERVISE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        if spawn_workers {
            Some(SupervisionManager::start(
                fc,
                shared_cfg.clone(),
                dispatcher.clone(),
                bookkeeping.clone(),
                api_state.notices.clone(),
            ))
        } else {
            None
        }
    } else {
        None
    };

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let ws_hub = dispatcher.ws.clone();
    let ws_shutdown = shutdown_rx.clone();
    let ws_task = tokio::spawn(async move {
        if let Err(e) = ws_hub.serve(&ws_bind, ws_shutdown).await {
            error!("{e}");
        }
    });

    let api_task = if !api_bind.is_empty() {
        let api_shutdown = shutdown_rx.clone();
        Some(tokio::spawn(async move {
            if let Err(e) = serve_api(api_state, &api_bind, api_shutdown).await {
                error!("{e}");
            }
        }))
    } else {
        None
    };

    info!("frigate-core started (standalone={standalone})");

    wait_for_shutdown_signal().await;
    info!("frigate-core shutting down...");

    let _ = shutdown_tx.send(true);
    if let Some(ref sup) = supervision {
        sup.stop_watchdogs();
    }
    bookkeeping.stop_before_recording_flush();
    if let Some(ref sup) = supervision {
        sup.stop_stream();
    }
    bookkeeping.flush_recordings_and_stop();
    if let Some(ref sup) = supervision {
        sup.stop_inference();
    }
    ipc_server.stop();
    dispatcher.shutdown().await;
    let _ = ws_task.await;
    if let Some(task) = api_task {
        let _ = task.await;
    }

    info!("frigate-core stopped");
    Ok(())
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
