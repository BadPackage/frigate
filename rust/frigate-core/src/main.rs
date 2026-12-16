//! `frigate-core` control-plane service binary.
//!
//! Starts the WebSocket server (default `127.0.0.1:5002`), ZMQ REP IPC control
//! endpoint (default `ipc:///tmp/cache/core_comms`), MQTT client worker, and
//! WebPush notification worker. Until Step 1.5, Python pushes the parsed
//! `CoreConfig` over `core_comms` (`configure`).

use std::process::ExitCode;
use std::sync::{Arc, RwLock};

use frigate_core::bookkeeping::BookkeepingManager;
use frigate_core::config::CoreConfig;
use frigate_core::dispatcher::CoreDispatcher;
use frigate_core::ipc::{CoreIpcServer, PythonCommsClient};
use frigate_core::{error, info};

#[tokio::main]
async fn main() -> ExitCode {
    if let Err(e) = run().await {
        error!("{e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

async fn run() -> Result<(), String> {
    let mut cfg = CoreConfig::default();

    if let Ok(ws_bind) = std::env::var("FRIGATE_CORE_WS_BIND")
        && !ws_bind.is_empty()
    {
        cfg.ws_bind = ws_bind;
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
    let core_comms = cfg.ipc.core_comms.clone();
    let python_comms = cfg.ipc.python_comms.clone();

    let shared_cfg = Arc::new(RwLock::new(cfg));
    let dispatcher = CoreDispatcher::new(shared_cfg.clone());
    let bookkeeping = BookkeepingManager::new(shared_cfg, dispatcher.clone());

    let py_client = PythonCommsClient::new(python_comms);
    dispatcher.set_python_forwarder(Arc::new(move |topic, payload| {
        py_client.send(topic, payload);
    }));

    dispatcher.start_transports();

    let mut ipc_server =
        CoreIpcServer::start_with_bookkeeping(core_comms, dispatcher.clone(), bookkeeping.clone())?;

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let ws_hub = dispatcher.ws.clone();
    let ws_task = tokio::spawn(async move {
        if let Err(e) = ws_hub.serve(&ws_bind, shutdown_rx).await {
            error!("{e}");
        }
    });

    info!("frigate-core started");

    wait_for_shutdown_signal().await;
    info!("frigate-core shutting down...");

    let _ = shutdown_tx.send(true);
    bookkeeping.stop_before_recording_flush();
    bookkeeping.flush_recordings_and_stop();
    ipc_server.stop();
    dispatcher.shutdown().await;
    let _ = ws_task.await;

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
