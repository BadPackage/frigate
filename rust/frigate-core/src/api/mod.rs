//! Axum HTTP API server for `frigate-core` (Step 1.4).
//!
//! Hosts all 193 HTTP API endpoints behind CSRF and `require_admin_by_default`
//! middleware, bound on `FRIGATE_CORE_API_BIND` (default `127.0.0.1:5003`).

pub mod app;
pub mod auth;
pub mod camera;
pub mod chat;
pub mod classification;
pub mod config_view;
pub mod debug_replay;
pub mod events;
pub mod export;
pub mod hardware;
pub mod media;
pub mod motion_search;
pub mod notices;
pub mod notification;
pub mod openapi;
pub mod preview;
pub mod record;
pub mod review;
pub mod state;

use axum::Router;
use axum::middleware;
use tokio::net::TcpListener;
use tokio::sync::watch;

pub use state::ApiState;

/// Build the complete Axum router with all 16 sub-routers and global middleware.
pub fn build_router(state: ApiState) -> Router {
    Router::new()
        .merge(auth::router())
        .merge(camera::router())
        .merge(chat::router())
        .merge(classification::router())
        .merge(review::router())
        .merge(app::router())
        .merge(preview::router())
        .merge(notification::router())
        .merge(export::router())
        .merge(hardware::router())
        .merge(notices::router())
        .merge(events::router())
        .merge(media::router())
        .merge(motion_search::router())
        .merge(record::router())
        .merge(debug_replay::router())
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::default_admin_middleware,
        ))
        .layer(middleware::from_fn(auth::csrf_middleware))
        .with_state(state)
}

/// Bind and serve the HTTP API until `shutdown_rx` signals `true`.
pub async fn serve_api(
    state: ApiState,
    bind_addr: &str,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<(), String> {
    let listener = TcpListener::bind(bind_addr)
        .await
        .map_err(|e| format!("Failed to bind core API on {bind_addr}: {e}"))?;
    info!("frigate-core HTTP API listening on {bind_addr}");

    let router = build_router(state);
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            let _ = shutdown_rx.wait_for(|v| *v).await;
        })
        .await
        .map_err(|e| format!("Core API server error: {e}"))
}
