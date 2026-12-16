//! Chat and VLM monitor endpoints (`frigate/api/chat.py`, 6 routes).
//! Native GenAI chat/VLM providers land in Step 1.5; during Step 1.4 these
//! bridge cleanly to Python when `python_api_url` is set.

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Uri};
use axum::response::Response;
use axum::routing::{get, post};

use super::state::ApiState;

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/chat/tools", get(proxy_get))
        .route("/chat/execute", post(proxy_post))
        .route("/chat/completion", post(proxy_post))
        .route(
            "/vlm/monitor",
            get(proxy_get).post(proxy_post).delete(proxy_delete),
        )
}

async fn proxy_get(State(state): State<ApiState>, headers: HeaderMap, uri: Uri) -> Response {
    let pq = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    state
        .proxy_to_python(Method::GET, pq, &headers, Vec::new())
        .await
}

async fn proxy_post(
    State(state): State<ApiState>,
    headers: HeaderMap,
    uri: Uri,
    body: Bytes,
) -> Response {
    let pq = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    state
        .proxy_to_python(Method::POST, pq, &headers, body.to_vec())
        .await
}

async fn proxy_delete(State(state): State<ApiState>, headers: HeaderMap, uri: Uri) -> Response {
    let pq = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    state
        .proxy_to_python(Method::DELETE, pq, &headers, Vec::new())
        .await
}
