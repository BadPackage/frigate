//! The go2rtc compatible HTTP API that Frigate and nginx use.
//!
//! - `GET /api/streams` lists streams; with `src` it connects that one and
//!   describes its media.
//! - `PUT /api/streams?name=..&src=..` adds or changes a stream, and
//!   `DELETE /api/streams?src=..` removes it.
//! - `GET /api/ws?src=..` is the live view WebSocket: MSE or WebRTC.
//! - `POST /api/webrtc?src=..` answers a WebRTC offer (WHEP style).
//! - `GET /api/stream.mp4?src=..` streams fragmented MP4.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, RawQuery, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::hub::{Hub, RecvError, Stream, VIEWER_MAX_DELAY, is_internal};
use crate::live::{Fmp4, Push, Supported};
use crate::output::jsmpeg::Jsmpeg;
use crate::source::masked;
use crate::webrtc::WebRtc;
use crate::{debug, info};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// A live viewer taking no data for this long is dropped.
const SEND_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone)]
pub struct Api {
    pub hub: Arc<Hub>,
    pub webrtc: Option<Arc<WebRtc>>,
    pub jsmpeg: Arc<Jsmpeg>,
}

pub fn router(api: Api) -> Router {
    Router::new()
        .route("/api", get(info))
        .route(
            "/api/streams",
            get(streams)
                .put(put_stream)
                .patch(put_stream)
                .delete(delete_stream),
        )
        .route("/api/ws", get(websocket))
        .route("/api/webrtc", post(webrtc_offer))
        .route("/api/stream.mp4", get(stream_mp4))
        .route("/api/jsmpeg/{name}", get(jsmpeg))
        .with_state(api)
}

async fn info() -> impl IntoResponse {
    axum::Json(json!({ "version": env!("CARGO_PKG_VERSION"), "server": "frigate-stream" }))
}

#[derive(Deserialize)]
struct Src {
    src: Option<String>,
}

fn producer(stream: &Stream, medias: Option<Vec<String>>) -> Value {
    let url = stream.with_status(|s| s.url.clone());
    let url = if url.is_empty() {
        stream
            .sources()
            .first()
            .map(|s| masked(s))
            .unwrap_or_default()
    } else {
        url
    };

    match medias {
        Some(medias) => json!({ "url": url, "medias": medias }),
        None => json!({ "url": url }),
    }
}

fn consumers(stream: &Stream) -> Value {
    let list: Vec<Value> = stream
        .consumers()
        .into_iter()
        .map(|c| json!({ "format_name": c }))
        .collect();

    if list.is_empty() {
        Value::Null
    } else {
        Value::Array(list)
    }
}

async fn streams(State(api): State<Api>, Query(query): Query<Src>) -> Response {
    let Some(name) = query.src else {
        let all: BTreeMap<String, Value> = api
            .hub
            .list_public()
            .iter()
            .map(|s| {
                (
                    s.name.clone(),
                    json!({ "producers": [producer(s, None)], "consumers": consumers(s) }),
                )
            })
            .collect();
        return axum::Json(all).into_response();
    };

    let Some(stream) = api.hub.get_public(&name) else {
        return (StatusCode::NOT_FOUND, "stream not found").into_response();
    };

    // like go2rtc, describing a stream connects it
    let mut sub = stream.subscribe("probe");
    let medias = sub.wait_tracks(CONNECT_TIMEOUT).await.map(|t| t.medias());
    drop(sub);

    axum::Json(json!({
        "producers": [producer(&stream, Some(medias.unwrap_or_default()))],
        "consumers": consumers(&stream),
    }))
    .into_response()
}

fn query_values(query: &str, key: &str) -> Vec<String> {
    url::form_urlencoded::parse(query.as_bytes())
        .filter(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
        .collect()
}

async fn put_stream(State(api): State<Api>, RawQuery(query): RawQuery) -> Response {
    let query = query.unwrap_or_default();
    let sources = query_values(&query, "src");
    let Some(name) = query_values(&query, "name")
        .into_iter()
        .next()
        .or_else(|| sources.first().cloned())
    else {
        return (StatusCode::BAD_REQUEST, "no stream name").into_response();
    };

    if is_internal(&name) {
        return (StatusCode::FORBIDDEN, "reserved stream name").into_response();
    }

    // PUT with a name only adds an empty stream, as in go2rtc
    info!("Setting stream {name}");
    api.hub.set(&name, sources);
    StatusCode::OK.into_response()
}

async fn delete_stream(State(api): State<Api>, Query(query): Query<Src>) -> Response {
    match query.src {
        Some(name) if !is_internal(&name) && api.hub.remove(&name) => {
            info!("Removed stream {name}");
            StatusCode::OK.into_response()
        }
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn websocket(
    State(api): State<Api>,
    Query(query): Query<Src>,
    headers: axum::http::HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    let Some(stream) = query.src.and_then(|name| api.hub.get_public(&name)) else {
        return (StatusCode::NOT_FOUND, "stream not found").into_response();
    };

    let viewer_host = crate::webrtc::viewer_host(&headers);

    upgrade.on_upgrade(move |socket| async move {
        if let Err(e) = serve_websocket(api, stream, socket, viewer_host).await {
            debug!("Live view WebSocket ended: {e}");
        }
    })
}

/// A JSMpeg viewer: MPEG-TS pictures of a camera or Birdseye, binary
/// messages. Who may watch which camera is checked by `/auth` in front.
async fn jsmpeg(
    State(api): State<Api>,
    axum::extract::Path(name): axum::extract::Path<String>,
    upgrade: WebSocketUpgrade,
) -> Response {
    let Some(mut viewer) = api.jsmpeg.join(&name) else {
        return (StatusCode::NOT_FOUND, "camera not found").into_response();
    };

    upgrade.on_upgrade(move |mut socket| async move {
        loop {
            tokio::select! {
                picture = viewer.rx.recv() => match picture {
                    Ok(data) => {
                        let sent =
                            tokio::time::timeout(SEND_TIMEOUT, socket.send(Message::Binary(data)))
                                .await;

                        if !matches!(sent, Ok(Ok(()))) {
                            break;
                        }
                    }
                    // a slow viewer skips ahead; MPEG-1 recovers at the next
                    // key frame
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                },
                incoming = socket.recv() => match incoming {
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    Some(Ok(_)) => continue,
                },
            }
        }

        debug!("JSMpeg viewer of {name} left");
    })
}

fn text(kind: &str, value: impl Into<Value>) -> Message {
    Message::Text(
        json!({ "type": kind, "value": value.into() })
            .to_string()
            .into(),
    )
}

async fn serve_websocket(
    api: Api,
    stream: Arc<Stream>,
    mut socket: WebSocket,
    viewer_host: Option<String>,
) -> Result<(), String> {
    let request: Value = loop {
        match socket.recv().await {
            Some(Ok(Message::Text(t))) => {
                break serde_json::from_str(&t).map_err(|e| e.to_string())?;
            }
            Some(Ok(Message::Close(_))) | None => return Ok(()),
            Some(Ok(_)) => continue,
            Some(Err(e)) => return Err(e.to_string()),
        }
    };

    let kind = request["type"].as_str().unwrap_or_default().to_string();
    let value = request["value"].as_str().unwrap_or_default().to_string();

    match kind.as_str() {
        "mse" => serve_mse(stream, socket, &value).await,
        "webrtc/offer" | "webrtc" => match &api.webrtc {
            Some(webrtc) => {
                webrtc
                    .serve_websocket(
                        stream,
                        socket,
                        &value,
                        viewer_host.as_deref(),
                        request["probe"] == true,
                    )
                    .await
            }
            None => {
                let _ = socket.send(text("error", "webrtc is disabled")).await;
                Ok(())
            }
        },
        other => {
            let _ = socket
                .send(text("error", format!("unsupported request {other}")))
                .await;
            Ok(())
        }
    }
}

async fn serve_mse(stream: Arc<Stream>, mut socket: WebSocket, codecs: &str) -> Result<(), String> {
    let mut sub = stream.subscribe("mse").live(VIEWER_MAX_DELAY);
    let Some(tracks) = sub.wait_tracks(CONNECT_TIMEOUT).await else {
        let _ = socket.send(text("error", "stream is offline")).await;
        return Ok(());
    };

    let supported = Supported::parse(codecs);
    let Some((mut muxer, init, mime)) = Fmp4::new(&tracks, &supported) else {
        let _ = socket
            .send(text(
                "error",
                format!("codecs not matched: {}", tracks.medias().join(", ")),
            ))
            .await;
        return Ok(());
    };

    socket
        .send(text("mse", mime))
        .await
        .map_err(|e| e.to_string())?;
    socket
        .send(Message::Binary(init.into()))
        .await
        .map_err(|e| e.to_string())?;

    loop {
        tokio::select! {
            message = socket.recv() => match message {
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return Ok(()),
                Some(Ok(_)) => {}
            },
            frame = sub.recv() => {
                let frame = match frame {
                    Ok(frame) => frame,
                    Err(RecvError::Lagged(_)) => {
                        muxer.lagged();
                        continue;
                    }
                    Err(RecvError::Closed) => return Ok(()),
                };

                match muxer.push(&frame) {
                    Push::Skip => {}
                    Push::Fragment(data) => {
                        tokio::time::timeout(SEND_TIMEOUT, socket.send(Message::Binary(data.into())))
                            .await
                            .map_err(|_| "the viewer stopped taking data".to_string())?
                            .map_err(|e| e.to_string())?
                    }
                    Push::Restart => {
                        let _ = socket.send(Message::Close(None)).await;
                        return Ok(());
                    }
                }
            }
        }
    }
}

async fn stream_mp4(State(api): State<Api>, Query(query): Query<Src>) -> Response {
    let Some(stream) = query.src.and_then(|name| api.hub.get_public(&name)) else {
        return (StatusCode::NOT_FOUND, "stream not found").into_response();
    };

    let mut sub = stream.subscribe("mp4").live(VIEWER_MAX_DELAY);
    let Some(tracks) = sub.wait_tracks(CONNECT_TIMEOUT).await else {
        return (StatusCode::NOT_FOUND, "stream is offline").into_response();
    };

    let Some((mut muxer, init, mime)) = Fmp4::new(&tracks, &Supported::all()) else {
        return (StatusCode::UNSUPPORTED_MEDIA_TYPE, "no supported codecs").into_response();
    };

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    tokio::spawn(async move {
        if tx.send(Ok(init.into())).await.is_err() {
            return;
        }

        loop {
            let frame = match sub.recv().await {
                Ok(frame) => frame,
                Err(RecvError::Lagged(_)) => {
                    muxer.lagged();
                    continue;
                }
                Err(RecvError::Closed) => return,
            };

            match muxer.push(&frame) {
                Push::Skip => {}
                Push::Fragment(data) => {
                    let sent = tokio::time::timeout(SEND_TIMEOUT, tx.send(Ok(data.into()))).await;
                    if !matches!(sent, Ok(Ok(()))) {
                        return;
                    }
                }
                Push::Restart => return,
            }
        }
    });

    let body = Body::from_stream(tokio_stream_from(rx));
    Response::builder()
        .header(header::CONTENT_TYPE, mime)
        .header(header::CACHE_CONTROL, "no-cache")
        .body(body)
        .expect("valid response")
}

fn tokio_stream_from<T: Send + 'static>(
    mut rx: mpsc::Receiver<T>,
) -> impl futures::Stream<Item = T> + Send + 'static {
    futures::stream::poll_fn(move |cx| rx.poll_recv(cx))
}

async fn webrtc_offer(
    State(api): State<Api>,
    Query(query): Query<Src>,
    headers: axum::http::HeaderMap,
    body: Bytes,
) -> Response {
    let Some(webrtc) = api.webrtc.clone() else {
        return (StatusCode::NOT_FOUND, "webrtc is disabled").into_response();
    };

    let Some(stream) = query.src.and_then(|name| api.hub.get_public(&name)) else {
        return (StatusCode::NOT_FOUND, "stream not found").into_response();
    };

    let json_body = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("json"));
    let offer = if json_body {
        serde_json::from_slice::<Value>(&body)
            .ok()
            .and_then(|v| v["sdp"].as_str().map(str::to_string))
            .unwrap_or_default()
    } else {
        String::from_utf8_lossy(&body).into_owned()
    };

    let viewer_host = crate::webrtc::viewer_host(&headers);

    match webrtc.answer(stream, &offer, viewer_host.as_deref()).await {
        Ok(answer) if json_body => {
            axum::Json(json!({ "type": "answer", "sdp": answer })).into_response()
        }
        Ok(answer) => Response::builder()
            .status(StatusCode::CREATED)
            .header(header::CONTENT_TYPE, "application/sdp")
            .body(Body::from(answer))
            .expect("valid response"),
        Err(e) => (StatusCode::BAD_REQUEST, e).into_response(),
    }
}
