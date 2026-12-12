//! A few seconds of caching for JSON answers of the API, per user, so a
//! page full of widgets asking the same thing costs one request.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::header::{self, HeaderMap};
use http::{Response, StatusCode};
use http_body_util::{BodyExt, Limited};
use hyper::body::Incoming;

use crate::http::body::{self, Body, Error};

const TTL: Duration = Duration::from_secs(5);
/// Answers larger than this are passed through, not kept.
const MAX_ENTRY: usize = 1 << 20;
const MAX_TOTAL: usize = 16 << 20;

#[derive(Clone)]
pub struct Entry {
    at: Instant,
    headers: HeaderMap,
    body: Bytes,
}

#[derive(Default)]
pub struct ApiCache {
    entries: Mutex<HashMap<String, Entry>>,
}

/// Whether the client asked to skip the cache.
pub fn bypassed(request: &HeaderMap) -> bool {
    request
        .get("x-cache-bypass")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether an upstream answer may be kept.
fn storable(response: &Response<Incoming>) -> bool {
    let headers = response.headers();
    let json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "application/json");
    let private = headers
        .get_all(header::CACHE_CONTROL)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .any(|v| v.contains("no-store") || v.contains("private") || v.contains("no-cache"));
    let small = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok())
        .is_some_and(|n| n <= MAX_ENTRY);

    response.status() == StatusCode::OK
        && json
        && small
        && !private
        && !headers.contains_key(header::SET_COOKIE)
        && headers.get(header::VARY).is_none_or(|v| v != "*")
}

impl ApiCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &str) -> Option<Entry> {
        let entries = self.entries.lock().unwrap();
        entries.get(key).filter(|e| e.at.elapsed() < TTL).cloned()
    }

    fn insert(&self, key: String, entry: Entry) {
        let mut entries = self.entries.lock().unwrap();
        entries.retain(|_, e| e.at.elapsed() < TTL);
        let used: usize = entries.values().map(|e| e.body.len()).sum();

        if used + entry.body.len() <= MAX_TOTAL {
            entries.insert(key, entry);
        }
    }

    /// Keeps an upstream answer if it may be kept; the answer to send
    /// either way.
    pub async fn store(&self, key: String, response: Response<Incoming>) -> Response<Body> {
        if !storable(&response) {
            let (parts, incoming) = response.into_parts();
            return Response::from_parts(parts, incoming.map_err(Error::from).boxed_unsync());
        }

        let (parts, incoming) = response.into_parts();
        let data = match Limited::new(incoming, MAX_ENTRY).collect().await {
            Ok(collected) => collected.to_bytes(),
            Err(_) => return body::status(StatusCode::BAD_GATEWAY),
        };
        self.insert(
            key,
            Entry {
                at: Instant::now(),
                headers: parts.headers.clone(),
                body: data.clone(),
            },
        );
        Response::from_parts(parts, body::full(data))
    }
}

impl Entry {
    pub fn response(&self) -> Response<Body> {
        let mut response = Response::new(body::full(self.body.clone()));
        *response.headers_mut() = self.headers.clone();
        response
    }
}
