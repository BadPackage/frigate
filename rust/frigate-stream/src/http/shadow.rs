//! Route-by-route shadow mode and cutover control for migrating HTTP API
//! endpoints from Python (`127.0.0.1:5001`) to `frigate-core` (`127.0.0.1:5003`).

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::header::{self, HeaderMap};
use http::{Method, StatusCode};
use http_body_util::{BodyExt, Limited};
use serde_json::Value;
use tokio::sync::Semaphore;

use crate::http::Ctx;
use crate::http::auth::Identity;
use crate::http::upstream::Upstream;

const SHADOW_TIMEOUT: Duration = Duration::from_secs(10);
pub const SHADOW_MAX_BYTES: usize = 2 << 20; // 2 MiB cap for shadow buffering
const MAX_CONCURRENT_SHADOWS: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteDecision {
    Python,
    Shadow(String),
    Core(String),
}

#[derive(Debug, Clone)]
pub struct CoreRouting {
    pub core_api: Option<String>,
    pub shadow_routes: Vec<String>,
    pub cutover_routes: Vec<String>,
    permits: Arc<Semaphore>,
}

impl CoreRouting {
    pub fn from_settings_and_env(
        settings_core_api: Option<&str>,
        settings_shadow: &[String],
        settings_cutover: &[String],
    ) -> Self {
        let env_api = std::env::var("FRIGATE_CORE_API_URL")
            .or_else(|_| std::env::var("FRIGATE_CORE_API"))
            .ok();
        let raw_api = env_api
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| settings_core_api.filter(|s| !s.trim().is_empty()));
        let core_api = raw_api.map(normalize_authority).filter(|s| !s.is_empty());

        let shadow_routes = match std::env::var("FRIGATE_CORE_SHADOW_ROUTES") {
            Ok(v) if !v.trim().is_empty() => parse_route_list(&v),
            _ => settings_shadow
                .iter()
                .map(|s| normalize_pattern(s))
                .filter(|s| !s.is_empty())
                .collect(),
        };
        let cutover_routes = match std::env::var("FRIGATE_CORE_CUTOVER_ROUTES") {
            Ok(v) if !v.trim().is_empty() => parse_route_list(&v),
            _ => settings_cutover
                .iter()
                .map(|s| normalize_pattern(s))
                .filter(|s| !s.is_empty())
                .collect(),
        };

        Self {
            core_api,
            shadow_routes,
            cutover_routes,
            permits: Arc::new(Semaphore::new(MAX_CONCURRENT_SHADOWS)),
        }
    }

    pub fn decide(&self, api_path: &str, method: &Method) -> RouteDecision {
        let Some(ref core) = self.core_api else {
            return RouteDecision::Python;
        };
        if matches_any(&self.cutover_routes, api_path) {
            return RouteDecision::Core(core.clone());
        }
        if (method == Method::GET || method == Method::HEAD)
            && matches_any(&self.shadow_routes, api_path)
        {
            return RouteDecision::Shadow(core.clone());
        }
        RouteDecision::Python
    }

    pub fn auth_backend<'a>(&'a self, default_api: &'a str) -> &'a str {
        if let Some(ref core) = self.core_api
            && matches_any(&self.cutover_routes, "/auth")
        {
            return core.as_str();
        }
        default_api
    }

    pub fn vod_backend<'a>(&'a self, default_api: &'a str) -> &'a str {
        if let Some(ref core) = self.core_api
            && matches_any(&self.cutover_routes, "/vod")
        {
            return core.as_str();
        }
        default_api
    }

    /// Spawn a background task comparing Python's response against `frigate-core`
    /// without delaying the response returned to the client.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_shadow_compare(
        &self,
        upstream: Upstream,
        core_authority: String,
        method: Method,
        target: String,
        req_headers: HeaderMap,
        ctx: Ctx,
        identity: Option<Identity>,
        py_status: StatusCode,
        py_content_type: String,
        py_body: Bytes,
    ) {
        let Ok(permit) = self.permits.clone().try_acquire_owned() else {
            return;
        };
        tokio::spawn(async move {
            let _permit = permit;
            let res = tokio::time::timeout(
                SHADOW_TIMEOUT,
                upstream.fetch_empty(
                    &core_authority,
                    &target,
                    method.clone(),
                    &req_headers,
                    &ctx,
                    identity.as_ref(),
                ),
            )
            .await;

            let core_resp = match res {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => {
                    crate::warning!("shadow {method} {target}: core request failed: {e}");
                    return;
                }
                Err(_) => {
                    crate::warning!("shadow {method} {target}: core request timed out");
                    return;
                }
            };

            let core_status = core_resp.status();
            let core_ct = core_resp
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();

            if core_status != py_status {
                crate::warning!(
                    "shadow diff {method} {target}: status python={py_status} core={core_status}"
                );
                return;
            }

            let core_body = match Limited::new(core_resp.into_body(), SHADOW_MAX_BYTES)
                .collect()
                .await
            {
                Ok(c) => c.to_bytes(),
                Err(e) => {
                    crate::warning!("shadow {method} {target}: failed reading core body: {e}");
                    return;
                }
            };

            if let Some(diff) = diff_bodies(&py_content_type, &py_body, &core_ct, &core_body) {
                crate::warning!("shadow diff {method} {target}: {diff}");
            }
        });
    }
}

fn normalize_authority(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed)
        .to_string()
}

fn normalize_pattern(raw: &str) -> String {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("all") || t == "*" {
        return "all".to_string();
    }
    let stripped = t.strip_prefix("/api").unwrap_or(t);
    if stripped.is_empty() {
        return "/".to_string();
    }
    if stripped.starts_with('/') {
        stripped.to_string()
    } else {
        format!("/{stripped}")
    }
}

fn parse_route_list(spec: &str) -> Vec<String> {
    spec.split(',')
        .map(normalize_pattern)
        .filter(|s| !s.is_empty())
        .collect()
}

pub fn matches_any(patterns: &[String], path: &str) -> bool {
    let normalized = path.strip_prefix("/api").unwrap_or(path);
    let normalized = if normalized.is_empty() {
        "/"
    } else {
        normalized
    };
    for pat in patterns {
        if pat == "all" || pat == "*" {
            return true;
        }
        if let Some(prefix) = pat.strip_suffix("/*") {
            if normalized == prefix
                || normalized
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with('/'))
            {
                return true;
            }
            continue;
        }
        if pat.ends_with('/') && pat.len() > 1 {
            if normalized.starts_with(pat.as_str()) {
                return true;
            }
            continue;
        }
        if normalized == pat
            || normalized
                .strip_prefix(pat.as_str())
                .is_some_and(|rest| rest.starts_with('/'))
        {
            return true;
        }
    }
    false
}

pub fn diff_bodies(py_ct: &str, py_body: &[u8], core_ct: &str, core_body: &[u8]) -> Option<String> {
    let py_json = py_ct.to_ascii_lowercase().contains("application/json");
    let core_json = core_ct.to_ascii_lowercase().contains("application/json");

    if py_json && core_json {
        let Ok(pv) = serde_json::from_slice::<Value>(py_body) else {
            return Some("python body was invalid json".to_string());
        };
        let Ok(cv) = serde_json::from_slice::<Value>(core_body) else {
            return Some("core body was invalid json".to_string());
        };
        return first_json_diff("", &pv, &cv);
    }

    if py_body != core_body {
        return Some(format!(
            "body bytes differ (python={} bytes ct={py_ct}, core={} bytes ct={core_ct})",
            py_body.len(),
            core_body.len()
        ));
    }
    None
}

fn first_json_diff(path: &str, a: &Value, b: &Value) -> Option<String> {
    match (a, b) {
        (Value::Null, Value::Null) => None,
        (Value::Bool(x), Value::Bool(y)) if x == y => None,
        (Value::String(x), Value::String(y)) if x == y => None,
        (Value::Number(x), Value::Number(y)) => {
            if x == y {
                return None;
            }
            if let (Some(fx), Some(fy)) = (x.as_f64(), y.as_f64())
                && (fx - fy).abs() <= 1e-6
            {
                return None;
            }
            Some(format!("number mismatch at '{path}': python={x} core={y}"))
        }
        (Value::Array(ax), Value::Array(bx)) => {
            if ax.len() != bx.len() {
                return Some(format!(
                    "array len mismatch at '{path}': python={} core={}",
                    ax.len(),
                    bx.len()
                ));
            }
            for (i, (ai, bi)) in ax.iter().zip(bx.iter()).enumerate() {
                let p = format!("{path}/{i}");
                if let Some(d) = first_json_diff(&p, ai, bi) {
                    return Some(d);
                }
            }
            None
        }
        (Value::Object(ao), Value::Object(bo)) => {
            for (k, av) in ao {
                let p = format!("{path}/{k}");
                match bo.get(k) {
                    None => return Some(format!("missing key in core at '{p}'")),
                    Some(bv) => {
                        if let Some(d) = first_json_diff(&p, av, bv) {
                            return Some(d);
                        }
                    }
                }
            }
            for k in bo.keys() {
                if !ao.contains_key(k) {
                    return Some(format!("extra key in core at '{path}/{k}'"));
                }
            }
            None
        }
        _ => Some(format!("value mismatch at '{path}': python={a} core={b}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_matching_handles_exact_prefix_and_all() {
        let pats = parse_route_list("/version,/events/*,/api/stats");
        assert!(matches_any(&pats, "/version"));
        assert!(matches_any(&pats, "/events/123"));
        assert!(matches_any(&pats, "/stats"));
        assert!(!matches_any(&pats, "/review"));

        let all = parse_route_list("all");
        assert!(matches_any(&all, "/anything/at/all"));
    }

    #[test]
    fn json_diff_ignores_key_order_and_flags_mismatches() {
        let a = br#"{"b": 2, "a": 1.0}"#;
        let b = br#"{"a": 1, "b": 2}"#;
        assert_eq!(
            diff_bodies("application/json", a, "application/json", b),
            None
        );

        let c = br#"{"a": 1, "b": 3}"#;
        let d = diff_bodies("application/json", a, "application/json", c);
        assert!(d.is_some());
        assert!(d.unwrap().contains("/b"));
    }
}
