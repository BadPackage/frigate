//! Authentication, authorization, JWT, PBKDF2-HMAC-SHA256 password hashing,
//! rate limiting, media URI RBAC, CSRF middleware, and all 10 `/auth*`,
//! `/login`, `/logout`, `/profile`, `/users*` routes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::net::IpAddr;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use aws_lc_rs::pbkdf2;
use axum::Json;
use axum::Router;
use axum::extract::{Path as AxumPath, Request, State};
use axum::http::header::{AUTHORIZATION, COOKIE, LOCATION, ORIGIN, SET_COOKIE};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use base64::Engine;
use base64::engine::general_purpose::{STANDARD as B64_STD, URL_SAFE_NO_PAD as B64_URL};
use hmac::{Hmac, KeyInit, Mac};
use percent_encoding::percent_decode_str;
use rand::RngExt;
use regex::Regex;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::config::{CoreConfig, ProxyConfig};
use crate::db::CoreDb;

use super::state::{ApiState, http_detail, json_error};

type HmacSha256 = Hmac<Sha256>;

pub const PASSWORD_HASH_ALGORITHM: &str = "pbkdf2_sha256";
const SUB_CACHE_TAG: &str = "@sub";
const FIRST_LOAD_TTL_SECS: u64 = 7 * 86400;

/// Exact paths exempt from `require_admin_by_default`, matching `frigate/api/auth.py`.
pub const EXEMPT_PATHS: &[&str] = &[
    "/",
    "/auth",
    "/auth/first_time_login",
    "/login",
    "/logout",
    "/profile",
    "/profiles",
    "/version",
    "/config/schema.json",
    "/config",
    "/stats",
    "/stats/history",
    "/metrics",
    "/events",
    "/event_ids",
    "/labels",
    "/sub_labels",
    "/categorized_object_names",
    "/recognized_license_plates",
    "/timeline",
    "/timeline/hourly",
    "/recordings/summary",
    "/recordings/unavailable",
    "/vainfo",
    "/nvinfo",
    "/restream/streams",
    "/go2rtc/streams",
    "/exports",
    "/exports/batch",
    "/cases",
    "/classification/attributes",
];

/// Path prefixes exempt from `require_admin_by_default`, matching `frigate/api/auth.py`.
pub const EXEMPT_PREFIXES: &[&str] = &[
    "/logs/",
    "/review",
    "/reviews/",
    "/events/",
    "/export/",
    "/restream/streams/",
    "/go2rtc/streams/",
    "/users/",
    "/preview/",
    "/cases/",
    "/exports/",
    "/jobs/export/",
    "/vod/",
    "/notifications/",
];

/// Password hash in exact Python `frigate/api/auth.py` format:
/// `pbkdf2_sha256$<iterations>$<salt>$<base64_hash>`.
pub fn hash_password(password: &str, salt: Option<&str>, iterations: u32) -> String {
    let salt_str = match salt {
        Some(s) => s.to_string(),
        None => random_hex(16),
    };
    let iters = NonZeroU32::new(iterations.max(1)).unwrap_or(NonZeroU32::MIN);
    let mut out = [0u8; 32];
    pbkdf2::derive(
        pbkdf2::PBKDF2_HMAC_SHA256,
        iters,
        salt_str.as_bytes(),
        password.as_bytes(),
        &mut out,
    );
    let encoded = B64_STD.encode(out);
    format!("{PASSWORD_HASH_ALGORITHM}${iterations}${salt_str}${encoded}")
}

/// Constant-time verification of a `pbkdf2_sha256$<iters>$<salt>$<b64>` hash.
pub fn verify_password(password: &str, stored_hash: &str) -> bool {
    let parts: Vec<&str> = stored_hash.split('$').collect();
    if parts.len() != 4 {
        return false;
    }
    let (algorithm, iterations_str, salt, _hash) = (parts[0], parts[1], parts[2], parts[3]);
    if algorithm != PASSWORD_HASH_ALGORITHM {
        return false;
    }
    let Ok(iterations) = iterations_str.parse::<u32>() else {
        return false;
    };
    if iterations == 0 {
        return false;
    }
    let candidate = hash_password(password, Some(salt), iterations);
    bool::from(candidate.as_bytes().ct_eq(stored_hash.as_bytes()))
}

pub fn validate_password_strength(password: &str) -> Result<(), &'static str> {
    if password.is_empty() {
        return Err("Password cannot be empty");
    }
    if password.chars().count() < 12 {
        return Err("Password must be at least 12 characters long");
    }
    Ok(())
}

pub fn random_hex(num_bytes: usize) -> String {
    let mut rng = rand::rng();
    let mut buf = vec![0u8; num_bytes];
    rng.fill(&mut buf[..]);
    let mut s = String::with_capacity(num_bytes * 2);
    for b in buf {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Convert a JWT secret string to raw HMAC key bytes matching Python `create_fastapi_app`:
/// even-length hex strings are decoded to raw bytes; otherwise UTF-8 bytes are used.
pub fn decode_jwt_key(secret: &str) -> Vec<u8> {
    if !secret.is_empty()
        && secret.len().is_multiple_of(2)
        && secret.bytes().all(|b| b.is_ascii_hexdigit())
    {
        let mut out = Vec::with_capacity(secret.len() / 2);
        let bytes = secret.as_bytes();
        for i in (0..bytes.len()).step_by(2) {
            if let Ok(hex_str) = std::str::from_utf8(&bytes[i..i + 2])
                && let Ok(v) = u8::from_str_radix(hex_str, 16)
            {
                out.push(v);
            }
        }
        if out.len() == secret.len() / 2 {
            return out;
        }
    }
    secret.as_bytes().to_vec()
}

/// Resolve or create the JWT secret matching Python `get_jwt_secret()` resolution order.
pub fn resolve_jwt_secret(config_dir: &Path) -> String {
    let secret = if let Ok(v) = std::env::var("FRIGATE_JWT_SECRET")
        && !v.trim().is_empty()
    {
        v.trim().to_string()
    } else if let Ok(v) = std::fs::read_to_string("/run/secrets/FRIGATE_JWT_SECRET")
        && !v.trim().is_empty()
    {
        v.trim().to_string()
    } else if let Ok(text) = std::fs::read_to_string("/data/options.json")
        && let Ok(val) = serde_json::from_str::<Value>(&text)
        && let Some(s) = val.get("jwt_secret").and_then(|v| v.as_str())
        && !s.trim().is_empty()
    {
        s.trim().to_string()
    } else {
        let path = config_dir.join(".jwt_secret");
        if path.exists() {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let first = text.lines().next().unwrap_or("").trim().to_string();
                    if first.is_empty() {
                        random_hex(64)
                    } else {
                        first
                    }
                }
                Err(e) => {
                    warning!(
                        "Failed to read {}: {e}; using ephemeral JWT secret",
                        path.display()
                    );
                    random_hex(64)
                }
            }
        } else {
            let generated = random_hex(64);
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&path) {
                Ok(mut f) => {
                    if let Err(e) = f.write_all(generated.as_bytes()) {
                        warning!("Failed to write {}: {e}", path.display());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if let Ok(text) = std::fs::read_to_string(&path) {
                        let first = text.lines().next().unwrap_or("").trim().to_string();
                        if !first.is_empty() {
                            return first;
                        }
                    }
                }
                Err(e) => {
                    warning!(
                        "Failed to create {}: {e}; using ephemeral JWT secret",
                        path.display()
                    );
                }
            }
            generated
        }
    };

    if secret.len() < 64 {
        warning!("JWT secret length is less than 64 characters; consider using a longer secret");
    }
    secret
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JwtClaims {
    pub sub: String,
    pub role: String,
    pub exp: i64,
    #[serde(default)]
    pub iat: i64,
}

#[derive(Debug, Deserialize)]
struct JwtHeader {
    alg: String,
}

/// Sign an HS256 JWT token matching `joserfc.jwt.encode({"alg": "HS256"}, claims, key)`.
pub fn encode_jwt(claims: &JwtClaims, key: &[u8]) -> Result<String, String> {
    let header_b64 = B64_URL.encode(br#"{"alg":"HS256"}"#);
    let payload_json = serde_json::to_vec(claims).map_err(|e| e.to_string())?;
    let payload_b64 = B64_URL.encode(payload_json);
    let signing_input = format!("{header_b64}.{payload_b64}");

    let mut mac = <HmacSha256 as KeyInit>::new_from_slice(key).map_err(|e| e.to_string())?;
    mac.update(signing_input.as_bytes());
    let sig = mac.finalize().into_bytes();
    let sig_b64 = B64_URL.encode(sig);
    Ok(format!("{signing_input}.{sig_b64}"))
}

/// Verify an HS256 JWT token in constant time and return its claims.
pub fn decode_jwt(token: &str, key: &[u8]) -> Result<JwtClaims, String> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 {
        return Err("invalid token format".to_string());
    }
    let header_bytes = B64_URL
        .decode(parts[0])
        .map_err(|_| "invalid header base64".to_string())?;
    let header: JwtHeader =
        serde_json::from_slice(&header_bytes).map_err(|_| "invalid header json".to_string())?;
    if header.alg != "HS256" {
        return Err("unsupported jwt algorithm".to_string());
    }

    let sig_bytes = B64_URL
        .decode(parts[2])
        .map_err(|_| "invalid signature base64".to_string())?;
    let signing_input = format!("{}.{}", parts[0], parts[1]);
    let mut mac = <HmacSha256 as KeyInit>::new_from_slice(key).map_err(|e| e.to_string())?;
    mac.update(signing_input.as_bytes());
    let expected = mac.finalize().into_bytes();
    if !bool::from(expected.as_slice().ct_eq(&sig_bytes)) {
        return Err("invalid signature".to_string());
    }

    let payload_bytes = B64_URL
        .decode(parts[1])
        .map_err(|_| "invalid payload base64".to_string())?;
    serde_json::from_slice::<JwtClaims>(&payload_bytes)
        .map_err(|_| "invalid claims json".to_string())
}

/// Parsed CIDR network for `auth.trusted_proxies`.
#[derive(Debug, Clone)]
pub enum IpNetwork {
    V4 { net: u32, mask: u32 },
    V6 { net: u128, mask: u128 },
}

impl IpNetwork {
    pub fn parse(spec: &str) -> Option<Self> {
        let s = spec.trim();
        if let Some((ip_s, prefix_s)) = s.split_once('/') {
            let ip: IpAddr = ip_s.parse().ok()?;
            let prefix: u32 = prefix_s.parse().ok()?;
            match ip {
                IpAddr::V4(v4) if prefix <= 32 => {
                    let mask = if prefix == 0 {
                        0
                    } else {
                        !0u32 << (32 - prefix)
                    };
                    Some(Self::V4 {
                        net: u32::from(v4) & mask,
                        mask,
                    })
                }
                IpAddr::V6(v6) if prefix <= 128 => {
                    let mask = if prefix == 0 {
                        0
                    } else {
                        !0u128 << (128 - prefix)
                    };
                    Some(Self::V6 {
                        net: u128::from(v6) & mask,
                        mask,
                    })
                }
                _ => None,
            }
        } else {
            let ip: IpAddr = s.parse().ok()?;
            match ip {
                IpAddr::V4(v4) => Some(Self::V4 {
                    net: u32::from(v4),
                    mask: !0u32,
                }),
                IpAddr::V6(v6) => Some(Self::V6 {
                    net: u128::from(v6),
                    mask: !0u128,
                }),
            }
        }
    }

    pub fn contains(&self, ip: IpAddr) -> bool {
        match (self, ip) {
            (Self::V4 { net, mask }, IpAddr::V4(v4)) => (u32::from(v4) & mask) == *net,
            (Self::V4 { net, mask }, IpAddr::V6(v6)) => {
                if let Some(mapped) = v6.to_ipv4_mapped() {
                    (u32::from(mapped) & mask) == *net
                } else {
                    false
                }
            }
            (Self::V6 { net, mask }, IpAddr::V6(v6)) => (u128::from(v6) & mask) == *net,
            (Self::V6 { .. }, IpAddr::V4(_)) => false,
        }
    }
}

/// Extract client IP honoring `trusted_proxies` right-to-left over `X-Forwarded-For`.
pub fn get_remote_addr(
    headers: &HeaderMap,
    direct_addr: &str,
    trusted_proxies: &[IpNetwork],
) -> String {
    let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) else {
        return if direct_addr.is_empty() {
            "127.0.0.1".to_string()
        } else {
            direct_addr.to_string()
        };
    };

    for raw in xff.rsplit(',') {
        let hop = raw.trim();
        if hop.is_empty() {
            continue;
        }
        let Ok(ip) = hop.parse::<IpAddr>() else {
            return if direct_addr.is_empty() {
                "127.0.0.1".to_string()
            } else {
                direct_addr.to_string()
            };
        };
        if !trusted_proxies.iter().any(|net| net.contains(ip)) {
            return ip.to_string();
        }
    }

    if direct_addr.is_empty() {
        "127.0.0.1".to_string()
    } else {
        direct_addr.to_string()
    }
}

#[derive(Debug, Clone)]
struct RateRule {
    count: usize,
    window_secs: u64,
    raw: String,
}

impl RateRule {
    fn parse_list(spec: &str) -> Vec<Self> {
        let mut out = Vec::new();
        for part in spec.split([';', ',']) {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((count_s, unit_s)) = trimmed.split_once('/') else {
                continue;
            };
            let Ok(count) = count_s.trim().parse::<usize>() else {
                continue;
            };
            if count == 0 {
                continue;
            }
            let unit_parts: Vec<&str> = unit_s.split_whitespace().collect();
            let (mult, unit_name) = match unit_parts.as_slice() {
                [u] => (1u64, *u),
                [n, u] => (n.parse::<u64>().unwrap_or(1).max(1), *u),
                _ => continue,
            };
            let base_secs: u64 = match unit_name.to_ascii_lowercase().trim_end_matches('s') {
                "second" | "sec" => 1,
                "minute" | "min" => 60,
                "hour" | "hr" => 3600,
                "day" => 86400,
                _ => continue,
            };
            out.push(Self {
                count,
                window_secs: base_secs.saturating_mul(mult),
                raw: trimmed.to_string(),
            });
        }
        out
    }
}

struct SlidingRateLimiter {
    rules: Vec<RateRule>,
    hits: HashMap<String, VecDeque<Instant>>,
}

impl SlidingRateLimiter {
    fn new() -> Self {
        Self {
            rules: Vec::new(),
            hits: HashMap::new(),
        }
    }

    fn set_limit(&mut self, spec: Option<&str>) {
        self.rules = spec.map(RateRule::parse_list).unwrap_or_default();
        self.hits.clear();
    }

    /// Returns `Ok(())` if allowed, or `Err(limit_rule_str)` if rate limited.
    fn check(&mut self, key: &str) -> Result<(), String> {
        if self.rules.is_empty() {
            return Ok(());
        }
        let now = Instant::now();
        let max_window = self.rules.iter().map(|r| r.window_secs).max().unwrap_or(60);

        // Periodic bound to prevent unbounded memory growth under IP spray
        if self.hits.len() > 10_000 {
            self.hits.retain(|_, q| {
                q.back()
                    .map(|t| now.duration_since(*t).as_secs() <= max_window)
                    .unwrap_or(false)
            });
        }

        let entry = self.hits.entry(key.to_string()).or_default();
        while let Some(front) = entry.front() {
            if now.duration_since(*front).as_secs() > max_window {
                entry.pop_front();
            } else {
                break;
            }
        }

        for rule in &self.rules {
            let count = entry
                .iter()
                .filter(|t| now.duration_since(**t).as_secs() < rule.window_secs)
                .count();
            if count >= rule.count {
                return Err(rule.raw.clone());
            }
        }

        entry.push_back(now);
        Ok(())
    }
}

/// Live user session state loaded from the SQLite `user` table:
/// `(role, password_changed_at_unix_secs)`.
#[derive(Debug, Clone)]
pub struct UserSession {
    pub role: String,
    pub password_changed_at: Option<i64>,
}

/// Authentication state shared across all HTTP handlers.
pub struct AuthState {
    config: Arc<RwLock<CoreConfig>>,
    jwt_key: RwLock<Option<Vec<u8>>>,
    user_sessions: RwLock<HashMap<String, UserSession>>,
    trusted_proxies: RwLock<Vec<IpNetwork>>,
    rate_limiter: Mutex<SlidingRateLimiter>,
    first_load_seen: Mutex<HashMap<String, Instant>>,
    admin_first_time_login: RwLock<bool>,
    internal_port: RwLock<u16>,
}

impl AuthState {
    pub fn new(config: Arc<RwLock<CoreConfig>>) -> Self {
        let (internal_port, first_time, proxies, rate_limit) = config
            .read()
            .map(|c| {
                (
                    c.internal_port,
                    c.auth.admin_first_time_login || c.auth.reset_admin_password,
                    c.auth
                        .trusted_proxies
                        .iter()
                        .filter_map(|p| IpNetwork::parse(p))
                        .collect::<Vec<_>>(),
                    c.auth.failed_login_rate_limit.clone(),
                )
            })
            .unwrap_or((5000, false, Vec::new(), None));

        let mut rl = SlidingRateLimiter::new();
        rl.set_limit(rate_limit.as_deref());

        Self {
            config,
            jwt_key: RwLock::new(None),
            user_sessions: RwLock::new(HashMap::new()),
            trusted_proxies: RwLock::new(proxies),
            rate_limiter: Mutex::new(rl),
            first_load_seen: Mutex::new(HashMap::new()),
            admin_first_time_login: RwLock::new(first_time),
            internal_port: RwLock::new(internal_port),
        }
    }

    pub fn configure(&self, cfg: &CoreConfig) {
        if let Ok(mut p) = self.internal_port.write() {
            *p = cfg.internal_port;
        }
        if let Ok(mut tp) = self.trusted_proxies.write() {
            *tp = cfg
                .auth
                .trusted_proxies
                .iter()
                .filter_map(|s| IpNetwork::parse(s))
                .collect();
        }
        if let Ok(mut rl) = self.rate_limiter.lock() {
            rl.set_limit(cfg.auth.failed_login_rate_limit.as_deref());
        }
        if cfg.auth.enabled {
            let need_key = self.jwt_key.read().map(|g| g.is_none()).unwrap_or(true);
            if need_key {
                let secret = resolve_jwt_secret(&cfg.config_dir);
                if let Ok(mut k) = self.jwt_key.write() {
                    *k = Some(decode_jwt_key(&secret));
                }
            }
        }
        if (cfg.auth.admin_first_time_login || cfg.auth.reset_admin_password)
            && let Ok(mut flag) = self.admin_first_time_login.write()
        {
            *flag = true;
        }
    }

    /// Port of `FrigateApp.init_auth()` + `load_user_sessions()`.
    pub fn init_with_db(&self, db: &CoreDb) {
        let cfg = self.config.read().map(|c| c.clone()).unwrap_or_default();
        self.configure(&cfg);

        let now_str = format_sqlite_datetime_now();

        let _ = db.query(|conn| {
            let user_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM user", [], |r| r.get(0))
                .unwrap_or(0);
            let admin_empty_hash: bool = conn
                .query_row(
                    "SELECT password_hash FROM user WHERE username = 'admin'",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .map(|h| h.is_empty())
                .unwrap_or(false);

            if cfg.auth.enabled {
                if user_count == 0 || admin_empty_hash {
                    let password = random_hex(16);
                    let pw_hash = hash_password(&password, None, cfg.auth.hash_iterations);
                    conn.execute(
                        "INSERT INTO user (username, role, password_hash, notification_tokens)
                         VALUES ('admin', 'admin', ?1, '[]')
                         ON CONFLICT(username) DO UPDATE SET
                           role = 'admin',
                           password_hash = excluded.password_hash",
                        params![pw_hash],
                    )?;
                    if let Ok(mut f) = self.admin_first_time_login.write() {
                        *f = true;
                    }
                    info!("*************************************************************");
                    info!("***    Your default admin password is: {password}    ***");
                    info!("*************************************************************");
                } else if cfg.auth.reset_admin_password {
                    let password = random_hex(16);
                    let pw_hash = hash_password(&password, None, cfg.auth.hash_iterations);
                    conn.execute(
                        "INSERT INTO user (username, role, password_hash, password_changed_at, notification_tokens)
                         VALUES ('admin', 'admin', ?1, ?2, '[]')
                         ON CONFLICT(username) DO UPDATE SET
                           role = 'admin',
                           password_hash = excluded.password_hash,
                           password_changed_at = excluded.password_changed_at",
                        params![pw_hash, now_str],
                    )?;
                    if let Ok(mut f) = self.admin_first_time_login.write() {
                        *f = true;
                    }
                    info!("*************************************************************");
                    info!("***    Your reset admin password is: {password}    ***");
                    info!("*************************************************************");
                }
            } else if user_count == 0 {
                conn.execute(
                    "INSERT INTO user (username, role, password_hash, notification_tokens)
                     VALUES ('admin', 'admin', '', '[]')",
                    [],
                )?;
            }
            Ok(())
        });

        self.refresh_all_sessions(db);
    }

    pub fn refresh_all_sessions(&self, db: &CoreDb) {
        let loaded = db
            .query(|conn| {
                let mut stmt =
                    conn.prepare("SELECT username, role, password_changed_at FROM user")?;
                let mut map = HashMap::new();
                let rows = stmt.query_map([], |r| {
                    let username: String = r.get(0)?;
                    let role: String = r.get(1)?;
                    let changed: Option<String> = r.get(2)?;
                    Ok((username, role, changed))
                })?;
                for row in rows.flatten() {
                    let ts = row.2.as_deref().and_then(parse_sqlite_datetime_ts);
                    map.insert(
                        row.0,
                        UserSession {
                            role: row.1,
                            password_changed_at: ts,
                        },
                    );
                }
                Ok(map)
            })
            .unwrap_or_default();

        if let Ok(mut guard) = self.user_sessions.write() {
            *guard = loaded;
        }
    }

    pub fn refresh_user_session(&self, db: &CoreDb, username: &str) {
        let entry = db
            .query(|conn| {
                conn.query_row(
                    "SELECT role, password_changed_at FROM user WHERE username = ?1",
                    params![username],
                    |r| {
                        let role: String = r.get(0)?;
                        let changed: Option<String> = r.get(1)?;
                        Ok(UserSession {
                            role,
                            password_changed_at: changed
                                .as_deref()
                                .and_then(parse_sqlite_datetime_ts),
                        })
                    },
                )
                .ok()
                .map_or(Ok(None), |u| Ok(Some(u)))
            })
            .ok()
            .flatten();

        if let Ok(mut guard) = self.user_sessions.write() {
            if let Some(sess) = entry {
                guard.insert(username.to_string(), sess);
            } else {
                guard.remove(username);
            }
        }
    }

    pub fn jwt_key(&self) -> Option<Vec<u8>> {
        if let Ok(guard) = self.jwt_key.read()
            && guard.is_some()
        {
            return guard.clone();
        }
        let cfg = self.config.read().ok()?.clone();
        if !cfg.auth.enabled {
            return None;
        }
        let secret = resolve_jwt_secret(&cfg.config_dir);
        let key = decode_jwt_key(&secret);
        if let Ok(mut guard) = self.jwt_key.write() {
            *guard = Some(key.clone());
        }
        Some(key)
    }

    pub fn check_rate_limit(&self, headers: &HeaderMap, direct_addr: &str) -> Result<(), String> {
        let proxies = self
            .trusted_proxies
            .read()
            .map(|p| p.clone())
            .unwrap_or_default();
        let ip = get_remote_addr(headers, direct_addr, &proxies);
        if let Ok(mut rl) = self.rate_limiter.lock() {
            rl.check(&ip)
        } else {
            Ok(())
        }
    }

    pub fn get_session(&self, username: &str) -> Option<UserSession> {
        self.user_sessions
            .read()
            .ok()
            .and_then(|g| g.get(username).cloned())
    }
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn format_sqlite_datetime_now() -> String {
    let ts = jiff::Timestamp::now();
    ts.strftime("%Y-%m-%d %H:%M:%S%.6f").to_string()
}

fn parse_sqlite_datetime_ts(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(n) = trimmed.parse::<f64>() {
        return Some(n as i64);
    }
    // Accept ISO-8601 or Peewee `YYYY-MM-DD HH:MM:SS[.ffffff]`
    let normalized = trimmed.replace(' ', "T");
    let with_z = if normalized.ends_with('Z') || normalized.contains('+') {
        normalized
    } else {
        format!("{normalized}Z")
    };
    with_z
        .parse::<jiff::Timestamp>()
        .ok()
        .map(|t| t.as_second())
}

// ---------------------------------------------------------------------------
// Role & camera access helpers (matching frigate/api/auth.py & media_auth.py)
// ---------------------------------------------------------------------------

pub fn configured_roles(cfg: &CoreConfig) -> HashMap<String, Vec<String>> {
    let mut roles = cfg.auth.roles.clone();
    roles.entry("admin".to_string()).or_default();
    roles.entry("viewer".to_string()).or_default();
    roles
}

pub fn get_allowed_cameras(role: &str, cfg: &CoreConfig) -> Vec<String> {
    let roles = configured_roles(cfg);
    let Some(role_cams) = roles.get(role) else {
        return Vec::new();
    };
    if role == "admin" || role_cams.is_empty() {
        return cfg.cameras.keys().cloned().collect();
    }
    role_cams
        .iter()
        .filter(|c| cfg.cameras.contains_key(*c))
        .cloned()
        .collect()
}

pub fn check_camera_access(role: &str, camera: &str, cfg: &CoreConfig) -> bool {
    if role == "admin" {
        return true;
    }
    let roles = configured_roles(cfg);
    let Some(role_cams) = roles.get(role) else {
        return false;
    };
    if role_cams.is_empty() {
        return true;
    }
    cfg.cameras.contains_key(camera) && role_cams.iter().any(|c| c == camera)
}

pub fn is_role_restricted(role: &str, cfg: &CoreConfig) -> bool {
    if role == "admin" {
        return false;
    }
    configured_roles(cfg)
        .get(role)
        .map(|cams| !cams.is_empty())
        .unwrap_or(true)
}

pub fn get_current_user(headers: &HeaderMap) -> Result<(String, String), Response> {
    let user = headers
        .get("remote-user")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let role = headers
        .get("remote-role")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match (user, role) {
        (Some(u), Some(r)) => Ok((u.to_string(), r.to_string())),
        _ => Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "message": "No authorization headers." })),
        )
            .into_response()),
    }
}

pub fn require_authenticated(headers: &HeaderMap) -> Result<(String, String), Response> {
    let role = headers
        .get("remote-role")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let user = headers
        .get("remote-user")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    if role == "admin" {
        return Ok((
            if user.is_empty() {
                "anonymous".to_string()
            } else {
                user.to_string()
            },
            "admin".to_string(),
        ));
    }
    if !user.is_empty() && user != "anonymous" {
        return Ok((user.to_string(), role.to_string()));
    }
    Err(http_detail(
        StatusCode::UNAUTHORIZED,
        "Authentication required",
    ))
}

pub fn require_role(
    headers: &HeaderMap,
    cfg: &CoreConfig,
    required: &[&str],
) -> Result<String, Response> {
    let roles_map = configured_roles(cfg);
    let raw = headers
        .get("remote-role")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let sep = if cfg.proxy.separator.is_empty() {
        ","
    } else {
        cfg.proxy.separator.as_str()
    };
    let provided: Vec<&str> = raw
        .split(sep)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if provided.is_empty() {
        return Err(http_detail(StatusCode::FORBIDDEN, "Role not provided"));
    }
    let valid: Vec<&str> = provided
        .iter()
        .copied()
        .filter(|r| roles_map.contains_key(*r))
        .collect();
    if valid.is_empty() {
        return Err(http_detail(
            StatusCode::FORBIDDEN,
            format!("No valid roles found in {provided:?}"),
        ));
    }
    for r in &valid {
        if required.contains(r) {
            return Ok((*r).to_string());
        }
    }
    Err(http_detail(
        StatusCode::FORBIDDEN,
        format!("Role {valid:?} not authorized. Required: {required:?}"),
    ))
}

pub fn require_camera_access(
    headers: &HeaderMap,
    cfg: &CoreConfig,
    camera_name: &str,
) -> Result<(), Response> {
    let (_user, role) = get_current_user(headers)
        .map_err(|_| http_detail(StatusCode::UNAUTHORIZED, "No authorization headers."))?;
    if check_camera_access(&role, camera_name, cfg) {
        return Ok(());
    }
    let allowed = get_allowed_cameras(&role, cfg);
    Err(http_detail(
        StatusCode::FORBIDDEN,
        format!("Access denied to camera '{camera_name}'. Allowed: {allowed:?}"),
    ))
}

pub fn get_allowed_cameras_for_filter(headers: &HeaderMap, cfg: &CoreConfig) -> Vec<String> {
    let Ok((_user, role)) = get_current_user(headers) else {
        return Vec::new();
    };
    get_allowed_cameras(&role, cfg)
}

pub fn require_full_camera_access(headers: &HeaderMap, cfg: &CoreConfig) -> Result<(), Response> {
    let allowed: HashSet<String> = get_allowed_cameras_for_filter(headers, cfg)
        .into_iter()
        .collect();
    if cfg.cameras.keys().all(|c| allowed.contains(c)) {
        return Ok(());
    }
    Err(http_detail(
        StatusCode::FORBIDDEN,
        "Full camera access is required.",
    ))
}

pub fn stream_owner_cameras(stream_name: &str, cfg: &CoreConfig) -> Vec<String> {
    let mut owners = Vec::new();
    for (cam_name, cam_cfg) in &cfg.cameras {
        if cam_name == stream_name || cam_cfg.live_streams.values().any(|s| s == stream_name) {
            owners.push(cam_name.clone());
        }
    }
    owners
}

pub fn require_restream_access(
    headers: &HeaderMap,
    cfg: &CoreConfig,
    stream_name: &str,
) -> Result<(), Response> {
    let (_user, role) = get_current_user(headers)
        .map_err(|_| http_detail(StatusCode::UNAUTHORIZED, "No authorization headers."))?;
    if !is_role_restricted(&role, cfg) {
        return Ok(());
    }
    let allowed: HashSet<String> = get_allowed_cameras(&role, cfg).into_iter().collect();
    let owners = stream_owner_cameras(stream_name, cfg);
    if !owners.is_empty() && owners.iter().any(|c| allowed.contains(c)) {
        return Ok(());
    }
    Err(http_detail(
        StatusCode::FORBIDDEN,
        format!("Access denied to stream '{stream_name}'."),
    ))
}

/// Resolve effective role from proxy headers when `auth.enabled == false`.
pub fn resolve_role(
    headers: &HeaderMap,
    proxy: &ProxyConfig,
    valid_roles: &HashSet<String>,
) -> String {
    let Some(role_header) = proxy.header_map_role.as_deref().filter(|s| !s.is_empty()) else {
        return proxy.default_role.clone();
    };
    let Some(raw) = headers
        .get(role_header.to_ascii_lowercase().as_str())
        .and_then(|v| v.to_str().ok())
    else {
        return proxy.default_role.clone();
    };
    let sep = if proxy.separator.is_empty() {
        ","
    } else {
        proxy.separator.as_str()
    };
    let incoming: Vec<&str> = raw
        .split(sep)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if !proxy.header_map_role_map.is_empty() {
        // Admin takes precedence when mapped
        if let Some(admin_vals) = proxy.header_map_role_map.get("admin")
            && incoming.iter().any(|v| admin_vals.iter().any(|m| m == v))
        {
            return "admin".to_string();
        }
        for (target_role, mapped_values) in &proxy.header_map_role_map {
            if valid_roles.contains(target_role)
                && incoming
                    .iter()
                    .any(|v| mapped_values.iter().any(|m| m == v))
            {
                return target_role.clone();
            }
        }
        return proxy.default_role.clone();
    }

    if incoming.contains(&"admin") {
        return "admin".to_string();
    }
    for v in incoming {
        if valid_roles.contains(v) {
            return v.to_string();
        }
    }
    proxy.default_role.clone()
}

// ---------------------------------------------------------------------------
// Media URI RBAC & stream/origin checks (port of frigate/api/media_auth.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaAuthResolution {
    Camera,
    AdminOnly,
    ListingMultiCamera,
    ListingNeutral,
    UnresolvedMedia,
    Unknown,
}

pub fn split_request_uri(request_uri: &str) -> (&str, &str) {
    let stripped = if let Some(idx) = request_uri.find("://") {
        let scheme = &request_uri[..idx];
        let valid_scheme = !scheme.is_empty()
            && scheme.as_bytes()[0].is_ascii_alphabetic()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
        if valid_scheme {
            let after = &request_uri[idx + 3..];
            match after.find(['/', '?']) {
                Some(pos) => &after[pos..],
                None => "",
            }
        } else {
            request_uri
        }
    } else {
        request_uri
    };
    let before_frag = stripped.split('#').next().unwrap_or("");
    match before_frag.split_once('?') {
        Some((p, q)) => (p, q),
        None => (before_frag, ""),
    }
}

pub fn normalize_request_path(path: &str) -> String {
    let decoded = percent_decode_str(path).decode_utf8_lossy();
    let mut segments: Vec<&str> = Vec::new();
    for seg in decoded.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            segments.pop();
            continue;
        }
        segments.push(seg);
    }
    format!("/{}", segments.join("/"))
}

pub fn extract_path(original_url: &str) -> Option<String> {
    if original_url.is_empty() {
        return None;
    }
    let (raw_path, _) = split_request_uri(original_url);
    let decoded = percent_decode_str(raw_path).decode_utf8_lossy();
    let mut collapsed = String::with_capacity(decoded.len());
    let mut prev_slash = false;
    for ch in decoded.chars() {
        if ch == '/' {
            if !prev_slash {
                collapsed.push('/');
            }
            prev_slash = true;
        } else {
            collapsed.push(ch);
            prev_slash = false;
        }
    }
    if collapsed.is_empty() {
        return None;
    }
    if !collapsed.starts_with('/') {
        collapsed.insert(0, '/');
    }
    if collapsed.split('/').any(|s| s == "." || s == "..") {
        return None;
    }
    Some(collapsed)
}

fn longest_prefix_camera(stem: &str, cfg: &CoreConfig) -> Option<String> {
    let mut cams: Vec<&String> = cfg.cameras.keys().collect();
    cams.sort_by_key(|c| std::cmp::Reverse(c.len()));
    for cam in cams {
        if stem.starts_with(cam.as_str()) && stem[cam.len()..].starts_with('-') {
            return Some(cam.clone());
        }
    }
    None
}

fn lookup_export_camera(
    db: Option<&CoreDb>,
    col: &str,
    full_path: &str,
) -> (MediaAuthResolution, Option<String>) {
    let Some(db) = db else {
        return (MediaAuthResolution::UnresolvedMedia, None);
    };
    let sql = format!("SELECT camera FROM export WHERE {col} = ?1 LIMIT 1");
    match db.query(|conn| {
        conn.query_row(&sql, params![full_path], |r| r.get::<_, String>(0))
            .ok()
            .map_or(Ok(None), |c| Ok(Some(c)))
    }) {
        Ok(Some(cam)) => (MediaAuthResolution::Camera, Some(cam)),
        _ => (MediaAuthResolution::UnresolvedMedia, None),
    }
}

pub fn resolve_media_uri(
    uri: &str,
    cfg: &CoreConfig,
    db: Option<&CoreDb>,
) -> (MediaAuthResolution, Option<String>) {
    let parts: Vec<&str> = uri.split('/').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return (MediaAuthResolution::Unknown, None);
    }
    match parts[0] {
        "recordings" => {
            if parts.len() <= 2 {
                (MediaAuthResolution::ListingNeutral, None)
            } else if parts.len() == 3 {
                (MediaAuthResolution::ListingMultiCamera, None)
            } else {
                let cam = parts[3].strip_suffix(SUB_CACHE_TAG).unwrap_or(parts[3]);
                (MediaAuthResolution::Camera, Some(cam.to_string()))
            }
        }
        "clips" => {
            if parts.len() == 1 {
                return (MediaAuthResolution::ListingMultiCamera, None);
            }
            let second = parts[1];
            if matches!(second, "thumbs" | "previews" | "triggers") {
                if parts.len() == 2 {
                    return (MediaAuthResolution::ListingMultiCamera, None);
                }
                return (MediaAuthResolution::Camera, Some(parts[2].to_string()));
            }
            if second == "review" {
                if parts.len() == 2 {
                    return (MediaAuthResolution::ListingMultiCamera, None);
                }
                if let Some(rest) = parts[2].strip_prefix("thumb-") {
                    let stem = match rest.rfind('.') {
                        Some(dot) if dot > 0 => &rest[..dot],
                        _ => rest,
                    };
                    if let Some(cam) = longest_prefix_camera(stem, cfg) {
                        return (MediaAuthResolution::Camera, Some(cam));
                    }
                }
                return (MediaAuthResolution::UnresolvedMedia, None);
            }
            if second == "export" && parts.len() == 3 {
                let full = cfg.clips_dir.join("export").join(parts[2]);
                return lookup_export_camera(db, "thumb_path", &full.to_string_lossy());
            }
            if matches!(second, "faces" | "genai-requests" | "preview_restart_cache") {
                return (MediaAuthResolution::AdminOnly, None);
            }
            if parts.len() >= 3 && matches!(parts[2], "train" | "dataset") {
                return (MediaAuthResolution::AdminOnly, None);
            }
            if parts.len() == 2 {
                let stem = match second.rfind('.') {
                    Some(dot) if dot > 0 => &second[..dot],
                    _ => second,
                };
                if let Some(cam) = longest_prefix_camera(stem, cfg) {
                    return (MediaAuthResolution::Camera, Some(cam));
                }
                return (MediaAuthResolution::UnresolvedMedia, None);
            }
            (MediaAuthResolution::UnresolvedMedia, None)
        }
        "exports" => {
            if parts.len() == 1 {
                return (MediaAuthResolution::ListingMultiCamera, None);
            }
            if parts.len() != 2 {
                return (MediaAuthResolution::UnresolvedMedia, None);
            }
            let full = cfg.export_dir.join(parts[1]);
            lookup_export_camera(db, "video_path", &full.to_string_lossy())
        }
        _ => (MediaAuthResolution::Unknown, None),
    }
}

pub fn deny_response_for_media_uri(
    original_url: Option<&str>,
    role: Option<&str>,
    cfg: &CoreConfig,
    db: Option<&CoreDb>,
) -> Option<StatusCode> {
    let original_url = original_url?;
    if original_url.is_empty() {
        return None;
    }

    let Some(path) = extract_path(original_url) else {
        let normalized = normalize_request_path(split_request_uri(original_url).0);
        let first = normalized
            .trim_start_matches('/')
            .split('/')
            .next()
            .unwrap_or("");
        if matches!(first, "clips" | "recordings" | "exports") {
            return Some(StatusCode::FORBIDDEN);
        }
        return None;
    };

    let (resolution, camera) = resolve_media_uri(&path, cfg, db);
    if resolution == MediaAuthResolution::Unknown {
        return None;
    }

    let role = role.filter(|r| !r.is_empty())?;
    if role == "admin" {
        return None;
    }
    if resolution == MediaAuthResolution::AdminOnly {
        return Some(StatusCode::FORBIDDEN);
    }
    if !is_role_restricted(role, cfg) {
        return None;
    }

    match resolution {
        MediaAuthResolution::ListingNeutral => None,
        MediaAuthResolution::ListingMultiCamera | MediaAuthResolution::UnresolvedMedia => {
            Some(StatusCode::FORBIDDEN)
        }
        MediaAuthResolution::Camera => {
            if let Some(cam) = camera
                && check_camera_access(role, &cam, cfg)
            {
                return None;
            }
            Some(StatusCode::FORBIDDEN)
        }
        _ => Some(StatusCode::FORBIDDEN),
    }
}

fn is_known_restream(src: &str, cfg: &CoreConfig) -> bool {
    if src == "birdseye" && cfg.birdseye_enabled && cfg.birdseye_restream {
        return true;
    }
    if cfg.restream_streams.contains_key(src) {
        return true;
    }
    if cfg.cameras.contains_key(src) {
        return true;
    }
    cfg.cameras
        .values()
        .any(|c| c.live_streams.values().any(|s| s == src))
}

fn deny_response_for_restream(
    original_url: Option<&str>,
    role: Option<&str>,
    cfg: &CoreConfig,
) -> Option<StatusCode> {
    let url = original_url?;
    let (raw_path, query) = split_request_uri(url);
    let path = normalize_request_path(raw_path);
    let is_restream = path.starts_with("/live/mse/")
        || path.starts_with("/live/webrtc/")
        || path.starts_with("/api/restream/webrtc")
        || path.starts_with("/api/go2rtc/webrtc");
    if !is_restream {
        return None;
    }
    let src = query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == "src")
        .map(|(_, v)| percent_decode_str(v).decode_utf8_lossy().into_owned())
        .unwrap_or_default();

    if src.is_empty() {
        return None;
    }
    if !is_known_restream(&src, cfg) {
        return Some(StatusCode::FORBIDDEN);
    }

    if let Some(r) = role
        && is_role_restricted(r, cfg)
    {
        let allowed: HashSet<String> = get_allowed_cameras(r, cfg).into_iter().collect();
        let owners = stream_owner_cameras(&src, cfg);
        if owners.is_empty() || !owners.iter().any(|c| allowed.contains(c)) {
            return Some(StatusCode::FORBIDDEN);
        }
    }
    None
}

fn deny_response_for_jsmpeg(
    original_url: Option<&str>,
    role: Option<&str>,
    cfg: &CoreConfig,
) -> Option<StatusCode> {
    let url = original_url?;
    let path = normalize_request_path(split_request_uri(url).0);
    let rest = path.strip_prefix("/live/jsmpeg/")?;
    let target = rest.split('/').next().unwrap_or("");
    if target.is_empty() {
        return None;
    }
    let r = role?;
    if !is_role_restricted(r, cfg) {
        return None;
    }
    if target == "birdseye" {
        // Birdseye combines all cameras; restricted roles are denied unless all cameras allowed
        let allowed: HashSet<String> = get_allowed_cameras(r, cfg).into_iter().collect();
        if cfg.cameras.keys().all(|c| allowed.contains(c)) {
            return None;
        }
        return Some(StatusCode::FORBIDDEN);
    }
    if check_camera_access(r, target, cfg) {
        None
    } else {
        Some(StatusCode::FORBIDDEN)
    }
}

fn extract_hostname(host_or_origin: &str) -> Option<String> {
    let trimmed = host_or_origin.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains("://") {
        let u = url::Url::parse(trimmed).ok()?;
        return u.host_str().map(|h| h.to_ascii_lowercase());
    }
    let dummy = format!("http://{trimmed}");
    let u = url::Url::parse(&dummy).ok()?;
    u.host_str().map(|h| h.to_ascii_lowercase())
}

fn is_cross_origin_stream_request(headers: &HeaderMap) -> bool {
    let is_ws = headers
        .get("x-original-upgrade")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("websocket"))
        .unwrap_or(false);
    let is_stream_proxy = headers
        .get("x-stream-proxy")
        .and_then(|v| v.to_str().ok())
        .map(|v| v == "1")
        .unwrap_or(false);

    if !is_ws && !is_stream_proxy {
        return false;
    }

    let Some(origin) = headers.get(ORIGIN).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Some(origin_host) = extract_hostname(origin) else {
        return true;
    };

    let target_host = headers
        .get("x-forwarded-host")
        .or_else(|| headers.get("x-original-host"))
        .and_then(|v| v.to_str().ok())
        .and_then(|h| h.split(',').next())
        .and_then(extract_hostname);

    match target_host {
        Some(h) => h != origin_host,
        None => false,
    }
}

fn extract_cookie<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    for val in headers.get_all(COOKIE) {
        let Ok(s) = val.to_str() else {
            continue;
        };
        for pair in s.split(';') {
            let Some((k, v)) = pair.trim().split_once('=') else {
                continue;
            };
            if k.trim() == name {
                return Some(v.trim());
            }
        }
    }
    None
}

fn is_secure_request(headers: &HeaderMap, cfg: &CoreConfig) -> bool {
    cfg.auth.cookie_secure
        || headers
            .get("x-forwarded-proto")
            .and_then(|v| v.to_str().ok())
            .map(|v| v.eq_ignore_ascii_case("https"))
            .unwrap_or(false)
}

fn format_jwt_cookie(name: &str, token: &str, max_age: i64, secure: bool) -> String {
    let mut c = format!("{name}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={max_age}");
    if secure {
        c.push_str("; Secure");
    }
    c
}

fn format_delete_cookie(name: &str) -> String {
    format!(
        "{name}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT"
    )
}

// ---------------------------------------------------------------------------
// Global Middleware: CSRF & require_admin_by_default
// ---------------------------------------------------------------------------

pub async fn csrf_middleware(req: Request, next: Next) -> Response {
    let safe = matches!(
        *req.method(),
        Method::GET | Method::HEAD | Method::OPTIONS | Method::TRACE
    );
    if !safe && req.headers().contains_key(ORIGIN) && !req.headers().contains_key("x-csrf-token") {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "success": false, "message": "Missing CSRF header" })),
        )
            .into_response();
    }
    next.run(req).await
}

pub async fn default_admin_middleware(
    State(state): State<ApiState>,
    req: Request,
    next: Next,
) -> Response {
    if !state.enforce_default_admin {
        return next.run(req).await;
    }
    let path = req.uri().path();
    let cfg = state.cfg();

    let is_exempt = EXEMPT_PATHS.contains(&path)
        || EXEMPT_PREFIXES.iter().any(|p| path.starts_with(p))
        || is_camera_scoped_path(path, &cfg);

    if !is_exempt {
        let role = req
            .headers()
            .get("remote-role")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if role != "admin" {
            return http_detail(
                StatusCode::FORBIDDEN,
                "Access denied. A user with the admin role is required.",
            );
        }
    }

    next.run(req).await
}

/// True when the first path segment matches a configured camera name AND the
/// path is a camera-template route (not a reserved top-level admin namespace).
fn is_camera_scoped_path(path: &str, cfg: &CoreConfig) -> bool {
    let trimmed = path.trim_start_matches('/');
    let Some(first) = trimmed.split('/').next() else {
        return false;
    };
    if first.is_empty() {
        return false;
    }
    // Reserved admin-only top-level namespaces cannot be bypassed by a camera
    // having the same name (matches route.path.startswith("/{camera_name}") in Python).
    const RESERVED: &[&str] = &[
        "auth",
        "login",
        "logout",
        "profile",
        "profiles",
        "users",
        "config",
        "stats",
        "metrics",
        "events",
        "event_ids",
        "review",
        "reviews",
        "review_ids",
        "recordings",
        "preview",
        "vod",
        "notifications",
        "notices",
        "exports",
        "export",
        "cases",
        "jobs",
        "faces",
        "classification",
        "lpr",
        "reindex",
        "audio",
        "audio_labels",
        "chat",
        "vlm",
        "debug_replay",
        "hardware",
        "camera",
        "cameras",
        "restream",
        "go2rtc",
        "ffprobe",
        "keyframe_analysis",
        "reolink",
        "onvif",
        "genai",
        "ffmpeg",
        "vainfo",
        "nvinfo",
        "logs",
        "restart",
        "media",
        "labels",
        "sub_labels",
        "categorized_object_names",
        "recognized_license_plates",
        "timeline",
        "trigger",
        "triggers",
        "description",
        "version",
    ];
    if RESERVED.contains(&first) {
        return false;
    }
    cfg.cameras.contains_key(first)
        || (first == "birdseye" && cfg.birdseye_enabled && cfg.birdseye_restream)
}

// ---------------------------------------------------------------------------
// Auth Router & All 10 Route Handlers
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct LoginBody {
    user: String,
    password: String,
}

#[derive(Deserialize)]
struct CreateUserBody {
    username: String,
    password: String,
    #[serde(default)]
    role: Option<String>,
}

#[derive(Deserialize)]
struct PutPasswordBody {
    password: String,
    #[serde(default)]
    old_password: Option<String>,
}

#[derive(Deserialize)]
struct PutRoleBody {
    role: String,
}

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/auth/first_time_login", get(first_time_login))
        .route("/auth", get(auth_check))
        .route("/profile", get(profile))
        .route("/logout", get(logout))
        .route("/login", post(login))
        .route("/users", get(get_users).post(create_user))
        .route("/users/{username}", delete(delete_user))
        .route("/users/{username}/password", put(update_password))
        .route("/users/{username}/role", put(update_role))
}

async fn first_time_login(State(state): State<ApiState>) -> Response {
    let cfg = state.cfg();
    let flag = state
        .auth
        .admin_first_time_login
        .read()
        .map(|f| *f)
        .unwrap_or(false)
        || cfg.auth.admin_first_time_login
        || cfg.auth.reset_admin_password;
    Json(json!({ "admin_first_time_login": flag })).into_response()
}

async fn auth_check(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    let db = state.bookkeeping.db();
    let original_url = headers.get("x-original-url").and_then(|v| v.to_str().ok());

    if is_cross_origin_stream_request(&headers) {
        return (StatusCode::FORBIDDEN, "").into_response();
    }

    let internal_port = state
        .auth
        .internal_port
        .read()
        .map(|p| *p)
        .unwrap_or(cfg.internal_port);

    if let Some(port_str) = headers.get("x-server-port").and_then(|v| v.to_str().ok())
        && let Ok(port) = port_str.parse::<u16>()
        && port == internal_port
    {
        if let Some(deny) = deny_response_for_restream(original_url, None, &cfg) {
            return (deny, "").into_response();
        }
        let mut resp = (StatusCode::ACCEPTED, "").into_response();
        resp.headers_mut()
            .insert("remote-user", HeaderValue::from_static("anonymous"));
        resp.headers_mut()
            .insert("remote-role", HeaderValue::from_static("admin"));
        return resp;
    }

    if let Some(expected_secret) = cfg.proxy.auth_secret.as_deref().filter(|s| !s.is_empty()) {
        let provided = headers
            .get("x-proxy-secret")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !bool::from(provided.as_bytes().ct_eq(expected_secret.as_bytes())) {
            return (StatusCode::UNAUTHORIZED, "").into_response();
        }
    }

    let valid_roles: HashSet<String> = configured_roles(&cfg).into_keys().collect();

    if !cfg.auth.enabled {
        let user = cfg
            .proxy
            .header_map_user
            .as_deref()
            .filter(|s| !s.is_empty())
            .and_then(|h| headers.get(h.to_ascii_lowercase().as_str()))
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty())
            .unwrap_or("viewer")
            .to_string();

        let role = resolve_role(&headers, &cfg.proxy, &valid_roles);
        if role == "none" {
            return (StatusCode::FORBIDDEN, "").into_response();
        }

        if let Some(deny) =
            deny_response_for_media_uri(original_url, Some(&role), &cfg, db.as_ref())
                .or_else(|| deny_response_for_restream(original_url, Some(&role), &cfg))
                .or_else(|| deny_response_for_jsmpeg(original_url, Some(&role), &cfg))
        {
            return (deny, "").into_response();
        }

        let mut resp = (StatusCode::ACCEPTED, "").into_response();
        if let Ok(v) = HeaderValue::from_str(&user) {
            resp.headers_mut().insert("remote-user", v);
        }
        if let Ok(v) = HeaderValue::from_str(&role) {
            resp.headers_mut().insert("remote-role", v);
        }
        return resp;
    }

    // JWT auth enabled
    let unauth = || {
        let mut r = (StatusCode::UNAUTHORIZED, "").into_response();
        r.headers_mut()
            .insert(LOCATION, HeaderValue::from_static("/login"));
        r
    };

    let (token, jwt_source) = if let Some(auth_hdr) =
        headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok())
        && let Some(bearer) = auth_hdr
            .strip_prefix("Bearer ")
            .or_else(|| auth_hdr.strip_prefix("bearer "))
    {
        (bearer.trim().to_string(), "bearer")
    } else if let Some(cookie_val) = extract_cookie(&headers, &cfg.auth.cookie_name) {
        (cookie_val.to_string(), "cookie")
    } else {
        return unauth();
    };

    let Some(jwt_key) = state.auth.jwt_key() else {
        return unauth();
    };
    let Ok(claims) = decode_jwt(&token, &jwt_key) else {
        return unauth();
    };
    let now = now_unix_secs();
    if claims.exp <= now {
        return unauth();
    }

    // Always authorize against live DB session map, not the JWT role claim
    let session = match state.auth.get_session(&claims.sub) {
        Some(s) => s,
        None => {
            if let Some(ref db_ref) = db {
                state.auth.refresh_user_session(db_ref, &claims.sub);
            }
            match state.auth.get_session(&claims.sub) {
                Some(s) => s,
                None => return unauth(),
            }
        }
    };

    if let Some(changed_at) = session.password_changed_at
        && claims.iat < changed_at
    {
        return unauth();
    }
    if !valid_roles.contains(&session.role) {
        return unauth();
    }

    if let Some(deny) =
        deny_response_for_media_uri(original_url, Some(&session.role), &cfg, db.as_ref())
            .or_else(|| deny_response_for_restream(original_url, Some(&session.role), &cfg))
            .or_else(|| deny_response_for_jsmpeg(original_url, Some(&session.role), &cfg))
    {
        return (deny, "").into_response();
    }

    let mut resp = (StatusCode::ACCEPTED, "").into_response();
    if let Ok(v) = HeaderValue::from_str(&claims.sub) {
        resp.headers_mut().insert("remote-user", v);
    }
    if let Ok(v) = HeaderValue::from_str(&session.role) {
        resp.headers_mut().insert("remote-role", v);
    }

    // Sliding cookie refresh
    if jwt_source == "cookie" && claims.exp - cfg.auth.refresh_time <= now {
        let new_claims = JwtClaims {
            sub: claims.sub,
            role: session.role,
            exp: now + cfg.auth.session_length,
            iat: now,
        };
        if let Ok(new_tok) = encode_jwt(&new_claims, &jwt_key) {
            let cookie = format_jwt_cookie(
                &cfg.auth.cookie_name,
                &new_tok,
                cfg.auth.session_length,
                is_secure_request(&headers, &cfg),
            );
            if let Ok(hv) = HeaderValue::from_str(&cookie) {
                resp.headers_mut().append(SET_COOKIE, hv);
            }
        }
    }

    resp
}

async fn profile(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let cfg = state.cfg();
    let username = headers
        .get("remote-user")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .unwrap_or("viewer")
        .to_string();
    let role = headers
        .get("remote-role")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .unwrap_or("viewer")
        .to_string();

    // Anonymous first-load logging (deduplicated for 7 days)
    if username == "anonymous" {
        let proxies = state
            .auth
            .trusted_proxies
            .read()
            .map(|p| p.clone())
            .unwrap_or_default();
        let addr = get_remote_addr(&headers, "127.0.0.1", &proxies);
        let ua = headers
            .get("user-agent")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let mut h = Sha256::new();
        h.update(format!("{addr}|{ua}").as_bytes());
        let digest = h.finalize();
        let mut key = String::with_capacity(digest.len() * 2);
        for b in digest {
            key.push_str(&format!("{b:02x}"));
        }
        if let Ok(mut seen) = state.auth.first_load_seen.lock() {
            let now = Instant::now();
            seen.retain(|_, t| now.duration_since(*t).as_secs() < FIRST_LOAD_TTL_SECS);
            if let std::collections::hash_map::Entry::Vacant(e) = seen.entry(key) {
                e.insert(now);
                info!("First anonymous UI load from {addr}");
            }
        }
    }

    let allowed_cameras = get_allowed_cameras(&role, &cfg);
    Json(json!({
        "username": username,
        "role": role,
        "allowed_cameras": allowed_cameras,
    }))
    .into_response()
}

async fn logout(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    let base_path = headers
        .get("x-ingress-path")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim_end_matches('/');
    let location = format!("{base_path}/login");

    let mut resp = (StatusCode::SEE_OTHER, "").into_response();
    if let Ok(hv) = HeaderValue::from_str(&location) {
        resp.headers_mut().insert(LOCATION, hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&format_delete_cookie(&cfg.auth.cookie_name)) {
        resp.headers_mut().append(SET_COOKIE, hv);
    }
    resp
}

async fn login(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<LoginBody>,
) -> Response {
    if let Err(rule) = state.auth.check_rate_limit(&headers, "127.0.0.1") {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "error": format!("Rate limit exceeded: {rule}") })),
        )
            .into_response();
    }

    let cfg = state.cfg();
    if !cfg.auth.enabled {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "message": "Authentication is disabled" })),
        )
            .into_response();
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let user_row = db
        .query(|conn| {
            conn.query_row(
                "SELECT username, role, password_hash FROM user WHERE username = ?1",
                params![body.user],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .ok()
            .map_or(Ok(None), |u| Ok(Some(u)))
        })
        .ok()
        .flatten();

    let valid_roles: HashSet<String> = configured_roles(&cfg).into_keys().collect();
    let iterations = cfg.auth.hash_iterations;
    let password = body.password.clone();

    let auth_ok = tokio::task::spawn_blocking(move || match user_row {
        Some((username, role, pw_hash)) => {
            if verify_password(&password, &pw_hash) && valid_roles.contains(&role) {
                Some((username, role))
            } else {
                None
            }
        }
        None => {
            // Constant-time mitigation against username enumeration
            let _ = hash_password(&password, None, iterations);
            None
        }
    })
    .await
    .ok()
    .flatten();

    let Some((username, role)) = auth_ok else {
        let proxies = state
            .auth
            .trusted_proxies
            .read()
            .map(|p| p.clone())
            .unwrap_or_default();
        let addr = get_remote_addr(&headers, "127.0.0.1", &proxies);
        let safe_user: String = body.user.chars().take(64).collect();
        warning!("Login failed for user '{safe_user}' from {addr}");
        state.notices.raise_notice(
            &format!("failed_login:{safe_user}"),
            "failed_login",
            "warning",
            None,
            &format!("Failed login attempt for '{safe_user}' from {addr}"),
            Some(&json!({ "username": safe_user, "ip": addr })),
        );
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "message": "Login failed" })),
        )
            .into_response();
    };

    if role == "admin"
        && let Ok(mut flag) = state.auth.admin_first_time_login.write()
    {
        *flag = false;
    }

    let Some(jwt_key) = state.auth.jwt_key() else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "JWT key unavailable");
    };
    let now = now_unix_secs();
    let claims = JwtClaims {
        sub: username.clone(),
        role,
        exp: now + cfg.auth.session_length,
        iat: now,
    };
    let Ok(tok) = encode_jwt(&claims, &jwt_key) else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Failed to sign token");
    };

    state.auth.refresh_user_session(&db, &username);

    let mut resp = (StatusCode::OK, "").into_response();
    let cookie = format_jwt_cookie(
        &cfg.auth.cookie_name,
        &tok,
        cfg.auth.session_length,
        is_secure_request(&headers, &cfg),
    );
    if let Ok(hv) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().append(SET_COOKIE, hv);
    }
    resp
}

async fn get_users(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let users = db
        .query(|conn| {
            let mut stmt = conn.prepare("SELECT username, role FROM user ORDER BY username ASC")?;
            let rows = stmt.query_map([], |r| {
                Ok(json!({
                    "username": r.get::<_, String>(0)?,
                    "role": r.get::<_, String>(1)?,
                }))
            })?;
            Ok(rows.filter_map(|r| r.ok()).collect::<Vec<_>>())
        })
        .unwrap_or_default();

    Json(users).into_response()
}

fn is_valid_username(username: &str) -> bool {
    if username.is_empty() || username.chars().all(|c| c == '.') {
        return false;
    }
    let re = Regex::new(r"^[A-Za-z0-9._]+$").expect("valid username regex");
    re.is_match(username)
}

async fn create_user(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<CreateUserBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !is_valid_username(&body.username) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "message": "Invalid username" })),
        )
            .into_response();
    }
    let role = body.role.unwrap_or_else(|| "viewer".to_string());
    let valid_roles = configured_roles(&cfg);
    if !valid_roles.contains_key(&role) {
        let mut names: Vec<&String> = valid_roles.keys().collect();
        names.sort();
        let list = names
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "message": format!("Role must be one of: {list}") })),
        )
            .into_response();
    }
    if let Err(msg) = validate_password_strength(&body.password) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "message": msg }))).into_response();
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let iterations = cfg.auth.hash_iterations;
    let pw = body.password.clone();
    let pw_hash = match tokio::task::spawn_blocking(move || hash_password(&pw, None, iterations))
        .await
    {
        Ok(h) => h,
        Err(_) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Password hashing failed"),
    };
    let now_str = format_sqlite_datetime_now();

    let insert_res = db.query(|conn| {
        conn.execute(
            "INSERT INTO user (username, role, password_hash, password_changed_at, notification_tokens)
             VALUES (?1, ?2, ?3, ?4, '[]')",
            params![body.username, role, pw_hash, now_str],
        )?;
        Ok(())
    });

    if let Err(e) = insert_res {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "message": format!("Failed to create user: {e}") })),
        )
            .into_response();
    }

    state.auth.refresh_user_session(&db, &body.username);
    state
        .dispatcher
        .publish("config/auth", json!({}), false, false, false);

    Json(json!({ "username": body.username })).into_response()
}

async fn delete_user(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(username): AxumPath<String>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if username == "admin" {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "message": "Cannot delete admin user" })),
        )
            .into_response();
    }
    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let _ = db.query(|conn| {
        conn.execute("DELETE FROM user WHERE username = ?1", params![username])?;
        Ok(())
    });

    state.auth.refresh_user_session(&db, &username);
    state
        .dispatcher
        .publish("config/auth", json!({}), false, false, false);

    Json(json!({ "success": true })).into_response()
}

async fn update_password(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(username): AxumPath<String>,
    Json(body): Json<PutPasswordBody>,
) -> Response {
    if let Err(rule) = state.auth.check_rate_limit(&headers, "127.0.0.1") {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({ "error": format!("Rate limit exceeded: {rule}") })),
        )
            .into_response();
    }
    if let Err(resp) = require_authenticated(&headers) {
        return resp;
    }
    let (current_username, current_role) = match get_current_user(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };

    if current_role != "admin" && current_username != username {
        return http_detail(
            StatusCode::FORBIDDEN,
            "Users can only update their own password",
        );
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let existing_hash: Option<(String, String)> = db
        .query(|conn| {
            conn.query_row(
                "SELECT role, password_hash FROM user WHERE username = ?1",
                params![username],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .ok()
            .map_or(Ok(None), |v| Ok(Some(v)))
        })
        .ok()
        .flatten();

    let Some((user_role, stored_hash)) = existing_hash else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "message": "User not found" })),
        )
            .into_response();
    };

    if current_role != "admin" {
        let Some(old_pw) = body.old_password.as_deref().filter(|s| !s.is_empty()) else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "message": "Current password is required" })),
            )
                .into_response();
        };
        let old_pw_owned = old_pw.to_string();
        let ok = tokio::task::spawn_blocking(move || verify_password(&old_pw_owned, &stored_hash))
            .await
            .unwrap_or(false);
        if !ok {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({ "message": "Current password is incorrect" })),
            )
                .into_response();
        }
    }

    if let Err(msg) = validate_password_strength(&body.password) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "message": msg }))).into_response();
    }

    let cfg = state.cfg();
    let iterations = cfg.auth.hash_iterations;
    let new_pw = body.password.clone();
    let new_hash =
        match tokio::task::spawn_blocking(move || hash_password(&new_pw, None, iterations)).await {
            Ok(h) => h,
            Err(_) => {
                return json_error(StatusCode::INTERNAL_SERVER_ERROR, "Password hashing failed");
            }
        };
    let now_str = format_sqlite_datetime_now();

    let _ = db.query(|conn| {
        conn.execute(
            "UPDATE user SET password_hash = ?1, password_changed_at = ?2 WHERE username = ?3",
            params![new_hash, now_str, username],
        )?;
        Ok(())
    });

    state.auth.refresh_user_session(&db, &username);

    let mut resp = Json(json!({ "success": true })).into_response();
    if current_username == username
        && cfg.auth.enabled
        && let Some(jwt_key) = state.auth.jwt_key()
    {
        let now = now_unix_secs();
        let claims = JwtClaims {
            sub: username,
            role: user_role,
            exp: now + cfg.auth.session_length,
            iat: now,
        };
        if let Ok(tok) = encode_jwt(&claims, &jwt_key) {
            let cookie = format_jwt_cookie(
                &cfg.auth.cookie_name,
                &tok,
                cfg.auth.session_length,
                is_secure_request(&headers, &cfg),
            );
            if let Ok(hv) = HeaderValue::from_str(&cookie) {
                resp.headers_mut().append(SET_COOKIE, hv);
            }
        }
    }

    resp
}

async fn update_role(
    State(state): State<ApiState>,
    headers: HeaderMap,
    AxumPath(username): AxumPath<String>,
    Json(body): Json<PutRoleBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let (_current_user, current_role) = match get_current_user(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };
    if current_role == "viewer" {
        return http_detail(
            StatusCode::FORBIDDEN,
            "Admin role is required to change user roles",
        );
    }
    if username == "admin" {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "message": "Cannot modify admin user's role" })),
        )
            .into_response();
    }

    let valid_roles = configured_roles(&cfg);
    if !valid_roles.contains_key(&body.role) {
        let mut names: Vec<&String> = valid_roles.keys().collect();
        names.sort();
        let list = names
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "message": format!("Role must be one of: {list}") })),
        )
            .into_response();
    }

    let db = match state.db() {
        Ok(d) => d,
        Err(r) => return r,
    };

    let _ = db.query(|conn| {
        conn.execute(
            "UPDATE user SET role = ?1 WHERE username = ?2",
            params![body.role, username],
        )?;
        Ok(())
    });

    state.auth.refresh_user_session(&db, &username);
    state
        .dispatcher
        .publish("config/auth", json!({}), false, false, false);

    Json(json!({ "success": true })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbkdf2_matches_python_hashlib_vector() {
        // Generated with Python:
        // hashlib.pbkdf2_hmac("sha256", b"testpassword123", b"0123456789abcdef0123456789abcdef", 1000)
        let h = hash_password(
            "testpassword123",
            Some("0123456789abcdef0123456789abcdef"),
            1000,
        );
        assert!(h.starts_with("pbkdf2_sha256$1000$0123456789abcdef0123456789abcdef$"));
        assert!(verify_password("testpassword123", &h));
        assert!(!verify_password("wrongpassword123", &h));
    }

    #[test]
    fn jwt_roundtrip_and_tamper_rejection() {
        let key =
            decode_jwt_key("00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff");
        let claims = JwtClaims {
            sub: "admin".to_string(),
            role: "admin".to_string(),
            exp: now_unix_secs() + 3600,
            iat: now_unix_secs(),
        };
        let tok = encode_jwt(&claims, &key).unwrap();
        let decoded = decode_jwt(&tok, &key).unwrap();
        assert_eq!(decoded.sub, "admin");
        assert_eq!(decoded.role, "admin");

        // Tamper signature
        let tampered = format!("{tok}x");
        assert!(decode_jwt(&tampered, &key).is_err());
    }

    #[test]
    fn trusted_proxies_right_to_left() {
        let nets = vec![IpNetwork::parse("10.0.0.0/8").unwrap()];
        let mut hdrs = HeaderMap::new();
        hdrs.insert(
            "x-forwarded-for",
            HeaderValue::from_static("1.2.3.4, 10.1.2.3"),
        );
        assert_eq!(get_remote_addr(&hdrs, "127.0.0.1", &nets), "1.2.3.4");
    }

    #[test]
    fn media_uri_traversal_and_camera_resolution() {
        let mut cfg = CoreConfig::default();
        cfg.cameras
            .insert("front-door".to_string(), Default::default());
        cfg.cameras.insert("front".to_string(), Default::default());

        assert_eq!(
            extract_path("/recordings/2026-01-01/12/front/../back/file.mp4"),
            None
        );
        let (res, cam) = resolve_media_uri("/clips/front-door-12345.67-abc.jpg", &cfg, None);
        assert_eq!(res, MediaAuthResolution::Camera);
        assert_eq!(cam.as_deref(), Some("front-door"));

        let (res2, cam2) =
            resolve_media_uri("/clips/review/thumb-front-door-12345.webp", &cfg, None);
        assert_eq!(res2, MediaAuthResolution::Camera);
        assert_eq!(cam2.as_deref(), Some("front-door"));

        let (res3, _) = resolve_media_uri("/clips/faces/alice/1.webp", &cfg, None);
        assert_eq!(res3, MediaAuthResolution::AdminOnly);
    }
}
