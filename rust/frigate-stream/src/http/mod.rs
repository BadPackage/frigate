//! Frigate's HTTP front door, in place of nginx: the web UI, the API and
//! its websocket behind the auth check, media files, recording playback
//! (VOD) and the live stream endpoints.
//!
//! Two kinds of listener: the internal one (port 5000) that Frigate's own
//! processes and trusted local tools use, which `/auth` treats as admin,
//! and the external one (port 8971, TLS by default) for everyone else.

pub mod auth;
pub mod body;
pub mod cache;
pub mod conn;
pub mod files;
pub mod path;
pub mod shadow;
pub mod tls;
pub mod upstream;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use bytes::Bytes;
use http::header::{self, HeaderName, HeaderValue};
use http::{Method, Request, Response, StatusCode};
use http_body_util::{BodyExt, Limited};
use hyper::body::Incoming;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use serde::Deserialize;
use tokio::net::{TcpListener, TcpStream};

use crate::vod::{self, Vod};
use auth::{Identity, Outcome};
use body::Body;
use cache::ApiCache;
use files::{Listing, Media, WebUi};
use shadow::{CoreRouting, RouteDecision, SHADOW_MAX_BYTES};
use upstream::Upstream;

const MAX_MAPPING: usize = 16 << 20;
const HSTS: &str = "max-age=63072000";

fn default_web_root() -> PathBuf {
    PathBuf::from("/opt/frigate/web")
}

fn default_media_root() -> PathBuf {
    PathBuf::from("/media/frigate")
}

fn default_acme_root() -> PathBuf {
    PathBuf::from("/etc/letsencrypt/www")
}

fn default_api() -> String {
    "127.0.0.1:5003".into()
}

fn default_mqtt_ws() -> String {
    "127.0.0.1:5002".into()
}

fn default_stream() -> String {
    "127.0.0.1:1984".into()
}

/// What `frigate-core http-settings` prints, from Frigate's config file.
#[derive(Debug, Clone, Deserialize)]
pub struct Settings {
    pub internal: Vec<String>,
    pub internal_port: u16,
    pub external: Vec<String>,
    pub external_port: u16,
    #[serde(default)]
    pub tls: Option<PathBuf>,
    #[serde(default)]
    pub base_path: String,
    #[serde(default)]
    pub trusted_headers: Vec<String>,
    #[serde(default = "default_web_root")]
    pub web_root: PathBuf,
    #[serde(default = "default_media_root")]
    pub media_root: PathBuf,
    #[serde(default = "default_acme_root")]
    pub acme_root: PathBuf,
    #[serde(default = "default_api")]
    pub api: String,
    #[serde(default = "default_mqtt_ws")]
    pub mqtt_ws: String,
    #[serde(default = "default_stream")]
    pub stream: String,
    #[serde(default)]
    pub core_api: Option<String>,
    #[serde(default)]
    pub shadow_routes: Vec<String>,
    #[serde(default)]
    pub cutover_routes: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
struct Conn {
    remote: SocketAddr,
    port: u16,
    tls: bool,
}

#[derive(Debug, Clone)]
pub struct Ctx {
    pub remote: SocketAddr,
    pub server_port: u16,
    pub scheme: &'static str,
    pub host: String,
    pub host_header: String,
    pub forwarded_host: String,
    pub request_uri: String,
    pub ingress_path: String,
}

/// A base path someone else put in front of us (Home Assistant ingress),
/// kept only if it is a plain path, since it ends up in pages.
fn clean_ingress(value: &str) -> String {
    let value = value.trim_end_matches('/');
    let plain = value.starts_with('/')
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/-_.~".contains(&b));
    if plain {
        value.to_string()
    } else {
        String::new()
    }
}

pub struct Server {
    settings: Settings,
    upstream: Upstream,
    routing: CoreRouting,
    vod: Arc<Vod>,
    cache: ApiCache,
    ui: WebUi,
}

struct Routed {
    response: Response<Body>,
    log: bool,
    identity: Option<Identity>,
}

impl Routed {
    fn new(response: Response<Body>) -> Self {
        Self {
            response,
            log: true,
            identity: None,
        }
    }
}

fn method_allowed(method: &Method, allowed: &Method) -> bool {
    method == allowed || (allowed == Method::GET && method == Method::HEAD)
}

fn with_query(path: &str, query: Option<&str>) -> String {
    let mut out = path::encode(path);

    if let Some(query) = query {
        out.push('?');
        out.push_str(query);
    }

    out
}

impl Server {
    pub fn new(settings: Settings) -> Self {
        let routing = CoreRouting::from_settings_and_env(
            settings.core_api.as_deref(),
            &settings.shadow_routes,
            &settings.cutover_routes,
        );
        Self {
            upstream: Upstream::new(&settings.api, &settings.mqtt_ws),
            routing,
            vod: Arc::new(Vod::new()),
            cache: ApiCache::new(),
            ui: WebUi::new(&settings.web_root),
            settings,
        }
    }

    async fn authorize(
        &self,
        request: &Request<Incoming>,
        ctx: &Ctx,
        stream: bool,
    ) -> Result<Identity, Response<Body>> {
        let auth_authority = self.routing.auth_backend(&self.upstream.api);
        match auth::check_against(
            &self.upstream,
            auth_authority,
            ctx,
            request,
            stream,
            &self.settings.trusted_headers,
        )
        .await
        {
            Outcome::Allowed(identity) => Ok(identity),
            Outcome::Denied(code) => Err(auth::denied(code)),
        }
    }

    async fn handle(self: Arc<Self>, request: Request<Incoming>, conn: Conn) -> Response<Body> {
        let started = Instant::now();
        let method = request.method().clone();
        let host_header = request
            .headers()
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
            .or_else(|| request.uri().authority().map(|a| a.to_string()))
            .unwrap_or_default();
        let host = host_header
            .rsplit_once(':')
            .filter(|(_, port)| port.bytes().all(|b| b.is_ascii_digit()))
            .map_or(host_header.as_str(), |(h, _)| h)
            .to_ascii_lowercase();
        let forwarded_host = request
            .headers()
            .get("x-forwarded-host")
            .and_then(|v| v.to_str().ok())
            .filter(|v| !v.is_empty())
            .map_or_else(|| host_header.clone(), str::to_string);
        let request_uri = request
            .uri()
            .path_and_query()
            .map_or_else(|| "/".to_string(), |pq| pq.to_string());
        let ingress = request
            .headers()
            .get("x-ingress-path")
            .and_then(|v| v.to_str().ok())
            .map(clean_ingress)
            .unwrap_or_default();
        let mut ctx = Ctx {
            remote: conn.remote,
            server_port: conn.port,
            scheme: if conn.tls { "https" } else { "http" },
            host: if host.is_empty() {
                "localhost".into()
            } else {
                host
            },
            host_header,
            forwarded_host,
            request_uri,
            ingress_path: ingress,
        };
        let line = access_line_start(&request, &ctx);

        let routed = match path::normalize(request.uri().path()) {
            None => Routed::new(body::status(StatusCode::BAD_REQUEST)),
            Some(path) => {
                let base = &self.settings.base_path;

                if !base.is_empty() && path == *base {
                    Routed::new(body::redirect(StatusCode::FOUND, &format!("{base}/")))
                } else if let Some(rest) = path
                    .strip_prefix(base.as_str())
                    .filter(|r| !base.is_empty() && r.starts_with('/'))
                {
                    // the UI under the base path is the external one, so
                    // it is always behind the auth check
                    ctx.ingress_path = base.clone();
                    ctx.server_port = self.settings.external_port;
                    // /auth must see the path served, as with nginx's self proxy
                    ctx.request_uri = match request.uri().query() {
                        Some(query) => format!("{}?{query}", path::encode(rest)),
                        None => path::encode(rest),
                    };
                    let rest = rest.to_string();
                    self.route(request, &ctx, &rest, conn).await
                } else {
                    self.route(request, &ctx, &path, conn).await
                }
            }
        };

        let Routed {
            mut response,
            log,
            identity,
        } = routed;
        let status = response.status();
        let headers = response.headers_mut();
        headers.insert(
            HeaderName::from_static("x-content-type-options"),
            HeaderValue::from_static("nosniff"),
        );
        headers.insert(
            HeaderName::from_static("referrer-policy"),
            HeaderValue::from_static("strict-origin-when-cross-origin"),
        );

        if conn.tls {
            headers.insert(
                header::STRICT_TRANSPORT_SECURITY,
                HeaderValue::from_static(HSTS),
            );
        }

        // a refreshed session cookie or a redirect from the auth check, on
        // the answers nginx added them to
        let replies = matches!(
            status.as_u16(),
            200 | 201 | 204 | 206 | 301 | 302 | 303 | 304 | 307 | 308
        );

        if let Some(identity) = identity.filter(|_| replies) {
            for (name, value) in identity.reply {
                headers.append(name, value);
            }
        }

        if log && (status.is_client_error() || status.is_server_error()) {
            access_log(&line, &response, &method, started);
        }

        response
    }

    async fn route(&self, request: Request<Incoming>, ctx: &Ctx, path: &str, conn: Conn) -> Routed {
        let method = request.method().clone();
        let query = request.uri().query().map(str::to_string);
        let query = query.as_deref();

        if conn.tls
            && let Some(rest) = path.strip_prefix("/.well-known/acme-challenge/")
        {
            let options = files::FileOptions {
                content_type: "text/plain",
                cache_control: "no-store",
                expires: None,
            };
            let file = self
                .settings
                .acme_root
                .join(".well-known/acme-challenge")
                .join(rest);
            return Routed::new(
                files::send_file(&method, request.headers(), &file, &options).await,
            );
        }

        // internal locations of the nginx config
        if path.starts_with("/auth") || path.starts_with("/cache/") {
            return Routed::new(body::status(StatusCode::NOT_FOUND));
        }

        if let Some(rest) = ["/live/mse/api/ws", "/live/webrtc/api/ws"]
            .iter()
            .find_map(|p| path.strip_prefix(p))
        {
            let target = with_query(&format!("/api/ws{rest}"), query);
            return self.stream_proxy(request, ctx, &Method::GET, &target).await;
        }

        if let Some(rest) = ["/api/restream/webrtc", "/api/go2rtc/webrtc"]
            .iter()
            .find_map(|p| path.strip_prefix(p))
        {
            let target = with_query(&format!("/api/webrtc{rest}"), query);
            return self
                .stream_proxy(request, ctx, &Method::POST, &target)
                .await;
        }

        if path.starts_with("/api/") {
            return self.api(request, ctx, path, query).await;
        }

        if path.starts_with("/vod/") {
            let identity = match self.authorize(&request, ctx, false).await {
                Ok(identity) => identity,
                Err(response) => return Routed::new(response),
            };
            let response = self
                .vod(&request, &identity, path, query.unwrap_or(""))
                .await;
            return Routed {
                response,
                log: true,
                identity: Some(identity),
            };
        }

        if path.starts_with("/ws") || path.starts_with("/live/jsmpeg/") {
            let identity = match self.authorize(&request, ctx, false).await {
                Ok(identity) => identity,
                Err(response) => return Routed::new(response),
            };
            // JSMpeg is served by the camera session; `/auth` checked the
            // camera
            let (authority, target) = match path.strip_prefix("/live/jsmpeg") {
                Some(rest) => (&self.settings.stream, format!("/api/jsmpeg{rest}")),
                None => (&self.upstream.mqtt_ws, with_query(path, query)),
            };
            let response = self
                .upstream
                .proxy(authority, &target, request, ctx, Some(&identity))
                .await;
            return Routed {
                response,
                log: true,
                identity: Some(identity),
            };
        }

        let media = if path.starts_with("/clips/") {
            Some(Media {
                listing: Listing::Html,
                types: files::clip_types,
                cache_control: "private",
                expires: Some(7 * 24 * 3600),
            })
        } else if path.starts_with("/recordings/") || path.starts_with("/exports/") {
            Some(Media {
                listing: Listing::Json,
                types: files::recording_types,
                cache_control: "private",
                expires: None,
            })
        } else {
            None
        };

        if let Some(how) = media {
            let identity = match self.authorize(&request, ctx, false).await {
                Ok(identity) => identity,
                Err(response) => return Routed::new(response),
            };
            let response = files::media(
                &method,
                request.headers(),
                &self.settings.media_root,
                path,
                how,
            )
            .await;
            return Routed {
                response,
                log: true,
                identity: Some(identity),
            };
        }

        if !method_allowed(&method, &Method::GET) {
            return Routed::new(body::status(StatusCode::METHOD_NOT_ALLOWED));
        }

        let quiet = path.starts_with("/assets/")
            || path.starts_with("/locales/")
            || path.ends_with(".webmanifest");
        let response = self
            .ui
            .serve(&method, request.headers(), path, &ctx.ingress_path)
            .await;
        Routed {
            response,
            log: !quiet,
            identity: None,
        }
    }

    async fn stream_proxy(
        &self,
        request: Request<Incoming>,
        ctx: &Ctx,
        allowed: &Method,
        target: &str,
    ) -> Routed {
        let identity = match self.authorize(&request, ctx, true).await {
            Ok(identity) => identity,
            Err(response) => return Routed::new(response),
        };

        if !method_allowed(request.method(), allowed) {
            return Routed::new(body::status(StatusCode::FORBIDDEN));
        }

        let response = self
            .upstream
            .proxy(&self.settings.stream, target, request, ctx, Some(&identity))
            .await;
        Routed {
            response,
            log: true,
            identity: Some(identity),
        }
    }

    async fn api(
        &self,
        request: Request<Incoming>,
        ctx: &Ctx,
        path: &str,
        query: Option<&str>,
    ) -> Routed {
        let method = request.method().clone();
        let api_path = path.strip_prefix("/api").unwrap_or(path);
        let decision = self.routing.decide(api_path, &method);
        let backend: &str = match &decision {
            RouteDecision::Core(core) => core.as_str(),
            RouteDecision::Python | RouteDecision::Shadow(_) => &self.upstream.api,
        };
        let shadow_core: Option<String> = match &decision {
            RouteDecision::Shadow(core) => Some(core.clone()),
            _ => None,
        };
        let target = with_query(api_path, query);
        let lower = path.to_ascii_lowercase();
        let image = [".jpg", ".jpeg", ".png", ".webp", ".gif"]
            .iter()
            .any(|e| lower.ends_with(e));

        if !image
            && (path.starts_with("/api/login")
                || path.starts_with("/api/logout")
                || path.starts_with("/api/auth/first_time_login"))
        {
            if path.starts_with("/api/auth/first_time_login")
                && !method_allowed(&method, &Method::GET)
            {
                return Routed::new(body::status(StatusCode::FORBIDDEN));
            }

            let response = self
                .upstream
                .proxy(backend, &target, request, ctx, None)
                .await;
            return Routed::new(response);
        }

        let identity = match self.authorize(&request, ctx, false).await {
            Ok(identity) => identity,
            Err(response) => return Routed::new(response),
        };
        let quiet = path.starts_with("/api/stats") || path.starts_with("/api/version");
        let cacheable = !image
            && !path.starts_with("/api/vod/")
            && (method == Method::GET || method == Method::HEAD);
        let req_headers_for_shadow = shadow_core.as_ref().map(|_| request.headers().clone());
        let mut response = if !cacheable {
            self.upstream
                .proxy(backend, &target, request, ctx, Some(&identity))
                .await
        } else {
            let key = format!("{} {}|{}", method, ctx.request_uri, identity.cache_key());
            let bypass = cache::bypassed(request.headers());
            let cached = if bypass { None } else { self.cache.get(&key) };

            let (mut response, status) = match cached {
                Some(entry) => (entry.response(), "HIT"),
                None => {
                    let status = if bypass { "BYPASS" } else { "MISS" };
                    match self
                        .upstream
                        .fetch(backend, &target, request, ctx, Some(&identity))
                        .await
                    {
                        Ok(py_resp) => {
                            if let (Some(core_auth), Some(req_hdrs)) =
                                (shadow_core, req_headers_for_shadow)
                            {
                                let (parts, incoming_body) = py_resp.into_parts();
                                let py_status = parts.status;
                                let py_ct = parts
                                    .headers
                                    .get(header::CONTENT_TYPE)
                                    .and_then(|v| v.to_str().ok())
                                    .unwrap_or("")
                                    .to_string();
                                match Limited::new(incoming_body, SHADOW_MAX_BYTES)
                                    .collect()
                                    .await
                                {
                                    Ok(collected) => {
                                        let py_bytes = collected.to_bytes();
                                        self.routing.spawn_shadow_compare(
                                            self.upstream.clone(),
                                            core_auth,
                                            method.clone(),
                                            target.clone(),
                                            req_hdrs,
                                            ctx.clone(),
                                            Some(identity.clone()),
                                            py_status,
                                            py_ct,
                                            py_bytes.clone(),
                                        );
                                        let rebuilt =
                                            Response::from_parts(parts, body::full(py_bytes));
                                        (rebuilt, status)
                                    }
                                    Err(_) => (body::status(StatusCode::BAD_GATEWAY), status),
                                }
                            } else {
                                (self.cache.store(key, py_resp).await, status)
                            }
                        }
                        Err(response) => (response, status),
                    }
                }
            };
            response.headers_mut().insert(
                HeaderName::from_static("x-cache-status"),
                HeaderValue::from_static(status),
            );
            response
        };

        if !image {
            response
                .headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        }

        Routed {
            response,
            log: !quiet,
            identity: Some(identity),
        }
    }

    async fn vod(
        &self,
        request: &Request<Incoming>,
        identity: &Identity,
        path: &str,
        query: &str,
    ) -> Response<Body> {
        let Some((mapping, file)) = path.rsplit_once('/') else {
            return body::status(StatusCode::NOT_FOUND);
        };
        let Some(what) = vod::Request::parse(file) else {
            return body::status(StatusCode::NOT_FOUND);
        };
        let key = format!("{mapping}|{}", identity.cache_key());

        let plan = match self.vod.cached_plan(&key, what) {
            Some(plan) => plan,
            None => {
                let mut headers = http::HeaderMap::new();
                for (name, value) in &identity.headers {
                    headers.insert(name.clone(), value.clone());
                }
                let vod_backend = self.routing.vod_backend(&self.upstream.api);
                let response = match self
                    .upstream
                    .api_request_to(vod_backend, Method::GET, &path::encode(mapping), headers)
                    .await
                {
                    Ok(r) => r,
                    Err(e) => {
                        crate::warning!("The VOD mapping {mapping} failed: {e}");
                        return body::status(StatusCode::BAD_GATEWAY);
                    }
                };

                match response.status() {
                    StatusCode::OK => {}
                    code @ (StatusCode::NOT_FOUND
                    | StatusCode::UNAUTHORIZED
                    | StatusCode::FORBIDDEN) => {
                        return body::status(code);
                    }
                    code => {
                        crate::warning!("The VOD mapping {mapping} answered {code}");
                        return body::status(StatusCode::BAD_GATEWAY);
                    }
                }

                let json = match Limited::new(response.into_body(), MAX_MAPPING)
                    .collect()
                    .await
                {
                    Ok(collected) => collected.to_bytes(),
                    Err(e) => {
                        crate::warning!("The VOD mapping {mapping} couldn't be read: {e}");
                        return body::status(StatusCode::BAD_GATEWAY);
                    }
                };

                match self.vod.plan(&key, &json) {
                    Ok(plan) => plan,
                    Err(e) => {
                        crate::warning!("The VOD mapping {mapping} is unusable: {e}");
                        return body::status(StatusCode::NOT_FOUND);
                    }
                }
            }
        };

        let vod = self.vod.clone();
        let query = query.to_string();
        let built = tokio::task::spawn_blocking(move || vod.respond(&plan, what, &query)).await;

        match built {
            Ok(Ok(data)) => {
                let mut response =
                    body::bytes_response(request.headers(), what.content_type(), Bytes::from(data));
                response
                    .headers_mut()
                    .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                if request.method() == Method::HEAD {
                    *response.body_mut() = body::empty();
                }
                response
            }
            Ok(Err(vod::VodError::NotFound)) => body::status(StatusCode::NOT_FOUND),
            Ok(Err(vod::VodError::Io(e))) => {
                // a recording removed by retention while it plays
                crate::warning!("VOD {path}: {e}");
                body::status(StatusCode::NOT_FOUND)
            }
            Err(_) => body::status(StatusCode::INTERNAL_SERVER_ERROR),
        }
    }
}

fn access_line_start<B>(request: &Request<B>, ctx: &Ctx) -> String {
    let header = |name: header::HeaderName| {
        request
            .headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("-")
            .replace('"', "\\x22")
    };
    let forwarded_for = request
        .headers()
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .replace('"', "\\x22");
    let version = match request.version() {
        http::Version::HTTP_2 => "HTTP/2.0",
        http::Version::HTTP_10 => "HTTP/1.0",
        _ => "HTTP/1.1",
    };
    format!(
        "{} - - [{}] \"{} {} {version}\" {{status}} {{bytes}} \"{}\" \"{}\" \"{forwarded_for}\"",
        ctx.remote.ip(),
        local_time(SystemTime::now()),
        request.method(),
        ctx.request_uri.replace('"', "\\x22"),
        header(header::REFERER),
        header(header::USER_AGENT),
    )
}

fn access_log(line: &str, response: &Response<Body>, method: &Method, started: Instant) {
    let bytes = if method == Method::HEAD {
        0
    } else {
        response
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
    };
    let line = line
        .replace("{status}", response.status().as_str())
        .replace("{bytes}", &bytes.to_string());
    let elapsed = started.elapsed().as_secs_f64();
    println!("{line} request_time=\"{elapsed:.3}\"");
}

/// The time as nginx's $time_local writes it: 11/Dec/2026:10:00:00 +0100
fn local_time(time: SystemTime) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let secs = time
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    // SAFETY: localtime_r only writes the tm it is given
    let tm = unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&secs, &mut tm);
        tm
    };
    let offset = tm.tm_gmtoff / 60;
    format!(
        "{:02}/{}/{}:{:02}:{:02}:{:02} {}{:02}{:02}",
        tm.tm_mday,
        MONTHS[tm.tm_mon.clamp(0, 11) as usize],
        tm.tm_year + 1900,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec,
        if offset < 0 { '-' } else { '+' },
        offset.abs() / 60,
        offset.abs() % 60
    )
}

async fn bind(address: &str) -> Result<Vec<TcpListener>, String> {
    let addresses: Vec<SocketAddr> = tokio::net::lookup_host(address)
        .await
        .map_err(|e| format!("{address}: {e}"))?
        .collect();
    let mut listeners = Vec::new();

    for addr in addresses {
        let socket = socket2::Socket::new(
            socket2::Domain::for_address(addr),
            socket2::Type::STREAM,
            Some(socket2::Protocol::TCP),
        )
        .map_err(|e| format!("{addr}: {e}"))?;
        let setup = || -> std::io::Result<()> {
            socket.set_reuse_address(true)?;
            if addr.is_ipv6() {
                // [::] next to 0.0.0.0, as nginx's ipv6only=on
                socket.set_only_v6(true)?;
            }
            socket.set_nonblocking(true)?;
            socket.bind(&addr.into())?;
            socket.listen(1024)
        };
        setup().map_err(|e| format!("{addr}: {e}"))?;
        let listener = TcpListener::from_std(socket.into()).map_err(|e| format!("{addr}: {e}"))?;
        listeners.push(listener);
    }

    Ok(listeners)
}

async fn serve_connection<I>(
    server: Arc<Server>,
    io: I,
    conn: Conn,
    slot: tokio::sync::OwnedSemaphorePermit,
) where
    I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let activity = conn::Activity::new();
    let io = conn::Watched::new(io, activity.clone(), slot);
    let watched = activity.clone();
    let service = hyper::service::service_fn(move |request| {
        let server = server.clone();
        let busy = watched.request();
        async move {
            let response = server.handle(request, conn).await;
            drop(busy);
            Ok::<_, Infallible>(response)
        }
    });
    let mut builder = hyper_util::server::conn::auto::Builder::new(TokioExecutor::new());
    builder
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(Duration::from_secs(60));
    builder.http2().timer(TokioTimer::new());

    let connection = builder.serve_connection_with_upgrades(TokioIo::new(io), service);

    // an upgrade resolves `connection`, so WebSockets are never idled out
    tokio::select! {
        result = connection => {
            if let Err(e) = result {
                crate::debug!("HTTP connection from {}: {e}", conn.remote);
            }
        }
        _ = activity.idle(conn::IDLE_TIMEOUT) => {
            crate::debug!("Closed the idle HTTP connection from {}", conn.remote);
        }
    }
}

async fn accept_loop(
    server: Arc<Server>,
    listener: TcpListener,
    port: u16,
    tls: Option<tokio_rustls::TlsAcceptor>,
    slots: Arc<tokio::sync::Semaphore>,
) {
    loop {
        let Ok(slot) = slots.clone().acquire_owned().await else {
            return;
        };
        let (stream, remote) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(e) => {
                // out of file descriptors and the like; don't spin
                crate::warning!("Accepting an HTTP connection failed: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let server = server.clone();
        let tls = tls.clone();

        tokio::spawn(async move {
            let conn = Conn {
                remote,
                port,
                tls: tls.is_some(),
            };

            match tls {
                None => serve_connection::<TcpStream>(server, stream, conn, slot).await,
                Some(acceptor) => {
                    let handshake =
                        tokio::time::timeout(Duration::from_secs(30), acceptor.accept(stream))
                            .await;
                    if let Ok(Ok(stream)) = handshake {
                        serve_connection(server, stream, conn, slot).await;
                    }
                }
            }
        });
    }
}

#[derive(Debug, Clone)]
pub struct Bound {
    pub internal: Vec<SocketAddr>,
    pub external: Vec<SocketAddr>,
}

/// Binds every listener and serves in the background. Binding errors are
/// returned, so a taken port stops the start.
pub async fn start(settings: Settings) -> Result<Bound, String> {
    let tls = match &settings.tls {
        Some(dir) => {
            let certificate = Arc::new(tls::Certificate::new(dir)?);
            let config = tls::server_config(certificate)?;
            Some(tokio_rustls::TlsAcceptor::from(Arc::new(config)))
        }
        None => None,
    };
    let mut listeners = Vec::new();

    for address in &settings.internal {
        for listener in bind(address).await? {
            listeners.push((listener, settings.internal_port, None));
        }
    }

    for address in &settings.external {
        for listener in bind(address).await? {
            listeners.push((listener, settings.external_port, tls.clone()));
        }
    }

    let mut bound = Bound {
        internal: Vec::new(),
        external: Vec::new(),
    };
    let server = Arc::new(Server::new(settings.clone()));
    let slots = Arc::new(tokio::sync::Semaphore::new(conn::MAX_CONNECTIONS));

    for (listener, port, tls) in listeners {
        let local = listener.local_addr().map_err(|e| e.to_string())?;
        if port == settings.internal_port {
            bound.internal.push(local);
        } else {
            bound.external.push(local);
        }
        tokio::spawn(accept_loop(
            server.clone(),
            listener,
            port,
            tls,
            slots.clone(),
        ));
    }

    crate::info!(
        "Serving HTTP on {} and {} ({})",
        settings.internal.join(", "),
        settings.external.join(", "),
        if tls.is_some() { "TLS" } else { "no TLS" }
    );
    Ok(bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nginx_time_format() {
        let t = SystemTime::UNIX_EPOCH + Duration::from_secs(1_796_983_200);
        let text = local_time(t);
        assert_eq!(text.len(), "11/Dec/2026:10:00:00 +0000".len(), "{text}");
        assert!(text.contains("/Dec/2026:"), "{text}");
    }

    #[test]
    fn only_plain_ingress_paths_are_kept() {
        assert_eq!(
            clean_ingress("/api/hassio_ingress/abc/"),
            "/api/hassio_ingress/abc"
        );
        assert_eq!(clean_ingress("/x\";alert(1)//"), "");
        assert_eq!(clean_ingress("relative"), "");
    }
}
