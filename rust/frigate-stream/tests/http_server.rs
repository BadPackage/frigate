use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get};
use bytes::Bytes;
use frigate_stream::http::{self, Settings};
use http_body_util::{BodyExt, Empty};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;

const INTERNAL_PORT: u16 = 5000;

#[derive(Default)]
struct Backend {
    counted: AtomicUsize,
    vod_root: PathBuf,
}

async fn auth(headers: HeaderMap) -> Response {
    let get = |n: &str| headers.get(n).and_then(|v| v.to_str().ok()).unwrap_or("");

    if get("x-server-port") == INTERNAL_PORT.to_string() {
        return ([("remote-user", "admin"), ("remote-role", "admin")], "").into_response();
    }

    if get("authorization") == "Bearer good" {
        assert!(!get("x-original-url").is_empty());
        assert_eq!(get("x-csrf-token"), "1");
        return (
            [
                ("remote-user", "alice"),
                ("remote-role", "viewer"),
                ("set-cookie", "frigate_token=refreshed"),
            ],
            "",
        )
            .into_response();
    }

    // a role limited to cameras other than the one in /recordings
    if get("authorization") == "Bearer restricted" {
        if get("x-original-url").starts_with("/recordings/") {
            return StatusCode::FORBIDDEN.into_response();
        }
        return ([("remote-user", "bob"), ("remote-role", "limited")], "").into_response();
    }

    StatusCode::UNAUTHORIZED.into_response()
}

async fn echo(request: Request) -> Response {
    let headers = request.headers();
    let get = |n: &str| {
        headers
            .get(n)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    };
    axum::Json(serde_json::json!({
        "path": request.uri().to_string(),
        "user": get("remote-user"),
        "role": get("remote-role"),
        "host": get("host"),
        "proto": get("x-forwarded-proto"),
    }))
    .into_response()
}

async fn raw_echo(mut request: Request) -> Response {
    let upgrade = hyper::upgrade::on(&mut request);
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut io = hyper_util::rt::TokioIo::new(upgrade.await.unwrap());
        let mut buf = [0u8; 64];
        let n = io.read(&mut buf).await.unwrap();
        io.write_all(&buf[..n]).await.unwrap();
    });
    Response::builder()
        .status(StatusCode::SWITCHING_PROTOCOLS)
        .header("upgrade", "websocket")
        .header("connection", "upgrade")
        .body(axum::body::Body::empty())
        .unwrap()
}

async fn count(State(backend): State<Arc<Backend>>) -> Response {
    let n = backend.counted.fetch_add(1, Ordering::SeqCst) + 1;
    axum::Json(serde_json::json!({ "n": n })).into_response()
}

async fn mapping(State(backend): State<Arc<Backend>>, request: Request) -> Response {
    let headers = request.headers();
    assert_eq!(headers.get("remote-user").unwrap(), "alice");
    let name = request.uri().path().rsplit('/').next().unwrap().to_string();
    let path = backend.vod_root.join("mappings").join(&name);
    let Ok(json) = std::fs::read_to_string(path) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let json = json.replace(
        "\"/fixtures/",
        &format!("\"{}/", backend.vod_root.display()),
    );
    ([("content-type", "application/json")], json).into_response()
}

async fn start_backend(backend: Arc<Backend>) -> SocketAddr {
    let app = Router::new()
        .route("/auth", get(auth))
        .route("/count", get(count))
        .route("/vod/case/{name}", get(mapping))
        .route("/login", any(echo))
        .route("/ws", get(raw_echo))
        .fallback(echo)
        .with_state(backend);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}

struct Fixture {
    external: SocketAddr,
    internal: SocketAddr,
    client: Client<HttpConnector, Empty<Bytes>>,
    _dir: TempDir,
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn vod_fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vod")
}

async fn fixture(base_path: &str) -> Fixture {
    let backend = Arc::new(Backend {
        vod_root: vod_fixtures(),
        ..Default::default()
    });
    let api = start_backend(backend).await;
    let dir = std::env::temp_dir().join(format!(
        "frigate-http-{}-{}",
        std::process::id(),
        rand_suffix()
    ));
    let web = dir.join("web");
    let media = dir.join("media");
    std::fs::create_dir_all(web.join("assets")).unwrap();
    std::fs::create_dir_all(media.join("clips/review")).unwrap();
    std::fs::create_dir_all(media.join("recordings/2026-12-11")).unwrap();
    std::fs::write(
        web.join("index.html"),
        "<html><body><script src=\"/BASE_PATH/assets/app.js\"></script></body></html>",
    )
    .unwrap();
    std::fs::write(web.join("assets/app.js"), "x=\"/BASE_PATH/assets/y.js\"").unwrap();
    std::fs::write(media.join("clips/cam-1.jpg"), vec![7u8; 1000]).unwrap();
    std::fs::write(media.join("clips/page.html"), "<script>alert(1)</script>").unwrap();
    std::fs::write(media.join("recordings/2026-12-11/a.mp4"), vec![1u8; 10]).unwrap();
    // links below the media folders lead outside them; a linked media folder
    // (one on another disk) is fine
    std::os::unix::fs::symlink(
        web.join("index.html"),
        media.join("recordings/2026-12-11/escape.mp4"),
    )
    .unwrap();
    std::os::unix::fs::symlink(&web, media.join("recordings/linked")).unwrap();
    std::fs::create_dir_all(dir.join("elsewhere")).unwrap();
    std::fs::write(dir.join("elsewhere/e.mp4"), vec![2u8; 4]).unwrap();
    std::os::unix::fs::symlink(dir.join("elsewhere"), media.join("exports")).unwrap();

    let settings: Settings = serde_json::from_value(serde_json::json!({
        "internal": ["127.0.0.1:0"],
        "internal_port": INTERNAL_PORT,
        "external": ["127.0.0.1:0"],
        "external_port": 8971,
        "base_path": base_path,
        "web_root": web,
        "media_root": media,
        "api": api.to_string(),
        "mqtt_ws": api.to_string(),
        "jsmpeg": api.to_string(),
        "stream": api.to_string(),
    }))
    .unwrap();
    let bound = http::start(settings).await.unwrap();
    Fixture {
        external: bound.external[0],
        internal: bound.internal[0],
        client: Client::builder(TokioExecutor::new()).build_http(),
        _dir: TempDir(dir),
    }
}

fn rand_suffix() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    static N: AtomicUsize = AtomicUsize::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .subsec_nanos() as u64;
    nanos ^ ((N.fetch_add(1, Ordering::SeqCst) as u64) << 32)
}

struct Answer {
    status: u16,
    headers: axum::http::HeaderMap,
    body: Vec<u8>,
}

impl Answer {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).unwrap()
    }

    fn header(&self, name: &str) -> &str {
        self.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }
}

impl Fixture {
    async fn get(&self, addr: SocketAddr, path: &str, headers: &[(&str, &str)]) -> Answer {
        let mut request = axum::http::Request::builder().uri(format!("http://{addr}{path}"));
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let response = self
            .client
            .request(request.body(Empty::new()).unwrap())
            .await
            .unwrap();
        let status = response.status().as_u16();
        let headers = response.headers().clone();
        let body = response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        Answer {
            status,
            headers,
            body,
        }
    }

    async fn ext(&self, path: &str, headers: &[(&str, &str)]) -> Answer {
        self.get(self.external, path, headers).await
    }
}

const GOOD: (&str, &str) = ("authorization", "Bearer good");

#[tokio::test]
async fn the_api_is_behind_the_auth_check() {
    let f = fixture("").await;

    let denied = f.ext("/api/config", &[]).await;
    assert_eq!(denied.status, 401);
    assert_eq!(denied.header("x-content-type-options"), "nosniff");

    let allowed = f.ext("/api/config?x=1", &[GOOD]).await;
    assert_eq!(allowed.status, 200);
    let echoed = allowed.json();
    assert_eq!(echoed["path"], "/config?x=1");
    assert_eq!(echoed["user"], "alice");
    assert_eq!(echoed["role"], "viewer");
    assert_eq!(echoed["proto"], "http");
    assert_eq!(allowed.header("set-cookie"), "frigate_token=refreshed");
    assert_eq!(allowed.header("cache-control"), "no-store");

    let forged = f
        .ext(
            "/api/config",
            &[GOOD, ("remote-user", "admin"), ("remote-role", "admin")],
        )
        .await;
    assert_eq!(forged.json()["user"], "alice");

    let internal = f.get(f.internal, "/api/config", &[]).await;
    assert_eq!(internal.json()["role"], "admin");

    assert_eq!(f.ext("/api/login", &[]).await.status, 200);

    assert_eq!(f.ext("/auth", &[GOOD]).await.status, 404);
    assert_eq!(f.ext("/../etc/passwd", &[GOOD]).await.status, 400);
}

#[tokio::test]
async fn json_answers_are_cached_briefly_per_user() {
    let f = fixture("").await;
    let first = f.ext("/api/count", &[GOOD]).await;
    assert_eq!(first.header("x-cache-status"), "MISS");
    let second = f.ext("/api/count", &[GOOD]).await;
    assert_eq!(second.header("x-cache-status"), "HIT");
    assert_eq!(first.json(), second.json());

    let bypassed = f.ext("/api/count", &[GOOD, ("x-cache-bypass", "1")]).await;
    assert_eq!(bypassed.header("x-cache-status"), "BYPASS");
    assert_eq!(bypassed.json()["n"], 2);

    let admin = f.get(f.internal, "/api/count", &[]).await;
    assert_eq!(admin.header("x-cache-status"), "MISS");
    assert_eq!(admin.json()["n"], 3);
}

#[tokio::test]
async fn media_files_ranges_and_listings() {
    let f = fixture("").await;
    assert_eq!(f.ext("/clips/cam-1.jpg", &[]).await.status, 401);

    let whole = f.ext("/clips/cam-1.jpg", &[GOOD]).await;
    assert_eq!(whole.status, 200);
    assert_eq!(whole.header("content-type"), "image/jpeg");
    assert_eq!(whole.body.len(), 1000);
    assert!(whole.header("cache-control").contains("private"));

    let part = f
        .ext("/clips/cam-1.jpg", &[GOOD, ("range", "bytes=100-199")])
        .await;
    assert_eq!(part.status, 206);
    assert_eq!(part.body.len(), 100);
    assert_eq!(part.header("content-range"), "bytes 100-199/1000");

    let cached = f
        .ext(
            "/clips/cam-1.jpg",
            &[GOOD, ("if-none-match", whole.header("etag"))],
        )
        .await;
    assert_eq!(cached.status, 304);

    let page = f.ext("/clips/page.html", &[GOOD]).await;
    assert_eq!(page.header("content-type"), "application/octet-stream");

    let listing = f.ext("/recordings/2026-12-11/", &[GOOD]).await;
    assert_eq!(listing.json()[0]["name"], "a.mp4");
    assert_eq!(listing.json()[0]["size"], 10);

    let redirect = f.ext("/clips/review", &[GOOD]).await;
    assert_eq!(redirect.status, 301);
    assert_eq!(redirect.header("location"), "/clips/review/");

    assert!(f.ext("/clips/", &[GOOD]).await.text().contains("cam-1.jpg"));
}

#[tokio::test]
async fn links_below_the_media_folders_are_not_followed() {
    let f = fixture("").await;

    for path in [
        "/recordings/2026-12-11/escape.mp4",
        "/recordings/linked/index.html",
        "/recordings/linked/",
    ] {
        assert_eq!(f.ext(path, &[GOOD]).await.status, 404, "{path}");
    }

    let listing = f.ext("/recordings/2026-12-11/", &[GOOD]).await.json();
    let names: Vec<&str> = listing
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["a.mp4"]);
    assert!(
        !f.ext("/recordings/", &[GOOD])
            .await
            .text()
            .contains("linked")
    );

    let exported = f.ext("/exports/e.mp4", &[GOOD]).await;
    assert_eq!(exported.status, 200);
    assert_eq!(exported.body, vec![2u8; 4]);
    assert_eq!(f.ext("/exports/", &[GOOD]).await.json()[0]["name"], "e.mp4");
}

#[tokio::test]
async fn the_web_ui_gets_its_base_path() {
    let f = fixture("/frigate").await;

    let root = f.ext("/", &[]).await;
    assert_eq!(root.status, 200);
    assert!(
        root.text().contains("src=\"/assets/app.js\""),
        "{}",
        root.text()
    );
    assert!(root.text().contains("window.baseUrl=\"/\""));
    assert_eq!(root.header("cache-control"), "no-store");

    assert!(
        f.ext("/review", &[])
            .await
            .text()
            .contains("window.baseUrl")
    );

    let asset = f.ext("/assets/app.js", &[]).await;
    assert_eq!(asset.text(), "x=\"/assets/y.js\"");
    assert!(asset.header("cache-control").contains("public"));

    let missing = f.ext("/assets/Explore-old.js", &[]).await;
    assert_eq!(missing.status, 404);
    assert_eq!(missing.header("cache-control"), "no-store");

    let ingress = f
        .ext("/", &[("x-ingress-path", "/api/hassio_ingress/abc")])
        .await;
    assert!(
        ingress
            .text()
            .contains("src=\"/api/hassio_ingress/abc/assets/app.js\"")
    );

    let based = f.ext("/frigate/", &[]).await;
    assert!(based.text().contains("src=\"/frigate/assets/app.js\""));
    assert_eq!(f.ext("/frigate", &[]).await.header("location"), "/frigate/");

    let api = f.get(f.internal, "/frigate/api/config", &[]).await;
    assert_eq!(api.status, 401);
}

#[tokio::test]
async fn the_base_path_is_stripped_before_the_auth_check() {
    let f = fixture("/frigate").await;
    let restricted = ("authorization", "Bearer restricted");

    for path in [
        "/frigate/recordings/2026-12-11/a.mp4",
        "/frigate/recordings/2026-12-11/",
        "/frigate//recordings/x/../2026-12-11/a.mp4?t=1",
    ] {
        assert_eq!(f.ext(path, &[restricted]).await.status, 403, "{path}");
    }

    let allowed = f.ext("/frigate/recordings/2026-12-11/a.mp4", &[GOOD]).await;
    assert_eq!(allowed.status, 200);
    assert_eq!(
        f.ext("/frigate/clips/cam-1.jpg", &[restricted])
            .await
            .status,
        200
    );
}

#[tokio::test]
async fn recordings_play_through_vod() {
    let f = fixture("").await;
    let auth = [GOOD];

    assert_eq!(
        f.ext("/vod/case/continuous/master.m3u8", &[]).await.status,
        401
    );

    let master = f
        .ext("/vod/case/continuous/master.m3u8?authSig=s", &auth)
        .await;
    assert_eq!(master.status, 200, "{}", master.text());
    assert_eq!(
        master.header("content-type"),
        "application/vnd.apple.mpegurl"
    );
    assert_eq!(master.header("cache-control"), "no-store");
    assert!(master.text().contains("index.m3u8?authSig=s"));

    let index = f.ext("/vod/case/continuous/index.m3u8", &auth).await;
    let segments: Vec<String> = index
        .text()
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(str::to_string)
        .collect();
    assert!(!segments.is_empty());

    let init = f.ext("/vod/case/continuous/init.mp4", &auth).await;
    assert_eq!(init.status, 200);
    assert_eq!(&init.body[4..8], b"ftyp");

    let segment = f
        .ext(&format!("/vod/case/continuous/{}", segments[0]), &auth)
        .await;
    assert_eq!(segment.status, 200);
    assert_eq!(segment.header("content-type"), "video/mp4");
    assert_eq!(&segment.body[4..8], b"moof");

    assert_eq!(
        f.ext("/vod/case/continuous/seg-999.m4s", &auth)
            .await
            .status,
        404
    );
    assert_eq!(
        f.ext("/vod/case/missing/master.m3u8", &auth).await.status,
        404
    );
}

#[tokio::test]
async fn websockets_are_tunneled() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let f = fixture("").await;
    let request = axum::http::Request::builder()
        .uri(format!("http://{}/ws", f.external))
        .header("authorization", "Bearer good")
        .header("upgrade", "websocket")
        .header("connection", "upgrade")
        .body(Empty::<Bytes>::new())
        .unwrap();
    let response = f.client.request(request).await.unwrap();
    assert_eq!(response.status(), 101);
    let mut io = hyper_util::rt::TokioIo::new(hyper::upgrade::on(response).await.unwrap());
    io.write_all(b"ping").await.unwrap();
    let mut buf = [0u8; 4];
    io.read_exact(&mut buf).await.unwrap();
    assert_eq!(&buf, b"ping");
}

fn certificate(dir: &Path, name: &str) -> Option<()> {
    std::fs::create_dir_all(dir).ok()?;
    let status = std::process::Command::new("openssl")
        .args([
            "req",
            "-new",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
        ])
        .args(["-days", "1", "-nodes", "-x509", "-subj"])
        .arg(format!("/CN={name}"))
        .arg("-keyout")
        .arg(dir.join("privkey.pem"))
        .arg("-out")
        .arg(dir.join("fullchain.pem"))
        .stderr(std::process::Stdio::null())
        .status()
        .ok()?;
    status.success().then_some(())
}

#[tokio::test]
async fn tls_is_served_with_the_current_certificate() {
    let dir = std::env::temp_dir().join(format!(
        "frigate-tls-{}-{}",
        std::process::id(),
        rand_suffix()
    ));
    let _cleanup = TempDir(dir.clone());
    if certificate(&dir, "first").is_none() {
        eprintln!("openssl is missing, skipping");
        return;
    }

    let settings: Settings = serde_json::from_value(serde_json::json!({
        "internal": ["127.0.0.1:0"],
        "internal_port": INTERNAL_PORT,
        "external": ["127.0.0.1:0"],
        "external_port": 8971,
        "tls": dir,
        "web_root": dir,
    }))
    .unwrap();
    let bound = http::start(settings).await.unwrap();
    let addr = bound.external[0];

    let subject = |addr: SocketAddr| {
        let output = std::process::Command::new("sh")
            .arg("-c")
            .arg(format!(
                "openssl s_client -connect {addr} -alpn h2 </dev/null 2>/dev/null | openssl x509 -noout -subject"
            ))
            .output()
            .unwrap();
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let first = tokio::task::spawn_blocking(move || subject(addr))
        .await
        .unwrap();
    assert!(first.contains("first"), "{first}");
}

#[tokio::test]
async fn shadow_mode_mirrors_get_and_returns_python() {
    let py_hits = Arc::new(AtomicUsize::new(0));
    let core_hits = Arc::new(AtomicUsize::new(0));

    let py_hits_c = py_hits.clone();
    let py_app = Router::new().route("/auth", get(auth)).route(
        "/version",
        get(move || {
            let h = py_hits_c.clone();
            async move {
                h.fetch_add(1, Ordering::SeqCst);
                axum::Json(serde_json::json!({ "from": "python", "version": "0.19.0" }))
            }
        }),
    );
    let py_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let py_addr = py_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(py_listener, py_app).await.unwrap() });

    let core_hits_c = core_hits.clone();
    let core_app = Router::new().route(
        "/version",
        get(move || {
            let h = core_hits_c.clone();
            async move {
                h.fetch_add(1, Ordering::SeqCst);
                axum::Json(serde_json::json!({ "from": "core", "version": "0.19.0" }))
            }
        }),
    );
    let core_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let core_addr = core_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(core_listener, core_app).await.unwrap() });

    let dir = std::env::temp_dir().join(format!(
        "frigate-shadow-{}-{}",
        std::process::id(),
        rand_suffix()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = TempDir(dir.clone());

    let settings: Settings = serde_json::from_value(serde_json::json!({
        "internal": ["127.0.0.1:0"],
        "internal_port": INTERNAL_PORT,
        "external": ["127.0.0.1:0"],
        "external_port": 8971,
        "web_root": dir,
        "api": py_addr.to_string(),
        "core_api": core_addr.to_string(),
        "shadow_routes": ["/version"],
    }))
    .unwrap();
    let bound = http::start(settings).await.unwrap();
    let client: Client<HttpConnector, Empty<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    let req = hyper::Request::builder()
        .uri(format!("http://{}/api/version", bound.internal[0]))
        .body(Empty::new())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), 200);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(val["from"], "python");
    assert_eq!(py_hits.load(Ordering::SeqCst), 1);

    for _ in 0..50 {
        if core_hits.load(Ordering::SeqCst) > 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(core_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cutover_routes_api_and_auth_to_core() {
    let py_hits = Arc::new(AtomicUsize::new(0));
    let core_auth_hits = Arc::new(AtomicUsize::new(0));
    let core_api_hits = Arc::new(AtomicUsize::new(0));

    let py_hits_c = py_hits.clone();
    let py_app = Router::new().fallback(move || {
        let h = py_hits_c.clone();
        async move {
            h.fetch_add(1, Ordering::SeqCst);
            "python"
        }
    });
    let py_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let py_addr = py_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(py_listener, py_app).await.unwrap() });

    let ca = core_auth_hits.clone();
    let ci = core_api_hits.clone();
    let core_app = Router::new()
        .route(
            "/auth",
            get(move || {
                let h = ca.clone();
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    (
                        StatusCode::ACCEPTED,
                        [("remote-user", "core_admin"), ("remote-role", "admin")],
                        "",
                    )
                }
            }),
        )
        .route(
            "/version",
            get(move |headers: HeaderMap| {
                let h = ci.clone();
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    let u = headers
                        .get("remote-user")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    axum::Json(serde_json::json!({ "from": "core", "user": u }))
                }
            }),
        );
    let core_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let core_addr = core_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(core_listener, core_app).await.unwrap() });

    let dir = std::env::temp_dir().join(format!(
        "frigate-cutover-{}-{}",
        std::process::id(),
        rand_suffix()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = TempDir(dir.clone());

    let settings: Settings = serde_json::from_value(serde_json::json!({
        "internal": ["127.0.0.1:0"],
        "internal_port": INTERNAL_PORT,
        "external": ["127.0.0.1:0"],
        "external_port": 8971,
        "web_root": dir,
        "api": py_addr.to_string(),
        "core_api": core_addr.to_string(),
        "cutover_routes": ["/auth", "/version"],
    }))
    .unwrap();
    let bound = http::start(settings).await.unwrap();
    let client: Client<HttpConnector, Empty<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    let req = hyper::Request::builder()
        .uri(format!("http://{}/api/version", bound.external[0]))
        .body(Empty::new())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), 200);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(val["from"], "core");
    assert_eq!(val["user"], "core_admin");
    assert_eq!(core_auth_hits.load(Ordering::SeqCst), 1);
    assert_eq!(core_api_hits.load(Ordering::SeqCst), 1);
    assert_eq!(py_hits.load(Ordering::SeqCst), 0);
}
