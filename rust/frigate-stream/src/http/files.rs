use std::collections::HashMap;
use std::io::SeekFrom;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use bytes::Bytes;
use futures::TryStreamExt;
use http::header::{self, HeaderMap, HeaderValue};
use http::{Method, Response, StatusCode};
use http_body_util::{BodyExt, StreamBody};
use hyper::body::Frame;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio_util::io::ReaderStream;

use crate::http::body::{self, Body, Error};
use crate::http::path::encode;

pub fn content_type(name: &str) -> &'static str {
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    match ext.as_deref() {
        Some("html" | "htm") => "text/html",
        Some("css") => "text/css",
        Some("js" | "mjs") => "application/javascript",
        Some("json" | "map") => "application/json",
        Some("webmanifest") => "application/manifest+json",
        Some("txt") => "text/plain",
        Some("xml") => "text/xml",
        Some("svg" | "svgz") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("avif") => "image/avif",
        Some("ico") => "image/x-icon",
        Some("bmp") => "image/bmp",
        Some("woff") => "font/woff",
        Some("woff2") => "font/woff2",
        Some("ttf") => "font/ttf",
        Some("otf") => "font/otf",
        Some("wasm") => "application/wasm",
        Some("mp4" | "m4s") => "video/mp4",
        Some("webm") => "video/webm",
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("m3u8") => "application/vnd.apple.mpegurl",
        Some("ts") => "video/mp2t",
        Some("pdf") => "application/pdf",
        Some("zip") => "application/zip",
        _ => "application/octet-stream",
    }
}

fn http_date(time: SystemTime) -> HeaderValue {
    HeaderValue::from_str(&httpdate::fmt_http_date(time)).unwrap_or(HeaderValue::from_static(""))
}

fn etag(modified: SystemTime, len: u64) -> String {
    let secs = modified
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("\"{secs:x}-{len:x}\"")
}

fn not_modified(request: &HeaderMap, tag: &str, modified: SystemTime) -> bool {
    if let Some(value) = request
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
    {
        return value.split(',').any(|t| {
            let t = t.trim();
            t == "*" || t.trim_start_matches("W/") == tag
        });
    }

    request
        .get(header::IF_MODIFIED_SINCE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| httpdate::parse_http_date(v).ok())
        .is_some_and(|since| {
            let secs = |t: SystemTime| {
                t.duration_since(SystemTime::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0)
            };
            secs(modified) <= secs(since)
        })
}

/// The single byte range asked for, as (start, length). Err for a range
/// that can't be satisfied; Ok(None) for no (usable) range.
fn byte_range(request: &HeaderMap, len: u64) -> Result<Option<(u64, u64)>, ()> {
    let Some(value) = request.get(header::RANGE).and_then(|v| v.to_str().ok()) else {
        return Ok(None);
    };
    let Some(spec) = value.trim().strip_prefix("bytes=") else {
        return Ok(None);
    };

    // several ranges at once: send the whole file, as nginx does
    if spec.contains(',') {
        return Ok(None);
    }

    let Some((first, last)) = spec.trim().split_once('-') else {
        return Ok(None);
    };

    let (start, end) = match (first.trim(), last.trim()) {
        ("", "") => return Ok(None),
        ("", suffix) => {
            let n: u64 = suffix.parse().map_err(|_| ())?;
            if n == 0 {
                return Err(());
            }
            (len.saturating_sub(n), len.saturating_sub(1))
        }
        (first, "") => (first.parse().map_err(|_| ())?, len.saturating_sub(1)),
        (first, last) => {
            let last: u64 = last.parse().map_err(|_| ())?;
            (
                first.parse().map_err(|_| ())?,
                last.min(len.saturating_sub(1)),
            )
        }
    };

    if start >= len || start > end {
        return Err(());
    }

    Ok(Some((start, end - start + 1)))
}

pub struct FileOptions<'a> {
    pub content_type: &'a str,
    pub cache_control: &'a str,
    pub expires: Option<u64>,
}

pub async fn send_file(
    method: &Method,
    request: &HeaderMap,
    path: &Path,
    options: &FileOptions<'_>,
) -> Response<Body> {
    let Ok(file) = tokio::fs::File::open(path).await else {
        return body::status(StatusCode::NOT_FOUND);
    };
    send_opened(method, request, file, options).await
}

async fn send_opened(
    method: &Method,
    request: &HeaderMap,
    mut file: tokio::fs::File,
    options: &FileOptions<'_>,
) -> Response<Body> {
    let Ok(meta) = file.metadata().await else {
        return body::status(StatusCode::NOT_FOUND);
    };

    if !meta.is_file() {
        return body::status(StatusCode::NOT_FOUND);
    }

    let len = meta.len();
    let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    let tag = etag(modified, len);
    let mut response = Response::new(body::empty());
    let headers = response.headers_mut();

    if let Ok(value) = HeaderValue::from_str(options.content_type) {
        headers.insert(header::CONTENT_TYPE, value);
    }

    headers.insert(header::LAST_MODIFIED, http_date(modified));

    if let Ok(value) = HeaderValue::from_str(&tag) {
        headers.insert(header::ETAG, value);
    }

    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    cache_headers(headers, options);

    if not_modified(request, &tag, modified) {
        *response.status_mut() = StatusCode::NOT_MODIFIED;
        return response;
    }

    let range = match byte_range(request, len) {
        Ok(range) => range,
        Err(()) => {
            let mut response = body::status(StatusCode::RANGE_NOT_SATISFIABLE);
            if let Ok(value) = HeaderValue::from_str(&format!("bytes */{len}")) {
                response.headers_mut().insert(header::CONTENT_RANGE, value);
            }
            return response;
        }
    };

    let (start, count) = range.unwrap_or((0, len));

    if let Some((start, count)) = range {
        *response.status_mut() = StatusCode::PARTIAL_CONTENT;
        let value = format!("bytes {start}-{}/{len}", start + count - 1);
        if let Ok(value) = HeaderValue::from_str(&value) {
            response.headers_mut().insert(header::CONTENT_RANGE, value);
        }
    }

    response
        .headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from(count));

    if method == Method::HEAD {
        return response;
    }

    if start > 0 && file.seek(SeekFrom::Start(start)).await.is_err() {
        return body::status(StatusCode::INTERNAL_SERVER_ERROR);
    }

    let stream = ReaderStream::with_capacity(file.take(count), 256 << 10)
        .map_ok(Frame::data)
        .map_err(Error::from);
    *response.body_mut() = StreamBody::new(stream).boxed_unsync();
    response
}

fn cache_headers(headers: &mut HeaderMap, options: &FileOptions<'_>) {
    if let Some(secs) = options.expires {
        let at = SystemTime::now() + std::time::Duration::from_secs(secs);
        headers.insert(header::EXPIRES, http_date(at));
        let value = format!("max-age={secs}, {}", options.cache_control);
        if let Ok(value) = HeaderValue::from_str(&value) {
            headers.insert(header::CACHE_CONTROL, value);
        }
    } else if let Ok(value) = HeaderValue::from_str(options.cache_control) {
        headers.insert(header::CACHE_CONTROL, value);
    }
}

pub enum Listing {
    Html,
    Json,
}

struct Entry {
    name: String,
    dir: bool,
    size: u64,
    modified: SystemTime,
}

async fn entries(root: &Path, url_path: &str) -> Option<Vec<Entry>> {
    let root = root.to_path_buf();
    let url_path = url_path.to_string();
    tokio::task::spawn_blocking(move || {
        let dir = open_media(&root, &url_path, true).ok()?;
        let dir_path = PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd()));
        let mut out = Vec::new();

        for entry in std::fs::read_dir(&dir_path).ok()?.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();

            if name.starts_with('.') {
                continue;
            }

            let Ok(meta) = std::fs::symlink_metadata(entry.path()) else {
                continue;
            };

            if meta.file_type().is_symlink() {
                continue;
            }
            out.push(Entry {
                name,
                dir: meta.is_dir(),
                size: meta.len(),
                modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
            });
        }

        out.sort_by(|a, b| b.dir.cmp(&a.dir).then_with(|| a.name.cmp(&b.name)));
        Some(out)
    })
    .await
    .ok()
    .flatten()
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

pub async fn listing(
    request: &HeaderMap,
    root: &Path,
    url_path: &str,
    format: Listing,
    cache_control: &str,
) -> Response<Body> {
    let Some(entries) = entries(root, url_path).await else {
        return body::status(StatusCode::NOT_FOUND);
    };

    let (content_type, text) = match format {
        Listing::Json => {
            let items: Vec<serde_json::Value> = entries
                .iter()
                .map(|e| {
                    let mut item = serde_json::json!({
                        "name": e.name,
                        "type": if e.dir { "directory" } else { "file" },
                        "mtime": httpdate::fmt_http_date(e.modified),
                    });
                    if !e.dir {
                        item["size"] = e.size.into();
                    }
                    item
                })
                .collect();
            (
                "application/json",
                serde_json::to_string(&items).unwrap_or_default(),
            )
        }
        Listing::Html => {
            let title = escape_html(url_path);
            let mut page = format!(
                "<html>\r\n<head><title>Index of {title}</title></head>\r\n<body>\r\n\
                 <h1>Index of {title}</h1><hr><pre><a href=\"../\">../</a>\r\n"
            );

            for e in &entries {
                let slash = if e.dir { "/" } else { "" };
                let size = if e.dir {
                    "-".to_string()
                } else {
                    e.size.to_string()
                };
                page.push_str(&format!(
                    "<a href=\"{}{slash}\">{}{slash}</a> {} {size}\r\n",
                    escape_html(&encode(&e.name)),
                    escape_html(&e.name),
                    httpdate::fmt_http_date(e.modified),
                ));
            }

            page.push_str("</pre><hr></body>\r\n</html>\r\n");
            ("text/html", page)
        }
    };

    let mut response = body::bytes_response(request, content_type, Bytes::from(text));

    if let Ok(value) = HeaderValue::from_str(cache_control) {
        response.headers_mut().insert(header::CACHE_CONTROL, value);
    }

    response
}

pub struct Media<'a> {
    pub listing: Listing,
    pub types: fn(&str) -> &'static str,
    pub cache_control: &'a str,
    pub expires: Option<u64>,
}

pub async fn media(
    method: &Method,
    request: &HeaderMap,
    root: &Path,
    url_path: &str,
    how: Media<'_>,
) -> Response<Body> {
    if url_path.ends_with('/') {
        return listing(request, root, url_path, how.listing, how.cache_control).await;
    }

    let opened = {
        let root = root.to_path_buf();
        let url_path = url_path.to_string();
        tokio::task::spawn_blocking(move || {
            let file = open_media(&root, &url_path, false)?;
            let dir = file.metadata()?.is_dir();
            Ok::<_, std::io::Error>((file, dir))
        })
        .await
    };

    match opened {
        Ok(Ok((_, true))) => body::redirect(
            StatusCode::MOVED_PERMANENTLY,
            &format!("{}/", encode(url_path)),
        ),
        Ok(Ok((file, false))) => {
            let options = FileOptions {
                content_type: (how.types)(url_path),
                cache_control: how.cache_control,
                expires: how.expires,
            };
            send_opened(method, request, tokio::fs::File::from_std(file), &options).await
        }
        _ => body::status(StatusCode::NOT_FOUND),
    }
}

/// Opens a normalized media path. The top folder may be a symlink (another
/// disk); nothing below it may be.
fn open_media(root: &Path, url_path: &str, directory: bool) -> std::io::Result<std::fs::File> {
    use std::ffi::CString;
    use std::os::fd::FromRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    let relative = url_path.trim_matches('/');
    let mut parts = relative.split('/');
    let top = parts
        .next()
        .filter(|t| !t.is_empty())
        .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))?;
    let mut current = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY)
        .open(root.join(top))?;
    let parts: Vec<&str> = parts.collect();

    for (i, part) in parts.iter().enumerate() {
        let last = i + 1 == parts.len();
        let name = CString::new(*part).map_err(|_| std::io::ErrorKind::InvalidInput)?;
        let mut flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;

        if !last || directory {
            flags |= libc::O_DIRECTORY;
        }

        // SAFETY: valid directory fd and NUL terminated name
        let fd = unsafe { libc::openat(current.as_raw_fd(), name.as_ptr(), flags) };

        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }

        // SAFETY: fd was just opened and nothing else owns it
        current = unsafe { std::fs::File::from_raw_fd(fd) };
    }

    if directory && !current.metadata()?.is_dir() {
        return Err(std::io::ErrorKind::NotADirectory.into());
    }

    Ok(current)
}

/// Snapshots, thumbnails and clips: nothing a browser would run.
pub fn clip_types(name: &str) -> &'static str {
    match content_type(name) {
        t @ ("video/mp4" | "image/jpeg" | "image/png" | "image/webp") => t,
        _ => "application/octet-stream",
    }
}

pub fn recording_types(name: &str) -> &'static str {
    match content_type(name) {
        "video/mp4" => "video/mp4",
        _ => "application/octet-stream",
    }
}

/// The web UI's build, whose files name their base path `/BASE_PATH/`: it
/// is filled in per request with the ingress path (Home Assistant) or the
/// configured base path.
pub struct WebUi {
    root: PathBuf,
    filled: Mutex<HashMap<(PathBuf, String), (SystemTime, Bytes)>>,
}

fn fillable(content_type: &str) -> bool {
    matches!(
        content_type,
        "text/html" | "text/css" | "application/javascript" | "application/manifest+json"
    )
}

pub fn fill_base_path(text: &str, content_type: &str, ingress: &str) -> String {
    if content_type == "application/manifest+json" {
        return text
            .replace(
                "\"start_url\": \"/BASE_PATH/\"",
                &format!("\"start_url\": \"{ingress}/\""),
            )
            .replace("\"src\": \"/BASE_PATH/", &format!("\"src\": \"{ingress}/"));
    }

    // the router's base URL comes from the page, so it follows the ingress
    let mut out = text.replace("return`/BASE_PATH/`", "return window.baseUrl");

    for prefix in ["href=\"", "url(", "\"", "`"] {
        out = out.replace(
            &format!("{prefix}/BASE_PATH/"),
            &format!("{prefix}{ingress}/"),
        );
    }

    if content_type == "text/html" {
        let script = format!("<body><script>window.baseUrl=\"{ingress}/\";</script>");
        out = out.replacen("<body>", &script, 1);
    }

    out
}

const FILLED_CACHE_BYTES: usize = 128 << 20;

impl WebUi {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            filled: Mutex::new(HashMap::new()),
        }
    }

    async fn find(&self, url_path: &str, hashed: bool) -> Option<PathBuf> {
        let relative = url_path.trim_start_matches('/');
        let base = self.root.join(relative);
        // Never cache the SPA shell under a missing build asset's URL.
        if hashed {
            return tokio::fs::metadata(&base)
                .await
                .ok()?
                .is_file()
                .then_some(base);
        }
        let mut candidates = Vec::new();

        if !url_path.ends_with('/') {
            candidates.push(base.clone());
            candidates.push(self.root.join(format!("{relative}.html")));
        }

        candidates.push(base.join("index.html"));
        candidates.push(self.root.join("index.html"));

        for candidate in candidates {
            if tokio::fs::metadata(&candidate)
                .await
                .is_ok_and(|m| m.is_file())
            {
                return Some(candidate);
            }
        }

        None
    }

    async fn filled(&self, path: &Path, content_type: &str, ingress: &str) -> Option<Bytes> {
        let modified = tokio::fs::metadata(path).await.ok()?.modified().ok()?;
        let key = (path.to_path_buf(), ingress.to_string());

        if let Some((at, text)) = self.filled.lock().unwrap().get(&key)
            && *at == modified
        {
            return Some(text.clone());
        }

        let raw = tokio::fs::read(path).await.ok()?;
        let text = Bytes::from(fill_base_path(
            &String::from_utf8_lossy(&raw),
            content_type,
            ingress,
        ));
        let mut filled = self.filled.lock().unwrap();
        let used: usize = filled.values().map(|(_, t)| t.len()).sum();

        if used + text.len() > FILLED_CACHE_BYTES {
            filled.clear();
        }

        filled.insert(key, (modified, text.clone()));
        Some(text)
    }

    pub async fn serve(
        &self,
        method: &Method,
        request: &HeaderMap,
        url_path: &str,
        ingress: &str,
    ) -> Response<Body> {
        let hashed = url_path.starts_with("/assets/") || is_hashed_manifest(url_path);
        let Some(path) = self.find(url_path, hashed).await else {
            let mut response = body::status(StatusCode::NOT_FOUND);
            response
                .headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            return response;
        };

        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let content_type = content_type(&name);
        let (cache_control, expires) = if hashed {
            ("public", Some(365 * 24 * 3600))
        } else if url_path.starts_with("/locales/") {
            ("public", None)
        } else {
            ("no-store", None)
        };
        let options = FileOptions {
            content_type,
            cache_control,
            expires,
        };

        if !fillable(content_type) {
            return send_file(method, request, &path, &options).await;
        }

        let Some(text) = self.filled(&path, content_type, ingress).await else {
            return body::status(StatusCode::NOT_FOUND);
        };
        let mut response = body::bytes_response(request, content_type, text);
        cache_headers(response.headers_mut(), &options);

        if method == Method::HEAD {
            *response.body_mut() = body::empty();
        }

        response
    }
}

fn is_hashed_manifest(url_path: &str) -> bool {
    url_path
        .strip_suffix(".webmanifest")
        .and_then(|stem| stem.rsplit_once('-'))
        .is_some_and(|(_, hash)| {
            !hash.is_empty() && hash.bytes().all(|b| b.is_ascii_alphanumeric())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges() {
        let mut headers = HeaderMap::new();
        assert_eq!(byte_range(&headers, 100), Ok(None));
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=0-"));
        assert_eq!(byte_range(&headers, 100), Ok(Some((0, 100))));
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=10-19"));
        assert_eq!(byte_range(&headers, 100), Ok(Some((10, 10))));
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=-10"));
        assert_eq!(byte_range(&headers, 100), Ok(Some((90, 10))));
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=90-500"));
        assert_eq!(byte_range(&headers, 100), Ok(Some((90, 10))));
        headers.insert(header::RANGE, HeaderValue::from_static("bytes=100-"));
        assert_eq!(byte_range(&headers, 100), Err(()));
    }

    #[test]
    fn base_path_is_filled_in() {
        let html = "<html><body><a href=\"/BASE_PATH/x\"></a></body>";
        assert_eq!(
            fill_base_path(html, "text/html", "/frigate"),
            "<html><body><script>window.baseUrl=\"/frigate/\";</script><a href=\"/frigate/x\"></a></body>"
        );
        let js = "a=\"/BASE_PATH/assets/x.js\";function u(){return`/BASE_PATH/`}";
        assert_eq!(
            fill_base_path(js, "application/javascript", ""),
            "a=\"/assets/x.js\";function u(){return window.baseUrl}"
        );
        let manifest =
            "{\"start_url\": \"/BASE_PATH/\", \"icons\": [{\"src\": \"/BASE_PATH/a.png\"}]}";
        assert_eq!(
            fill_base_path(manifest, "application/manifest+json", "/x"),
            "{\"start_url\": \"/x/\", \"icons\": [{\"src\": \"/x/a.png\"}]}"
        );
        assert!(is_hashed_manifest("/site-ab12.webmanifest"));
        assert!(!is_hashed_manifest("/site.webmanifest"));
    }
}
