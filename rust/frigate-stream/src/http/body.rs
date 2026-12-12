//! Response bodies and small response helpers.

use std::io::Write;

use bytes::Bytes;
use http::header::{self, HeaderValue};
use http::{Response, StatusCode};
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Empty, Full};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Body = UnsyncBoxBody<Bytes, Error>;

pub fn full(data: impl Into<Bytes>) -> Body {
    Full::new(data.into())
        .map_err(|e| match e {})
        .boxed_unsync()
}

pub fn empty() -> Body {
    Empty::new().map_err(|e| match e {}).boxed_unsync()
}

/// A short HTML error page, as nginx sends one.
pub fn status(code: StatusCode) -> Response<Body> {
    let reason = code.canonical_reason().unwrap_or("");
    let page = format!(
        "<html>\r\n<head><title>{} {reason}</title></head>\r\n<body>\r\n\
         <center><h1>{} {reason}</h1></center>\r\n</body>\r\n</html>\r\n",
        code.as_u16(),
        code.as_u16()
    );
    let mut response = Response::new(full(page));
    *response.status_mut() = code;
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("text/html"));
    response
}

pub fn redirect(code: StatusCode, location: &str) -> Response<Body> {
    let mut response = status(code);

    if let Ok(value) = HeaderValue::from_str(location) {
        response.headers_mut().insert(header::LOCATION, value);
    }

    response
}

/// Content types worth compressing.
pub fn compressible(content_type: &str) -> bool {
    let base = content_type.split(';').next().unwrap_or("").trim();
    matches!(
        base,
        "text/html"
            | "text/plain"
            | "text/css"
            | "text/javascript"
            | "application/javascript"
            | "application/x-javascript"
            | "application/json"
            | "application/vnd.apple.mpegurl"
            | "image/svg+xml"
            | "image/x-icon"
            | "image/bmp"
    )
}

pub fn accepts_gzip(headers: &http::HeaderMap) -> bool {
    headers
        .get_all(header::ACCEPT_ENCODING)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .any(|e| {
            let mut parts = e.split(';');
            let name = parts.next().unwrap_or("").trim();
            let zero = parts.any(|p| p.trim().replace(' ', "") == "q=0");
            (name.eq_ignore_ascii_case("gzip") || name == "*") && !zero
        })
}

pub fn gzip(data: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(
        Vec::with_capacity(data.len() / 3),
        flate2::Compression::new(6),
    );
    // writing to a Vec can't fail
    let _ = encoder.write_all(data);
    encoder.finish().unwrap_or_default()
}

/// An in-memory response, gzipped when the client takes it and it pays.
pub fn bytes_response(
    request_headers: &http::HeaderMap,
    content_type: &str,
    data: Bytes,
) -> Response<Body> {
    let mut response = Response::new(empty());
    let headers = response.headers_mut();

    if let Ok(value) = HeaderValue::from_str(content_type) {
        headers.insert(header::CONTENT_TYPE, value);
    }

    if compressible(content_type) {
        headers.insert(header::VARY, HeaderValue::from_static("Accept-Encoding"));

        if data.len() > 256 && accepts_gzip(request_headers) {
            let packed = gzip(&data);
            headers.insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
            headers.insert(header::CONTENT_LENGTH, HeaderValue::from(packed.len()));
            *response.body_mut() = full(packed);
            return response;
        }
    }

    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(data.len()));
    *response.body_mut() = full(data);
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gzip_is_taken_unless_refused() {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            header::ACCEPT_ENCODING,
            HeaderValue::from_static("gzip, deflate, br"),
        );
        assert!(accepts_gzip(&headers));
        headers.insert(
            header::ACCEPT_ENCODING,
            HeaderValue::from_static("br, gzip;q=0"),
        );
        assert!(!accepts_gzip(&headers));
    }
}
