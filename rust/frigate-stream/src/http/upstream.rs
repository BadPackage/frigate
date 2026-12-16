use std::time::Duration;

use http::header::{self, HeaderMap, HeaderName, HeaderValue};
use http::{Method, Request, Response, StatusCode, Uri, Version};
use http_body_util::{BodyExt, Limited};
use hyper::body::Incoming;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo};

use crate::http::Ctx;
use crate::http::auth::{IDENTITY_HEADERS, Identity};
use crate::http::body::{self, Body, Error};

pub const MAX_BODY: usize = 20 << 20;
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(360);

const HOP_BY_HOP: [&str; 8] = [
    "connection",
    "keep-alive",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
];

const SERVER_SET: [&str; 8] = [
    "x-forwarded-proto",
    "x-forwarded-host",
    "x-forwarded-uri",
    "x-forwarded-ssl",
    "x-forwarded-for",
    "x-real-ip",
    "x-original-url",
    "x-ingress-path",
];

#[derive(Clone)]
pub struct Upstream {
    client: Client<HttpConnector, Body>,
    pub api: String,
    pub mqtt_ws: String,
}

impl Upstream {
    pub fn new(api: &str, mqtt_ws: &str) -> Self {
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(Duration::from_secs(10)));
        connector.set_nodelay(true);
        let client = Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(55))
            .build(connector);
        Self {
            client,
            api: api.to_string(),
            mqtt_ws: mqtt_ws.to_string(),
        }
    }

    async fn send(&self, request: Request<Body>) -> Result<Response<Incoming>, Error> {
        match tokio::time::timeout(RESPONSE_TIMEOUT, self.client.request(request)).await {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(e)) => Err(e.into()),
            Err(_) => Err("the backend didn't answer in time".into()),
        }
    }

    pub async fn api_request(
        &self,
        method: Method,
        path_and_query: &str,
        headers: HeaderMap,
    ) -> Result<Response<Incoming>, Error> {
        self.api_request_to(&self.api, method, path_and_query, headers)
            .await
    }

    pub async fn api_request_to(
        &self,
        authority: &str,
        method: Method,
        path_and_query: &str,
        headers: HeaderMap,
    ) -> Result<Response<Incoming>, Error> {
        let uri: Uri = format!("http://{authority}{path_and_query}").parse()?;
        let mut request = Request::builder()
            .method(method)
            .uri(uri)
            .body(body::empty())?;
        *request.headers_mut() = headers;
        self.send(request).await
    }

    /// Forward a bodyless (GET/HEAD) request with full header/identity
    /// sanitization, used by shadow mode to mirror requests to `frigate-core`.
    pub async fn fetch_empty(
        &self,
        authority: &str,
        path_and_query: &str,
        method: Method,
        incoming_headers: &HeaderMap,
        ctx: &Ctx,
        identity: Option<&Identity>,
    ) -> Result<Response<Incoming>, Error> {
        let uri: Uri = format!("http://{authority}{path_and_query}").parse()?;
        let mut headers = forward_headers(incoming_headers, ctx);
        for name in IDENTITY_HEADERS {
            headers.remove(name);
        }
        if let Some(identity) = identity {
            for (name, value) in &identity.headers {
                headers.insert(name.clone(), value.clone());
            }
        }
        let mut outgoing = Request::new(body::empty());
        *outgoing.method_mut() = method;
        *outgoing.uri_mut() = uri;
        *outgoing.headers_mut() = headers;
        self.send(outgoing).await
    }

    fn outgoing(
        authority: &str,
        path_and_query: &str,
        request: Request<Incoming>,
        ctx: &Ctx,
        identity: Option<&Identity>,
        upgrade: Option<&HeaderValue>,
    ) -> Result<Request<Body>, Response<Body>> {
        let too_big = request
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|n| n > MAX_BODY);

        if too_big {
            return Err(body::status(StatusCode::PAYLOAD_TOO_LARGE));
        }

        let uri: Uri = format!("http://{authority}{path_and_query}")
            .parse()
            .map_err(|_| body::status(StatusCode::BAD_REQUEST))?;
        let (parts, incoming) = request.into_parts();
        let mut headers = forward_headers(&parts.headers, ctx);

        for name in IDENTITY_HEADERS {
            headers.remove(name);
        }

        if let Some(identity) = identity {
            for (name, value) in &identity.headers {
                headers.insert(name.clone(), value.clone());
            }
        }

        if let Some(value) = upgrade {
            headers.insert(header::UPGRADE, value.clone());
            headers.insert(header::CONNECTION, HeaderValue::from_static("Upgrade"));
        }

        let limited = Limited::new(incoming, MAX_BODY)
            .map_err(|e| -> Error { e })
            .boxed_unsync();
        let mut outgoing = Request::new(limited);
        *outgoing.method_mut() = parts.method;
        *outgoing.uri_mut() = uri;
        *outgoing.headers_mut() = headers;
        Ok(outgoing)
    }

    pub async fn fetch(
        &self,
        authority: &str,
        path_and_query: &str,
        request: Request<Incoming>,
        ctx: &Ctx,
        identity: Option<&Identity>,
    ) -> Result<Response<Incoming>, Response<Body>> {
        let outgoing = Self::outgoing(authority, path_and_query, request, ctx, identity, None)?;

        match self.send(outgoing).await {
            Ok(mut response) => {
                strip_hop_by_hop(response.headers_mut());
                rewrite_location(response.headers_mut(), ctx);
                Ok(response)
            }
            Err(e) => {
                crate::warning!("{authority}{path_and_query} failed: {e}");
                Err(body::status(StatusCode::BAD_GATEWAY))
            }
        }
    }

    /// Like fetch, and a WebSocket upgrade is tunneled through.
    pub async fn proxy(
        &self,
        authority: &str,
        path_and_query: &str,
        mut request: Request<Incoming>,
        ctx: &Ctx,
        identity: Option<&Identity>,
    ) -> Response<Body> {
        let upgrade = request
            .headers()
            .get(header::UPGRADE)
            .cloned()
            .filter(|_| request.version() == Version::HTTP_11);
        let client_upgrade = upgrade.as_ref().map(|_| hyper::upgrade::on(&mut request));
        let outgoing = match Self::outgoing(
            authority,
            path_and_query,
            request,
            ctx,
            identity,
            upgrade.as_ref(),
        ) {
            Ok(r) => r,
            Err(response) => return response,
        };

        let mut response = match self.send(outgoing).await {
            Ok(r) => r,
            Err(e) => {
                crate::warning!("{authority}{path_and_query} failed: {e}");
                return body::status(StatusCode::BAD_GATEWAY);
            }
        };

        if response.status() == StatusCode::SWITCHING_PROTOCOLS
            && let Some(client_upgrade) = client_upgrade
        {
            let backend_upgrade = hyper::upgrade::on(&mut response);
            tokio::spawn(async move {
                let (Ok(client), Ok(backend)) = (client_upgrade.await, backend_upgrade.await)
                else {
                    return;
                };
                let _ = tokio::io::copy_bidirectional(
                    &mut TokioIo::new(client),
                    &mut TokioIo::new(backend),
                )
                .await;
            });
            let (parts, _) = response.into_parts();
            return Response::from_parts(parts, body::empty());
        }

        let (mut parts, incoming) = response.into_parts();
        strip_hop_by_hop(&mut parts.headers);
        rewrite_location(&mut parts.headers, ctx);
        Response::from_parts(parts, incoming.map_err(Error::from).boxed_unsync())
    }
}

/// A backend's absolute redirect names plain http, since it only sees this
/// server; behind TLS it is turned into https, as nginx's proxy_redirect.
fn rewrite_location(headers: &mut HeaderMap, ctx: &Ctx) {
    if ctx.scheme != "https" {
        return;
    }

    let rewritten = headers
        .get(header::LOCATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("http://"))
        .and_then(|rest| HeaderValue::from_str(&format!("https://{rest}")).ok());

    if let Some(value) = rewritten {
        headers.insert(header::LOCATION, value);
    }
}

fn strip_hop_by_hop(headers: &mut HeaderMap) {
    // headers the Connection header names are hop-by-hop too
    let named: Vec<HeaderName> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .filter_map(|n| HeaderName::from_bytes(n.trim().as_bytes()).ok())
        .collect();

    for name in named {
        headers.remove(name);
    }

    for name in HOP_BY_HOP {
        headers.remove(name);
    }
}

fn forward_headers(incoming: &HeaderMap, ctx: &Ctx) -> HeaderMap {
    let mut headers = incoming.clone();
    strip_hop_by_hop(&mut headers);

    for name in SERVER_SET {
        headers.remove(name);
    }

    let forwarded_for = match incoming
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
    {
        Some(earlier) => format!("{earlier}, {}", ctx.remote.ip()),
        None => ctx.remote.ip().to_string(),
    };
    let mut set = |name: &'static str, value: &str| {
        if let Ok(value) = HeaderValue::from_str(value) {
            headers.insert(HeaderName::from_static(name), value);
        }
    };
    set("host", &ctx.host);
    set("x-original-url", &ctx.request_uri);
    set("x-forwarded-proto", ctx.scheme);
    set("x-forwarded-host", &ctx.forwarded_host);
    set("x-forwarded-uri", &ctx.request_uri);
    set("x-forwarded-ssl", "on");
    set("x-forwarded-for", &forwarded_for);
    set("x-real-ip", &ctx.remote.ip().to_string());

    if !ctx.ingress_path.is_empty() {
        set("x-ingress-path", &ctx.ingress_path);
    }

    headers
}
