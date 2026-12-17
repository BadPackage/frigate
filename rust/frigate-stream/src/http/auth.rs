//! The auth check every protected request makes against Frigate's `/auth`
//! endpoint (frigate/api/auth.py), as nginx's auth_request did.
//!
//! `/auth` trusts X-Server-Port, X-Stream-Proxy and X-Forwarded-Proto
//! because only this server sets them; client values never get through.

use http::header::{self, HeaderMap, HeaderName, HeaderValue};
use http::{Method, Request, StatusCode};

use crate::http::Ctx;
use crate::http::body;
use crate::http::upstream::Upstream;

/// Headers common auth proxies send, copied to `/auth` so the proxy
/// header_map can name them (Authelia, Traefik forward auth, oauth2_proxy,
/// Authentik). Header names from the config's header_map are added.
pub const TRUSTED_HEADERS: &[&str] = &[
    "x-proxy-secret",
    "remote-user",
    "remote-groups",
    "remote-email",
    "remote-name",
    "x-forwarded-user",
    "x-forwarded-groups",
    "x-forwarded-email",
    "x-forwarded-preferred-username",
    "x-auth-request-user",
    "x-auth-request-groups",
    "x-auth-request-email",
    "x-auth-request-preferred-username",
    "x-authentik-username",
    "x-authentik-groups",
    "x-authentik-email",
    "x-authentik-name",
    "x-authentik-uid",
];

pub const IDENTITY_HEADERS: [&str; 5] = [
    "remote-user",
    "remote-role",
    "remote-groups",
    "remote-email",
    "remote-name",
];

#[derive(Debug, Default, Clone)]
pub struct Identity {
    /// Remote-* headers for the backend
    pub headers: Vec<(HeaderName, HeaderValue)>,
    /// Headers for the client: a refreshed cookie, a redirect
    pub reply: Vec<(HeaderName, HeaderValue)>,
}

impl Identity {
    /// Escaped bytes, so non-ASCII names and `|` can't collide.
    pub fn cache_key(&self) -> String {
        let get = |name: &str| {
            self.headers
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| {
                    v.as_bytes()
                        .escape_ascii()
                        .to_string()
                        .replace('|', "\\x7c")
                })
                .unwrap_or_default()
        };
        format!(
            "{}|{}|{}",
            get("remote-role"),
            get("remote-groups"),
            get("remote-user")
        )
    }
}

pub enum Outcome {
    Allowed(Identity),
    Denied(StatusCode),
}

/// Asks `/auth` about a request. `stream_proxy` marks the restream paths,
/// whose camera checks `/auth` applies itself.
pub async fn check<B>(
    upstream: &Upstream,
    ctx: &Ctx,
    request: &Request<B>,
    stream_proxy: bool,
    trusted: &[String],
) -> Outcome {
    check_against(upstream, &upstream.api, ctx, request, stream_proxy, trusted).await
}

/// Like [`check`], targeting an explicit auth backend authority (Python or `frigate-core`).
pub async fn check_against<B>(
    upstream: &Upstream,
    authority: &str,
    ctx: &Ctx,
    request: &Request<B>,
    stream_proxy: bool,
    trusted: &[String],
) -> Outcome {
    let incoming = request.headers();
    let mut headers = HeaderMap::new();
    let mut set = |name: &'static str, value: &str| {
        if !value.is_empty()
            && let Ok(value) = HeaderValue::from_str(value)
        {
            headers.insert(HeaderName::from_static(name), value);
        }
    };
    let get = |name: &str| {
        incoming
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    };

    set("x-original-method", request.method().as_str());
    set("x-original-url", &ctx.request_uri);
    set("x-stream-proxy", if stream_proxy { "1" } else { "" });
    set("x-server-port", &ctx.server_port.to_string());
    set("x-forwarded-proto", ctx.scheme);
    set("origin", &get("origin"));
    set("x-original-host", &ctx.host_header);
    set("x-forwarded-host", &ctx.forwarded_host);
    set("x-original-upgrade", &get("upgrade"));
    set("authorization", &get("authorization"));
    set("cookie", &get("cookie"));
    set("x-csrf-token", "1");

    for name in TRUSTED_HEADERS
        .iter()
        .map(|n| n.to_string())
        .chain(trusted.iter().map(|n| n.to_ascii_lowercase()))
    {
        if let (Ok(name), Some(value)) =
            (HeaderName::from_bytes(name.as_bytes()), incoming.get(&name))
        {
            headers.insert(name, value.clone());
        }
    }

    let response = match upstream
        .api_request_to(authority, Method::GET, "/auth", headers)
        .await
    {
        Ok(r) => r,
        Err(e) => {
            crate::warning!("The auth request failed: {e}");
            return Outcome::Denied(StatusCode::INTERNAL_SERVER_ERROR);
        }
    };

    match response.status() {
        s if s.is_success() => {}
        StatusCode::UNAUTHORIZED => return Outcome::Denied(StatusCode::UNAUTHORIZED),
        StatusCode::FORBIDDEN => return Outcome::Denied(StatusCode::FORBIDDEN),
        s => {
            crate::warning!("The auth request answered {s}");
            return Outcome::Denied(StatusCode::INTERNAL_SERVER_ERROR);
        }
    }

    let answer = response.headers();
    let mut identity = Identity::default();

    for name in IDENTITY_HEADERS {
        if let Some(value) = answer.get(name).filter(|v| !v.is_empty()) {
            identity
                .headers
                .push((HeaderName::from_static(name), value.clone()));
        }
    }

    for value in answer.get_all(header::SET_COOKIE) {
        identity.reply.push((header::SET_COOKIE, value.clone()));
    }

    if let Some(value) = answer.get(header::LOCATION).filter(|v| !v.is_empty()) {
        identity.reply.push((header::LOCATION, value.clone()));
    }

    Outcome::Allowed(identity)
}

pub fn denied(code: StatusCode) -> http::Response<body::Body> {
    body::status(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(user: &[u8], role: &str) -> Identity {
        Identity {
            headers: vec![
                (
                    HeaderName::from_static("remote-user"),
                    HeaderValue::from_bytes(user).unwrap(),
                ),
                (
                    HeaderName::from_static("remote-role"),
                    HeaderValue::from_str(role).unwrap(),
                ),
            ],
            reply: Vec::new(),
        }
    }

    #[test]
    fn names_that_are_not_ascii_get_their_own_cache_key() {
        let jose = identity("jos\u{e9}".as_bytes(), "viewer");
        let andre = identity(b"andr\xe9", "viewer");
        let other = identity(b"andr\xe8", "viewer");

        assert_ne!(jose.cache_key(), andre.cache_key());
        assert_ne!(andre.cache_key(), other.cache_key());
        assert_eq!(
            andre.cache_key(),
            identity(b"andr\xe9", "viewer").cache_key()
        );
        assert_ne!(
            identity(b"b", "a|").cache_key(),
            identity(b"|b", "a").cache_key()
        );
    }
}
