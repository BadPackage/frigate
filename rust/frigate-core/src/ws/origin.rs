//! WebSocket handshake Origin validation (exact port of `frigate/util/origin.py`).

use url::Url;

fn normalize_host(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Strip first value if comma-separated (X-Forwarded-Host)
    let first = trimmed.split(',').next()?.trim();
    if first.is_empty() {
        return None;
    }
    // Parse via synthetic URL so IPv6 literals `[::1]:8971` and ports are stripped cleanly
    let parsed = Url::parse(&format!("http://{first}")).ok()?;
    parsed.host_str().map(|h| h.to_ascii_lowercase())
}

/// Return true if the WebSocket `Origin` header is absent or matches `X-Forwarded-Host` or `Host`.
pub fn origin_allowed(
    origin: Option<&str>,
    host: Option<&str>,
    x_forwarded_host: Option<&str>,
) -> bool {
    let Some(origin_raw) = origin.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let Ok(parsed_origin) = Url::parse(origin_raw) else {
        return false;
    };
    let Some(origin_host) = parsed_origin.host_str().map(|h| h.to_ascii_lowercase()) else {
        return false;
    };

    if let Some(xfh) = x_forwarded_host.and_then(normalize_host)
        && origin_host == xfh
    {
        return true;
    }
    if let Some(h) = host.and_then(normalize_host)
        && origin_host == h
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_origin_is_allowed() {
        assert!(origin_allowed(None, Some("frigate.local:8971"), None));
        assert!(origin_allowed(Some(""), Some("frigate.local"), None));
    }

    #[test]
    fn matching_host_or_forwarded_host_is_allowed() {
        assert!(origin_allowed(
            Some("https://frigate.example.com:8971"),
            Some("127.0.0.1:5002"),
            Some("frigate.example.com, proxy.internal"),
        ));
        assert!(origin_allowed(
            Some("http://LOCALHOST:5000"),
            Some("localhost:5000"),
            None,
        ));
        assert!(origin_allowed(
            Some("https://[::1]:8971"),
            Some("[::1]:8971"),
            None,
        ));
    }

    #[test]
    fn mismatched_or_invalid_origin_is_rejected() {
        assert!(!origin_allowed(
            Some("https://evil.example.com"),
            Some("frigate.example.com"),
            None,
        ));
        assert!(!origin_allowed(
            Some("not-a-url"),
            Some("frigate.example.com"),
            None,
        ));
        assert!(!origin_allowed(Some("https://example.com"), None, None));
    }
}
