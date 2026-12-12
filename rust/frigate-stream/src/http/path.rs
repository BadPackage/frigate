//! Request paths: normalized the way nginx did before matching locations,
//! and encoded again for upstream requests.

/// Percent-decodes a path, merges repeated slashes and resolves dot
/// segments. None for a path that climbs above the root, isn't UTF-8 or
/// holds a NUL. Frigate's `/auth` (media_auth.py) normalizes the same way,
/// so what it authorizes is what is served.
pub fn normalize(raw: &str) -> Option<String> {
    // nginx ends the URI at a literal '#'
    let raw = raw.split('#').next().unwrap_or("");
    let bytes = raw.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok()?;
            decoded.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else if bytes[i] == b'%' {
            return None;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }

    let decoded = String::from_utf8(decoded).ok()?;

    if decoded.contains('\0') || !decoded.starts_with('/') {
        return None;
    }

    let mut parts: Vec<&str> = Vec::new();

    for part in decoded.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            p => parts.push(p),
        }
    }

    let mut out = String::with_capacity(decoded.len());

    for p in &parts {
        out.push('/');
        out.push_str(p);
    }

    // a trailing slash (or a trailing dot segment) marks a directory
    let trailing = decoded.ends_with('/') || decoded.ends_with("/.") || decoded.ends_with("/..");

    if out.is_empty() || trailing {
        out.push('/');
    }

    Some(out)
}

/// Percent-encodes what a decoded path can't carry as is.
pub fn encode(path: &str) -> String {
    let mut out = String::with_capacity(path.len());

    for b in path.bytes() {
        let keep = b.is_ascii_alphanumeric() || b"/-._~!$&'()*+,;=:@".contains(&b);

        if keep {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_normalized_like_nginx() {
        assert_eq!(normalize("/clips//a/./b").as_deref(), Some("/clips/a/b"));
        assert_eq!(
            normalize("/clips/x/../y.jpg").as_deref(),
            Some("/clips/y.jpg")
        );
        assert_eq!(
            normalize("/clips/%2e%2e/secret").as_deref(),
            Some("/secret")
        );
        assert_eq!(normalize("/a/b/").as_deref(), Some("/a/b/"));
        assert_eq!(normalize("/").as_deref(), Some("/"));
        assert_eq!(normalize("/a%20b").as_deref(), Some("/a b"));
        assert_eq!(normalize("/../etc/passwd"), None);
        assert_eq!(normalize("/a%00"), None);
        assert_eq!(normalize("/a%2"), None);
        assert_eq!(normalize("/a#/../.."), Some("/a".to_string()));
    }

    #[test]
    fn encoding_round_trips() {
        let path = "/api/events/a b%/snapshot.jpg";
        assert_eq!(normalize(&encode(path)).as_deref(), Some(path));
    }
}
