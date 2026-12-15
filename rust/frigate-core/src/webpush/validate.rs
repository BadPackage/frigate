//! SSRF-safe Web Push endpoint validation (exact port of
//! `frigate/comms/webpush.py:validate_push_endpoint`).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use url::{Host, Url};

const MAX_ENDPOINT_LEN: usize = 2048;
const BLOCKED_SUFFIXES: &[&str] = &[".local", ".localdomain", ".internal", ".home.arpa"];

fn is_global_v4(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    !(ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_documentation()
        || ip.is_unspecified()
        || ip.is_multicast()
        // 100.64.0.0/10 shared CGNAT
        || (octets[0] == 100 && (octets[1] & 0xC0) == 64)
        // 0.0.0.0/8
        || octets[0] == 0
        // 240.0.0.0/4 reserved
        || octets[0] >= 240)
}

fn is_global_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_global_v4(v4);
    }
    let seg0 = ip.segments()[0];
    !(ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        // fc00::/7 unique local
        || (seg0 & 0xFE00) == 0xFC00
        // fe80::/10 link-local
        || (seg0 & 0xFFC0) == 0xFE80)
}

fn is_global_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_global_v4(v4),
        IpAddr::V6(v6) => is_global_v6(v6),
    }
}

pub fn validate_push_endpoint(endpoint: &str) -> Result<Url, String> {
    if endpoint.is_empty() || endpoint.len() > MAX_ENDPOINT_LEN {
        return Err("push endpoint URL is empty or exceeds 2048 characters".to_string());
    }

    let url = Url::parse(endpoint).map_err(|e| format!("invalid push endpoint URL: {e}"))?;

    if url.scheme() != "https" {
        return Err("push endpoint must use https".to_string());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("push endpoint must not contain credentials".to_string());
    }
    if let Some(port) = url.port()
        && port != 443
    {
        return Err("push endpoint must use default port 443".to_string());
    }
    if url.path().len() <= 1 {
        return Err("push endpoint must include a non-root path".to_string());
    }

    let host = url
        .host()
        .ok_or_else(|| "push endpoint missing host".to_string())?;
    match host {
        Host::Ipv4(v4) => {
            if !is_global_ip(IpAddr::V4(v4)) {
                return Err("push endpoint IP is not globally routable".to_string());
            }
            // Also require FQDN (no raw IP literals) matching Python's FQDN check
            return Err("push endpoint must use a public domain name".to_string());
        }
        Host::Ipv6(v6) => {
            if !is_global_ip(IpAddr::V6(v6)) {
                return Err("push endpoint IPv6 is not globally routable".to_string());
            }
            return Err("push endpoint must use a public domain name".to_string());
        }
        Host::Domain(domain) => {
            let lower = domain.trim_end_matches('.').to_ascii_lowercase();
            if lower.is_empty() || lower == "localhost" || !lower.contains('.') {
                return Err("push endpoint must be a valid FQDN".to_string());
            }
            if lower.split('.').any(str::is_empty) {
                return Err("push endpoint domain contains empty labels".to_string());
            }
            if BLOCKED_SUFFIXES.iter().any(|s| lower.ends_with(s)) {
                return Err("push endpoint domain uses a reserved local suffix".to_string());
            }
        }
    }

    Ok(url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_push_endpoints_and_blocks_ssrf() {
        assert!(validate_push_endpoint("https://fcm.googleapis.com/fcm/send/abc123").is_ok());
        assert!(
            validate_push_endpoint("https://updates.push.services.mozilla.com:443/wpush/v2/xyz")
                .is_ok()
        );
        assert!(validate_push_endpoint("http://fcm.googleapis.com/fcm/send/abc").is_err());
        assert!(validate_push_endpoint("https://127.0.0.1/push").is_err());
        assert!(validate_push_endpoint("https://192.168.1.10/push").is_err());
        assert!(validate_push_endpoint("https://localhost/push").is_err());
        assert!(validate_push_endpoint("https://nas.local/push").is_err());
        assert!(validate_push_endpoint("https://fcm.googleapis.com:8443/push").is_err());
        assert!(validate_push_endpoint("https://user:pass@fcm.googleapis.com/push").is_err());
        assert!(validate_push_endpoint("https://fcm.googleapis.com/").is_err());
    }
}
