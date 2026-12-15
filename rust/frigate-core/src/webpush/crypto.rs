//! Pure-Rust RFC 8292 (VAPID ES256 JWT) and RFC 8291 (`aes128gcm` Web Push
//! payload encryption) built directly on `p256`, `hkdf`, `aes-gcm`, `sha2`,
//! and `base64` (already in workspace `Cargo.lock`).

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use aes_gcm::aead::{Aead, KeyInit};
use aes_gcm::{Aes128Gcm, Nonce};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use hkdf::Hkdf;
use p256::ecdh::diffie_hellman;
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{Signature, SigningKey};
use p256::elliptic_curve::sec1::ToSec1Point;
use p256::pkcs8::{DecodePrivateKey, EncodePrivateKey, LineEnding};
use p256::{PublicKey, SecretKey};
use rand::Rng;
use serde_json::json;
use sha2::Sha256;

pub struct VapidKey {
    signing_key: SigningKey,
    public_b64: String,
}

impl VapidKey {
    /// Load an existing PKCS#8 or SEC1 P-256 private key PEM, or generate and
    /// persist a fresh one at `path`.
    pub fn load_or_generate(path: &Path) -> Result<Self, String> {
        let secret = if path.exists() {
            let pem = fs::read_to_string(path)
                .map_err(|e| format!("failed reading VAPID key {}: {e}", path.display()))?;
            SecretKey::from_pkcs8_pem(&pem)
                .or_else(|_| SecretKey::from_sec1_pem(&pem))
                .map_err(|e| format!("failed parsing VAPID key {}: {e}", path.display()))?
        } else {
            let mut rng = rand::rng();
            let mut raw = [0u8; 32];
            rng.fill_bytes(&mut raw);
            let sk = SecretKey::from_slice(&raw)
                .map_err(|e| format!("failed generating VAPID P-256 key: {e}"))?;
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = fs::create_dir_all(parent);
            }
            let pem = sk
                .to_pkcs8_pem(LineEnding::LF)
                .map_err(|e| format!("failed encoding VAPID PEM: {e}"))?;
            fs::write(path, pem.as_bytes())
                .map_err(|e| format!("failed writing VAPID key {}: {e}", path.display()))?;
            sk
        };

        let public = secret.public_key();
        let uncompressed = public.to_sec1_point(false);
        let public_b64 = URL_SAFE_NO_PAD.encode(uncompressed.as_bytes());
        let signing_key = SigningKey::from(secret);

        Ok(Self {
            signing_key,
            public_b64,
        })
    }

    pub fn public_key_b64(&self) -> &str {
        &self.public_b64
    }

    /// Generate an RFC 8292 `Authorization: vapid t=<jwt>, k=<pub>` header value.
    pub fn authorization_header(&self, audience: &str, email: &str) -> String {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let exp = now + 3600;
        let sub = if email.starts_with("mailto:") {
            email.to_string()
        } else {
            format!("mailto:{email}")
        };

        let header =
            URL_SAFE_NO_PAD.encode(json!({"typ": "JWT", "alg": "ES256"}).to_string().as_bytes());
        let claims = URL_SAFE_NO_PAD.encode(
            json!({"aud": audience, "exp": exp, "sub": sub})
                .to_string()
                .as_bytes(),
        );
        let signing_input = format!("{header}.{claims}");
        let sig: Signature = self.signing_key.sign(signing_input.as_bytes());
        let sig_b64 = URL_SAFE_NO_PAD.encode(sig.to_bytes());
        format!("vapid t={signing_input}.{sig_b64}, k={}", self.public_b64)
    }
}

fn decode_b64_flexible(input: &str) -> Result<Vec<u8>, String> {
    let trimmed = input.trim().trim_end_matches('=');
    URL_SAFE_NO_PAD
        .decode(trimmed)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(trimmed))
        .map_err(|e| format!("invalid base64 key material: {e}"))
}

/// Encrypt `plaintext` according to RFC 8291 (`aes128gcm`) for a Web Push
/// subscription's `p256dh` and `auth` keys.
pub fn encrypt_aes128gcm(
    ua_p256dh_b64: &str,
    auth_secret_b64: &str,
    plaintext: &[u8],
) -> Result<Vec<u8>, String> {
    let ua_pub_bytes = decode_b64_flexible(ua_p256dh_b64)?;
    let auth_secret = decode_b64_flexible(auth_secret_b64)?;
    let ua_pub = PublicKey::from_sec1_bytes(&ua_pub_bytes)
        .map_err(|e| format!("invalid subscriber p256dh key: {e}"))?;

    let mut rng = rand::rng();
    let mut salt = [0u8; 16];
    rng.fill_bytes(&mut salt);

    let mut eph_bytes = [0u8; 32];
    rng.fill_bytes(&mut eph_bytes);
    let eph_sk =
        SecretKey::from_slice(&eph_bytes).map_err(|e| format!("ephemeral key init failed: {e}"))?;
    let as_pub = eph_sk.public_key();
    let as_pub_point = as_pub.to_sec1_point(false);
    let as_pub_bytes = as_pub_point.as_bytes();
    let ua_pub_point = ua_pub.to_sec1_point(false);

    let shared = diffie_hellman(eph_sk.to_nonzero_scalar(), ua_pub.as_affine());

    // RFC 8291 Section 3.3: IKM derivation
    let hk_auth = Hkdf::<Sha256>::new(Some(&auth_secret), shared.raw_secret_bytes().as_slice());
    let mut key_info = Vec::with_capacity(14 + 65 + 65);
    key_info.extend_from_slice(b"WebPush: info\x00");
    key_info.extend_from_slice(ua_pub_point.as_bytes());
    key_info.extend_from_slice(as_pub_bytes);
    let mut ikm = [0u8; 32];
    hk_auth
        .expand(&key_info, &mut ikm)
        .map_err(|_| "HKDF IKM expand failed".to_string())?;

    // RFC 8291 Section 3.4: CEK (16 bytes) and NONCE (12 bytes)
    let hk_cek = Hkdf::<Sha256>::new(Some(&salt), &ikm);
    let mut cek = [0u8; 16];
    hk_cek
        .expand(b"Content-Encoding: aes128gcm\x00", &mut cek)
        .map_err(|_| "HKDF CEK expand failed".to_string())?;
    let mut nonce_bytes = [0u8; 12];
    hk_cek
        .expand(b"Content-Encoding: nonce\x00", &mut nonce_bytes)
        .map_err(|_| "HKDF NONCE expand failed".to_string())?;

    // RFC 8188 final record delimiter 0x02
    let mut padded = Vec::with_capacity(plaintext.len() + 1);
    padded.extend_from_slice(plaintext);
    padded.push(0x02);

    let cipher = Aes128Gcm::new_from_slice(&cek).map_err(|_| "AES-GCM init failed".to_string())?;
    let nonce = Nonce::from(nonce_bytes);
    let ciphertext = cipher
        .encrypt(&nonce, padded.as_slice())
        .map_err(|_| "AES-GCM encryption failed".to_string())?;

    // Header: salt(16) || rs(4, BE 4096) || idlen(1 = 65) || as_pub(65) || ciphertext
    let mut body = Vec::with_capacity(16 + 4 + 1 + as_pub_bytes.len() + ciphertext.len());
    body.extend_from_slice(&salt);
    body.extend_from_slice(&4096u32.to_be_bytes());
    body.push(as_pub_bytes.len() as u8);
    body.extend_from_slice(as_pub_bytes);
    body.extend_from_slice(&ciphertext);
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use p256::ecdh::diffie_hellman;

    #[test]
    fn vapid_key_generates_persists_and_signs_es256() {
        let dir = std::env::temp_dir().join(format!("frigate-vapid-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let pem_path = dir.join("notifications.pem");

        let k1 = VapidKey::load_or_generate(&pem_path).unwrap();
        let k2 = VapidKey::load_or_generate(&pem_path).unwrap();
        assert_eq!(k1.public_key_b64(), k2.public_key_b64());

        let hdr = k1.authorization_header("https://fcm.googleapis.com", "admin@example.com");
        assert!(hdr.starts_with("vapid t="));
        assert!(hdr.contains(", k="));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rfc8291_aes128gcm_round_trip_decrypts_cleanly() {
        let mut rng = rand::rng();
        let mut ua_raw = [0u8; 32];
        rng.fill_bytes(&mut ua_raw);
        let ua_sk = SecretKey::from_slice(&ua_raw).unwrap();
        let ua_pub_b64 = URL_SAFE_NO_PAD.encode(ua_sk.public_key().to_sec1_point(false).as_bytes());

        let mut auth = [0u8; 16];
        rng.fill_bytes(&mut auth);
        let auth_b64 = URL_SAFE_NO_PAD.encode(auth);

        let msg = br#"{"title":"Person detected","type":"alert"}"#;
        let body = encrypt_aes128gcm(&ua_pub_b64, &auth_b64, msg).unwrap();

        // Parse header & decrypt as the browser User-Agent
        let salt = &body[0..16];
        let idlen = body[20] as usize;
        assert_eq!(idlen, 65);
        let as_pub_bytes = &body[21..21 + idlen];
        let ciphertext = &body[21 + idlen..];
        let as_pub = PublicKey::from_sec1_bytes(as_pub_bytes).unwrap();

        let shared = diffie_hellman(ua_sk.to_nonzero_scalar(), as_pub.as_affine());
        let hk_auth = Hkdf::<Sha256>::new(Some(&auth), shared.raw_secret_bytes().as_slice());
        let mut key_info = Vec::new();
        key_info.extend_from_slice(b"WebPush: info\x00");
        key_info.extend_from_slice(ua_sk.public_key().to_sec1_point(false).as_bytes());
        key_info.extend_from_slice(as_pub_bytes);
        let mut ikm = [0u8; 32];
        hk_auth.expand(&key_info, &mut ikm).unwrap();

        let hk_cek = Hkdf::<Sha256>::new(Some(salt), &ikm);
        let mut cek = [0u8; 16];
        hk_cek
            .expand(b"Content-Encoding: aes128gcm\x00", &mut cek)
            .unwrap();
        let mut nonce_bytes = [0u8; 12];
        hk_cek
            .expand(b"Content-Encoding: nonce\x00", &mut nonce_bytes)
            .unwrap();

        let cipher = Aes128Gcm::new_from_slice(&cek).unwrap();
        let decrypted = cipher
            .decrypt(&Nonce::from(nonce_bytes), ciphertext)
            .unwrap();
        assert_eq!(decrypted.last().copied(), Some(0x02));
        assert_eq!(&decrypted[..decrypted.len() - 1], msg);
    }
}
