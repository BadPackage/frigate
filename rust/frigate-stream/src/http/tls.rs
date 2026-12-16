//! TLS for the external listener. The certificate is read again when its
//! files change (a certbot renewal, a new mount), so no restart is needed.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};

/// Mounted certificates are managed externally. Only provision the local pair.
pub fn ensure_certificate(dir: &Path) -> std::io::Result<()> {
    use std::fs::{self, OpenOptions};
    use std::io::{Error, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    fs::create_dir_all(dir)?;
    let handle = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
        .open(dir)?;
    let dir = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
    let key = dir.join("privkey.pem");
    let chain = dir.join("fullchain.pem");
    if key.is_symlink() || chain.is_symlink() {
        return Err(Error::other("refusing symlink in generated TLS paths"));
    }
    if key.is_file() && chain.is_file() {
        return Ok(());
    }
    let mut params =
        rcgen::CertificateParams::new(vec!["localhost".to_owned()]).map_err(Error::other)?;
    params.not_before = SystemTime::now().into();
    params.not_after = params.not_before + Duration::from_secs(365 * 86400);
    params.distinguished_name = rcgen::DistinguishedName::new();
    params
        .distinguished_name
        .push(rcgen::DnType::OrganizationName, "FRIGATE DEFAULT CERT");
    params
        .distinguished_name
        .push(rcgen::DnType::CommonName, "*");
    let signing_key = rcgen::KeyPair::generate().map_err(Error::other)?;
    let cert = params.self_signed(&signing_key).map_err(Error::other)?;
    for (path, mode, kind, der) in [
        (key, 0o600, "PRIVATE KEY", signing_key.serialize_der()),
        (chain, 0o644, "CERTIFICATE", cert.der().to_vec()),
    ] {
        let tmp = path.with_extension(format!("tmp-{:016x}", rand::random::<u64>()));
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(mode)
            .open(&tmp)?;
        if let Err(e) = file
            .write_all(pem::encode(&pem::Pem::new(kind, der)).as_bytes())
            .and_then(|_| fs::rename(&tmp, path))
        {
            let _ = fs::remove_file(tmp);
            return Err(e);
        }
    }
    Ok(())
}

const CHECK_EVERY: Duration = Duration::from_secs(30);

type Stamp = Option<(SystemTime, u64)>;

struct Loaded {
    key: Arc<CertifiedKey>,
    stamps: (Stamp, Stamp),
    checked: Instant,
}

#[derive(Debug)]
pub struct Certificate {
    dir: PathBuf,
    check_every: Duration,
    loaded: Mutex<Option<Loaded>>,
}

impl std::fmt::Debug for Loaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loaded")
            .field("stamps", &self.stamps)
            .finish()
    }
}

fn stamp(path: &Path) -> Stamp {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

impl Certificate {
    /// The certificate in `dir` (fullchain.pem and privkey.pem).
    pub fn new(dir: &Path) -> Result<Self, String> {
        Self::checked_every(dir, CHECK_EVERY)
    }

    fn checked_every(dir: &Path, check_every: Duration) -> Result<Self, String> {
        let certificate = Self {
            dir: dir.to_path_buf(),
            check_every,
            loaded: Mutex::new(None),
        };
        let loaded = certificate.load()?;
        *certificate.loaded.lock().unwrap() = Some(loaded);
        Ok(certificate)
    }

    fn paths(&self) -> (PathBuf, PathBuf) {
        (self.dir.join("fullchain.pem"), self.dir.join("privkey.pem"))
    }

    fn load(&self) -> Result<Loaded, String> {
        let (chain_path, key_path) = self.paths();
        let stamps = (stamp(&chain_path), stamp(&key_path));
        let chain: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(&chain_path)
            .and_then(|certs| certs.collect())
            .map_err(|e| format!("{}: {e}", chain_path.display()))?;

        if chain.is_empty() {
            return Err(format!("{}: no certificate", chain_path.display()));
        }

        let key = PrivateKeyDer::from_pem_file(&key_path)
            .map_err(|e| format!("{}: {e}", key_path.display()))?;
        let signer = rustls::crypto::aws_lc_rs::sign::any_supported_type(&key)
            .map_err(|e| format!("{}: {e}", key_path.display()))?;

        let key = CertifiedKey::new(chain, signer);

        // a check between the two file writes sees a new cert with the old key
        if let Err(rustls::Error::InconsistentKeys(rustls::InconsistentKeys::KeyMismatch)) =
            key.keys_match()
        {
            return Err(format!(
                "{} doesn't hold the key of {}",
                key_path.display(),
                chain_path.display()
            ));
        }

        Ok(Loaded {
            key: Arc::new(key),
            stamps,
            checked: Instant::now(),
        })
    }

    fn current(&self) -> Option<Arc<CertifiedKey>> {
        let mut loaded = self.loaded.lock().unwrap();
        let state = loaded.as_mut()?;

        if state.checked.elapsed() >= self.check_every {
            state.checked = Instant::now();
            let (chain_path, key_path) = self.paths();
            let stamps = (stamp(&chain_path), stamp(&key_path));

            if stamps != state.stamps {
                match self.load() {
                    Ok(fresh) => {
                        crate::info!("Loaded the new TLS certificate in {}", self.dir.display());
                        *state = fresh;
                    }
                    Err(e) => {
                        // keep the old one; stamps unchanged so the next check retries
                        crate::warning!("The TLS certificate changed but can't be read: {e}");
                    }
                }
            }
        }

        Some(state.key.clone())
    }
}

impl ResolvesServerCert for Certificate {
    fn resolve(&self, _hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        self.current()
    }
}

pub fn server_config(certificate: Arc<Certificate>) -> Result<rustls::ServerConfig, String> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut config = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| e.to_string())?
        .with_no_client_auth()
        .with_cert_resolver(certificate);
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_key_publish_removes_temporary_file() {
        let dir = std::env::temp_dir().join(format!("frigate-key-fail-{}", rand::random::<u64>()));
        std::fs::create_dir_all(dir.join("privkey.pem")).unwrap();
        assert!(ensure_certificate(&dir).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn generated_pair_is_private_stable_and_rejects_symlinks() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = std::env::temp_dir().join(format!("frigate-key-{}", rand::random::<u64>()));
        ensure_certificate(&dir).unwrap();
        let key = dir.join("privkey.pem");
        let before = std::fs::read(&key).unwrap();
        assert_eq!(
            std::fs::metadata(&key).unwrap().permissions().mode() & 0o777,
            0o600
        );
        ensure_certificate(&dir).unwrap();
        assert_eq!(before, std::fs::read(&key).unwrap());
        std::fs::remove_file(&key).unwrap();
        symlink("fullchain.pem", &key).unwrap();
        assert!(ensure_certificate(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_renewed_certificate_is_picked_up() {
        let dir = std::env::temp_dir().join(format!("frigate-cert-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        ensure_certificate(&dir).unwrap();

        let certificate = Certificate::checked_every(&dir, Duration::ZERO).unwrap();
        let first = certificate.current().unwrap().cert[0].clone();
        assert_eq!(certificate.current().unwrap().cert[0], first);

        std::fs::write(dir.join("fullchain.pem"), "garbage").unwrap();
        assert_eq!(certificate.current().unwrap().cert[0], first);

        let next = dir.join("next");
        std::fs::create_dir_all(&next).unwrap();
        ensure_certificate(&next).unwrap();
        std::fs::copy(next.join("fullchain.pem"), dir.join("fullchain.pem")).unwrap();
        assert_eq!(certificate.current().unwrap().cert[0], first);

        std::fs::copy(next.join("privkey.pem"), dir.join("privkey.pem")).unwrap();
        let second = certificate.current().unwrap().cert[0].clone();
        assert_ne!(second, first);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
