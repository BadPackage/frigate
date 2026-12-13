//! TLS for the external listener. The certificate is read again when its
//! files change (a certbot renewal, a new mount), so no restart is needed.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};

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

    fn make(dir: &Path, name: &str) -> bool {
        std::process::Command::new("openssl")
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
            .is_ok_and(|s| s.success())
    }

    #[test]
    fn a_renewed_certificate_is_picked_up() {
        let dir = std::env::temp_dir().join(format!("frigate-cert-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        if !make(&dir, "first") {
            return;
        }

        let certificate = Certificate::checked_every(&dir, Duration::ZERO).unwrap();
        let first = certificate.current().unwrap().cert[0].clone();
        assert_eq!(certificate.current().unwrap().cert[0], first);

        std::fs::write(dir.join("fullchain.pem"), "garbage").unwrap();
        assert_eq!(certificate.current().unwrap().cert[0], first);

        let next = dir.join("next");
        std::fs::create_dir_all(&next).unwrap();
        assert!(make(&next, "second"));
        std::fs::copy(next.join("fullchain.pem"), dir.join("fullchain.pem")).unwrap();
        assert_eq!(certificate.current().unwrap().cert[0], first);

        std::fs::copy(next.join("privkey.pem"), dir.join("privkey.pem")).unwrap();
        let second = certificate.current().unwrap().cert[0].clone();
        assert_ne!(second, first);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
