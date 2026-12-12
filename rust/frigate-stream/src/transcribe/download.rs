use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::info;

const READ_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_SIZE: u64 = 1 << 30;

pub fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|endpoint| !endpoint.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_string()
}

pub struct Remote<'a> {
    pub path: PathBuf,
    pub url: String,
    /// The lowercase hex SHA-256 the file must have, when pinned.
    pub sha256: Option<&'a str>,
}

pub fn ensure(files: &[Remote<'_>]) -> Result<(), String> {
    for file in files {
        if file.path.is_file() {
            continue;
        }

        info!("Downloading {}", file.url);
        fetch(file)?;
    }

    Ok(())
}

fn fetch(file: &Remote<'_>) -> Result<(), String> {
    let fail = |e: &dyn std::fmt::Display| format!("failed to download {}: {e}", file.url);
    let dir = file.path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(dir).map_err(|e| fail(&e))?;

    let agent = ureq::Agent::config_builder()
        .timeout_recv_body(Some(READ_TIMEOUT))
        .build()
        .new_agent();
    let response = agent.get(&file.url).call().map_err(|e| fail(&e))?;
    let mut reader = response
        .into_body()
        .into_with_config()
        .limit(MAX_SIZE)
        .reader();

    let temp = file.path.with_extension(format!(
        "{}.part{}",
        file.path.extension().and_then(|e| e.to_str()).unwrap_or(""),
        std::process::id()
    ));
    let result = (|| {
        let mut out = fs::File::create(&temp).map_err(|e| fail(&e))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1 << 16];

        loop {
            let read = reader.read(&mut buffer).map_err(|e| fail(&e))?;

            if read == 0 {
                break;
            }

            hasher.update(&buffer[..read]);
            out.write_all(&buffer[..read]).map_err(|e| fail(&e))?;
        }

        out.sync_all().map_err(|e| fail(&e))?;

        if let Some(expected) = file.sha256 {
            let actual: String = hasher
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();

            if actual != expected {
                return Err(fail(&format!("SHA-256 is {actual}, expected {expected}")));
            }
        }

        fs::rename(&temp, &file.path).map_err(|e| fail(&e))
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }

    result
}
