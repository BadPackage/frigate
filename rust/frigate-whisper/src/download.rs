//! Pinned Whisper ONNX model, tokenizer, and Silero VAD downloads.
//!
//! Files are written to a `.part<pid>` temporary file, verified against their
//! pinned SHA-256 digest, synced, and atomically renamed into place under
//! `<model_dir>/whisper-onnx/`.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::asr::Files;
use crate::lock;

/// Model files are tens of megabytes; this only bounds a stalled transfer.
const READ_TIMEOUT: Duration = Duration::from_secs(60);
/// The largest file any Whisper model downloads, with room to spare.
const MAX_SIZE: u64 = 1 << 30;

/// Serializes model downloads within this process so concurrent loads never
/// race writing shared `.part<pid>` temporary files.
static DOWNLOAD_LOCK: Mutex<()> = Mutex::new(());

/// Supported Whisper ONNX model sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WhisperModelSize {
    Tiny,
    Small,
}

impl WhisperModelSize {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Small => "small",
        }
    }
}

struct ModelSpec {
    name: &'static str,
    repo: &'static str,
    revision: &'static str,
    encoder: &'static str,
    decoder: &'static str,
}

const TINY: ModelSpec = ModelSpec {
    name: "tiny",
    repo: "onnx-community/whisper-tiny",
    revision: "ff4177021cc41f7db950912b73ea4fdf7d01d8e7",
    encoder: "6642befb640f950d4a8cbbd17834d59e7e75f575b81ccf213e06b050623ab1dd",
    decoder: "8d20f4157407006e871d63ca0a3c54dddd7db33dfc4ee076960f1f8b2763ce3e",
};

const SMALL: ModelSpec = ModelSpec {
    name: "small",
    repo: "onnx-community/whisper-small",
    revision: "36050c46d777d46dc4b5f43f6d90574fc38f8732",
    encoder: "b37cd6625dc36f9178ec7539a1876b9680ea26a910097e092be39dc766320c7b",
    decoder: "6ed5e35feaba79ad2e89b368ddc7b4ddaa3c00b4c37a664375d3428a76fecc6a",
};

/// The tokenizer faster-whisper loaded for tiny (both models share it); the
/// onnx-community copy splits runs of spaces differently.
const TOKENIZER_URL: &str =
    "Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356/tokenizer.json";
const TOKENIZER: &str = "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab";

/// The Silero VAD v6 faster-whisper 1.2.1 ships, under GITHUB_RAW_ENDPOINT.
const VAD_PATH: &str = "SYSTRAN/faster-whisper/v1.2.1/faster_whisper/assets/silero_vad_v6.onnx";
const VAD: &str = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2";

/// Local paths to all files required to load a Whisper [`crate::Asr`] instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPaths {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub tokenizer: PathBuf,
    pub vad: PathBuf,
}

impl ModelPaths {
    pub fn as_files(&self) -> Files<'_> {
        Files {
            encoder: &self.encoder,
            decoder: &self.decoder,
            tokenizer: &self.tokenizer,
            vad: &self.vad,
        }
    }
}

struct Remote<'a> {
    path: &'a Path,
    url: String,
    sha256: &'static str,
}

/// Hugging Face, or the mirror named by `HF_ENDPOINT`.
pub fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|endpoint| !endpoint.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_string()
}

/// GitHub raw content, or the mirror named by `GITHUB_RAW_ENDPOINT`.
pub fn github_raw_endpoint() -> String {
    std::env::var("GITHUB_RAW_ENDPOINT")
        .ok()
        .filter(|endpoint| !endpoint.is_empty())
        .unwrap_or_else(|| "https://raw.githubusercontent.com".into())
        .trim_end_matches('/')
        .to_string()
}

/// Ensures all Whisper ONNX files for `size` exist under `model_dir/whisper-onnx/`.
///
/// Missing files are downloaded and verified against their pinned SHA-256
/// digests. `on_download` is invoked with the URL right before each download.
pub fn ensure_model_files(
    model_dir: &Path,
    size: WhisperModelSize,
    mut on_download: impl FnMut(&str),
) -> Result<ModelPaths, String> {
    let spec = match size {
        WhisperModelSize::Tiny => &TINY,
        WhisperModelSize::Small => &SMALL,
    };
    let dir = model_dir.join("whisper-onnx");
    let paths = ModelPaths {
        encoder: dir.join(format!("{}-encoder.onnx", spec.name)),
        decoder: dir.join(format!("{}-decoder.onnx", spec.name)),
        tokenizer: dir.join("tokenizer.json"),
        vad: dir.join("silero_vad_v6.onnx"),
    };

    if paths.encoder.is_file()
        && paths.decoder.is_file()
        && paths.tokenizer.is_file()
        && paths.vad.is_file()
    {
        return Ok(paths);
    }

    let endpoint = hf_endpoint();
    let github_raw = github_raw_endpoint();
    let hf = |path: &str| format!("{endpoint}/{}/resolve/{}/{path}", spec.repo, spec.revision);
    let files = [
        Remote {
            path: &paths.encoder,
            url: hf("onnx/encoder_model.onnx"),
            sha256: spec.encoder,
        },
        Remote {
            path: &paths.decoder,
            url: hf("onnx/decoder_model_merged.onnx"),
            sha256: spec.decoder,
        },
        Remote {
            path: &paths.tokenizer,
            url: format!("{endpoint}/{TOKENIZER_URL}"),
            sha256: TOKENIZER,
        },
        Remote {
            path: &paths.vad,
            url: format!("{github_raw}/{VAD_PATH}"),
            sha256: VAD,
        },
    ];

    let _guard = lock(&DOWNLOAD_LOCK);

    for file in &files {
        if file.path.is_file() {
            continue;
        }

        on_download(&file.url);
        fetch(file)?;
    }

    Ok(paths)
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

        let actual: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();

        if actual != file.sha256 {
            return Err(fail(&format!(
                "SHA-256 is {actual}, expected {}",
                file.sha256
            )));
        }

        fs::rename(&temp, file.path).map_err(|e| fail(&e))
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_model_files_skips_download_when_cached() {
        let root = std::env::temp_dir().join(format!("frigate-whisper-dl-{}", std::process::id()));
        let dir = root.join("whisper-onnx");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&dir).unwrap();

        for name in [
            "small-encoder.onnx",
            "small-decoder.onnx",
            "tokenizer.json",
            "silero_vad_v6.onnx",
        ] {
            fs::write(dir.join(name), b"cached").unwrap();
        }

        let mut downloads = Vec::new();
        let paths = ensure_model_files(&root, WhisperModelSize::Small, |url| {
            downloads.push(url.to_string());
        })
        .unwrap();

        assert!(downloads.is_empty());
        assert_eq!(paths.encoder, dir.join("small-encoder.onnx"));
        assert_eq!(paths.decoder, dir.join("small-decoder.onnx"));
        assert_eq!(paths.tokenizer, dir.join("tokenizer.json"));
        assert_eq!(paths.vad, dir.join("silero_vad_v6.onnx"));
        assert_eq!(WhisperModelSize::Tiny.as_str(), "tiny");
        assert_eq!(WhisperModelSize::Small.as_str(), "small");

        fs::remove_dir_all(&root).unwrap();
    }
}
