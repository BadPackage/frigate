"""Record live Whisper transcription parity fixtures from Frigate's Python code.

The Rust `large` transcriber (src/transcribe/whisper.rs) must reproduce what
`frigate.data_processing.real_time.audio_transcription` did with
`model_size: large`: faster-whisper's tiny model behind whisper_online's
FasterWhisperASR (with the VAD filter) and OnlineASRProcessor, fed the audio
detector's 15600 sample chunks. This feeds speech through that code and
stores what it published, plus tokenizer and log-mel references, as JSON.

It needs a venv with faster-whisper (the version in
docker/main/requirements-wheels.txt) and network access for the models and
the speech. From the checkout's root:

    python3 rust/frigate-stream/tests/gen_whisper_fixtures.py \
        rust/frigate-stream/tests/fixtures/whisper.json /path/to/cache

whisper_online.py is loaded from the checkout, so the fixture follows the
code Frigate shipped rather than a copy.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import os
import urllib.request
import wave

import numpy as np

# LibriSpeech utterances from a sherpa-onnx model repo, at a fixed revision
WAV_REPO = "csukuangfj/sherpa-onnx-whisper-tiny"
WAV_REVISION = "65176e2deb88badc814a94058666cadccc29b61c"
WAVS = {
    "0.wav": "6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f",
    "1.wav": "5143a6ba93c4b274e2c4ac22deb75c2c48936c853f0519add1de828b6c79cc5a",
}

# speech with pauses around it, so the VAD has silence to drop and the
# transcriber has an utterance boundary to cross. Kept under 30 seconds: past
# that the Rust buffer bound (which Python lacks) starts trimming silence.
LAYOUT = [
    {"silence": 1.0},
    {"wav": "0.wav"},
    {"silence": 2.0},
    {"wav": "1.wav"},
    {"silence": 2.0},
]

CHUNK_SAMPLES = 15600
SAMPLE_RATE = 16000

# strings the prompt tokenizer has to split like Hugging Face's
TOKENIZER_SAMPLES = [
    "",
    " hello world",
    "Hello, world! It's 3:45pm.",
    " AFTER EARLY NIGHTFALL THE YELLOW LAMPS",
    "  two  spaces\nand a newline \n\n end ",
    " don't we'll they've I'd you're",
    " naïve café, Straße, 東京, привет",
    " 12345 67.89 -- ♪♪ (( ))",
]


def fetch(url: str, sha256: str, cache: str) -> bytes:
    path = os.path.join(cache, sha256)

    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
    else:
        with urllib.request.urlopen(url) as response:
            data = response.read()

    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"{url} does not match its sha256")

    os.makedirs(cache, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)

    return data


def compose(cache: str) -> np.ndarray:
    parts = []

    for part in LAYOUT:
        if "silence" in part:
            parts.append(np.zeros(int(part["silence"] * SAMPLE_RATE), np.int16))
            continue

        name = part["wav"]
        data = fetch(
            f"https://huggingface.co/{WAV_REPO}/resolve/{WAV_REVISION}/test_wavs/{name}",
            WAVS[name],
            cache,
        )
        with wave.open(io.BytesIO(data)) as w:
            assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1
            assert w.getsampwidth() == 2
            parts.append(np.frombuffer(w.readframes(w.getnframes()), np.int16))

    return np.concatenate(parts)


def load_whisper_online(root: str):
    path = os.path.join(root, "frigate/data_processing/real_time/whisper_online.py")
    spec = importlib.util.spec_from_file_location("whisper_online", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LiveWhisper:
    """The `large` branches of AudioTranscriptionRealTimeProcessor."""

    def __init__(self, whisper_online, language: str, model_dir: str):
        self.asr = whisper_online.FasterWhisperASR(
            modelsize="tiny", device="cpu", lan=language, model_dir=model_dir
        )
        self.asr.use_vad()
        self.stream = whisper_online.OnlineASRProcessor(asr=self.asr)
        self.segments: list[str] = []

    def accept(self, chunk: np.ndarray) -> tuple[str, bool] | None:
        audio = chunk.astype(np.float32)

        if audio.max() > 1.0 or audio.min() < -1.0:
            audio = audio / 32768.0

        self.stream.insert_audio_chunk(audio)
        output = self.stream.process_iter()
        text = output[2].strip()
        is_endpoint = (
            text.endswith((".", "!", "?"))
            and sum(len(str(lines)) for lines in self.segments) > 300
        )

        if text:
            self.segments.append(text)

        text = " ".join(self.segments)

        if not text:
            return None

        return text, is_endpoint

    def reset(self) -> str:
        output = self.stream.finish()
        self.segments = []
        self.stream.init()
        return output[2].strip() + " "


def run(whisper_online, audio: np.ndarray, language: str, model_dir: str) -> dict:
    live = LiveWhisper(whisper_online, language, model_dir)
    events = []
    utterances = []
    last = ""

    for start in range(0, len(audio) - CHUNK_SAMPLES + 1, CHUNK_SAMPLES):
        result = live.accept(audio[start : start + CHUNK_SAMPLES])

        if result is None:
            continue

        text, endpoint = result
        events.append({"chunk": start // CHUNK_SAMPLES, "text": text, "endpoint": endpoint})
        last = text

        if endpoint:
            tail = live.reset()
            events.append({"chunk": start // CHUNK_SAMPLES, "reset": tail})
            utterances.append(f"{last} {tail}".strip())
            last = ""

    # the end of the audio closes the last utterance like an endpoint would
    tail = live.reset()
    events.append({"final": tail})
    utterances.append(f"{last} {tail}".strip())

    return {
        "language": language,
        "events": events,
        "transcript": " ".join(u for u in utterances if u),
    }


def tokenizer_reference(model_dir: str) -> dict:
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import Tokenizer

    model = WhisperModel("tiny", device="cpu", compute_type="int8", download_root=model_dir)
    tokenizer = Tokenizer(model.hf_tokenizer, True, task="transcribe", language="en")
    encodings = [[text, tokenizer.encode(text)] for text in TOKENIZER_SAMPLES]
    ids = [ids for _, ids in encodings if ids]
    words = [
        [ids, *tokenizer.split_to_word_tokens(ids + [tokenizer.eot])] for ids in ids
    ]

    return {
        "encode": encodings,
        "non_speech_tokens": list(tokenizer.non_speech_tokens),
        "split_to_word_tokens": words,
    }


def mel_reference() -> dict:
    from faster_whisper.feature_extractor import FeatureExtractor

    # a chirp with some noise, 0.3 s, as int16 like the camera's audio
    rng = np.random.default_rng(7)
    t = np.arange(int(0.3 * SAMPLE_RATE)) / SAMPLE_RATE
    signal = 0.3 * np.sin(2 * np.pi * (200 + 3000 * t) * t) + 0.01 * rng.standard_normal(
        t.size
    )
    pcm = np.round(signal * 32767).astype(np.int16)
    # what the batched pipeline encodes: features minus the last frame
    features = FeatureExtractor()(pcm.astype(np.float32) / 32768.0)[..., :-1]

    return {
        "pcm": pcm.tolist(),
        "frames": features.shape[1],
        "features": np.round(features.T, 6).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", help="the fixture JSON to write")
    parser.add_argument("cache", help="where models and speech are downloaded")
    args = parser.parse_args()

    whisper_online = load_whisper_online(os.getcwd())
    audio = compose(os.path.join(args.cache, "wavs"))
    model_dir = os.path.join(args.cache, "whisper")

    fixture = {
        "wav_repo": WAV_REPO,
        "wav_revision": WAV_REVISION,
        "wavs": WAVS,
        "layout": LAYOUT,
        "chunk_samples": CHUNK_SAMPLES,
        "cases": [
            run(whisper_online, audio, language, model_dir) for language in ["en", "auto"]
        ],
        "tokenizer": tokenizer_reference(model_dir),
        "mel": mel_reference(),
    }

    with open(args.output, "w") as f:
        json.dump(fixture, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
