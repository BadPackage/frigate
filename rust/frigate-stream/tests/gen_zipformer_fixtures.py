"""Record live transcription parity fixtures from sherpa-onnx.

The Rust zipformer transcriber (src/transcribe/zipformer.rs) must reproduce
what Frigate's Python live transcription did with sherpa-onnx and the
streaming zipformer `csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26`:

- the 80-dimensional fbank features of kaldi-native-fbank, the library
  sherpa-onnx computes them with, recorded for a synthetic signal the Rust
  test makes again, so that part runs without the model;
- the text and endpoints published for the model's test wavs fed in 0.975 s
  chunks, the way `AudioTranscriptionRealTimeProcessor` fed and reset the
  recognizer, with the settings of `AudioTranscriptionModelRunner`.

Run it in a venv with sherpa-onnx, kaldi-native-fbank and numpy, with the
model in Frigate's layout (`encoder.onnx`, `decoder.onnx`, `joiner.onnx`,
`tokens.txt`) and the repo's `test_wavs/0.wav` and `1.wav` in that directory:

    python3 rust/frigate-stream/tests/gen_zipformer_fixtures.py \
        /path/to/model_cache/sherpa-onnx \
        rust/frigate-stream/tests/fixtures/zipformer.json
"""

import base64
import json
import os
import sys
import wave

import kaldi_native_fbank as knf
import numpy as np
import sherpa_onnx

CHUNK = 15600
SAMPLE_RATE = 16000
# frames of the synthetic signal: two chunks
SIGNAL_SAMPLES = 2 * CHUNK
SILENCE = np.zeros(3 * SAMPLE_RATE, dtype=np.int16)


def signal() -> np.ndarray:
    """A triangle wave with noise, in integers so Rust makes the same one."""
    state = 12345
    out = []

    for n in range(SIGNAL_SAMPLES):
        state = (1103515245 * state + 12345) % (1 << 31)
        noise = (state >> 16) % 2001 - 1000
        # a 100 Hz triangle between -6000 and 6000
        phase = n % 160
        triangle = (phase * 150 if phase < 80 else (160 - phase) * 150) - 6000
        out.append(triangle + noise)

    return np.array(out, dtype=np.int16)


def fbank(samples: np.ndarray) -> list[list[float]]:
    """The features sherpa-onnx's FeatureExtractor makes with its defaults."""
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.remove_dc_offset = True
    opts.frame_opts.preemph_coeff = 0.97
    opts.frame_opts.window_type = "povey"
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20
    opts.mel_opts.high_freq = -400
    online = knf.OnlineFbank(opts)

    for start in range(0, len(samples), CHUNK):
        chunk = samples[start : start + CHUNK].astype(np.float32) / 32768.0
        online.accept_waveform(SAMPLE_RATE, chunk.tolist())

    return [online.get_frame(i).tolist() for i in range(online.num_frames_ready)]


def recognizer(model_dir: str) -> sherpa_onnx.OnlineRecognizer:
    """As frigate/data_processing/common/audio_transcription/model.py made it."""
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=os.path.join(model_dir, "tokens.txt"),
        encoder=os.path.join(model_dir, "encoder.onnx"),
        decoder=os.path.join(model_dir, "decoder.onnx"),
        joiner=os.path.join(model_dir, "joiner.onnx"),
        num_threads=2,
        sample_rate=16000,
        feature_dim=80,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.2,
        rule3_min_utterance_length=300,
        decoding_method="greedy_search",
        provider="cpu",
    )


def transcribe(model: sherpa_onnx.OnlineRecognizer, samples: np.ndarray) -> list:
    """What was published per chunk, as the small model branch of
    AudioTranscriptionRealTimeProcessor did it: [chunk, text, endpoint]."""
    stream = model.create_stream()
    published = []

    for index in range(len(samples) // CHUNK):
        audio = samples[index * CHUNK : (index + 1) * CHUNK].astype(np.float32)

        if audio.max() > 1.0 or audio.min() < -1.0:
            audio = audio / 32768.0

        stream.accept_waveform(16000, audio)

        while model.is_ready(stream):
            model.decode_stream(stream)

        text = model.get_result(stream).strip()
        is_endpoint = model.is_endpoint(stream)

        if not text:
            continue

        if is_endpoint:
            # once in __process_audio_stream and again in reset()
            model.reset(stream)
            model.reset(stream)

        published.append([index, text, is_endpoint])

    return published


def read_wav(path: str) -> np.ndarray:
    with wave.open(path) as f:
        assert f.getframerate() == SAMPLE_RATE and f.getnchannels() == 1
        assert f.getsampwidth() == 2
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)


def main() -> None:
    model_dir, output = sys.argv[1], sys.argv[2]
    features = np.array(fbank(signal()), dtype="<f4")
    wavs = {
        name: read_wav(os.path.join(model_dir, "test_wavs", name))
        for name in ("0.wav", "1.wav")
    }
    cases = {
        "0.wav": [("0.wav", "wav")],
        "1.wav": [("1.wav", "wav")],
        # silence after speech ends utterances by the endpoint rules
        "0.wav, silence, 1.wav, silence": [
            ("0.wav", "wav"),
            ("3 s", "silence"),
            ("1.wav", "wav"),
            ("3 s", "silence"),
        ],
    }
    model = recognizer(model_dir)
    results = []

    for name, parts in cases.items():
        samples = np.concatenate(
            [wavs[part] if kind == "wav" else SILENCE for part, kind in parts]
        )
        results.append(
            {
                "name": name,
                "parts": [part for part, _ in parts],
                "published": transcribe(model, samples),
            }
        )

    with open(output, "w") as f:
        json.dump(
            {
                "fbank": {
                    "frames": features.shape[0],
                    "features": base64.b64encode(features.tobytes()).decode(),
                },
                "transcripts": results,
            },
            f,
            indent=1,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
