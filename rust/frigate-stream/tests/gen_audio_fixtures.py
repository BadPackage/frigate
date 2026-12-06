"""Record audio detection parity fixtures from Frigate's Python audio detector.

The Rust audio classifier must reproduce what `frigate.events.audio` did: the
TFLite YAMNet scores, the RMS and dBFS levels, the labels heard, and what was
published for a camera's listen list, filters and labelmap. This feeds fixed
waveforms through that code with LiteRT and stores inputs and results as JSON.

It has to run where the Python audio detector, ai-edge-litert,
/cpu_audio_model.tflite and /audio-labelmap.txt exist: a Frigate image from
before audio detection moved to Rust (commit 502c5fc31 or earlier), with
that checkout mounted, from the checkout's root:

    python3 rust/frigate-stream/tests/gen_audio_fixtures.py \
        rust/frigate-stream/tests/fixtures/audio.json
"""

import base64
import functools
import json
import logging
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, os.getcwd())

from frigate.const import AUDIO_SAMPLE_RATE, UPDATE_AUDIO_ACTIVITY  # noqa: E402
from frigate.events.audio import AudioEventMaintainer, AudioTfl  # noqa: E402

SAMPLES = 15600

CONFIGS = {
    # the defaults of AudioConfig
    "default": {
        "min_volume": 500,
        "listen": ["bark", "fire_alarm", "speech", "yell"],
        "filters": {},
        "labelmap": {},
    },
    # everything the cases make the model hear, with some thresholds
    "wide": {
        "min_volume": 0,
        "listen": [
            "aircraft",
            "beep",
            "keyboard",
            "music",
            "noise",
            "silence",
            "sine_wave",
            "sound_effect",
            "speech",
            "static",
            "synthesizer",
            "white_noise",
        ],
        "filters": {
            "aircraft": {"threshold": 0.5},
            "noise": {"threshold": 0.5},
            "silence": {"threshold": 0.5},
            "sine_wave": {"threshold": 0.95},
            "static": {"threshold": 0.5},
            "white_noise": {"threshold": 0.55},
        },
        "labelmap": {},
    },
    # overrides that group classes under one label, and rename one
    "remap": {
        "min_volume": 200,
        "listen": ["tone", "hiss", "silence"],
        "filters": {"tone": {"threshold": 0.6}, "hiss": {"threshold": 0.5}},
        "labelmap": {"475": "tone", "495": "tone", "507": "hiss", "514": "hiss"},
    },
}


def pcm(signal: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.clip(signal, -1, 1) * 32767), -32768, 32767).astype(
        np.int16
    )


def cases() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(20261206)
    t = np.arange(SAMPLES) / AUDIO_SAMPLE_RATE
    f0 = 140 + 30 * np.sin(2 * np.pi * 3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / AUDIO_SAMPLE_RATE
    voiced = sum(np.sin(k * phase) / k for k in range(1, 20))

    return [
        ("silence", pcm(np.zeros(SAMPLES))),
        ("quiet_noise", pcm(rng.uniform(-0.005, 0.005, SAMPLES))),
        ("sine_440", pcm(0.5 * np.sin(2 * np.pi * 440 * t))),
        ("sine_1000", pcm(0.5 * np.sin(2 * np.pi * 1000 * t))),
        ("white_noise", pcm(rng.uniform(-0.1, 0.1, SAMPLES))),
        ("voiced", pcm(0.3 * voiced * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)))),
        ("loud_noise", pcm(rng.uniform(-0.9, 0.9, SAMPLES))),
    ]


def run_detector(name: str, config: dict, audio: np.ndarray) -> dict:
    """What AudioEventMaintainer.detect_audio published for one chunk."""
    labelmap = {int(k): v for k, v in config["labelmap"].items()}
    camera = SimpleNamespace(
        name="front",
        audio=SimpleNamespace(
            enabled=True,
            min_volume=config["min_volume"],
            listen=config["listen"],
            filters=config["filters"],
            labelmap=labelmap,
        ),
        audio_transcription=SimpleNamespace(live_enabled=False),
    )
    maintainer = SimpleNamespace(
        camera_config=camera,
        stop_event=threading.Event(),
        camera_stop_event=threading.Event(),
        metrics=SimpleNamespace(
            audio_rms=SimpleNamespace(), audio_dBFS=SimpleNamespace()
        ),
        detector=AudioTfl(threading.Event(), 1, labelmap),
        logger=logging.getLogger("audio"),
        requestor=MagicMock(),
        detection_publisher=MagicMock(),
        transcription_processor=None,
    )
    maintainer.calculate_audio_levels = functools.partial(
        AudioEventMaintainer.calculate_audio_levels, maintainer
    )
    heard = maintainer.detector.detect((audio / 32768.0).astype(np.float32))
    AudioEventMaintainer.detect_audio(maintainer, audio)

    published = maintainer.detection_publisher.publish.call_args_list
    activity = [
        call.args[1]["front"]["detections"]
        for call in maintainer.requestor.send_data.call_args_list
        if call.args[0] == UPDATE_AUDIO_ACTIVITY
    ]
    rms = maintainer.metrics.audio_rms.value
    return {
        "rms": rms,
        "dbfs": maintainer.metrics.audio_dBFS.value,
        "heard": [[label, score] for label, score, _ in heard]
        if rms >= config["min_volume"]
        else [],
        "published": published[0].args[0][3] if published else None,
        "activity": [[label, score] for label, score in activity[0]],
    }


def main() -> None:
    output = sys.argv[1]
    tflite = AudioTfl(threading.Event(), 1)
    interpreter = tflite.interpreter
    fixture_cases = []

    for name, audio in cases():
        interpreter.set_tensor(
            tflite.tensor_input_details[0]["index"],
            (audio / 32768.0).astype(np.float32),
        )
        interpreter.invoke()
        scores = interpreter.get_tensor(tflite.tensor_output_details[0]["index"])[0]
        # the int8 model's scores are steps of 1/256, stored as those steps
        steps = np.rint(scores * 256).astype(int)
        assert np.array_equal(steps / 256, scores), "scores are not steps of 1/256"

        results = {
            key: run_detector(key, config, audio) for key, config in CONFIGS.items()
        }
        first = next(iter(results.values()))
        fixture_cases.append(
            {
                "name": name,
                "pcm": base64.b64encode(audio.astype("<i2").tobytes()).decode(),
                "score_steps": steps.tolist(),
                "rms": first["rms"],
                "dbfs": first["dbfs"],
                "results": {
                    key: {k: v for k, v in result.items() if k not in ("rms", "dbfs")}
                    for key, result in results.items()
                },
            }
        )
        top = np.argsort(-scores)[:3]
        print(name, [(int(i), round(float(scores[i]), 3)) for i in top])

    # a case per line keeps the file small and its diffs readable
    with open(output, "w") as f:
        f.write('{\n"configs": ' + json.dumps(CONFIGS) + ',\n"cases": [\n')
        f.write(",\n".join(json.dumps(case) for case in fixture_cases))
        f.write("\n]\n}\n")


if __name__ == "__main__":
    main()
