"""Record parity fixtures for the GenAI live transcription helpers.

The Rust GenAI transcriber must reproduce what `frigate.util.audio` and the
live GenAI path in `frigate.data_processing.real_time.audio_transcription`
did: transcript cleaning, overlap stitching, language resolution, the WAV
container and the float32 RMS of the silence gate. This runs those helpers on
fixed and generated inputs and stores inputs and results as JSON.

It needs numpy, peewee and pathvalidate (what `frigate.util.audio` imports),
and runs from the root of a checkout that still has the Python helpers:

    python3 rust/frigate-stream/tests/gen_genai_fixtures.py \
        rust/frigate-stream/tests/fixtures/genai.json
"""

import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from frigate.util.audio import (  # noqa: E402
    clean_transcript,
    pcm16_to_wav,
    resolve_language,
    stitch_transcripts,
)

MASK = (1 << 64) - 1


def lcg_samples(seed: int, count: int, shift: int) -> np.ndarray:
    """Pseudo-random int16 samples the Rust test regenerates bit for bit."""
    state = seed
    out = np.empty(count, dtype=np.int16)

    for i in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK
        value = (state >> 48) & 0xFFFF
        value = value - 0x10000 if value >= 0x8000 else value
        out[i] = value >> shift

    return out


def window_rms(window: np.ndarray) -> float:
    # exactly the gate in __process_audio_genai
    window_as_float = window.astype(np.float32)
    return float(np.sqrt(np.mean(np.absolute(np.square(window_as_float)))))


CLEAN_INPUTS = [
    None,
    "",
    "   ",
    "hello",
    "  hello   there \n friend  ",
    "language English<asr_text>Yeah, that works.",
    "language English<asr_text>",
    "<asr_text>",
    "a<b>c<d>e",
    "text before</asr_text> after",
    "keep this<|endoftext|>",
    "<|startoftranscript|>hello<|endoftext|>",
    "<>empty tag",
    "unclosed <tag and text",
    "x < y > z",
    "x <y <z> w",
    "a </b> <c> d",
    "lone > bracket",
    "nested <<a>> tags",
    "tail <",
    "<|x|> <y> z </w>",
    "tab\tsep\x0bvt\x0cff\x1cfs\x1dgs\x1ers\x1fus\x85nel\xa0nbsp　ideo",
    "unicode <tag>Straße Σίσυφος ﬁne",
]

STITCH_CASES = [
    ("the quick brown", "brown fox jumps"),
    ("and then the quick brown", "the quick brown fox"),
    ("hello there", "general kenobi"),
    ("the quick brown fox", "brown fox"),
    ("", "first words"),
    ("already here", ""),
    ("  spaced   out  ", "out again"),
    ("this is just gonna be a fun time", "It's gonna be a fun time."),
    (
        "well anyway one two three four five six",
        "one two three four five six seven",
    ),
    ("a b c fun time", "fun time fun time"),
    ("go go go", "go go go"),
    ("Yeah. this is Jessica.", "This is just gonna be fun."),
    ("the cat sat on a mat", "a dog barked"),
    ("Work.", "work hard"),
    ("... ok", "!!! ok then"),
    ("he said ...", "... and left"),
    ("die Straße", "STRASSE ist lang"),
    ("ΣΊΣΥΦΟΣ", "σίσυφος rolls"),
    ("the ﬁle", "FILE saved"),
    ("one\x1ctwo", "two three"),
    ("a", "a"),
    ("a b", "b"),
    ("x y z", "q x y"),
]

VOCAB = ["the", "The", "cat", "cat.", "Cat,", "sat", "on", "a", "mat", "mat!", "-", "..."]

LANGUAGES = [None, "", "auto", "en", "de", "AUTO"]


def main(path: str) -> None:
    rng = random.Random(7)
    stitch = [list(case) for case in STITCH_CASES]

    # random sequences from a tiny vocabulary hit the revise and tie-break paths
    for _ in range(400):
        committed = " ".join(rng.choice(VOCAB) for _ in range(rng.randint(0, 22)))
        incoming = " ".join(rng.choice(VOCAB) for _ in range(rng.randint(0, 22)))
        stitch.append([committed, incoming])

    rms = []

    for seed, count, shift in [
        (1, 31200, 0),
        (2, 31200, 4),
        (3, 31200, 8),
        (4, 31200, 12),
        (5, 31200, 15),
        (6, 7, 0),
        (7, 129, 3),
        (8, 15600, 6),
        (9, 1000, 9),
    ]:
        rms.append(
            {
                "seed": seed,
                "count": count,
                "shift": shift,
                "rms": window_rms(lcg_samples(seed, count, shift)),
            }
        )

    fixture = {
        "clean": [[text, clean_transcript(text)] for text in CLEAN_INPUTS],
        "stitch": [
            [committed, incoming, stitch_transcripts(committed, incoming)]
            for committed, incoming in stitch
        ],
        "language": [[lang, resolve_language(lang)] for lang in LANGUAGES],
        "wav": [
            {
                # sample i is start + step * i
                "start": -1000,
                "step": 1,
                "count": 2000,
                "rate": 16000,
                "wav": pcm16_to_wav(np.arange(-1000, 1000, dtype=np.int16)).hex(),
            },
            {
                "start": 0,
                "step": 0,
                "count": 4,
                "rate": 8000,
                "wav": pcm16_to_wav(np.zeros(4, np.int16), 8000).hex(),
            },
        ],
        "rms": rms,
    }

    with open(path, "w") as f:
        json.dump(fixture, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
