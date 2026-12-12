"""Record VOD parity fixtures from nginx-vod-module, as Frigate's nginx ran it.

The Rust VOD packager is not a copy of nginx-vod, but `vod_parity.rs` holds
it to the same timeline and the same frames served for the same mapping JSON.
This makes small synthetic recordings with ffmpeg, writes mapping JSON shaped
like the ones `frigate/api/media.py` builds, serves them through the nginx of
a Frigate image from before nginx was replaced, and stores every response.

Run it on the host from the checkout's root, with ffmpeg, ffprobe and docker:

    python3 rust/frigate-stream/tests/gen_vod_fixtures.py frigate:latest-cuda

No camera content is involved: the pictures are ffmpeg test patterns.
"""

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fixtures", "vod")
MEDIA = os.path.join(OUT, "media")
MAPPINGS = os.path.join(OUT, "mappings")
GOLDEN = os.path.join(OUT, "golden")

# where the container sees the fixtures; mapping paths use it
CONTAINER_ROOT = "/fixtures"

# the vod directives of docker/main/rootfs/usr/local/nginx/conf/nginx.conf
NGINX_CONF = """
daemon off;
master_process off;
error_log stderr warn;
pid /tmp/nginx-vod.pid;
events { worker_connections 64; }
http {
    access_log off;
    client_body_temp_path /tmp/nginx_body;
    proxy_temp_path /tmp/nginx_proxy;
    fastcgi_temp_path /tmp/nginx_fastcgi;
    uwsgi_temp_path /tmp/nginx_uwsgi;
    scgi_temp_path /tmp/nginx_scgi;
    server {
        listen 127.0.0.1:8081;
        location / {
            root /fixtures/mappings;
            default_type application/json;
        }
    }
    server {
        listen 8080;
        vod_base_url '';
        vod_segments_base_url '';
        vod_mode mapped;
        vod_max_mapping_response_size 1m;
        vod_upstream_location /api;
        vod_align_segments_to_key_frames on;
        vod_manifest_segment_durations_mode accurate;
        vod_ignore_edit_list on;
        vod_bootstrap_segment_durations 1000;
        vod_bootstrap_segment_durations 2000;
        vod_bootstrap_segment_durations 4000;
        vod_segment_duration 10000;
        vod_hls_mpegts_align_frames off;
        vod_hls_mpegts_interleave_frames on;

        # vod reads mappings only from a proxied upstream, like the API
        location /api/vod/ {
            proxy_pass http://127.0.0.1:8081/;
        }

        location /vod/ {
            vod hls;
            vod_hls_container_format fmp4;
            vod_hls_version 6;
        }
    }
}
"""


def run(*args: str) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def ffmpeg(name: str, *args: str) -> None:
    path = os.path.join(MEDIA, name)
    run("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args, path)


def make_media() -> None:
    """Recordings shaped like Frigate's: short files, low resolution, test patterns."""
    os.makedirs(MEDIA, exist_ok=True)
    video = "testsrc2=size=96x64:rate={rate}"
    tone = "sine=frequency=440:sample_rate={rate}"
    h264 = [
        "-c:v", "libx264", "-preset", "veryfast", "-b:v", "24k",
        "-pix_fmt", "yuv420p", "-bf", "0", "-video_track_timescale", "90000",
    ]
    aac = ["-c:a", "aac", "-b:a", "16k", "-ac", "1"]

    # four consecutive 10 s segments of one camera, as the recorder writes them
    for i in range(4):
        ffmpeg(
            f"a{i}.mp4",
            "-f", "lavfi", "-i", video.format(rate=15),
            "-f", "lavfi", "-i", tone.format(rate=16000),
            "-t", "10", *h264, "-g", "30", *aac,
        )

    # video only, with keyframes at uneven times
    ffmpeg(
        "b.mp4",
        "-f", "lavfi", "-i", video.format(rate=20),
        "-t", "12.35", *h264, "-g", "1000", "-sc_threshold", "0",
        "-force_key_frames", "0,1.3,2.1,5.0,8.7,9.2",
    )

    # H.265 with 8 kHz audio
    ffmpeg(
        "c.mp4",
        "-f", "lavfi", "-i", video.format(rate=15),
        "-f", "lavfi", "-i", tone.format(rate=8000),
        "-t", "10", "-c:v", "libx265", "-preset", "veryfast", "-b:v", "24k",
        "-x265-params", "log-level=error:keyint=30:min-keyint=30:bframes=0",
        "-tag:v", "hvc1", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000",
        *aac,
    )

    # ffmpeg's own defaults: B-frames, edit lists, stereo 44.1 kHz
    ffmpeg(
        "d.mp4",
        "-f", "lavfi", "-i", video.format(rate=25),
        "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=44100",
        "-t", "6", "-c:v", "libx264", "-preset", "veryfast", "-b:v", "24k",
        "-pix_fmt", "yuv420p", "-g", "25", "-bf", "2",
        "-c:a", "aac", "-b:a", "24k", "-ac", "2",
    )

    # audio that stops 6 s before the video does
    ffmpeg(
        "e.mp4",
        "-f", "lavfi", "-i", video.format(rate=15),
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=4",
        *h264, "-g", "30", *aac, "-t", "10",
    )

    # a sub stream at a smaller size
    ffmpeg(
        "s0.mp4",
        "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=5",
        "-f", "lavfi", "-i", tone.format(rate=16000),
        "-t", "10", *h264, "-g", "10", *aac,
    )


def probe(name: str) -> dict:
    """Duration, keyframe offsets and audio length, as Frigate stores them."""
    path = os.path.join(MEDIA, name)
    duration = float(
        run("ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", path).strip()
    )
    packets = run(
        "ffprobe", "-v", "error", "-show_entries",
        "packet=codec_type,stream_index,pts_time,duration_time,flags",
        "-of", "csv=p=0", path,
    )
    # frigate.util.media.parse_playback_index
    keyframes: list[int] = []
    audio = 0.0
    for line in packets.strip().splitlines():
        codec_type, _, ts, dur, flags = line.strip().split(",")[:5]
        if codec_type == "video" and "K" in flags:
            keyframes.append(int(float(ts) * 1000))
        elif codec_type == "audio":
            audio += float(dur)
    return {"duration": duration, "keyframes": keyframes, "audio": audio or None}


def clip(name: str, info: dict, start_ms: int = 0, end_ms: int | None = None,
         index: bool = True) -> tuple[dict, int]:
    """One mapping clip for [start_ms, end_ms) of a file, like plan_clip."""
    duration = int(info["duration"] * 1000)
    clip_from = None

    if start_ms > 0:
        # snapped back to the keyframe before, as plan_clip does
        clip_from = max(k for k in info["keyframes"] if k <= start_ms)
        duration -= clip_from

    if end_ms is not None:
        duration -= int(info["duration"] * 1000) - end_ms

    out: dict = {"type": "source", "path": f"{CONTAINER_ROOT}/media/{name}"}

    if clip_from is not None:
        out["clipFrom"] = clip_from

    begin = clip_from or 0
    relative = [k - begin for k in info["keyframes"] if begin <= k < begin + duration]

    if index and len(relative) >= 2:
        if relative[0] > 0:
            out["firstKeyFrameOffset"] = relative[0]
        out["keyFrameDurations"] = [b - a for a, b in zip(relative, relative[1:])]
    else:
        out["keyFrameDurations"] = [duration]

    return out, duration


def mapping(clips: list[tuple[dict, int]], discontinuity: bool = False,
            initial_clip_index: bool = False, video_only: bool = False) -> dict:
    if video_only:
        for c, _ in clips:
            c["tracks"] = "v"

    out = {
        "cache": True,
        "discontinuity": discontinuity,
        "consistentSequenceMediaInfo": True,
        "durations": [d for _, d in clips],
        "sequences": [{"clips": [c for c, _ in clips]}],
    }

    if initial_clip_index:
        out["initialClipIndex"] = 1

    return out


def make_mappings() -> list[str]:
    os.makedirs(MAPPINGS, exist_ok=True)
    names = ["a0.mp4", "a1.mp4", "a2.mp4", "a3.mp4", "b.mp4", "c.mp4",
             "d.mp4", "e.mp4", "s0.mp4"]
    info = {name: probe(name) for name in names}

    cases = {
        "single_whole": mapping([clip("a0.mp4", info["a0.mp4"], index=False)]),
        "single_kf": mapping([clip("a0.mp4", info["a0.mp4"])]),
        "clip_from": mapping([clip("a1.mp4", info["a1.mp4"], start_ms=4500)]),
        "continuous": mapping(
            [clip("a0.mp4", info["a0.mp4"], start_ms=3100)]
            + [clip(f"a{i}.mp4", info[f"a{i}.mp4"]) for i in (1, 2)]
            + [clip("a3.mp4", info["a3.mp4"], end_ms=6500)]
        ),
        "continuous_whole": mapping(
            [clip(f"a{i}.mp4", info[f"a{i}.mp4"], index=False) for i in range(4)]
        ),
        "forced_discontinuity": mapping(
            [clip(f"a{i}.mp4", info[f"a{i}.mp4"]) for i in range(3)],
            discontinuity=True,
        ),
        "mixed_codec": mapping(
            [clip("a0.mp4", info["a0.mp4"]), clip("c.mp4", info["c.mp4"]),
             clip("a1.mp4", info["a1.mp4"])],
            discontinuity=True, initial_clip_index=True,
        ),
        "mixed_audio": mapping(
            [clip("a0.mp4", info["a0.mp4"]), clip("b.mp4", info["b.mp4"])],
            video_only=True,
        ),
        "sub_main": mapping(
            [clip("s0.mp4", info["s0.mp4"]), clip("a1.mp4", info["a1.mp4"])],
            discontinuity=True, initial_clip_index=True,
        ),
        "no_audio": mapping([clip("b.mp4", info["b.mp4"])]),
        "no_audio_clip_from": mapping([clip("b.mp4", info["b.mp4"], start_ms=5600)]),
        "bframes": mapping([clip("d.mp4", info["d.mp4"])]),
        "hevc": mapping([clip("c.mp4", info["c.mp4"], start_ms=2500)]),
        "short_audio": mapping([clip("e.mp4", info["e.mp4"])]),
    }

    for name, content in cases.items():
        with open(os.path.join(MAPPINGS, name), "w") as f:
            json.dump(content, f, indent=1)

    return list(cases)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fetch(port: int, path: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}") as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), b""


def record(image: str, cases: list[str]) -> None:
    conf = os.path.join(OUT, "nginx.conf")
    with open(conf, "w") as f:
        f.write(NGINX_CONF)

    port = free_port()
    container = subprocess.run(
        ["docker", "run", "-d", "--rm", "-p", f"127.0.0.1:{port}:8080",
         "-v", f"{OUT}:{CONTAINER_ROOT}:ro", "--entrypoint",
         "/usr/local/nginx/sbin/nginx", image, "-c", f"{CONTAINER_ROOT}/nginx.conf"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()

    try:
        for _ in range(50):
            try:
                fetch(port, "/")
                break
            except OSError:
                time.sleep(0.1)

        shutil.rmtree(GOLDEN, ignore_errors=True)
        responses: dict[str, dict] = {}

        for case in cases:
            base = f"/vod/{case}"
            os.makedirs(os.path.join(GOLDEN, case), exist_ok=True)
            queue = ["master.m3u8"]
            seen: set[str] = set()

            while queue:
                name = queue.pop(0)
                if name in seen:
                    continue
                seen.add(name)
                status, content_type, body = fetch(port, f"{base}/{name}")
                responses[f"{case}/{name}"] = {
                    "status": status,
                    "content_type": content_type,
                    "sha256": hashlib.sha256(body).hexdigest(),
                }

                if status != 200:
                    continue

                with open(os.path.join(GOLDEN, case, name), "wb") as f:
                    f.write(body)

                if name.endswith(".m3u8"):
                    text = body.decode()
                    queue += re.findall(r'URI="([^"]+)"', text)
                    queue += [
                        line for line in text.splitlines()
                        if line and not line.startswith("#")
                    ]

            # requests past the end and malformed names
            for name in ("seg-999-v1-a1-x3.m4s", "init-c99-v1-x3.mp4", "nothing.txt"):
                status, content_type, _ = fetch(port, f"{base}/{name}")
                responses[f"{case}/{name}"] = {
                    "status": status, "content_type": content_type, "sha256": None,
                }

        with open(os.path.join(GOLDEN, "responses.json"), "w") as f:
            json.dump(responses, f, indent=1, sort_keys=True)
    finally:
        logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True)
        subprocess.run(["docker", "kill", container], capture_output=True)
        with open(os.path.join(GOLDEN, "nginx.log"), "w") as f:
            f.write(logs.stdout + logs.stderr)


def main() -> None:
    image = sys.argv[1] if len(sys.argv) > 1 else "frigate:latest-cuda"
    make_media()
    cases = make_mappings()
    record(image, cases)
    print(f"recorded {len(cases)} cases in {GOLDEN}")


if __name__ == "__main__":
    main()
