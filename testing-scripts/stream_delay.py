"""Compare a fresh camera RTSP feed with the existing slim-deps restream.

Run on the Docker host with the delayed stream still playing:
docker exec -i frigate python3 -B -u - room_main --passive < stream_delay.py

Omitting --passive opens a second connection to the camera, which can
interrupt an existing stream on cameras with connection limits. No decoding, recording, configuration changes or restarts.
"""

import argparse
import ctypes as c
import hashlib
import http.client
import json
import logging
import multiprocessing
import os
import resource
import signal
import socket
import statistics
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlsplit


def _urls(name: str) -> tuple[str, str]:
    from ruamel.yaml import YAML

    sys.path.insert(0, "/opt/frigate")
    from frigate.util.env import candidate_env_vars, substitute_frigate_vars

    path = Path(os.getenv("CONFIG_FILE", "/config/config.yml"))
    if not path.exists():
        path = path.with_suffix(".yaml" if path.suffix == ".yml" else ".yml")
    config = YAML(typ="safe").load(path)
    section = config.get("restream") or config.get("go2rtc") or {}
    source = section.get("streams", {}).get(name)
    if isinstance(source, list) and len(source) == 1:
        source = source[0]
    if not isinstance(source, str):
        sys.exit("Specify a configured stream name with one RTSP source.")
    rtsp = section.get("rtsp") or {}
    with candidate_env_vars(config.get("environment_vars")):
        direct = substitute_frigate_vars(source).removeprefix("ffmpeg:").split("#")[0]
        if not direct.startswith("rtsp://"):
            sys.exit("This comparison needs a direct RTSP camera source.")
        auth = ""
        if rtsp.get("username") is not None and rtsp.get("password") is not None:
            user, password = (
                quote(substitute_frigate_vars(str(rtsp[key])), safe="")
                for key in ("username", "password")
            )
            auth = f"{user}:{password}@"
    port = int(str(rtsp.get("listen", ":8554")).rsplit(":", 1)[-1])
    return direct, f"rtsp://{auth}127.0.0.1:{port}/{quote(name, safe='')}"


_STATS = Path("/dev/shm/frigate_stream.json")


def _socket_ids(pid: int) -> set[str]:
    """Collect socket inodes without requesting extra container privileges."""
    sockets = set()
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            link = os.readlink(fd)
        except FileNotFoundError:
            continue
        if link.startswith("socket:["):
            sockets.add(link[8:-1])
    return sockets


def _queues(pid: int, endpoints: set[tuple[str, int]]) -> tuple[dict[str, int], str]:
    """Prefer producer ownership. Label any endpoint-only match explicitly."""
    try:
        owned = _socket_ids(pid)
    except PermissionError:
        owned = None
    queues = {}
    seen_table = False
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            rows = table.read_text().splitlines()[1:]
        except FileNotFoundError:
            continue
        seen_table = True
        for line in rows:
            fields = line.split()
            if fields[3] != "01":
                continue
            host, port = fields[2].split(":")
            if (host, int(port, 16)) in endpoints:
                queues[fields[9]] = int(fields[4].split(":")[1], 16)
    if not seen_table:
        return {}, "TCP tables unavailable"
    if not queues:
        return {}, "no established TCP socket to configured camera address and port"
    if owned is None:
        return (
            queues,
            "process FD access denied, matching by endpoint only (owner unverified)",
        )
    matched = {key: value for key, value in queues.items() if key in owned}
    if not matched:
        return {}, "camera endpoint found but no socket belongs to the stream process"
    return matched, "verified stream process"


def _passive(name: str, url: str, seconds: int) -> int:
    """Observe the running producer without creating any media consumers."""
    target = urlsplit(url)
    endpoints = set()
    try:
        for family, _, _, _, addr in socket.getaddrinfo(
            target.hostname, target.port or 554, type=socket.SOCK_STREAM
        ):
            packed = socket.inet_pton(family, addr[0])
            # Linux prints each 32-bit word in host byte order.
            host = "".join(
                f"{int.from_bytes(packed[i : i + 4], sys.byteorder):08X}"
                for i in range(0, len(packed), 4)
            )
            endpoints.add((host, addr[1]))
            if family == socket.AF_INET:
                # A dual-stack socket can appear in tcp6 for an IPv4 camera.
                prefix = (
                    "0000000000000000"
                    + f"{int.from_bytes(bytes.fromhex('0000ffff'), sys.byteorder):08X}"
                )
                endpoints.add((prefix + host, addr[1]))
    except OSError:
        print("Camera address unavailable for socket matching")
        return 1
    print("Passive sample. No new RTSP connections.")
    start = time.monotonic()
    previous = None
    samples = []
    totals = []
    for i in range(seconds + 1):
        time.sleep(max(0, start + i - time.monotonic()))
        try:
            stats = json.loads(_STATS.read_bytes())
            stream = stats["streams"][name]
            pid = int(stats["pid"])
            count = int(stream["bytes"])
            online = bool(stream["online"])
            reconnects = int(stream["reconnects"])
        except (OSError, ValueError, TypeError, KeyError):
            print(f"+{i}s stream stats unavailable")
            continue
        try:
            queues, source = _queues(pid, endpoints)
        except PermissionError:
            queues, source = {}, "TCP table access denied"
        except OSError as error:
            queues, source = {}, f"socket lookup failed (errno {error.errno})"
        consumers = stream.get("consumers")
        state = (pid, online, reconnects, set(queues), source, consumers)
        if previous is None or previous[4] != source:
            print(f"Socket lookup: {source}")
        if previous != state or i % 10 == 0:
            print(
                f"+{i}s online {online}, reconnects {reconnects}, "
                f"consumers {consumers}, matching TCP sockets {len(queues)}, "
                f"received {count} bytes"
            )
            if ingest := stream.get("ingest"):
                print("Native ingest (ms)", json.dumps(ingest, sort_keys=True))
        if previous and previous[3] and state[3] and previous[3] != state[3]:
            print("Camera socket set changed")
        previous = state
        totals.append((pid, count, time.monotonic()))
        if online and len(queues) == 1:
            samples.extend(queues.values())
    rate = None
    if len(totals) >= 2:
        first, last = totals[0], totals[-1]
        if first[0] == last[0] and last[1] > first[1]:
            rate = (last[1] - first[1]) / (last[2] - first[2])
            print(f"Average media rate {rate * 8 / 1e6:.2f} Mbit/s")
    if not samples:
        print(
            "No single matching TCP queue to measure. A missing measurement does not mean an empty queue."
        )
        return 1
    median = statistics.median(samples)
    print(
        f"TCP receive queue, {len(samples)} samples, median {median:.0f} bytes, peak {max(samples)} bytes"
    )
    if rate:
        print(
            f"Median queued bytes at average media rate represent about {median / rate:.3f} s"
        )
    return 0


def _status(name: str) -> tuple[int, int] | None:
    marker = None
    try:
        stats = json.loads(_STATS.read_bytes())
        stream = stats["streams"][name]
        pid = int(stats["pid"])
        marker = pid, int(stream["reconnects"])
        started = int(
            Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        )
        age = time.clock_gettime(time.CLOCK_BOOTTIME) - started / os.sysconf(
            "SC_CLK_TCK"
        )
        print(
            f"Stream process age {age / 3600:.2f} h, "
            f"online {bool(stream['online'])}, consumers {int(stream['consumers'])}, "
            f"reconnects in past hour {int(stream['reconnects'])}"
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        print("Stream statistics unavailable")
    conn = http.client.HTTPConnection("127.0.0.1", 1984, timeout=3)
    try:
        conn.request("GET", "/api/streams")
        data = json.load(conn.getresponse())[name]
        # Report roles without printing RTSP peers' addresses or camera names.
        roles = Counter(
            item["format_name"].split()[0] for item in data.get("consumers") or []
        )
        print("Active consumers", dict(roles))
        url = data["producers"][0]["url"]
        if url.startswith("rtsp://"):
            print("Producer reports native RTSP")
        elif " -i " in url:
            print("Producer reports an FFmpeg relay")
        else:
            print("Producer type unknown")
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ):
        print("Producer details unavailable")
    finally:
        conn.close()
    return marker


# Public structure prefixes for the bundled FFmpeg 9 ABI. Calling libavformat
# directly keeps credentials out of argv and timestamps reads before buffering
# by command-line output or stream analysis.
class _Stream(c.Structure):
    _fields_ = [
        ("av_class", c.c_void_p),
        ("index", c.c_int),
        ("id", c.c_int),
        ("codecpar", c.POINTER(c.c_int)),
        ("private", c.c_void_p),
        ("num", c.c_int),
        ("den", c.c_int),
    ]


class _Context(c.Structure):
    _fields_ = [
        ("pointers", c.c_void_p * 5),
        ("flags", c.c_int),
        ("count", c.c_uint),
        ("streams", c.POINTER(c.POINTER(_Stream))),
    ]


class _Packet(c.Structure):
    _fields_ = [
        ("buf", c.c_void_p),
        ("pts", c.c_int64),
        ("dts", c.c_int64),
        ("data", c.c_void_p),
        ("size", c.c_int),
        ("index", c.c_int),
    ]


def _read(url: str, seconds: int) -> tuple[list, list]:
    libs = sorted(Path("/usr/lib/ffmpeg").glob("*/lib/libavformat.so.63*"))
    # The stream binary has its own library search path. Python may lack it.
    if libs:
        for name in ("avutil", "swresample", "swscale", "avcodec"):
            paths = sorted(libs[0].parent.glob(f"lib{name}.so.*"))
            if paths:
                c.CDLL(str(paths[0]))
    av = c.CDLL(str(libs[0]) if libs else "libavformat.so.63")
    if av.avformat_version() >> 16 != 63 or av.avcodec_version() >> 16 != 63:
        raise RuntimeError
    av.av_log_set_level(-8)
    av.av_packet_alloc.restype = c.POINTER(_Packet)
    ctx = c.POINTER(_Context)()
    opts = c.c_void_p()
    av.av_dict_set(c.byref(opts), b"rtsp_transport", b"tcp", 0)
    av.av_dict_set(c.byref(opts), b"timeout", b"5000000", 0)
    result = av.avformat_open_input(c.byref(ctx), url.encode(), None, c.byref(opts))
    av.av_dict_free(c.byref(opts))
    if result < 0:
        raise ConnectionError
    packet = av.av_packet_alloc()
    tracks = ([], [])
    try:
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            if av.av_read_frame(ctx, packet) < 0:
                raise ConnectionError
            now = time.monotonic()
            p = packet.contents
            stream = ctx.contents.streams[p.index].contents
            kind = stream.codecpar[0]
            # Ignore cached startup GOPs. Hash the tail to tolerate different
            # parameter sets and start codes prepended by the two RTSP servers.
            if kind in (0, 1) and now - start >= 3:
                digest = None
                if kind == 0 and p.size >= 256:
                    digest = hashlib.blake2s(
                        c.string_at(p.data + p.size - 256, 256)
                    ).digest()
                pts = None if p.pts == -(1 << 63) else p.pts * stream.num / stream.den
                tracks[kind].append((now, pts, digest))
            av.av_packet_unref(packet)
    finally:
        av.av_packet_free(c.byref(packet))
        av.avformat_close_input(c.byref(ctx))
    return tracks


def _worker(url: str, seconds: int, pipe) -> None:
    # Bound even a stalled RTSP handshake. Never forward raw library errors.
    signal.alarm(seconds + 15)
    try:
        pipe.send(_read(url, seconds))
    except ConnectionError:
        pipe.send(
            "RTSP failed. Check credentials, stream availability and session limits."
        )
    except (OSError, AttributeError, RuntimeError):
        pipe.send("Could not load the bundled FFmpeg 9 libraries.")
    finally:
        pipe.close()


def _describe(label: str, tracks: tuple[list, list]) -> dict[bytes, float]:
    for kind, samples in zip(("video", "audio"), tracks):
        if len(samples) < 2:
            print(f"{label} {kind} unavailable")
            continue
        times = [t for t, _, _ in samples]
        gap = max(b - a for a, b in zip(times, times[1:]))
        offsets = [pts - t for t, pts, _ in samples if pts is not None]
        message = f"{label} {kind} {len(times)} packets, max gap {gap * 1000:.0f} ms"
        if len(offsets) >= 10:
            n = len(offsets) // 5
            skew = statistics.median(offsets[-n:]) - statistics.median(offsets[:n])
            message += f", PTS minus arrival change {skew * 1000:+.1f} ms"
        print(message)
    counts = Counter(h for _, _, h in tracks[0])
    return {h: t for t, _, h in tracks[0] if h and counts[h] == 1}


def _compare(camera: dict, relay: dict) -> int:
    matches = sorted(
        (camera[h], relay[h] - camera[h]) for h in camera.keys() & relay.keys()
    )
    if len(matches) < 10 or matches[-1][0] - matches[0][0] < 2:
        print(
            "Inconclusive. Too few unique matches. Check for transcoding or different feeds."
        )
        return 1
    delays = [d * 1000 for _, d in matches]
    deciles = statistics.quantiles(delays, n=10, method="inclusive")
    print(
        f"{len(matches)} matched video packets over {matches[-1][0] - matches[0][0]:.1f} s"
    )
    print(
        f"Frigate minus fresh camera, ms (positive means Frigate arrived later)\n"
        f"p10 {deciles[0]:+.1f}   median {statistics.median(delays):+.1f}   p90 {deciles[-1]:+.1f}"
    )
    return 0


def main() -> int:
    """Sample both feeds concurrently and report relative delivery time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", help="Configured restream name")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument(
        "--passive",
        action="store_true",
        help="Sample existing TCP queues and stream counters only",
    )
    args = parser.parse_args()
    if not 15 <= args.seconds <= 300:
        parser.error("Use 15 to 300 seconds")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    try:
        urls = _urls(args.stream)
    except Exception:
        sys.exit(
            "Cannot read stream configuration. Run inside the slim-deps container and check config substitutions."
        )
    before = _status(args.stream)
    if args.passive:
        return _passive(args.stream, urls[0], args.seconds)
    print(f"Comparing two RTSP connections for {args.seconds} s, excluding first 3 s")
    ctx = multiprocessing.get_context("fork")
    jobs = []
    for url in urls:
        reader, writer = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_worker, args=(url, args.seconds, writer))
        process.start()
        writer.close()
        jobs.append((process, reader))
    results = []
    for label, (process, reader) in zip(("Camera", "Frigate"), jobs):
        try:
            result = reader.recv()
        except EOFError:
            result = "Probe timed out or exited unexpectedly."
        reader.close()
        process.join()
        if isinstance(result, str):
            print(label, result)
            results.append({})
        else:
            results.append(_describe(label, result))
    after = _status(args.stream)
    result = _compare(*results)
    if before and after and before != after:
        print(
            "Process or reconnect counter changed. Matches may exclude the delayed session."
        )
        return 1
    return result


if __name__ == "__main__":
    sys.exit(main())
