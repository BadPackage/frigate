"""Measure Frigate's process footprint from inside the container.

Records, over a window (10 minutes by default):
- every process with its RSS, anonymous RSS, PSS (as root) and average CPU
- ffmpeg and ffprobe processes started during the window, by parent
- API latency (p50/p95) of a few read endpoints on the internal port
- Recordings and ReviewSegment rows written during the window

Only stdlib, and nothing it reads is camera content. Run it in the container:

    ssh <host> 'docker exec -i -u 0 frigate python3 - --minutes 10' \
        < testing-scripts/footprint_baseline.py > baseline.json

A summary goes to stderr, the full result as JSON to stdout.
"""

import argparse
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.request
from collections import Counter

CLK_TCK = os.sysconf("SC_CLK_TCK")
SPAWN_NAMES = ("ffmpeg", "ffprobe")
# uvicorn's internal port; the HTTP server strips the /api prefix before it
API = "http://127.0.0.1:5001"
API_HEADERS = {"remote-user": "anonymous", "remote-role": "admin"}
ENDPOINTS = (
    "/review?limit=100",
    "/events?limit=100",
    "/stats",
    "/config",
)
DB_PATH = "/config/frigate.db"


def read(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="replace")
    except OSError:
        return None


def proc_name(pid: int) -> str:
    cmdline = read(f"/proc/{pid}/cmdline")

    if cmdline:
        return cmdline.replace("\0", " ").strip()[:100]

    return (read(f"/proc/{pid}/comm") or "?").strip()


def cpu_ticks(pid: int) -> int | None:
    stat = read(f"/proc/{pid}/stat")

    if not stat:
        return None

    fields = stat[stat.rfind(")") + 2 :].split()
    return int(fields[11]) + int(fields[12])


def ppid_of(pid: int) -> int | None:
    stat = read(f"/proc/{pid}/stat")

    if not stat:
        return None

    return int(stat[stat.rfind(")") + 2 :].split()[1])


def memory_kb(pid: int) -> tuple[int, int, int | None]:
    """RSS, anonymous RSS and PSS of a process in kB.

    status is readable for every process; smaps_rollup (PSS) needs ptrace
    access, which docker exec lacks unless run as root, so PSS may be None.
    Anonymous RSS leaves out the shared frame buffers every process maps.
    """
    rss = anon = 0

    for line in (read(f"/proc/{pid}/status") or "").splitlines():
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1])
        elif line.startswith("RssAnon:"):
            anon = int(line.split()[1])

    pss = None

    for line in (read(f"/proc/{pid}/smaps_rollup") or "").splitlines():
        if line.startswith("Pss:"):
            pss = int(line.split()[1])

    return rss, anon, pss


def pids() -> set[int]:
    return {int(p) for p in os.listdir("/proc") if p.isdigit()}


def watch_spawns(stop: threading.Event, spawns: list[dict]) -> None:
    """Poll /proc for new ffmpeg/ffprobe processes.

    Polling every 20 ms can miss a process that lives shorter than that, so
    the count is a lower bound; an ffprobe of a segment runs longer.
    """
    seen = pids()

    while not stop.wait(0.02):
        current = pids()

        for pid in current - seen:
            comm = (read(f"/proc/{pid}/comm") or "").strip()

            if comm not in SPAWN_NAMES:
                continue

            ppid = ppid_of(pid)
            spawns.append(
                {
                    "time": time.time(),
                    "name": comm,
                    "parent": proc_name(ppid) if ppid else "?",
                }
            )

        seen = current


def check_api() -> None:
    """Exit before the window starts if an endpoint does not answer."""
    for endpoint in ENDPOINTS:
        request = urllib.request.Request(API + endpoint, headers=API_HEADERS)

        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                response.read()
        except OSError as err:
            sys.exit(f"{API}{endpoint}: {err}")


def measure_api(stop: threading.Event, samples: dict[str, list[float]]) -> None:
    while True:
        for endpoint in ENDPOINTS:
            request = urllib.request.Request(API + endpoint, headers=API_HEADERS)
            start = time.perf_counter()

            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    response.read()
            except OSError as err:
                print(f"{endpoint}: {err}", file=sys.stderr)
                continue

            samples[endpoint].append((time.perf_counter() - start) * 1000)

        if stop.wait(5):
            return


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[index]


def db_rows(since: float) -> dict:
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=30)

    try:
        recordings = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(duration), 0), "
            "COUNT(DISTINCT camera) FROM recordings WHERE start_time >= ?",
            (since,),
        ).fetchone()
        reviews = db.execute(
            "SELECT severity, COUNT(*) FROM reviewsegment "
            "WHERE start_time >= ? GROUP BY severity",
            (since,),
        ).fetchall()
    finally:
        db.close()

    return {
        "recordings": {
            "rows": recordings[0],
            "seconds": round(recordings[1], 1),
            "cameras": recordings[2],
        },
        "review_segments": dict(reviews),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=10)
    args = parser.parse_args()
    window = args.minutes * 60
    check_api()

    stop = threading.Event()
    spawns: list[dict] = []
    api_samples: dict[str, list[float]] = {e: [] for e in ENDPOINTS}
    threads = [
        threading.Thread(target=watch_spawns, args=(stop, spawns), daemon=True),
        threading.Thread(target=measure_api, args=(stop, api_samples), daemon=True),
    ]

    started = time.time()
    start_ticks = {pid: cpu_ticks(pid) for pid in pids()}
    start_mono = time.monotonic()

    for thread in threads:
        thread.start()

    print(f"measuring for {args.minutes:g} min", file=sys.stderr)
    time.sleep(window)
    stop.set()

    for thread in threads:
        thread.join()

    elapsed = time.monotonic() - start_mono
    me = os.getpid()
    processes = []

    for pid, before in start_ticks.items():
        after = cpu_ticks(pid)

        if before is None or after is None or pid == me:
            continue

        rss, anon, pss = memory_kb(pid)
        processes.append(
            {
                "pid": pid,
                "name": proc_name(pid),
                "rss_mb": round(rss / 1024, 1),
                "anon_mb": round(anon / 1024, 1),
                "pss_mb": round(pss / 1024, 1) if pss is not None else None,
                "cpu_pct": round((after - before) / CLK_TCK / elapsed * 100, 2),
            }
        )

    processes.sort(key=lambda p: p["anon_mb"], reverse=True)
    spawn_counts = Counter(f"{s['name']} <- {s['parent']}" for s in spawns)
    api = {
        endpoint: {
            "samples": len(values),
            "p50_ms": round(percentile(values, 50), 1),
            "p95_ms": round(percentile(values, 95), 1),
        }
        for endpoint, values in api_samples.items()
    }
    result = {
        "started": started,
        "minutes": args.minutes,
        "process_count": len(processes),
        "total_anon_mb": round(sum(p["anon_mb"] for p in processes), 1),
        "total_cpu_pct": round(sum(p["cpu_pct"] for p in processes), 1),
        "processes": processes,
        "spawns": dict(spawn_counts),
        "api": api,
        "db": db_rows(started),
    }

    print(
        f"{result['process_count']} processes, "
        f"anon {result['total_anon_mb']} MB, CPU {result['total_cpu_pct']}%",
        file=sys.stderr,
    )

    for p in processes:
        print(
            f"  anon {p['anon_mb']:7.1f} MB  rss {p['rss_mb']:7.1f} MB "
            f"{p['cpu_pct']:6.1f}%  {p['name']}",
            file=sys.stderr,
        )

    print("spawns:", file=sys.stderr)

    for key, count in spawn_counts.most_common():
        print(f"  {count:5d}  {key}", file=sys.stderr)

    print("api:", file=sys.stderr)

    for endpoint, stats in api.items():
        print(
            f"  p50 {stats['p50_ms']:7.1f} ms  p95 {stats['p95_ms']:7.1f} ms  "
            f"{endpoint}",
            file=sys.stderr,
        )

    print(f"db: {result['db']}", file=sys.stderr)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
