"""Utilities for services."""

import asyncio
import contextlib
import glob
import json
import logging
import os
import re
import resource
import shutil
import signal
import subprocess as sp
import traceback
from datetime import datetime
from enum import Enum
from typing import Any

import cv2
import psutil
import pynvml as nvml

from frigate.const import (
    FFMPEG_HWACCEL_NVIDIA,
    FFMPEG_HWACCEL_VAAPI,
    SHM_FRAMES_VAR,
)
from frigate.util.builtin import clean_camera_user_pass, escape_special_characters
from frigate.util.env import (
    UnknownVariableError,
    candidate_env_vars,
    substitute_frigate_vars,
)
from frigate.util.live_streams import is_valid_go2rtc_stream_name

logger = logging.getLogger(__name__)


def restart_frigate():
    proc = psutil.Process(1)

    # if this is running via s6, sigterm pid 1
    if proc.name() == "s6-svscan":
        try:
            proc.terminate()
            return
        except psutil.AccessDenied:
            # frigate runs unprivileged, so it cannot signal root's s6-svscan.
            # exiting this process instead runs frigate/finish, which halts s6
            logger.debug("Not permitted to signal s6-svscan, exiting instead")

    # otherwise, just try and exit frigate
    os.kill(os.getpid(), signal.SIGINT)


def print_stack(sig, frame):
    traceback.print_stack(frame)


def listen():
    signal.signal(signal.SIGUSR1, print_stack)


def get_cgroups_version() -> str:
    """Determine what version of cgroups is enabled."""

    cgroup_path = "/sys/fs/cgroup"

    if not os.path.ismount(cgroup_path):
        logger.debug(f"{cgroup_path} is not a mount point.")
        return "unknown"

    try:
        with open("/proc/mounts") as f:
            mounts = f.readlines()

        for mount in mounts:
            mount_info = mount.split()
            if mount_info[1] == cgroup_path:
                fs_type = mount_info[2]
                if fs_type == "cgroup2fs" or fs_type == "cgroup2":
                    return "cgroup2"
                elif fs_type == "tmpfs":
                    return "cgroup"
                else:
                    logger.debug(
                        f"Could not determine cgroups version: unhandled filesystem {fs_type}"
                    )
                break
    except Exception as e:
        logger.debug(f"Could not determine cgroups version: {e}")

    return "unknown"


def get_docker_memlimit_bytes() -> int:
    """Get mem limit in bytes set in docker if present. Returns -1 if no limit detected."""

    # check running a supported cgroups version
    if get_cgroups_version() == "cgroup2":
        memlimit_path = "/sys/fs/cgroup/memory.max"

        try:
            with open(memlimit_path) as f:
                value = f.read().strip()

            if value.isnumeric():
                return int(value)
            elif value.lower() == "max":
                return -1
        except Exception as e:
            logger.debug(f"Unable to get docker memlimit: {e}")

    return -1


def get_cpu_stats() -> dict[str, dict]:
    """Get cpu usages for each process id"""
    usages = {}
    docker_memlimit = get_docker_memlimit_bytes() / 1024
    total_mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024

    system_cpu = psutil.cpu_percent(
        interval=None
    )  # no interval as we don't want to be blocking
    system_mem = psutil.virtual_memory()
    usages["frigate.full_system"] = {
        "cpu": str(system_cpu),
        "mem": str(system_mem.percent),
    }

    keywords = ["ffmpeg", "frigate-stream", "frigate.", "frigate-detector", "python3"]
    for process in psutil.process_iter(["pid", "name", "cpu_percent", "cmdline"]):
        pid = str(process.info["pid"])
        try:
            cpu_percent = process.info["cpu_percent"]
            cmdline = " ".join(process.info["cmdline"]).rstrip()

            if not any(keyword in cmdline for keyword in keywords):
                continue

            with open(f"/proc/{pid}/stat") as f:
                stats = f.readline().split()
            utime = int(stats[13])
            stime = int(stats[14])
            start_time = int(stats[21])

            with open("/proc/uptime") as f:
                system_uptime_sec = int(float(f.read().split()[0]))

            clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])

            process_utime_sec = utime // clk_tck
            process_stime_sec = stime // clk_tck
            process_start_time_sec = start_time // clk_tck

            process_elapsed_sec = system_uptime_sec - process_start_time_sec
            process_usage_sec = process_utime_sec + process_stime_sec
            cpu_average_usage = process_usage_sec * 100 // process_elapsed_sec

            with open(f"/proc/{pid}/statm") as f:
                mem_stats = f.readline().split()
            mem_res = int(mem_stats[1]) * os.sysconf("SC_PAGE_SIZE") / 1024

            if docker_memlimit > 0:
                mem_pct = round((mem_res / docker_memlimit) * 100, 1)
            else:
                mem_pct = round((mem_res / total_mem) * 100, 1)

            usages[pid] = {
                "cpu": str(cpu_percent),
                "cpu_average": str(round(cpu_average_usage, 2)),
                "mem": f"{mem_pct}",
                "cmdline": clean_camera_user_pass(cmdline),
            }
        except Exception:
            continue

    return usages


def get_physical_interfaces(interfaces) -> list:
    if not interfaces:
        return []

    with open("/proc/net/dev") as file:
        lines = file.readlines()

    physical_interfaces = []
    for line in lines:
        if ":" in line:
            interface = line.split(":")[0].strip()
            for int in interfaces:
                if interface.startswith(int):
                    physical_interfaces.append(interface)

    return physical_interfaces


_bandwidth_warning_logged = False


def get_bandwidth_stats(config) -> dict[str, dict]:
    """Get bandwidth usages for each ffmpeg process id"""
    global _bandwidth_warning_logged

    if os.geteuid() != 0:
        if not _bandwidth_warning_logged:
            logger.warning(
                "Network bandwidth stats require root (nethogs needs CAP_NET_ADMIN/CAP_NET_RAW) "
                "and are disabled; set FRIGATE_ROOT_SERVICES=frigate (or FRIGATE_RUN_AS_ROOT=true) "
                "or disable telemetry.stats.network_bandwidth to silence this warning"
            )
            _bandwidth_warning_logged = True
        return {}

    usages = {}
    top_command = ["nethogs", "-t", "-v0", "-c5", "-d1"] + get_physical_interfaces(
        config.telemetry.network_interfaces
    )

    p = sp.run(
        top_command,
        encoding="ascii",
        capture_output=True,
    )

    if p.returncode != 0:
        logger.error(f"Error getting network stats :: {p.stderr}")
        return usages
    else:
        lines = p.stdout.split("\n")
        for line in lines:
            stats = list(filter(lambda a: a != "", line.strip().split("\t")))
            try:
                if re.search(
                    r"(^ffmpeg|\/go2rtc|frigate\.detector\.[a-z]+)/([0-9]+)/", stats[0]
                ):
                    process = stats[0].split("/")
                    usages[process[len(process) - 2]] = {
                        "bandwidth": round(float(stats[1]) + float(stats[2]), 1),
                    }
            except IndexError, ValueError:
                continue

    return usages


def get_amd_gpu_stats() -> dict[str, str] | None:
    """Get stats using radeontop."""
    radeontop_command = ["radeontop", "-d", "-", "-l", "1"]

    p = sp.run(
        radeontop_command,
        encoding="ascii",
        capture_output=True,
    )

    if p.returncode != 0:
        logger.error(f"Unable to poll radeon GPU stats: {p.stderr}")
        return None
    else:
        usages = p.stdout.split(",")
        results: dict[str, str] = {}

        for hw in usages:
            if "gpu" in hw:
                results["gpu"] = f"{hw.strip().split(' ')[1].replace('%', '')}%"
            elif "vram" in hw:
                results["mem"] = f"{hw.strip().split(' ')[1].replace('%', '')}%"

        return results


_PCI_ADDRESS_RE = re.compile(
    r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$"
)


def enumerate_drm_devices() -> dict[str, str]:
    """Map each PCI-attached DRM device to its bound kernel driver.

    Reads /sys/class/drm, which reflects every GPU on the host even when only
    some render nodes are mapped into the container, so device presence can be
    verified without /dev access. Returns {pdev: driver}, e.g.
    {"0000:03:00.0": "amdgpu"}.
    """
    devices: dict[str, str] = {}

    try:
        entries = os.listdir("/sys/class/drm")
    except OSError:
        return devices

    for entry in entries:
        device_dir = f"/sys/class/drm/{entry}/device"
        pdev = os.path.basename(os.path.realpath(device_dir))

        if not _PCI_ADDRESS_RE.match(pdev):
            continue

        try:
            driver = os.path.basename(os.readlink(f"{device_dir}/driver"))
        except OSError:
            continue

        devices[pdev] = driver

    return devices


def try_get_info(f, h, default="N/A", sensor=None):
    try:
        if h:
            if sensor is not None:
                v = f(h, sensor)
            else:
                v = f(h)
        else:
            v = f()
    except nvml.NVMLError_NotSupported:
        v = default
    return v


def get_nvidia_gpu_stats() -> dict[int, dict]:
    names: dict[str, int] = {}
    results = {}
    try:
        nvml.nvmlInit()
        deviceCount = nvml.nvmlDeviceGetCount()
        for i in range(deviceCount):
            handle = nvml.nvmlDeviceGetHandleByIndex(i)
            gpu_name = nvml.nvmlDeviceGetName(handle)

            # handle case where user has multiple of same GPU
            if gpu_name in names:
                names[gpu_name] += 1
                gpu_name += f" ({names.get(gpu_name)})"
            else:
                names[gpu_name] = 1

            meminfo = try_get_info(nvml.nvmlDeviceGetMemoryInfo, handle)
            util = try_get_info(nvml.nvmlDeviceGetUtilizationRates, handle)
            enc = try_get_info(nvml.nvmlDeviceGetEncoderUtilization, handle)
            dec = try_get_info(nvml.nvmlDeviceGetDecoderUtilization, handle)
            temp = try_get_info(
                nvml.nvmlDeviceGetTemperature, handle, default=None, sensor=0
            )
            pstate = try_get_info(nvml.nvmlDeviceGetPowerState, handle, default=None)

            if util != "N/A":
                gpu_util = util.gpu
            else:
                gpu_util = 0

            if meminfo != "N/A":
                gpu_mem_util = meminfo.used / meminfo.total * 100
            else:
                gpu_mem_util = -1

            if temp != "N/A" and temp is not None:
                temp = float(temp)
            else:
                temp = None

            if enc != "N/A":
                enc_util = enc[0]
            else:
                enc_util = -1

            if dec != "N/A":
                dec_util = dec[0]
            else:
                dec_util = -1

            results[i] = {
                "name": gpu_name,
                "gpu": gpu_util,
                "mem": gpu_mem_util,
                "enc": enc_util,
                "dec": dec_util,
                "pstate": pstate or "unknown",
                "temp": temp,
            }
    except Exception:
        # stats are best effort; return whatever was collected
        pass

    return results


# Snapshot: environment_vars lands in os.environ after import and must not
# be able to enable this.
_GO2RTC_ARBITRARY_EXEC_ENV = os.environ.get("GO2RTC_ALLOW_ARBITRARY_EXEC")


def is_go2rtc_arbitrary_exec_allowed() -> bool:
    """Read the GO2RTC_ALLOW_ARBITRARY_EXEC override from env, docker
    secrets, or the Home Assistant add-on options file."""
    raw: str | None = None
    if _GO2RTC_ARBITRARY_EXEC_ENV is not None:
        raw = _GO2RTC_ARBITRARY_EXEC_ENV
    elif (
        os.path.isdir("/run/secrets")
        and os.access("/run/secrets", os.R_OK)
        and "GO2RTC_ALLOW_ARBITRARY_EXEC" in os.listdir("/run/secrets")
    ):
        try:
            with open("/run/secrets/GO2RTC_ALLOW_ARBITRARY_EXEC") as f:
                raw = f.read().strip()
        except OSError:
            raw = None
    elif os.path.isfile("/data/options.json"):
        try:
            with open("/data/options.json") as f:
                options = json.loads(f.read())
            raw = options.get("go2rtc_allow_arbitrary_exec")
        except OSError, json.JSONDecodeError:
            raw = None

    return raw is not None and str(raw).lower() in ("true", "1", "yes")


def is_restricted_go2rtc_source(stream_source: str) -> bool:
    """Check if a stream source is restricted and the
    GO2RTC_ALLOW_ARBITRARY_EXEC override is not set.

    Restricted sources are the echo, expr and exec schemes, and any source
    using go2rtc's `${VAR:default}` expansion, which go2rtc runs over the raw
    config before parsing and whose default can name an exec source.
    """
    source = stream_source.strip()
    if not source.startswith(("echo:", "expr:", "exec:")) and "${" not in source:
        return False
    return not is_go2rtc_arbitrary_exec_allowed()


# go2rtc expands an `ffmpeg:` source into an `exec:` command line built from its
# `#key=value` parameters, so only parameters that map to fixed presets or plain
# numbers are accepted from the API
_GO2RTC_FFMPEG_NAME_PARAMS = frozenset({"video", "audio", "hardware"})
_GO2RTC_FFMPEG_NUMERIC_PARAMS = frozenset(
    {"width", "height", "rotate", "bitrate", "timeout"}
)
_GO2RTC_FFMPEG_FLAG_PARAMS = frozenset({"async"})
# a preset or codec name, optionally with a sample rate (e.g. opus/16000)
_GO2RTC_FFMPEG_NAME_VALUE = re.compile(r"^([A-Za-z0-9_]*|[A-Za-z0-9_]+/[0-9]{1,6})$")
_GO2RTC_FFMPEG_NUMERIC_VALUE = re.compile(r"^-?[0-9]+[kKmM]?$")


def _is_safe_go2rtc_ffmpeg_source(stream_source: str) -> bool:
    """Check that an `ffmpeg:` source only uses allowlisted parameters."""
    if any(c in stream_source for c in "'\"") or re.search(r"\s", stream_source):
        return False

    _, *params = stream_source.split("#")
    for param in params:
        key, has_value, value = param.partition("=")
        if key in _GO2RTC_FFMPEG_NAME_PARAMS:
            if not _GO2RTC_FFMPEG_NAME_VALUE.match(value):
                return False
        elif key in _GO2RTC_FFMPEG_NUMERIC_PARAMS:
            if not _GO2RTC_FFMPEG_NUMERIC_VALUE.match(value):
                return False
        elif key in _GO2RTC_FFMPEG_FLAG_PARAMS:
            if has_value:
                return False
        else:
            return False

    return True


def is_restricted_go2rtc_api_source(stream_source: str) -> bool:
    """Check if a stream source submitted through the API is restricted.

    In addition to the echo/expr/exec sources, this restricts `ffmpeg:` sources
    whose parameters could inject arbitrary ffmpeg arguments. The
    GO2RTC_ALLOW_ARBITRARY_EXEC override lifts both restrictions.
    """
    source = stream_source.strip()
    if is_restricted_go2rtc_source(source):
        return True
    if not source.startswith("ffmpeg:"):
        return False
    if _is_safe_go2rtc_ffmpeg_source(source[len("ffmpeg:") :]):
        return False
    return not is_go2rtc_arbitrary_exec_allowed()


def _go2rtc_stream_sources(stream: Any) -> list[Any]:
    return stream if isinstance(stream, list) else [stream]


class Go2rtcStreamIssue(str, Enum):
    """Why a go2rtc stream source was rejected."""

    restricted = "restricted"
    unknown_variable = "unknown_variable"
    invalid_placeholder = "invalid_placeholder"
    invalid_name = "invalid_name"


def _resolve_running_frigate_vars(source: str) -> str | None:
    try:
        return substitute_frigate_vars(source)
    except ValueError:
        return None


def find_restricted_go2rtc_stream_changes(
    old_streams: dict[str, Any] | None,
    new_streams: dict[str, Any] | None,
    new_env_vars: object,
) -> dict[str, Go2rtcStreamIssue]:
    """Return the go2rtc streams with new sources that must be rejected.

    Used when the config is changed through the API. Every source must resolve
    its {FRIGATE_*} placeholders against the new config's environment_vars. A
    source that is already in the saved config for the same stream and
    resolves to the same value as it does now is left alone, so streams the
    operator configured on disk keep working; any other source must pass
    `is_restricted_go2rtc_api_source`. New stream names must pass
    `is_valid_go2rtc_stream_name`.
    """
    old_streams = old_streams if isinstance(old_streams, dict) else {}
    new_streams = new_streams if isinstance(new_streams, dict) else {}
    issues: dict[str, Go2rtcStreamIssue] = {}

    for name, stream in new_streams.items():
        if name not in old_streams and not is_valid_go2rtc_stream_name(str(name)):
            issues[name] = Go2rtcStreamIssue.invalid_name
            continue

        existing = _go2rtc_stream_sources(old_streams.get(name))

        for source in _go2rtc_stream_sources(stream):
            if not isinstance(source, str):
                # the map form is only usable with arbitrary exec enabled
                if source in existing or is_go2rtc_arbitrary_exec_allowed():
                    continue
                issues[name] = Go2rtcStreamIssue.restricted
                break

            # the resolved value checked below is what go2rtc loads at startup
            try:
                with candidate_env_vars(new_env_vars):
                    resolved_source = substitute_frigate_vars(source)
            except UnknownVariableError:
                issues[name] = Go2rtcStreamIssue.unknown_variable
                break
            except ValueError:
                issues[name] = Go2rtcStreamIssue.invalid_placeholder
                break

            if source in existing and resolved_source == (
                _resolve_running_frigate_vars(source)
            ):
                continue

            if is_restricted_go2rtc_api_source(
                source
            ) or is_restricted_go2rtc_api_source(resolved_source):
                issues[name] = Go2rtcStreamIssue.restricted
                break

    return issues


# go2rtc runs `ffmpeg.bin` and `ngrok.command`, and every other `ffmpeg` key is a
# template of ffmpeg arguments that `#video=<name>` and friends can reference.
# `exec.allow_paths` and `echo.allow_paths` choose the binaries go2rtc may run.
_GO2RTC_EXEC_SECTIONS = ("ffmpeg", "ngrok", "exec", "echo")


def find_restricted_go2rtc_exec_changes(
    old_go2rtc: dict[str, Any] | None, new_go2rtc: dict[str, Any] | None
) -> list[str]:
    """Return the go2rtc exec-related keys added or changed through the API.

    These are only accepted with arbitrary exec enabled. Keys already in the
    saved config are left alone, the same as stream sources.
    """
    if is_go2rtc_arbitrary_exec_allowed():
        return []

    old_go2rtc = old_go2rtc if isinstance(old_go2rtc, dict) else {}
    new_go2rtc = new_go2rtc if isinstance(new_go2rtc, dict) else {}
    changed: list[str] = []

    for section in _GO2RTC_EXEC_SECTIONS:
        old = old_go2rtc.get(section)
        new = new_go2rtc.get(section)

        if not isinstance(new, dict):
            if new is not None and new != old:
                changed.append(section)
            continue

        old = old if isinstance(old, dict) else {}
        changed.extend(
            f"{section}.{key}" for key, value in new.items() if old.get(key) != value
        )

    return changed


def apply_go2rtc_ffmpeg_config(
    go2rtc_config: dict[str, Any], ffmpeg_path: str
) -> list[str]:
    """Set go2rtc's ffmpeg binary and exec allowlist for startup.

    Unless arbitrary exec is enabled, `ffmpeg.bin` is forced to Frigate's ffmpeg,
    `ngrok` is disabled, and go2rtc may only run Frigate's ffmpeg from `exec:` and
    `echo:` sources. Templates in the saved config are kept.

    Returns:
        The keys that were overridden or removed
    """
    allowed = is_go2rtc_arbitrary_exec_allowed()
    restricted: list[str] = []

    ffmpeg = go2rtc_config.get("ffmpeg")
    if not isinstance(ffmpeg, dict):
        ffmpeg = go2rtc_config["ffmpeg"] = {}

    if ffmpeg.get("bin") is None:
        ffmpeg["bin"] = ffmpeg_path
    elif ffmpeg["bin"] != ffmpeg_path and not allowed:
        restricted.append("ffmpeg.bin")
        ffmpeg["bin"] = ffmpeg_path

    # go2rtc merges its config files and this one loads last, so setting these
    # keys also overrides the HomeKit file and anything saved through its API
    if not allowed:
        forced = {
            "ngrok": {"command": ""},
            "exec": {"allow_paths": [ffmpeg_path]},
            "echo": {"allow_paths": [ffmpeg_path]},
        }
        for key, value in forced.items():
            if key in go2rtc_config and go2rtc_config[key] != value:
                restricted.append(key)
            go2rtc_config[key] = value

    return restricted


def ffprobe_stream(ffmpeg, path: str, detailed: bool = False) -> sp.CompletedProcess:
    """Run ffprobe on stream."""
    clean_path = escape_special_characters(path)

    # Base entries that are always included
    stream_entries = "codec_type,codec_long_name,width,height,bit_rate,duration,display_aspect_ratio,avg_frame_rate"

    # Additional detailed entries
    if detailed:
        stream_entries += ",codec_name,profile,level,pix_fmt,channels,sample_rate,channel_layout,r_frame_rate"
        format_entries = "format_name,size,bit_rate,duration"
    else:
        format_entries = None

    def run(rtsp_transport: str | None = None) -> sp.CompletedProcess:
        cmd = [ffmpeg.ffprobe_path]
        if rtsp_transport:
            cmd += ["-rtsp_transport", rtsp_transport]
        cmd += [
            "-timeout",
            "1000000",
            "-print_format",
            "json",
            "-show_entries",
            f"stream={stream_entries}",
        ]
        if detailed and format_entries:
            cmd.extend(["-show_entries", f"format={format_entries}"])
        cmd.extend(["-loglevel", "error", clean_path])
        try:
            return sp.run(cmd, capture_output=True, timeout=6)
        except sp.TimeoutExpired as e:
            logger.info(
                "ffprobe timed out while probing %s (transport=%s)",
                clean_camera_user_pass(path),
                rtsp_transport or "default",
            )
            return sp.CompletedProcess(
                args=cmd,
                returncode=1,
                stdout=e.stdout or b"",
                stderr=(e.stderr or b"") + b"\nffprobe timed out",
            )

    result = run()

    # For RTSP: retry with explicit TCP transport if the first attempt failed
    # (default UDP may be blocked)
    if result.returncode != 0 and clean_path.startswith("rtsp://"):
        result = run(rtsp_transport="tcp")

    return result


KEYFRAME_PROBE_WINDOW_SECONDS = 20
KEYFRAME_GAP_WARNING_SECONDS = 4.0
KEYFRAME_GAP_JITTER_SECONDS = 0.5


def parse_keyframe_packets(output: str) -> tuple[list[float], float | None]:
    """Parse ffprobe CSV `pts_time,flags` output.

    Returns the presentation timestamps of keyframes (flags containing "K")
    and the maximum timestamp observed across all packets.
    """
    keyframe_pts: list[float] = []
    max_pts: float | None = None

    for line in output.splitlines():
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            pts = float(parts[0])
        except ValueError:
            continue
        if max_pts is None or pts > max_pts:
            max_pts = pts
        if "K" in parts[1]:
            keyframe_pts.append(pts)

    return keyframe_pts, max_pts


def classify_keyframe_gaps(
    keyframe_pts: list[float], segment_time: int
) -> dict[str, Any]:
    """Classify keyframe spacing for recording suitability.

    A camera using a smart/+ codec or a long/variable GOP produces large or
    irregular gaps between keyframes, which breaks time-based recording
    segmentation. Severity:
      - "unknown" when fewer than two keyframes were observed
      - "error" when the longest gap exceeds the record segment length
      - "warning" when the longest gap exceeds the warning threshold
      - "ok" otherwise

    The "pattern" key separates the two causes so callers can give accurate
    advice: "fixed" is a regular GOP that is simply too long, "variable" is
    the irregular spacing a smart/+ codec produces.
    """
    thresholds = {
        "warning": KEYFRAME_GAP_WARNING_SECONDS,
        "error": segment_time,
    }

    if len(keyframe_pts) < 2:
        return {
            "keyframe_count": len(keyframe_pts),
            "max_gap": None,
            "mean_gap": None,
            "min_gap": None,
            "pattern": None,
            "segment_time": segment_time,
            "severity": "unknown",
            "thresholds": thresholds,
        }

    gaps = [b - a for a, b in zip(keyframe_pts, keyframe_pts[1:])]
    max_gap = max(gaps)
    min_gap = min(gaps)

    if max_gap > segment_time:
        severity = "error"
    elif max_gap > KEYFRAME_GAP_WARNING_SECONDS:
        severity = "warning"
    else:
        severity = "ok"

    # allow for encoder jitter and probe rounding before calling a GOP variable
    tolerance = max(KEYFRAME_GAP_JITTER_SECONDS, min_gap * 0.25)
    pattern = "variable" if (max_gap - min_gap) > tolerance else "fixed"

    return {
        "keyframe_count": len(keyframe_pts),
        "max_gap": round(max_gap, 2),
        "mean_gap": round(sum(gaps) / len(gaps), 2),
        "min_gap": round(min_gap, 2),
        "pattern": pattern,
        "segment_time": segment_time,
        "severity": severity,
        "thresholds": thresholds,
    }


async def analyze_record_keyframes(
    ffmpeg, url: str, segment_time: int, window: int = KEYFRAME_PROBE_WINDOW_SECONDS
) -> dict[str, Any]:
    """Probe a stream for ~`window` seconds and classify its keyframe spacing.

    Reads video packet flags via ffprobe to find keyframes, then measures the
    gaps between them. On timeout or failure returns an "unknown" result rather
    than a false all-clear.
    """
    clean_url = escape_special_characters(url)
    cmd = [
        ffmpeg.ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-read_intervals",
        f"%+{window}",
        "-show_entries",
        "packet=pts_time,flags",
        "-of",
        "csv=p=0",
        clean_url,
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=window + 15)
    except TimeoutError:
        logger.warning("Keyframe probe timed out for record stream")
        proc.kill()
        return classify_keyframe_gaps([], segment_time)
    except OSError as err:
        logger.error("Keyframe probe failed: %s", err)
        return classify_keyframe_gaps([], segment_time)

    keyframe_pts, max_pts = parse_keyframe_packets(stdout.decode("utf-8", "replace"))
    result = classify_keyframe_gaps(keyframe_pts, segment_time)
    result["duration_observed"] = round(max_pts, 2) if max_pts is not None else None
    return result


def vainfo_hwaccel(device_name: str | None = None) -> sp.CompletedProcess:
    """Run vainfo."""
    if not device_name:
        cmd = ["vainfo"]
    else:
        if os.path.isabs(device_name) and device_name.startswith("/dev/dri/"):
            device_path = device_name
        else:
            device_path = f"/dev/dri/{device_name}"

        cmd = ["vainfo", "--display", "drm", "--device", device_path]

    return sp.run(cmd, capture_output=True)


def get_nvidia_driver_info() -> dict[str, Any]:
    """Get general hardware info for nvidia GPU."""
    results = {}
    try:
        nvml.nvmlInit()
        deviceCount = nvml.nvmlDeviceGetCount()
        for i in range(deviceCount):
            handle = nvml.nvmlDeviceGetHandleByIndex(i)
            driver = try_get_info(nvml.nvmlSystemGetDriverVersion, None, default=None)
            cuda_compute = try_get_info(
                nvml.nvmlDeviceGetCudaComputeCapability, handle, default=None
            )

            if cuda_compute is not None:
                # pynvml returns (major, minor); report it as the major.minor
                # number this endpoint has always returned
                major, minor = cuda_compute
                cuda_compute = major + 0.1 * minor

            vbios = try_get_info(nvml.nvmlDeviceGetVbiosVersion, handle, default=None)
            results[i] = {
                "name": nvml.nvmlDeviceGetName(handle),
                "driver": driver or "unknown",
                "cuda_compute": cuda_compute or "unknown",
                "vbios": vbios or "unknown",
            }
    except Exception:
        # the driver info is best effort; return whatever was collected
        pass

    return results


def _hwaccel_device_works(ffmpeg_path: str, device: str) -> bool:
    """Whether ffmpeg can open a hardware device, as go2rtc checked it."""
    try:
        result = sp.run(
            [
                ffmpeg_path,
                "-hide_banner",
                "-v",
                "error",
                "-init_hw_device",
                device,
                "-f",
                "lavfi",
                "-i",
                "nullsrc=s=64x64",
                "-frames:v",
                "1",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=5,
        )
    except OSError, sp.TimeoutExpired:
        return False

    return result.returncode == 0


def auto_detect_hwaccel(ffmpeg_path: str = "ffmpeg") -> str:
    """Detect hwaccel args by default.

    Runs at config validation, before the stream server starts, so it asks
    ffmpeg directly whether a CUDA or VAAPI device opens.
    """
    if os.path.exists("/dev/nvidiactl") and _hwaccel_device_works(
        ffmpeg_path, "cuda=gpu"
    ):
        logger.info("Automatically detected nvidia hwaccel for video decoding")
        return FFMPEG_HWACCEL_NVIDIA

    render_nodes = sorted(glob.glob("/dev/dri/renderD*"))

    if render_nodes and _hwaccel_device_works(
        ffmpeg_path, f"vaapi=gpu:{render_nodes[0]}"
    ):
        logger.info("Automatically detected vaapi hwaccel for video decoding")
        return FFMPEG_HWACCEL_VAAPI

    logger.warning(
        "Did not detect hwaccel, using a GPU for accelerated video decoding is highly recommended"
    )
    return ""


async def get_video_properties(
    ffmpeg, url: str, get_duration: bool = False
) -> dict[str, Any]:
    async def probe_with_ffprobe(
        url: str,
        rtsp_transport: str | None = None,
    ) -> tuple[
        bool,
        int,
        int,
        str | None,
        str | None,
        float,
        bool | None,
        int | None,
        str | None,
    ]:
        """Probe using ffprobe: returns (valid, width, height, fourcc, video_codec, duration, has_audio, audio_rate, audio_codec).

        ffprobe reports the codec name directly, so fourcc and
        video_codec are the same value on this path.
        """
        cmd = [ffmpeg.ffprobe_path]
        if rtsp_transport:
            cmd += ["-rtsp_transport", rtsp_transport]
        cmd += [
            "-rw_timeout",
            "5000000",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            url,
        ]
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=6)
            except TimeoutError:
                logger.info(
                    "ffprobe timed out while probing %s (transport=%s)",
                    clean_camera_user_pass(url),
                    rtsp_transport or "default",
                )
                return False, 0, 0, None, None, -1, None, None, None

            if proc.returncode != 0:
                return False, 0, 0, None, None, -1, None, None, None

            data = json.loads(stdout.decode())
            video_streams = [
                s for s in data.get("streams", []) if s.get("codec_type") == "video"
            ]
            if not video_streams:
                return False, 0, 0, None, None, -1, None, None, None

            v = video_streams[0]
            width = int(v.get("width", 0))
            height = int(v.get("height", 0))
            codec = v.get("codec_name")

            duration_str = data.get("format", {}).get("duration")
            duration = float(duration_str) if duration_str else -1.0

            audio_streams = [
                s for s in data.get("streams", []) if s.get("codec_type") == "audio"
            ]
            has_audio = bool(audio_streams)

            # codec and sample rate distinguish audio tracks whose decoder
            # configs cannot share an HLS sequence
            audio_rate: int | None = None
            audio_codec: str | None = None
            if audio_streams:
                try:
                    audio_rate = int(audio_streams[0]["sample_rate"])
                except KeyError, TypeError, ValueError:
                    audio_rate = None
                audio_codec = audio_streams[0].get("codec_name")

            return (
                True,
                width,
                height,
                codec,
                codec,
                duration,
                has_audio,
                audio_rate,
                audio_codec,
            )
        except json.JSONDecodeError, ValueError, KeyError, sp.SubprocessError:
            return False, 0, 0, None, None, -1, None, None, None
        finally:
            # callers run in a per-cycle event loop, and an ffprobe still
            # running when that loop closes is finalized against a dead loop
            # ("Event loop is closed"). Draining after the kill is what
            # closes the pipes and their transports
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()

                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.communicate(), timeout=2)

    def probe_with_cv2(
        url: str,
    ) -> tuple[
        bool,
        int,
        int,
        str | None,
        str | None,
        float,
        bool | None,
        int | None,
        str | None,
    ]:
        """Probe using cv2: returns (valid, width, height, fourcc, video_codec, duration, has_audio, audio_rate, audio_codec).

        cv2 cannot report audio streams or a normalized codec name, so
        has_audio, audio_rate, audio_codec, and video_codec are always
        None (unknown) on this path.
        """
        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            cap.release()
            return False, 0, 0, None, None, -1, None, None, None

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        valid = width > 0 and height > 0
        fourcc = None
        duration = -1.0

        if valid:
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            fourcc = fourcc_int.to_bytes(4, "little").decode("latin-1").strip()

            if get_duration:
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if fps > 0 and total_frames > 0:
                    duration = total_frames / fps

        cap.release()
        return valid, width, height, fourcc, None, duration, None, None, None

    is_rtsp = url.startswith("rtsp://")

    if is_rtsp:
        # skip cv2 for RTSP: its FFmpeg backend has a hardcoded ~30s internal
        # timeout that cannot be shortened per-call, and ffprobe bounded by
        # -rw_timeout handles RTSP probing reliably
        (
            has_video,
            width,
            height,
            fourcc,
            video_codec,
            duration,
            has_audio,
            audio_rate,
            audio_codec,
        ) = await probe_with_ffprobe(url)
    elif get_duration:
        # ffprobe first: segment validation also needs audio presence,
        # which cv2 cannot report
        (
            has_video,
            width,
            height,
            fourcc,
            video_codec,
            duration,
            has_audio,
            audio_rate,
            audio_codec,
        ) = await probe_with_ffprobe(url)

        # fallback to cv2 if needed; audio stays unknown there
        if not has_video or duration < 0:
            (
                has_video,
                width,
                height,
                fourcc,
                video_codec,
                duration,
                has_audio,
                audio_rate,
                audio_codec,
            ) = probe_with_cv2(url)
    else:
        # try cv2 first for local files, HTTP, RTMP
        (
            has_video,
            width,
            height,
            fourcc,
            video_codec,
            duration,
            has_audio,
            audio_rate,
            audio_codec,
        ) = probe_with_cv2(url)

        # fallback to ffprobe if needed
        if not has_video:
            (
                has_video,
                width,
                height,
                fourcc,
                video_codec,
                duration,
                has_audio,
                audio_rate,
                audio_codec,
            ) = await probe_with_ffprobe(url)

    # last resort for RTSP: try TCP transport, since default UDP may be blocked
    if (not has_video or (get_duration and duration < 0)) and is_rtsp:
        (
            has_video,
            width,
            height,
            fourcc,
            video_codec,
            duration,
            has_audio,
            audio_rate,
            audio_codec,
        ) = await probe_with_ffprobe(url, rtsp_transport="tcp")

    result: dict[str, Any] = {"has_valid_video": has_video}
    if has_video:
        result.update(
            {
                "width": width,
                "height": height,
                "has_audio": has_audio,
                "audio_rate": audio_rate,
                "audio_codec": audio_codec,
                "video_codec": video_codec,
            }
        )
        if fourcc:
            result["fourcc"] = fourcc
    if get_duration:
        result["duration"] = duration

    return result


def process_logs(
    contents: str,
    service: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> tuple[int, list[str]]:
    log_lines = []
    last_message = None
    last_timestamp = None
    repeat_count = 0

    for raw_line in contents.splitlines():
        clean_line = raw_line.strip()

        if len(clean_line) < 10:
            continue

        # Handle cases where S6 does not include date in log line
        if "  " not in clean_line:
            clean_line = f"{datetime.now()}  {clean_line}"

        try:
            # Find the position of the first double space to extract timestamp and message
            date_end = clean_line.index("  ")
            timestamp = clean_line[:date_end]
            full_message = clean_line[date_end:].strip()

            # For frigate, remove the date part from message comparison
            if service == "frigate":
                # Skip the date at the start of the message if it exists
                date_parts = full_message.split("]", 1)
                if len(date_parts) > 1:
                    message_part = date_parts[1].strip()
                else:
                    message_part = full_message
            else:
                message_part = full_message

            if message_part == last_message:
                repeat_count += 1
                continue
            else:
                if repeat_count > 0:
                    # Insert a deduplication message formatted the same way as logs
                    dedup_message = f"{last_timestamp}  [LOGGING] Last message repeated {repeat_count} times"
                    log_lines.append(dedup_message)
                    repeat_count = 0

                log_lines.append(clean_line)
                last_timestamp = timestamp

                last_message = message_part

        except ValueError:
            # If we can't parse the line properly, just add it as is
            log_lines.append(clean_line)
            continue

    # If there were repeated messages at the end, log the count
    if repeat_count > 0:
        dedup_message = (
            f"{last_timestamp}  [LOGGING] Last message repeated {repeat_count} times"
        )
        log_lines.append(dedup_message)

    return len(log_lines), log_lines[start:end]


def set_file_limit() -> None:
    # Newer versions of containerd 2.X+ impose a very low soft file limit of 1024
    # This applies to OSs like HA OS (see https://github.com/home-assistant/operating-system/issues/4110)
    # Attempt to increase this limit
    soft_limit = int(os.getenv("SOFT_FILE_LIMIT", "65536") or "65536")

    current_soft, current_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    logger.debug(f"Current file limits - Soft: {current_soft}, Hard: {current_hard}")

    new_soft = min(soft_limit, current_hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, current_hard))
    logger.debug(
        f"File limit set. New soft limit: {new_soft}, Hard limit remains: {current_hard}"
    )


def get_fs_type(path: str) -> str:
    bestMatch = ""
    fsType = ""
    for part in psutil.disk_partitions(all=True):
        if path.startswith(part.mountpoint) and len(bestMatch) < len(part.mountpoint):
            fsType = part.fstype
            bestMatch = part.mountpoint
    return fsType


def calculate_shm_requirements(config) -> dict:
    try:
        storage_stats = shutil.disk_usage("/dev/shm")
    except FileNotFoundError, OSError:
        return {}

    total_mb = round(storage_stats.total / pow(2, 20), 1)
    used_mb = round(storage_stats.used / pow(2, 20), 1)
    free_mb = round(storage_stats.free / pow(2, 20), 1)

    # required for log files + nginx cache
    min_req_shm = 40 + 10

    if config.birdseye.restream:
        min_req_shm += 8

    available_shm = total_mb - min_req_shm
    cam_total_frame_size = 0.0

    for camera in config.cameras.values():
        if camera.enabled_in_config and camera.detect.width and camera.detect.height:
            cam_total_frame_size += round(
                (camera.detect.width * camera.detect.height * 1.5 + 270480) / 1048576,
                1,
            )

    # leave room for 2 cameras that are added dynamically, if a user wants to add more cameras they may need to increase the SHM size and restart after adding them.
    cam_total_frame_size += 2 * round(
        (1280 * 720 * 1.5 + 270480) / 1048576,
        1,
    )

    shm_frame_count = min(
        int(os.environ.get(SHM_FRAMES_VAR, "50")),
        int(available_shm / cam_total_frame_size),
    )

    # minimum required shm recommendation
    min_shm = round(min_req_shm + cam_total_frame_size * 20)

    return {
        "total": total_mb,
        "used": used_mb,
        "free": free_mb,
        "mount_type": get_fs_type("/dev/shm"),
        "available": round(available_shm, 1),
        "camera_frame_size": cam_total_frame_size,
        "shm_frame_count": shm_frame_count,
        "min_shm": min_shm,
    }
