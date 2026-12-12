"""Prints frigate-stream's HTTP settings as JSON to stdout.

The settings name the listen addresses, whether the external listener uses
TLS, the base path and the trusted proxy headers. The run script adds the
certificate folder.
"""

import json
import os
import sys
from typing import Any

from ruamel.yaml import YAML

sys.path.insert(0, "/opt/frigate")
from frigate.util.config import (
    find_config_file,
    ipv6_listen_address,
    parse_listen_address,
)

sys.path.remove("/opt/frigate")

yaml = YAML()

config_file = find_config_file()

try:
    with open(config_file) as f:
        raw_config = f.read()

    if config_file.endswith((".yaml", ".yml")):
        config: dict[str, Any] = yaml.load(raw_config)
    elif config_file.endswith(".json"):
        config: dict[str, Any] = json.loads(raw_config)
except FileNotFoundError:
    config: dict[str, Any] = {}

# an empty file loads as None
config = config or {}

tls_config: dict[str, Any] = config.get("tls", {})
tls_config.setdefault("enabled", True)

networking_config: dict[str, Any] = config.get("networking", {})
ipv6_config: dict[str, Any] = networking_config.get("ipv6", {})
ipv6_config.setdefault("enabled", False)

listen_config: dict[str, Any] = networking_config.get("listen", {})

# Frigate's own validation runs elsewhere, and a bad value here must not stop the
# HTTP server from serving the safe-mode UI. Valid values are kept so a fallback
# never widens the unauthenticated internal listener beyond the configured address.
for key, default in (("internal", 5000), ("external", 8971)):
    try:
        value, port = parse_listen_address(listen_config.get(key, default))
    except ValueError:
        print(
            f"[WARN] Invalid networking.listen.{key}, using {default}",
            file=sys.stderr,
        )
        value, port = default, default

    listen_config[key] = value
    listen_config[f"{key}_port"] = port
    listen_config[f"{key}_ipv6"] = (
        ipv6_listen_address(value, port) if ipv6_config["enabled"] else None
    )

if listen_config["internal_port"] == listen_config["external_port"]:
    print(
        "[ERROR] networking.listen.internal and external share a port",
        file=sys.stderr,
    )
    sys.exit(1)


def bind_addresses(key: str) -> list[str]:
    """The addresses a listener binds: a bare port or "*" means every IPv4
    address, and the IPv6 wildcard is added when IPv6 is on."""
    value = listen_config[key]
    port = listen_config[f"{key}_port"]

    if isinstance(value, int) or value.startswith("*:"):
        addresses = [f"0.0.0.0:{port}"]
    else:
        addresses = [value]

    if listen_config[f"{key}_ipv6"]:
        addresses.append(listen_config[f"{key}_ipv6"])

    return addresses


# header names of proxy.header_map, so /auth can read them
header_map: dict[str, Any] = (config.get("proxy") or {}).get("header_map") or {}
trusted_headers = [
    header_map[field]
    for field in ("user", "role")
    if isinstance(header_map.get(field), str) and header_map[field]
]

result: dict[str, Any] = {
    "internal": bind_addresses("internal"),
    "internal_port": listen_config["internal_port"],
    "external": bind_addresses("external"),
    "external_port": listen_config["external_port"],
    "tls_enabled": bool(tls_config["enabled"]),
    "base_path": os.environ.get("FRIGATE_BASE_PATH", "").rstrip("/"),
    "trusted_headers": trusted_headers,
}

print(json.dumps(result))
