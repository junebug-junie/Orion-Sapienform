"""Is this HTTP caller inside a Docker network? One rule for every service with a route that only Juniper's side may use (orion-hub
scripts/docker_caller_guard.py, orion-mind app/caller.py)."""

from __future__ import annotations

import ipaddress
from typing import Any, Iterable, Optional

# Docker's default bridge pools on athena: every network there is in 172.16.0.0/12 (checked
# 2026-12-03: app-net 172.18/16, bridge 172.17/16, ...). 192.168.0.0/16 is Docker's next pool but
# also the LAN (192.168.1.0/24), so it is not in the default.
DOCKER_NETS = "172.16.0.0/12"


def docker_nets(raw: Optional[str] = None) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    text = DOCKER_NETS if raw is None else raw
    return [ipaddress.ip_network(part.strip(), strict=False) for part in text.split(",") if part.strip()]


def is_docker_network_caller(host: Optional[str], nets: Optional[Iterable[Any]] = None) -> bool:
    """True when ``host`` sits in a Docker pool. An unknown or unparsable caller counts as one."""
    if not host:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in (docker_nets() if nets is None else nets))


__all__ = ["DOCKER_NETS", "docker_nets", "is_docker_network_caller"]
