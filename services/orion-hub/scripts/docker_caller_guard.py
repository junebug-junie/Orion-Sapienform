"""Refuse container-changing Hub routes to callers inside a Docker network.

The Hub runs with host networking. A container that can reach the host (the harness governor has
``host.docker.internal``) reaches every Hub route, including the ones that change containers
through cortex-exec's socket. Orion is root in the governor, so a route like
``POST /api/debug/container-bringup`` would be a way around the Docker door (spec 2026-12-03, A1).
Guarded: that route, and ``/api/chat`` requests that dispatch a skill directly (Skill Runner or a
single verb: prune, bring-up). Not guarded here: a skill request published straight on the bus; the
spec accepts that as "kept but watched" until a per-channel publish limit exists (issue #4359).

A Docker bridge caller arrives with its container address (no NAT on the way to the host), which
sits in one of Docker's address pools. Juniper's browser arrives from the LAN, Tailscale or
loopback. ``DOCKER_NETS`` lists Docker's pools on athena.
"""
from __future__ import annotations

import ipaddress
from typing import Any, Iterable, Optional

from fastapi import HTTPException

# Docker's default bridge pools on athena: every network there is in 172.16.0.0/12 (checked
# 2026-12-03: app-net 172.18/16, bridge 172.17/16, ...). 192.168.0.0/16 is Docker's next pool but
# also the LAN (192.168.1.0/24), so it is not in the default.
DOCKER_NETS = "172.16.0.0/12"
REFUSAL = "This route changes containers and is refused for callers inside a Docker network."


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


def refuse_docker_network_caller(request: Any) -> None:
    """Raise 403 when the request comes from a Docker network (or from no known address)."""
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if is_docker_network_caller(host):
        raise HTTPException(status_code=403, detail=REFUSAL)
