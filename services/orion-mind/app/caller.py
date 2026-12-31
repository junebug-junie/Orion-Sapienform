"""Who may answer for Juniper over HTTP. orion-mind had no route that changes anything for her before ``POST /agenda/{id}/answer`` (issue #5158).

Hub is the one caller. It runs on the host's network, so its requests reach this container from the gateway of its own Docker network. Every
other address in Docker's pools is another container, where Orion's tools run, and is refused: an answer "by juniper" must be hers.

A call to the published port also arrives from the gateway address, whoever made it. docker-compose.yml therefore publishes the port on
127.0.0.1 only: no other container and no other machine can reach it there.
"""

from __future__ import annotations

import ipaddress
import socket
import struct
from pathlib import Path
from typing import Optional

from orion.docker_callers import is_docker_network_caller

ROUTES = Path("/proc/net/route")


def gateway(routes: Path = ROUTES) -> Optional[str]:
    """This container's default gateway: the host. None when it can not be read, and then only a caller outside Docker's pools passes."""
    try:
        for line in routes.read_text().splitlines()[1:]:
            f = line.split()
            if f[1] == "00000000" and int(f[3], 16) & 2:
                return socket.inet_ntoa(struct.pack("<L", int(f[2], 16)))
    except (OSError, IndexError, ValueError):
        pass
    return None


def may_answer(host: Optional[str], *, gateway_ip: Optional[str]) -> bool:
    if not is_docker_network_caller(host):
        return True
    try:
        ip = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    return gateway_ip is not None and str(getattr(ip, "ipv4_mapped", None) or ip) == gateway_ip


__all__ = ["gateway", "may_answer"]
