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

from typing import Any

from fastapi import HTTPException

from orion.docker_callers import DOCKER_NETS, docker_nets, is_docker_network_caller  # noqa: F401 -- imported from here by Hub's routes

REFUSAL = "This route changes containers and is refused for callers inside a Docker network."


def refuse_docker_network_caller(request: Any) -> None:
    """Raise 403 when the request comes from a Docker network (or from no known address)."""
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if is_docker_network_caller(host):
        raise HTTPException(status_code=403, detail=REFUSAL)
