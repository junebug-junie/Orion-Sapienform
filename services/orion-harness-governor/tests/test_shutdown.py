"""A governor restart cancels running turns at once, so a deploy never waits for one.

Live 2026-12-17: a pull sat 909 s while the old governor waited on an agent turn, and a chat
message sent in that window was never picked up."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app import bus_listener
from test_lane_dispatch_channels import _FakeBus

SERVICE = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
async def test_stop_cancels_a_running_turn_at_once(monkeypatch):
    events: list[str] = []
    started = asyncio.Event()

    async def handle(_bus, _msg):
        events.append("start")
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events.append("cancelled")
            raise

    monkeypatch.setattr(bus_listener, "_handle_bus_message", handle)
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)
    queue: asyncio.Queue = asyncio.Queue()
    stop = asyncio.Event()
    task = asyncio.create_task(
        bus_listener.run_bus_worker("agent:channel", stop, lane="agent", bus=_FakeBus({"agent:channel": queue}))
    )
    await queue.put({"type": "message", "data": {}})
    await asyncio.wait_for(started.wait(), 2)
    stop.set()
    await asyncio.wait_for(task, 3)
    assert events == ["start", "cancelled"]


def test_docker_kills_a_stuck_governor_within_30_seconds():
    assert "    stop_grace_period: 30s\n" in (SERVICE / "docker-compose.yml").read_text()
