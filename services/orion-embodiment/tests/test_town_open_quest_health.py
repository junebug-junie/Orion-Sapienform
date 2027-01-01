"""GET /health carries the open-quest cap gate (EMBODIMENT_TOWN_ORION_OPEN_QUESTS_MAX).

The gate's refusal also goes out on orion:town:sim:event:result, but nothing in this
repo persists that envelope, and the container log rolls in roughly 14 h. The block
below is what makes a shut quest lane countable while the process lives.
"""
from __future__ import annotations

import asyncio
import os

# Same guard as test_town_self_start_health.py: the worker reads EMBODIMENT_FCC_ENV_PATH
# at construction, and a sandboxed runner cannot read /root/.fcc/.env.
os.environ.setdefault("EMBODIMENT_FCC_ENV_PATH", "/tmp/nonexistent-embodiment-fcc-test.env")


def test_health_shows_the_open_quest_gate_block() -> None:
    from app import main

    out = asyncio.run(main.health())
    assert out["status"] == "ok"
    block = out["town_open_quests"]
    # A bare import never starts the bridge, so the block says so rather than
    # reporting zero checks as if the gate had run and found room.
    assert block["started"] is False
    assert block["max"] == 2  # settings.py:86 default for the key this PR makes real
