"""Pure fixtures for the issue #3806 light-dominance check."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_camera_light_dominance_check import analyze  # noqa: E402

LOCAL = ZoneInfo("America/Los_Angeles")
ROOM = "node:substrate.perception"
WALK = "node:substrate.perception_walkway"


def _at(local_hour: int, day: int = 1) -> datetime:
    return datetime(2026, 12, day, local_hour, 0, tzinfo=LOCAL).astimezone(timezone.utc)


def test_even_hours_are_not_light_dominated() -> None:
    rows = []
    for h in range(24):
        rows.append((ROOM, _at(h), 0.3))
        rows.append((WALK, _at(h), 0.3))
    lines, dominates = analyze(rows, [])
    assert not dominates
    assert any("dominates=False" in line for line in lines)


def test_lightish_highs_and_high_mean_dominate() -> None:
    rows = []
    # 8 lightish hours at 3.0 nats, 16 other hours at 0.1 — cross_share and mean ratio clear.
    for h in (6, 7, 16, 17, 18, 19, 20, 21):
        rows.append((ROOM, _at(h), 3.0))
    for h in (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15):
        rows.append((ROOM, _at(h), 0.1))
    for h in range(24):
        rows.append((WALK, _at(h), 0.2))
    _, dominates = analyze(rows, [])
    assert dominates
