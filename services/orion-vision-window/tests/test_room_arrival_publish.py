from __future__ import annotations

import pathlib
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.presence import PresenceTracker  # noqa: E402
from app.room_arrival_coordinator import RoomArrivalCoordinator  # noqa: E402


def test_coordinator_fires_after_absent_to_present_and_sixty_seconds() -> None:
    coord = RoomArrivalCoordinator(streams=("cam0",), min_absent_sec=600.0, min_seen_sec=60.0)
    tr = PresenceTracker(grace_sec=120.0)
    t0 = 1_700_000_000.0
    tr.observe(frozenset(), now=t0)
    tr.observe(frozenset({"person"}), now=t0 + 1)
    snap = tr.observe(frozenset({"person"}), now=t0 + 61)
    coord._prev_state["cam0"] = "absent"  # noqa: SLF001
    coord._stretch_from["cam0"] = "absent"  # noqa: SLF001
    coord._stretch_since["cam0"] = t0 + 1  # noqa: SLF001
    coord._last_absent_ended_at["cam0"] = datetime.fromtimestamp(t0 - 700, tz=timezone.utc)  # noqa: SLF001
    event, narrative, verdict = coord.maybe_fire(
        "cam0",
        snap,
        tr,
        now=t0 + 61,
        identity_hint=None,
        correlation_id="c-1",
    )
    assert verdict.fired and event is not None and "someone" in narrative