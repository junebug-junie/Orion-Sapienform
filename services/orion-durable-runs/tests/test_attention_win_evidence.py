"""What happened, in words, for each source (attention winner design, step 2). An offer never carries only a label."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[1])]

from app import attention_win_evidence as ev  # noqa: E402

T = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


class Conn:
    def __init__(self, by_sql):
        self.by_sql = by_sql

    async def execute(self, sql, params):
        rows = self.by_sql.get(sql, [])

        class Cur:
            async def fetchall(self):
                return rows
        return Cur()


def find(source, **by):
    return asyncio.run(ev.find(Conn({getattr(ev, k): v for k, v in by.items()}), source, T))


def test_each_source_says_what_happened():
    joint = find("node:prediction.room_joint", JOINT_SQL=[{"joint_id": 7, "excess": 3.1, "top_shares": {
        "office.humidity_pct": 0.2, "office.eco2_ppm": 0.6, "office.lux": -0.001}}])
    assert "lux" not in joint.text
    assert "mostly office eco2 (60% of the miss), office humidity (20% of the miss)" in joint.text
    strain = find("node:substrate.strain", STRAIN_SQL=[{"event_id": "a:1", "occurred_at": T, "reasons": ["gpu_queue_sustained"]}])
    assert strain.text == "my body went under strain at 12:00Z: gpu queue sustained"
    hub = find("world:hub", HUB_SQL=[{"path": "/#hub", "n": 2, "event_id": "h:1"}, {"path": "/#energy", "n": 1, "event_id": "h:2"}])
    assert hub.text == "Juniper is browsing the Hub: /#hub (2 times), /#energy"
    walk = find("node:substrate.perception_walkway", SEEN_SQL=[{"event_id": "v", "narrative": "A car  is parked."}])
    assert walk.text.endswith("it saw: A car is parked.") and walk.ref == "vision_events:v"
    ring = find("node:substrate.street", LABEL_SQL=[{"event_id": "s:1", "label": "someone rang the doorbell"}])
    assert ring.text == "someone rang the doorbell"
    felt = find("node:substrate.feeling", LABEL_SQL=[{"event_id": "f:1", "label": "feeling onset: valence=-0.35, activation=0.62"}])
    assert felt.text.startswith("feeling onset") and felt.ref == "temporal_self_event:f:1"


def test_feeling_win_lookback_is_shorter_than_the_shortest_allowed_gap():
    """Orion PR #5976 r1 Q4: the lookup takes the newest feeling_transition in its window.

    The shortest allowed gap between two transitions is 600 s (FEELING_NEWS_MIN_GAP_SEC).
    A look-back shorter than that can hold only the row that fired.
    """
    assert ev.FEELING_LOOK_BACK.total_seconds() < 600
    assert ev.FEELING_LOOK_BACK.total_seconds() >= 300  # the orienting window itself


def test_a_changed_room_names_what_is_new_and_gone_and_a_dead_camera_is_not_a_change():
    scene = [{"recent": True, "labels": ["desk", "person"]}, {"recent": False, "labels": ["desk", "chair"]}]
    got = find("node:substrate.perception", SCENE_SQL=scene)
    assert "newly in view: person; no longer in view: chair" in got.text
    assert find("node:substrate.perception", SCENE_SQL=scene[:1]) is None
    assert find("node:substrate.perception", SCENE_SQL=[{"recent": True, "labels": ["a"]}, {"recent": False, "labels": ["a"]}]) is None


@pytest.mark.parametrize("source", [*ev.SERIES, *ev.JOINT_FAMILY, *ev.LABEL_KIND, "node:substrate.strain", "world:hub",
                                    "node:substrate.perception", "node:substrate.perception_walkway", "node:something.new"])
def test_no_row_means_no_offer_never_a_bare_label(source):
    assert find(source) is None
