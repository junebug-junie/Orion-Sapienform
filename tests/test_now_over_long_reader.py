"""A now longer than a reader accepts does not blank it (PR #5640, Orion R3 Q3).

The server may serve more items than a reader's own NOW_MAX_ITEMS (a reader image built before the served cap was
raised). Readers that parse through coerce_temporal_now keep the first NOW_MAX_ITEMS items, count the cut in
dropped_by_total_cap and report the cut as the binding cap. Prime reads the raw dict and keeps its first
NOW_MAX_ITEMS (orion/prime/thought.py now_items); its "N more" line counts the cut and names the cap it applied.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.prime.state import PrimeStateV1
from orion.prime.thought import FrameInputs, build_frame
from orion.schemas.temporal_self import NOW_MAX_ITEMS, coerce_temporal_now

T = datetime(2026, 12, 22, 3, tzinfo=timezone.utc)
OVER = NOW_MAX_ITEMS + 8


def _body(n: int, *, max_items: int, dropped_total: int = 5) -> dict:
    items = [{"event_id": f"reading_turn:over-{i:02d}", "organ": "reading", "source_kind": "reading_turn",
              "label": f"item {i}", "occurred_at": (T - timedelta(minutes=i)).isoformat()} for i in range(n)]
    return {"schema_version": "temporal_self.now.v1", "shown_id": "over", "reader_organ": "prime",
            "since": (T - timedelta(hours=1)).isoformat(), "as_of": T.isoformat(), "items": items,
            "candidates": n + dropped_total, "dropped_by_organ_cap": 0, "dropped_by_total_cap": dropped_total,
            "max_items": max_items}


def test_coerce_keeps_the_first_items_and_counts_the_cut():
    now = coerce_temporal_now(_body(OVER, max_items=OVER))
    assert now is not None, "an over-long now blanked the reader"
    assert [i.event_id for i in now.items] == [f"reading_turn:over-{i:02d}" for i in range(NOW_MAX_ITEMS)]
    assert now.dropped_by_total_cap == 5 + 8
    assert now.max_items == NOW_MAX_ITEMS


def test_coerce_tolerates_a_field_this_reader_does_not_know():
    body = {**_body(4, max_items=24), "a_later_field": 1}
    now = coerce_temporal_now(body)
    assert now is not None and len(now.items) == 4 and now.max_items == 24


def test_prime_frame_shows_its_cap_and_counts_its_own_cut():
    frame = build_frame(PrimeStateV1(), FrameInputs(now=T, orion_now=_body(OVER, max_items=OVER)))
    assert "WHAT YOUR ORGANS LIVED" in frame
    assert "(nothing new from the other organs" not in frame
    assert frame.count("[experience:reading_turn:over-") == NOW_MAX_ITEMS
    assert f"(13 more were recorded and not shown: at most 2 per organ, {NOW_MAX_ITEMS} in all)" in frame
