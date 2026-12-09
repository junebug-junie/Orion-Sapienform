"""A consolidation window's related refs are turn ids, never whole turns (#4752 measurement)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.integration.organs import load_organs
from orion.temporal_self import sources as S
from orion.temporal_self.now import NOW_REF_MAX, build_now

T = datetime(2026, 12, 8, 18, 47, tzinfo=timezone.utc)


def test_window_close_keeps_the_correlation_id_of_each_turn_object():
    turns = [{"correlation_id": "c-1", "prompt": "a long chat turn " * 200, "response": "r"}, "c-2", {"prompt": "x"},
             None]
    ev = S.consolidation_window_close({"memory_window_id": "w1", "closed_at": T, "turn_correlation_ids": turns,
                                       "close_reason": "legacy:time_gap", "source_platform": "hub"})
    assert ev is not None
    assert ev.related_refs == ["c-1", "c-2"]


def test_the_now_leaves_out_a_stored_ref_that_is_not_an_id():
    reg = load_organs()
    bad = "{'prompt': '" + "x" * 7000 + "'}"
    row = {"event_id": "consolidation_window_close:w1", "source_kind": "consolidation_window_close",
           "occurred_at": T, "label": "", "verdict": None, "payload": {}, "salience": None, "surprise_nats": None,
           "related_refs": [bad, "c-1", "u" * NOW_REF_MAX]}
    now = build_now([row], "prime", since=T - timedelta(hours=1), as_of=T, shown_id="s", registry=reg)
    assert now.items[0].related_refs == ["c-1", "u" * NOW_REF_MAX]
