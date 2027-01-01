"""A roam segment that an older writer refused can be put back, once, and only when the schema now takes it."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from app.roam_segment_replay import replay

T0 = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)


def seg(n, **over):
    return {"kind": "physical_body.roam_segment.v1", "segment_id": f"s{n}", "roam_id": "r1", "lease_id": "w", "seq_no": n,
            "started_by": "orion", "intent": "x", "correlation_id": "c", "speed_ceiling": 180, "driven_share": 1.0,
            "started_at": (T0 + timedelta(seconds=30 * n)).isoformat(), "shift_px_total": 1.0, "trace": [], "events": [],
            "ended_at": (T0 + timedelta(seconds=30 * n + 30)).isoformat(), **over}


class Table:
    def __init__(self):
        self.rows = {}

    def store(self, s, *, node, received_at):
        new = s.segment_id not in self.rows
        self.rows.setdefault(s.segment_id, s)
        return new


def run(rows, table, apply=True):
    return replay(rows, store=table.store, apply=apply, say=lambda line: None)


def test_a_refused_last_segment_is_stored_once_and_in_the_order_it_was_driven():
    table = Table()
    rows = [(7, json.dumps(seg(1, roam_ended_reason="eyes_lost")), T0), (8, seg(0), T0), (9, seg(0), T0)]
    assert run(rows, table)["stored"] == 2
    assert list(table.rows) == ["s0", "s1"] and table.rows["s1"].roam_ended_reason == "eyes_lost"
    again = run(rows, table)
    assert again["stored"] == 0 and again["already_there"] == 2


def test_without_apply_nothing_is_stored():
    table = Table()
    assert run([(1, seg(0), T0)], table, apply=False)["would_store"] == 1 and table.rows == {}


def test_a_segment_the_schema_still_refuses_is_counted_and_stops_nothing():
    table = Table()
    got = run([(1, seg(0, roam_ended_reason="no_such_word"), T0), (2, "not json", T0), (3, seg(1), T0)], table)
    assert got["still_refused"] == 2 and list(table.rows) == ["s1"]
