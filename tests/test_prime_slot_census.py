"""scripts/prime_slot_census.py: what each side counts, by hand-worked numbers."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from scripts import prime_slot_census as census

SPLIT = datetime(2026, 12, 24, tzinfo=timezone.utc)


class Conn:
    def __init__(self, split):
        self.split, self.seen = split, []

    def execute(self, sql, params):
        self.seen.append((sql, params))
        if sql == census.SPLIT_SQL:
            out = [{"at": self.split}]
        elif sql == census.CLOSED_SQL:
            out = [{"closed": 10, "displaced": 7 if params["lo"] < SPLIT else 1}]
        elif sql == census.SNAPSHOT_SQL:
            out = [{"at": SPLIT - timedelta(days=8 - k), "held": h} for k, h in enumerate((3, 3, 2, 3))]
        else:
            out = [{"at": SPLIT + timedelta(hours=k), "note": n} for k, n in enumerate((
                "woke: x | concerns +0 -0 kept 7 | held=7 waiting=2 | no move", "concerns +0 | held=5 waiting=0", "failed: timeout"))]
        return type("C", (), {"fetchall": lambda self: out})()


def test_both_sides_are_counted_with_their_own_number_of_slots():
    out = census.gather(Conn(SPLIT), days=14, split=None, now=SPLIT + timedelta(days=2))
    b, a = out["before"], out["after"]
    assert (b["days"], b["displaced_a_day"], b["all_slots_full"]) == (14, 0.5, {"thoughts": 4, "full": 3, "share": 0.75})
    assert b["all_slots_full_days"] == 8 and "waiting_mean" not in b
    assert (a["days"], a["displaced_a_day"], a["all_slots_full"]) == (2, 0.5, {"thoughts": 2, "full": 1, "share": 0.5})
    assert (a["waiting_mean"], a["waiting_max"]) == (1, 2)
    assert "not recorded then" in census.words(out)


def test_before_the_deploy_there_is_no_after_side():
    out = census.gather(Conn(None), days=14, split=None, now=SPLIT)
    assert out["after"] is None and "no thought from a 7-slot Prime" in census.words(out)
