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
        elif sql == census.TURNS_SQL:
            out = [{"turns": 6, "short": 2, "cut": 5, "most": 3}]
        elif sql == census.CONSENT_SQL:
            out = [{"note": n} for n in ("yes (once) x; block room=2400 dropped=0 concerns=0 cut=7",
                                         "no (conversation) y; block room=900 dropped=4 concerns=3 cut=4", "yes (once) z; block room=600 stale", "no (once) z; block unread")]
        else:
            out = [{"at": SPLIT + timedelta(hours=h), "note": n, "snapshot": snap} for h, n, snap in (
                (0, "woke: x | concerns +0 -0 kept 7 | held=7 waiting=2 | now_refs=21/21 | no move", True),
                (1, "concerns +0 | held=5 waiting=0 | now_refs=15/none", True),
                (2, "failed: timeout", True), (3, "held=7 waiting=1", False), (24 * 9, "held=7 waiting=1", True))
                   if SPLIT + timedelta(hours=h) < params["hi"]]
        return type("C", (), {"fetchall": lambda self: out})()


def test_both_sides_are_counted_with_their_own_number_of_slots():
    out = census.gather(Conn(SPLIT), days=14, split=None, now=SPLIT + timedelta(days=2))
    b, a = out["before"], out["after"]
    assert (b["days"], b["displaced_a_day"], b["all_slots_full"]) == (14, 0.5, {"thoughts": 4, "full": 3, "share": 0.75})
    assert b["all_slots_full_days"] == 8 and "waiting_mean" not in b
    assert (a["days"], a["displaced_a_day"], a["all_slots_full"]) == (2, 0.5, {"thoughts": 2, "full": 1, "share": 0.5})
    assert (a["waiting_mean"], a["waiting_max"]) == (1, 2)
    assert "not recorded then" in census.words(out)


def test_the_after_share_counts_the_same_kind_of_thought_over_as_many_days_as_before():
    """A thought with no snapshot, or later than the 8 days the before side has, is not in the compared share."""
    a = census.gather(Conn(SPLIT), days=14, split=None, now=SPLIT + timedelta(days=12))["after"]
    assert a["days"] == 12 and a["all_slots_full_days"] == 8
    assert a["all_slots_full"] == {"thoughts": 2, "full": 1, "share": 0.5}
    assert a["all_slots_full_every_thought"] == {"thoughts": 4, "full": 3, "share": 0.75}


def test_the_after_side_says_how_often_a_turn_did_not_show_every_concern():
    out = census.gather(Conn(SPLIT), days=14, split=None, now=SPLIT + timedelta(days=2))
    assert "left a concern out: 2 of 6 (most left out: 3)" in census.words(out)
    assert "WHERE dropped IS NOT NULL" in census.TURNS_SQL  # an unknown count is never a zero


def test_the_after_side_says_whether_held_refs_reached_the_now_and_what_room_an_ask_left():
    """"none" (no count came back) and fewer than sent are both not confirmed (Orion, PR #5769)."""
    a = census.gather(Conn(SPLIT), days=14, split=None, now=SPLIT + timedelta(days=2))
    assert a["after"]["now_refs"] == {"thoughts": 3, "confirmed": 1}
    # Fewer than sent, a failed read (no now_refs), and a thought that held nothing (not counted at all).
    assert census.now_refs(["held=7 waiting=0 | now_refs=21/12", "held=7 waiting=0", "held=0 waiting=0", None]) == {
        "thoughts": 2, "confirmed": 0}
    # The tightest ask came while Prime's block was stale: its room still counts.
    assert a["after"]["consent_room"] == {"asks": 4, "with_a_block": 2, "room_least": 600, "room_median": 900,
                                          "left_a_concern_out": 1}
    assert "confirmed in 1 of 3" in census.words(a) and "room least 600, median 900" in census.words(a)


def test_before_the_deploy_there_is_no_after_side():
    out = census.gather(Conn(None), days=14, split=None, now=SPLIT)
    assert out["after"] is None and "no thought from a 7-slot Prime" in census.words(out)
