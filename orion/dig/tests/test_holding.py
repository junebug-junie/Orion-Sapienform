"""`dig fading`, `dig hold`, `dig letgo` (living memory, build 1). A fake store stands in for the three tables."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.dig import holding as H

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
OLD, NEW, USED = "episode_memory:old", "episode_memory:new", "episode_memory:used"


@pytest.fixture(autouse=True)
def inside_a_turn(monkeypatch):
    monkeypatch.setattr("orion.dig.look.turn_id", lambda: "turn-1")


class Store:
    def __init__(self, mirror=True):
        ago = lambda d: (NOW - timedelta(days=d)).isoformat()  # noqa: E731
        self.memories = [{"ref": OLD, "text": "The canal walk was cold.", "strength": 0.9, "occurred_at": ago(120)},
                         {"ref": NEW, "text": "The bakery had closed.", "strength": 0.5, "occurred_at": ago(1)},
                         {"ref": USED, "text": "The kiln cooled overnight.", "strength": 0.4, "occurred_at": ago(120)}]
        self.marks = [{"memory_ref": USED, "output_ref": "chat_history_log:1", "organ": "chat", "at": ago(2), "quote": "the kiln cooled"}]
        self.holds, self.acts, self.mirror = [], [], mirror

    def run(self, sql, flags):
        assert "\\" not in sql  # ReadOnlyPsql refuses any backslash
        rows = (self.memories if "FROM episode_memory m" in sql else self.marks if "FROM memory_mark" in sql
                else [h for h in self.holds if "WHERE event_id" not in sql or h["event_id"] in sql])
        return "\n".join(json.dumps(r) for r in rows), 0

    def publish(self, event):
        if self.mirror:
            self.holds.append(event.model_dump(mode="json"))

    def do(self, action, *args, at=NOW):
        return H.run_hold(action, args, self, publish=self.publish, publish_act=self.acts.append, now=at, sleep=lambda s: None)[0]


def test_fading_lists_the_old_unused_memory_and_not_the_used_or_new_one():
    lines = "\n".join(H.cmd_fading([], Store(), now=NOW)[0])
    assert OLD in lines and NEW not in lines and USED not in lines
    assert "fading (under 25 of 100 near): 1 of 3" in lines


def test_fading_with_words_looks_only_at_those():
    assert "0 of 1 memories" in H.cmd_fading(["bakery"], Store(), now=NOW)[0][0]


def test_hold_keeps_it_where_it_is_and_letgo_returns_it_to_the_curve():
    s = Store()
    s.do("hold", "old", "--because", "It was a good day.")
    assert s.holds[0]["because"] == "It was a good day." and s.holds[0]["turn_corr"] == "turn-1"
    later = NOW + timedelta(days=60)
    near = {m["ref"]: m["near"] for m in H._memories(s, later)}
    assert near[OLD] == pytest.approx(0.5 ** 4) and "held because: It was a good day." in "\n".join(H.cmd_fading([], s, now=later)[0])
    s.do("release", OLD, "--because", "Enough.", at=later)
    assert {m["ref"]: m["near"] for m in H._memories(s, later)}[OLD] == pytest.approx(0.5 ** 6)
    opened, closed = s.acts[0]
    assert len(s.acts) == 2 and "It was a good day." in json.dumps(closed.model_dump(mode="json"))


def test_a_held_memory_can_be_held_again_only_once_it_came_nearer():
    s = Store()
    s.do("hold", "old", "--because", "first")
    with pytest.raises(H.HoldError, match="already held at 6 of 100, because: first"):
        s.do("hold", "old", "--because", "again", at=NOW + timedelta(days=9))
    later = NOW + timedelta(days=10)
    s.marks.append({"memory_ref": OLD, "output_ref": "chat_history_log:2", "organ": "chat", "at": later.isoformat(), "quote": "the canal walk"})
    s.do("hold", "old", "--because", "It came back.", at=later)
    [m] = [m for m in H._memories(s, later + timedelta(days=90)) if m["ref"] == OLD]
    assert m["near"] == pytest.approx(1.0) and m["because"] == "It came back."


@pytest.mark.parametrize("action, args, why", [
    ("hold", ["old"], "say why"), ("hold", ["old", "--because"], "usage"), ("hold", ["nope", "--because", "x"], "no live memory"),
    ("release", ["old", "--because", "x"], "not held"), ("hold", ["old'; drop", "--because", "x"], "not a memory id"),
    ("hold", ["person_fact:1", "--because", "x"], "only memories of episodes"),
])
def test_what_cannot_be_held_is_said_and_nothing_is_sent(action, args, why):
    s = Store()
    with pytest.raises(H.HoldError, match=why):
        s.do(action, *args)
    assert s.holds == [] and s.acts == []


def test_a_hold_that_did_not_land_is_not_called_held_and_its_act_did_not_produce():
    landed, lost = Store(), Store(mirror=False)
    landed.do("hold", "old", "--because", "x")
    assert "NOT seen" in lost.do("hold", "old", "--because", "x")[0]
    good, bad = (json.dumps(s.acts[0][1].model_dump(mode="json")) for s in (landed, lost))
    assert '"value": 1.0' in good and '"note": "held: x"' in good
    assert '"value": 0.0' in bad and "sent, and not seen in the table (held): x" in bad


def test_a_slow_writer_is_waited_for():
    s, waited = Store(mirror=False), []

    def sleep(sec):
        waited.append(sec)
        if sum(waited) > 10.1:  # the slowest of 171 want events took 10.0 s
            s.mirror, s.holds = True, [e.model_dump(mode="json") for e in sent]
    sent = []
    lines = H.run_hold("hold", ["old", "--because", "x"], s, publish=sent.append, publish_act=s.acts.append, now=NOW, sleep=sleep)[0]
    assert lines[0].startswith("held") and '"value": 1.0' in json.dumps(s.acts[0][1].model_dump(mode="json"))


def test_outside_a_turn_nobody_holds_in_orions_name(monkeypatch):
    monkeypatch.setattr("orion.dig.look.turn_id", lambda: None)
    s = Store()
    with pytest.raises(H.HoldError, match="only inside one of Orion's turns"):
        s.do("hold", "old", "--because", "x")
    assert s.holds == [] and s.acts == []


def test_a_missing_grant_is_named():
    class Denied:
        def run(self, sql, flags):
            return "ERROR: permission denied for table memory_mark", 1
    with pytest.raises(H.HoldError, match="grant_orion_readonly_living_memory"):
        H.cmd_fading([], Denied(), now=NOW)
