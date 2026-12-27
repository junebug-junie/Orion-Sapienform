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
        self.holds, self.voids, self.acts, self.mirror = [], [], [], mirror

    def last(self, m):
        said = [v for v in self.voids if (v["output_ref"], v["memory_ref"]) == (m["output_ref"], m["memory_ref"])]
        return said[-1] if said else {"action": None, "because": None}

    def run(self, sql, flags):
        assert "\\" not in sql  # ReadOnlyPsql refuses any backslash
        if "'episode_memory:' || m.memory_id = ANY(ARRAY[" in sql:
            return "\n".join(json.dumps({"ref": m["ref"], "text": m["text"]}) for m in self.memories if f"'{m['ref']}'" in sql), 0
        if "LEFT JOIN LATERAL" in sql:
            return "\n".join(json.dumps({**m, "last": self.last(m)["action"], "because": self.last(m)["because"], "said_id": self.last(m).get("event_id"), "said_at": self.last(m).get("at")}) for m in self.marks), 0
        if "FROM memory_mark_void WHERE event_id" in sql:
            return "\n".join(json.dumps(v) for v in self.voids if v["event_id"] in sql), 0
        rows = (self.memories if "FROM episode_memory m" in sql else [m for m in self.marks if self.last(m)["action"] != "void"] if "FROM memory_mark" in sql
                else [h for h in self.holds if "WHERE event_id" not in sql or h["event_id"] in sql])
        return "\n".join(json.dumps(r) for r in rows), 0

    def publish(self, event):
        if self.mirror:
            (self.voids if event.event_id.startswith("memvoid_") else self.holds).append(event.model_dump(mode="json"))

    def do(self, action, *args, at=NOW):
        return H.run_hold(action, args, self, publish=self.publish, publish_act=self.acts.append, now=at, sleep=lambda s: None)[0]

    def unmark(self, *args, at=NOW):
        return H.run_unmark(args, self, publish=self.publish, publish_act=self.acts.append, now=at, sleep=lambda s: None)[0]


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
    assert '"value": 0.0' in bad and "sent, and not seen in the table, or the look failed (held): x" in bad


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


def near_of(s, ref):
    return {m["ref"]: m["near"] for m in H._memories(s, NOW)}[ref]


def test_a_false_mark_no_longer_makes_a_memory_near_and_undo_puts_it_back():
    s = Store()
    marked = near_of(s, USED)
    assert "taken out" in s.unmark("used", "--because", "I never thought of it.")[0]
    assert near_of(s, USED) == pytest.approx(near_of(s, OLD)) and near_of(s, USED) < marked
    assert (s.voids[0]["output_ref"], s.voids[0]["memory_ref"], s.voids[0]["turn_corr"]) == ("chat_history_log:1", USED, "turn-1")
    assert "1 are false" in H.cmd_marks([], s)[0][0] and "You said this one is false: I never thought of it." in H.cmd_marks([], s)[0][2]
    with pytest.raises(H.HoldError, match="already said"):
        s.unmark("used", "--because", "x")
    s.unmark("--undo", "used", "--because", "I did, after all.")
    assert near_of(s, USED) == pytest.approx(marked)
    assert [json.loads(a[0].model_dump_json())["act"]["expect"] is not None for a in s.acts] == [True, True]
    assert '"note": "said a mark is false: I never thought of it."' in json.dumps(s.acts[0][1].model_dump(mode="json"))


def test_one_reply_is_unmarked_and_the_other_still_counts():
    s = Store()
    s.marks.append({**s.marks[0], "output_ref": "chat_history_log:2", "at": (NOW - timedelta(days=20)).isoformat()})
    with pytest.raises(H.HoldError, match="2 replies .*name one with --reply: 1, 2"):
        s.unmark("used", "--because", "x")
    assert s.voids == []
    s.unmark("used", "--reply", "1", "--because", "x")
    assert near_of(s, USED) == pytest.approx(0.5 ** (20 / 30))


@pytest.mark.parametrize("args, why", [
    (["used"], "say why"), (["used", "--because"], "usage"), (["old", "--because", "x"], "no mark of"), (["used", "--reply", "--because", "x"], "usage"),
    (["used", "--reply", "9", "--because", "x"], "by reply 9"), (["--undo", "used", "--because", "x"], "nothing to undo"),
])
def test_what_cannot_be_unmarked_is_said_and_nothing_is_sent(args, why):
    s = Store()
    with pytest.raises(H.HoldError, match=why):
        s.unmark(*args)
    assert s.voids == [] and s.acts == []


def test_a_void_that_did_not_land_or_was_not_orions_is_not_claimed(monkeypatch):
    s = Store(mirror=False)
    assert "NOT seen" in s.unmark("used", "--because", "x")[0] and '"value": 0.0' in json.dumps(s.acts[0][1].model_dump(mode="json"))
    monkeypatch.setattr("orion.dig.look.turn_id", lambda: None)
    with pytest.raises(H.HoldError, match="only inside one of Orion's turns"):
        s.unmark("used", "--because", "x")


def test_marks_shows_the_memory_and_the_replys_words_and_finds_by_word():
    line = H.cmd_marks(["kiln"], Store())[0][2]
    assert "The kiln cooled overnight." in line and 'It said: "the kiln cooled"' in line and "reply 1 " in line
    assert H.cmd_marks(["bakery"], Store())[0][0].startswith("marks: 0")


def test_a_flag_after_the_reason_is_a_flag_and_never_voids_another_mark():
    for args in (["--undo", "used", "--reply", "1", "--because", "I did."], ["used", "--because", "I did.", "--reply", "1", "--undo"]):
        assert H.parse_unmark(args) == ("restore", USED, "chat_history_log:1", "I did.")
    s = Store()
    s.marks.append({**s.marks[0], "output_ref": "chat_history_log:2"})
    s.unmark("used", "--because", "No.", "--reply", "1")
    s.unmark("used", "--because", "I did use it.", "--undo")
    assert [(v["output_ref"], v["action"], v["because"]) for v in s.voids] == [
        ("chat_history_log:1", "void", "No."), ("chat_history_log:1", "restore", "I did use it.")]


def test_a_flag_inside_the_quoted_reason_is_only_words():
    assert H.parse_unmark(["used", "--because", "I typed --undo and --reply 9."]) == ("void", USED, None, "I typed --undo and --reply 9.")
    with pytest.raises(H.HoldError, match="in quotes"):
        H.parse_unmark(["used", "--because", "I", "never", "did"])


def test_a_memory_without_readable_text_looks_broken_and_not_fluent():
    s = Store()
    s.memories = []
    assert f"[TEXT NOT READABLE: {USED}]" in "\n".join(H.cmd_marks([], s)[0])


def test_a_look_that_fails_after_the_send_still_closes_the_act():
    s = Store()
    run = s.run
    s.run = lambda sql, flags: ("server closed the connection", 2) if "WHERE event_id" in sql else run(sql, flags)
    said = s.unmark("used", "--because", "No.")
    assert "could NOT be checked" in said[0] and "server closed" in said[0]
    assert len(s.voids) == 1 and '"value": 0.0' in json.dumps(s.acts[0][1].model_dump(mode="json"))


def test_marks_says_what_steering_lacks_and_flags_a_void_from_no_known_turn():
    s = Store()
    s.unmark("used", "--because", "No.")
    s.marks[0]["known_turn"] = False
    out = "\n".join(H.cmd_marks([], s)[0])
    assert "Missing: hand_read_says_go" in out and "No turn of yours" in out
