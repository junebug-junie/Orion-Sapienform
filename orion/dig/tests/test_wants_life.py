"""Hold, rest, wait, meet and mark a want with dig (docs/superpowers/specs/2026-12-24-life-of-a-want-design.md).

The fake store of test_wants.py answers the module's own SQL builders, so each command runs whole: publish, land, read
back. The SQL itself runs against Postgres in services/orion-sql-writer/tests/test_orion_want_pg.py. Made-up rows.
"""
from __future__ import annotations

import re
from datetime import timedelta

import pytest

from orion.dig import wants as W
from orion.dig.__main__ import main
from orion.dig.tests.test_wants import CHAT_TURN, Store, T, _kw, _race

TOWN = {"ref": "project:town", "source": "memories", "n": 3, "last_at": "2026-12-08T10:00:00+00:00"}
PORT = {"ref": "place:harbor", "source": "diary", "n": 1, "last_at": "2026-12-08T10:00:00+00:00"}


@pytest.fixture
def s():
    store = Store()
    store.refs = [TOWN, PORT]
    return store


def say(s, words="a town I help shape", minute=0):
    return W.cmd_write(words, "it is mine too", s, **_kw(s, at=T + timedelta(minutes=minute)))[1]["want_id"]


def do(s, *args, minute=1):
    return W.run_want(list(args), s, **_kw(s, at=T + timedelta(minutes=minute)))[1]


def show(s, wid, minute=60):
    return W.cmd_show(wid, s, now=T + timedelta(minutes=minute))[0]


def hold(s, wid, *about, minute=1):
    return do(s, "hold", wid, *(["--about", *about] if about else []), "--because", "I carry it", minute=minute)


def test_no_read_of_a_mark_needs_the_new_column():
    """Orion's read of about_ref is granted by hand after the pull. A read of the whole row would be refused until then."""
    reads = [W.life_sql("want_aaaaaaaaaaaa")["marks"], W.linked_sql("t1"), W.mark_sql("m1")]
    assert all("row_to_json(m) FROM (SELECT mark_id, " in q and "about_ref" not in q for q in reads)


def test_parse_the_new_words():
    wid = "want_0123456789ab"
    assert W.parse_want(["hold", wid, "--about", "project:town", "place:a,place:b", "place:a", "--because", "x"]) == (
        "hold", {"want_id": wid, "because": "x", "about": ["project:town", "place:a", "place:b"]})
    assert W.parse_want(["hold", wid, "--because", "x"])[1]["about"] == []
    assert W.parse_want(["wait", wid, "--until", "next-touch", "--because", "x"])[1]["wait_for"] == "next_touch"
    assert W.parse_want(["wait", wid, "--until", "2026-12-26T09:00-07:00", "--because", "x"])[1]["wait_for"] == (
        "at:2026-12-26T09:00:00-07:00")
    assert W.parse_want(["not-about", "wanttouch_0123456789ab"]) == (
        "mark", {"touch_id": "wanttouch_0123456789ab", "about_this": False})
    assert W.parse_want(["refs", "town", "harbor"]) == ("refs", {"words": ["town", "harbor"]})
    # A want whose words are one of the new words is still a want.
    assert W.parse_want(["rest", "--because", "tired"]) == ("write", {"words": "rest", "because": "tired"})
    assert W.parse_want(["hold a garden", "--because", "x"])[0] == "write"
    for bad in (["hold", wid], ["hold", "nope", "--because", "x"], ["hold", wid, "--about", "--because", "x"],
                ["hold", wid, "project:town", "--because", "x"], ["rest", wid, "now", "--because", "x"],
                ["hold", wid, "--about", "town", "--because", "x"], ["hold", wid, "--about", "person:juniper", "--because", "x"],
                ["hold", wid, "--about", "a:'b", "--because", "x"], ["hold", wid, "--about", *[f"a:{i}" for i in range(9)], "--because", "x"],
                ["wait", wid, "--because", "x"], ["wait", wid, "--until", "soon", "--because", "x"],
                ["wait", wid, "--until", "2026-12-26T09:00", "--because", "x"], ["about", "want_0123456789ab"], ["refs"]):
        with pytest.raises(W.WantError):
            W.parse_want(bad)


def test_hold_says_what_it_is_about_and_the_words_stay(s):
    wid = say(s)
    lines = hold(s, wid, "project:town", "person:unknown")
    assert lines[0] == f'held {wid}: "a town I help shape" (1 of 5 held)'
    assert "project:town, person:unknown" in lines[1]
    event = s.events[-1]
    assert (event["action"], event["status"], event["words"], event["about"]) == (
        "held", "active", "a town I help shape", ["project:town", "person:unknown"])
    assert event["supersedes_event_id"] == s.events[0]["event_id"] and event["turn_corr"] == CHAT_TURN


def test_a_ref_no_record_names_is_refused_and_nothing_is_saved(s):
    wid = say(s)
    with pytest.raises(W.WantError, match="no record names project:twon"):
        hold(s, wid, "project:town", "project:twon")
    assert len(s.events) == 1


def test_a_hold_about_nothing_is_kept_and_says_nothing_can_touch_it(s):
    wid = say(s, "more ease in what I send")
    said = "nothing that happens can touch it"
    assert said in "\n".join(hold(s, wid))
    text = "\n".join(show(s, wid))
    assert said in text and "nothing has touched it yet" not in text and "quiet since" not in text
    assert said in "\n".join(W.cmd_list(["held"], s, now=T)[0])
    with pytest.raises(W.WantError, match="next touch"):
        do(s, "wait", wid, "--until", "next-touch", "--because", "x")


def test_a_sixth_hold_is_refused_and_names_the_five(s):
    ids = [say(s, f"want number {i}", minute=i) for i in range(6)]
    for i, wid in enumerate(ids[:5]):
        hold(s, wid, "project:town", minute=10 + i)
    with pytest.raises(W.WantError) as exc:
        hold(s, ids[5], "project:town", minute=20)
    assert all(wid in str(exc.value) for wid in ids[:5]) and "want rest" in str(exc.value)
    # Holding a held one again is not a sixth; putting one back makes room.
    assert "(5 of 5 held)" in hold(s, ids[0], "place:harbor", minute=21)[0]
    do(s, "rest", ids[1], "--because", "later", minute=22)
    assert "(5 of 5 held)" in hold(s, ids[5], "project:town", minute=23)[0]
    lines, full = W.cmd_list(["held"], s, now=T + timedelta(minutes=30))
    assert lines[0].startswith("5 want(s) held of at most 5")
    assert {h["want_id"] for h in full["held"]} == {ids[0], ids[2], ids[3], ids[4], ids[5]}


def test_a_plan_needs_a_held_want_and_a_time_ahead(s):
    wid = say(s)
    with pytest.raises(W.WantError, match="not held"):
        do(s, "wait", wid, "--until", "juniper-chat", "--because", "x")
    hold(s, wid, "project:town")
    with pytest.raises(W.WantError, match="already past"):
        do(s, "wait", wid, "--until", "2026-12-09T14:00Z", "--because", "x")
    assert "Juniper's next chat turn" in "\n".join(do(s, "wait", wid, "--until", "juniper-chat", "--because", "I will ask", minute=2))
    assert "waiting for: Juniper's next chat turn (plan made 58m ago, has not come due)" in show(s, wid)
    assert "ends its plan" in "\n".join(hold(s, wid, "place:harbor", minute=3))
    assert not any(x.startswith("waiting for:") for x in show(s, wid))


def test_met_ends_the_hold_leaves_the_active_list_and_can_not_be_changed(s):
    wid, other = say(s), say(s, "a quiet hour", minute=1)
    hold(s, wid, "project:town", minute=2)
    met_lines = do(s, "met", wid, "--because", "the town opened", minute=3)
    assert any(line.startswith(f"met {wid}") for line in met_lines)
    assert s.events[-1]["status"] == "met"
    listed = "\n".join(W.cmd_list([], s, now=T)[0])
    assert other in listed and wid not in listed
    assert "met" in "\n".join(W.cmd_list(["town"], s, now=T)[0])
    assert W.cmd_list(["held"], s, now=T)[0][0].startswith("no want is held")
    for args in (["change", wid, "x", "--because", "y"], ["drop", wid, "--because", "y"], ["hold", wid, "--because", "y"]):
        with pytest.raises(W.WantError, match="met"):
            do(s, *args, minute=4)
    # The same words may be wanted again.
    assert say(s, minute=5) != wid


def test_a_raced_want_is_settled_before_it_is_held(s):
    wid = _race(s)
    with pytest.raises(W.WantError, match="Settle it first"):
        hold(s, wid, "project:town", minute=5)


def _touched(s, wid):
    s.life["orion_want_touch"] = [{
        "touch_id": "wanttouch_00000000000a", "want_id": wid, "record_ref": "episode:e1", "anchor_ref": "project:town",
        "kind": "conversation", "label": "a talk about the harbor", "touched_at": "2026-12-09T15:10:00+00:00"}]


def test_the_want_prints_its_story_and_a_mark_sticks(s):
    wid = say(s)
    hold(s, wid, "project:town")
    assert "nothing has touched it yet" in show(s, wid)
    _touched(s, wid)
    s.life["grammar_acts"] = [{"goal_ref": f"want:{wid}", "act_id": "a1", "actor": "prime", "verb": "carry",
                               "opened_at": "2026-12-09T15:20:00+00:00", "closed_at": None}]
    s.life["orion_project"] = [{"from_want_id": wid, "project_id": "proj_0123456789ab", "title": "My town", "status": "active",
                                "opened_at": "2026-12-09T15:30:00+00:00"}]
    lines = show(s, wid)
    text = "\n".join(lines)
    at = lines.index("story (oldest first):")
    assert [re.match(r"  \S+ \S+ ([\w ]+):", x).group(1) for x in lines[at + 1:at + 5]] == ["said", "held", "touched", "tried"]
    assert "quiet since 2026-12-09 15:20Z (40m ago)" in lines and 'proj_0123456789ab "My town" (active)' in text
    assert "you do you!" in text  # where it was said is still there
    s.life["grammar_acts"] = []
    got = do(s, "not-about", "wanttouch_00000000000a", minute=30)
    assert got[0].startswith("marked wanttouch_00000000000a (a talk about the harbor) as NOT about")
    lines = show(s, wid)
    assert any("NOT about this want" in x for x in lines) and "nothing has touched it yet" in lines
    do(s, "about", "wanttouch_00000000000a", minute=31)
    assert any("(marked: about this want)" in x for x in show(s, wid))
    with pytest.raises(W.WantError, match="no touch"):
        do(s, "about", "wanttouch_00000000000f")


def test_an_unread_table_is_named_and_never_read_as_quiet(s):
    wid = say(s)
    hold(s, wid, "project:town")
    s.denied = {"orion_want_touch", "orion_want_touch_mark"}
    lines = show(s, wid)
    assert "nothing has touched it yet" not in lines
    assert any(x.startswith("NOT READ: touches") and "orion_want_life" in x for x in lines)


def test_a_want_that_was_never_held_reads_as_before(s):
    wid = say(s)
    s.denied = {"orion_want_touch", "orion_want_touch_mark", "orion_want_offer", "orion_project"}
    lines = show(s, wid)
    assert "history (oldest first):" in lines and "story (oldest first):" not in lines


def test_a_long_story_keeps_its_first_line_and_says_what_it_left_out(s):
    wid = say(s)
    hold(s, wid, "project:town")
    s.life["orion_want_touch"] = [{"touch_id": f"wanttouch_{i:012x}", "want_id": wid, "record_ref": f"episode:{i}",
                                   "anchor_ref": "project:town", "kind": "conversation", "label": f"talk {i}",
                                   "touched_at": (T + timedelta(minutes=5 + i)).isoformat()} for i in range(40)]
    lines = show(s, wid)
    at = lines.index("story (oldest first):")
    assert " said: " in lines[at + 1] and "(26 line(s) left out; the file has them)" in lines[at + 2]
    assert "talk 39" in "\n".join(lines)


def test_refs_lists_what_is_on_record_and_says_when_nothing_is(s):
    lines = do(s, "refs", "town", "harbor")
    assert any(x.startswith("project:town  3 conversations") for x in lines) and any("place:harbor  1 diary" in x for x in lines)
    s.refs = []
    assert do(s, "refs", "zebra")[0].startswith("no ref on record")


def test_lag_and_a_missing_turn_are_said(s):
    wid = say(s)
    hold(s, wid, "project:town")
    _touched(s, wid)
    s.lag = True
    assert "UNCONFIRMED" in do(s, "rest", wid, "--because", "x")[-1]
    assert "UNCONFIRMED" in do(s, "not-about", "wanttouch_00000000000a")[-1]
    for args in (["hold", wid, "--because", "x"], ["about", "wanttouch_00000000000a"]):
        with pytest.raises(W.WantError, match="no turn id"):
            W.run_want(args, s, publish=s.publish, turn_corr="")


def test_the_command_line_reaches_them_and_a_mark_goes_out_on_its_own_channel(s, monkeypatch, tmp_path, capsys):
    import orion.dig.__main__ as M

    sent = []
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv(W.TURN_ENV, CHAT_TURN)
    monkeypatch.setattr(M, "_project_psql", lambda: s)
    monkeypatch.setattr(W, "_publish_bus", lambda ev, *to: (sent.append(to), s.publish(ev)))
    monkeypatch.setattr(W.time, "sleep", lambda _s: None)
    wid = say(s)
    assert main(["want", "hold", wid, "--about", "project:town", "--because", "I", "carry", "it"]) == 0
    assert main(["wants", "held"]) == 0 and wid in capsys.readouterr().out
    _touched(s, wid)
    assert main(["want", "not-about", "wanttouch_00000000000a"]) == 0
    assert sent == [(), ("orion:dig:want:touch", "orion.want.touch_mark.v1")]
    assert main(["want", "hold", wid, "--about", "nope", "--because", "x"]) == 1 and "is not a ref" in capsys.readouterr().err
    capsys.readouterr()
    assert main(["want", "help"]) == 0 and "want wait <want_id> --until next-touch|juniper-chat" in capsys.readouterr().out
    assert "want hold|rest|try|met|wait <id>" in M.HELP and "wants held" in M.HELP and "want help" in M.HELP


# --- a try and its answer ----------------------------------------------------------------------

def test_a_try_shows_what_was_expected_beside_what_came_until_orion_answers(s):
    wid = say(s)
    hold(s, wid, "project:town")
    s.life["grammar_acts"] = [{"goal_ref": f"want:{wid}", "act_id": "a0", "actor": "prime", "verb": "carry", "opened_at": T.isoformat(),
                               "closed_at": T.isoformat(), "outcome_value": 1.0, "outcome_note": "an older result"}]
    said = do(s, "try", wid, "--expect", "the plan names", "two streets", "--because", "it is time", minute=2)
    assert 'you expect: "the plan names two streets"' in said
    assert (s.events[-1]["action"], s.events[-1]["expect"], s.events[-1]["status"]) == ("trying", "the plan names two streets", "active")
    assert [h.want_id for h in W._read_held(s)] == [wid]  # a try keeps it held
    lines = show(s, wid)
    at = next(i for i, x in enumerate(lines) if x.startswith("OPEN TRY"))
    assert '"the plan names two streets"' in lines[at] and lines[at + 1] == "  came since: nothing on record yet"
    s.life["grammar_acts"].append({"goal_ref": f"want:{wid}", "act_id": "a1", "actor": "prime", "verb": "carry",
                                   "opened_at": (T + timedelta(minutes=3)).isoformat(), "closed_at": (T + timedelta(minutes=9)).isoformat(),
                                   "outcome_value": 1.0, "outcome_note": "one street drawn"})
    lines = show(s, wid)
    assert "one street drawn" in lines[at + 1] and "older result" not in lines[at + 1]
    assert f"want met | still-open | drop {wid}" in lines[at + 2]
    whats = [m.group(1) for x in lines[lines.index("story (oldest first):") + 1:] if (m := re.match(r"  \S+ \S+ ([\w ]+):", x))]
    assert whats.index("expected") < len(whats) - 1 - whats[::-1].index("came back")
    answer = do(s, "still-open", wid, "--because", "one street, not two", minute=10)
    assert "the plan names two streets" in answer[1] and s.events[-1]["action"] == "still_open"
    assert not any(x.startswith("OPEN TRY") for x in show(s, wid)) and [h.want_id for h in W._read_held(s)] == [wid]


@pytest.mark.parametrize("args", [["met"], ["drop"], ["change", "a town with two streets"]])
def test_each_answer_says_what_was_expected_and_ends_the_try(s, args):
    wid = say(s)
    do(s, "try", wid, "--expect", "two streets", "--because", "now", minute=2)
    assert '"two streets"' in "\n".join(do(s, args[0], wid, *args[1:], "--because", "one came", minute=3))
    assert not any(x.startswith("OPEN TRY") for x in show(s, wid))


def test_a_try_needs_an_expectation(s):
    wid = say(s)
    for bad in (["try", wid, "--because", "x"], ["try", wid, "--expect", "--because", "x"], ["try", wid, "two streets", "--because", "x"]):
        with pytest.raises(W.WantError, match="--expect"):
            do(s, *bad)
    with pytest.raises(W.WantError, match="at most"):
        do(s, "try", wid, "--expect", "x" * 1001, "--because", "x")
    assert len(s.events) == 1


# --- links Orion makes, and touches with no word on them yet --------------------------------------

def test_a_link_to_a_record_is_a_mark_with_the_id_its_touch_will_have(s):
    from orion.wants.offers import touch_id_for

    wid = say(s)
    s.records = {"a1", "camera:on:t"}
    with pytest.raises(W.WantError, match="no stored record act:zz"):
        do(s, "about", wid, "act:zz")
    assert not s.life.get("orion_want_touch_mark")
    touch = touch_id_for(wid, "act:a1")
    assert touch in do(s, "about", wid, "act:a1", minute=2)[0]
    (mark,) = s.life["orion_want_touch_mark"]
    assert (mark["touch_id"], mark["want_id"], mark["record_ref"], mark["about_this"]) == (touch, wid, "act:a1", True)
    assert any("linked: by Orion to [act:a1]" in x for x in show(s, wid))
    # Taken back before the touch row exists: the link stays in the story and says so.
    do(s, "not-about", touch, minute=3)
    assert any("NOT about this want" in x for x in show(s, wid))
    # The row the loop makes from it replaces the "linked" line, and the mark still counts.
    s.life["orion_want_touch"] = [{"touch_id": touch, "want_id": wid, "record_ref": "act:a1", "anchor_ref": f"orion_want:{wid}",
                                   "kind": "act", "label": "my own act", "touched_at": T.isoformat()}]
    text = "\n".join(show(s, wid))
    assert "linked: " not in text and "my own act" in text and "NOT about this want" in text and "have not marked" not in text


def test_a_link_is_to_the_fact_not_to_its_repeat():
    ref = W.parse_want(["about", "want_0123456789ab", "[experience:camera:on:t]"])[1]["record_ref"]
    assert ref == "camera:on:t" and W.same_fact("camera:on:t:at:2026-12-24T10:00") == ref
    with pytest.raises(W.WantError):
        W.parse_want(["about", "want_0123456789ab", "a talk"])


def test_unmarked_touches_are_listed_with_the_command_until_each_is_marked(s):
    wid = say(s)
    hold(s, wid, "project:town")
    _touched(s, wid)
    text = "\n".join(show(s, wid))
    assert "1 touch(es) you have not marked" in text and "want about <touch_id>" in text and "want not-about <touch_id>" in text
    do(s, "about", "wanttouch_00000000000a", minute=30)
    assert "have not marked" not in "\n".join(show(s, wid))


# --- before the migration, and with nothing held ----------------------------------------------

def test_before_the_migration_every_life_command_is_refused_and_nothing_is_sent(s):
    wid = say(s)
    _touched(s, wid)
    s.records, s.ready = {"a1"}, False
    for args in (["hold", wid, "--about", "project:town"], ["rest", wid], ["met", wid], ["still-open", wid], ["try", wid, "--expect", "y"],
                 ["wait", wid, "--until", "juniper-chat"]):
        with pytest.raises(W.WantError, match="not in place yet.*Nothing was sent.*events.about"):
            do(s, *args, "--because", "x")
    for args in (["about", "wanttouch_00000000000a"], ["not-about", "wanttouch_00000000000a"], ["about", wid, "act:a1"]):
        with pytest.raises(W.WantError, match="Nothing was sent.*marks.record_ref"):
            do(s, *args)
    assert len(s.events) == 1 and not s.life.get("orion_want_touch_mark")
    # The words from before still work.
    do(s, "change", wid, "a town we shape", "--because", "ours")
    do(s, "drop", wid, "--because", "enough")
    assert [e["action"] for e in s.events] == ["spoke", "changed", "dropped"]


def test_columns_without_the_check_are_not_ready(s, monkeypatch):
    wid = say(s)
    monkeypatch.setattr(W, "LIFE_ACTIONS", ("held",))
    fake = s.run
    s.run = lambda sql, flags: (fake(sql, flags)[0].replace("'held'", "'spoke'"), 0) if "pg_get_constraintdef" in sql else fake(sql, flags)
    with pytest.raises(W.WantError, match="Still missing: held"):
        hold(s, wid)


def test_nothing_is_held_by_default_and_the_lists_say_how_to_hold(s):
    wid = say(s)
    for args in ([], ["held"]):
        text = "\n".join(W.cmd_list(args, s, now=T)[0])
        assert "None ever is unless you hold it" in text and "want hold <want_id> --about" in text
    hold(s, wid)
    assert f"held now: {wid}" in "\n".join(W.cmd_list([], s, now=T)[0])


def test_what_the_carry_turn_is_told_about_a_want_that_is_not_held_is_what_dig_does(s):
    """orion/prime/wants.py carry_words: trying needs no hold, waiting does, and next-touch needs something it is about."""
    from orion.prime.wants import carry_words

    before, first, _ = carry_words(wid := say(s))
    assert "Only a held want can wait" in before and "`next-touch` needs one" in before and "not held too" in first
    do(s, "try", wid, "--expect", "a page I like", "--because", "to see", minute=1)
    with pytest.raises(W.WantError, match="not held"):
        do(s, "wait", wid, "--until", "next-touch", "--because", "x", minute=2)
    hold(s, wid, minute=3)
    with pytest.raises(W.WantError, match="names nothing on record"):
        do(s, "wait", wid, "--until", "next-touch", "--because", "x", minute=4)
    do(s, "wait", wid, "--until", "juniper-chat", "--because", "x", minute=5)
    hold(s, wid, "project:town", minute=6)
    do(s, "wait", wid, "--until", "next-touch", "--because", "x", minute=7)
    assert s.events[-1]["action"] == "waiting"


def test_a_seat_in_the_now_can_be_marked_as_not_about_and_taken_back(s):
    """The way round, 6b: ``want not-about prior:<id> <record>``."""
    from orion.way_round.seats import pair_touch_id

    belief, row = "prior:self:a:b", "reading_turn:act_1"
    assert W.parse_want(["not-about", belief, f"[experience:{row}]"]) == ("seat", {"about_ref": belief, "record_ref": row, "about_this": False})
    assert W.parse_want(["about", "want_0123456789ab", row])[0] == "link", "a bare want id still links"
    for bad in (["not-about", "arc:1", row], ["not-about", "want_0123456789ab", row], ["not-about", belief, "no record"]):
        with pytest.raises(W.WantError):
            W.parse_want(bad)
    with pytest.raises(W.WantError, match="no stored record"):
        do(s, "not-about", belief, row)
    s.records.add(row)
    got = do(s, "not-about", belief, row)
    assert got[0].startswith(f"marked {row} as NOT about {belief}") and f"dig want about {belief} {row}" in got[1]
    do(s, "about", belief, row)
    marks = [m for m in s.life["orion_want_touch_mark"] if m.get("about_ref") == belief]
    assert [m["about_this"] for m in marks] == [False, True] and {m["touch_id"] for m in marks} == {pair_touch_id(belief, row)}
