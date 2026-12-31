"""Say which need a want is for, and follow a want back to the need it began as (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md).

The fake store of test_wants.py; the SQL itself runs in services/orion-sql-writer/tests/test_orion_want_pg.py. Made-up rows.
"""
from __future__ import annotations

from datetime import timedelta

import pytest

from orion.dig import wants as W
from orion.dig.__main__ import main
from orion.dig.tests.test_wants import CHAT_TURN, Store, T
from orion.dig.tests.test_wants_life import do, hold, say, show

WID, OPEN, BROUGHT = "want_0123456789ab", "needreach_00000000000a", "needreach_00000000000b"


@pytest.fixture
def s():
    store = Store()
    store.refs = [{"ref": "project:town", "source": "memories", "n": 1, "last_at": None}]
    store.life["orion_need_reach"] = [need(OPEN)]
    return store


def need(reach_id, want_id=None, minute=-10, quiet=None):
    return {"reach_id": reach_id, "need": "connection", "need_ref": "silence:1", "line": "a longer quiet than most", "want_id": want_id,
            "reached_at": (T + timedelta(minutes=minute)).isoformat(),
            "quiet_at": quiet and (T + timedelta(minutes=quiet)).isoformat()}


def test_parse_needs_wherever_they_stand():
    assert W.parse_want(["a", "talk", "--because", "it", "helps", "--for", "connection"]) == (
        "write", {"words": "a talk", "because": "it helps", "serves": ["connection"]})
    assert W.parse_want(["a talk", "--for", "surprise,learning", "--from-need", OPEN, "--because", "x"]) == (
        "write", {"words": "a talk", "because": "x", "serves": ["surprise", "learning"], "from_need": OPEN})
    assert W.parse_want(["a talk", "--because", "x", "--for", "surprise,", "learning"])[1]["serves"] == ["surprise", "learning"]
    assert W.parse_want(["hold", WID, "--about", "project:town", "--for", "connection", "--because", "x"]) == (
        "hold", {"want_id": WID, "because": "x", "about": ["project:town"], "serves": ["connection"]})
    # A wrong need is refused, never kept as a word of the reason. The horizon is a need, but no want can be for it here.
    for bad in (["a", "--because", "x", "--for", "conection"], ["a", "--because", "x", "--for"], ["a", "--because", "x", "--for", "horizon"],
                ["a", "--because", "x", "--for", "connection,"  "nope"], ["a", "--because", "x", "--from-need", "needreach_1"],
                ["a", "--because", "x", "--from-need"], ["rest", WID, "--because", "x", "--for", "connection"],
                ["change", WID, "b", "--because", "x", "--from-need", OPEN], [WID, "--for", "connection"]):
        with pytest.raises(W.WantError):
            W.parse_want(bad)
    # Inside quotes it is a word.
    assert W.parse_want(["a", "--because", "I looked --for it"])[1] == {"words": "a", "because": "I looked --for it"}


def test_a_new_want_from_an_open_need_starts_its_story_there(s):
    said = do(s, "a longer talk", "--because", "it is quiet", "--for", "connection", "--from-need", OPEN)
    (event,) = s.events
    assert (event["serves"], event["from_need"]) == (["connection"], OPEN)
    assert "for: connection" in said[2] and '"a longer quiet than most"' in said[3] and "not held yet" in said[4]
    wid = event["want_id"]
    s.life["orion_need_reach"][0]["quiet_at"] = (T + timedelta(minutes=40)).isoformat()
    s.life["orion_project"] = [{"from_want_id": wid, "project_id": "proj_0123456789ab", "title": "A letter", "status": "active",
                                "opened_at": (T + timedelta(minutes=20)).isoformat()}]
    lines = show(s, wid)
    assert lines[0] == 'It began as: the need connection (2026-12-09 14:50Z): "a longer quiet than most"'
    assert lines[1].startswith(f"{wid} active") and "for: connection, in your word" in lines
    story = lines[lines.index("story (oldest first):") + 1:]
    assert [x.split(": ")[0].split("Z ")[1] for x in story[:4]] == ["need", "said", "goal", "need quiet"]
    assert "the need was seen to be quiet 2026-12-09 15:40Z" in story[3] and "because" not in story[3]


def test_a_want_a_need_reached_for_says_the_want_was_there_first(s):
    wid = say(s)
    hold(s, wid, "project:town")
    s.life["orion_need_reach"].append(need(BROUGHT, wid, minute=5))
    lines = show(s, wid)
    assert lines[0].startswith("It began as: a want said 2026-12-09 15:00Z. Later the need connection reached for it")
    assert any(" need: connection reached for this want" in x for x in lines)
    assert not any(x.startswith("It began as") for x in show(s, say(s, "a quiet hour", minute=3)))


def test_the_open_need_must_be_on_record_and_open(s):
    wid = say(s)
    s.life["orion_need_reach"].append(need(BROUGHT, wid))
    for reach_id, why in (("needreach_0000000000ff", "on record"), (BROUGHT, "was not an open need")):
        with pytest.raises(W.WantError, match=why):
            do(s, "a talk", "--because", "x", "--for", "connection", "--from-need", reach_id)
        with pytest.raises(W.WantError, match=why):
            do(s, "hold", wid, "--because", "x", "--from-need", reach_id)
    assert len(s.events) == 1


def test_wants_for_a_need_lists_the_ones_in_force_held_first(s):
    a, b, c = (say(s, words, minute=i) for i, words in enumerate(("first", "second", "third")))
    assert W.cmd_list(["--for", "connection"], s, now=T)[0][0].startswith("no active want is named for connection")
    do(s, "hold", a, "--because", "x", "--for", "connection", minute=5)
    do(s, "hold", b, "--because", "x", "--for", "connection", minute=6)
    do(s, "hold", c, "--because", "x", "--for", "learning", minute=7)
    do(s, "rest", b, "--because", "later", minute=8)
    lines, full = W.cmd_list(["--for", "connection"], s, now=T + timedelta(hours=1))
    assert [(w["want_id"], w["held"]) for w in full["wants"]] == [(a, True), (b, False)] and a in lines[1] and "not held" in lines[2]
    # A newer hold for another need ends it, and so does a drop.
    said = do(s, "hold", a, "--because", "x", minute=9)
    assert "it was held for: connection. This hold names no need" in said[-1]
    do(s, "drop", b, "--because", "x", minute=10)
    assert W.cmd_list(["--for", "connection"], s, now=T)[1]["wants"] == []
    assert "  for: learning" in W.cmd_list(["held"], s, now=T)[0]
    for bad in (["--for"], ["--for", "connection", "town"], ["--for", "connection,learning"], ["--for", "horizon"]):
        with pytest.raises(W.WantError):
            W.cmd_list(bad, s)


def test_before_the_migration_naming_a_need_is_refused_and_nothing_is_sent(s):
    wid = say(s)
    s.needs_ready = False
    for args in (["a talk", "--because", "x", "--for", "connection"], ["hold", wid, "--because", "x", "--for", "connection"],
                 ["a talk", "--because", "x", "--from-need", OPEN]):
        with pytest.raises(W.WantError, match="Nothing was sent.*needs.serves.*orion_need_reach_v1"):
            do(s, *args)
    assert len(s.events) == 1
    hold(s, wid)  # a hold that names no need still works
    assert s.events[-1]["action"] == "held"


def test_an_unread_need_table_is_named_in_the_story(s):
    wid = say(s)
    hold(s, wid)
    s.denied = {"orion_need_reach"}
    assert any(x.startswith("NOT READ: reaches") and "the needs of a want or their read grant" in x for x in show(s, wid))


def test_an_offer_says_how_often_prime_saw_it_and_an_unread_count_is_not_never(s):
    wid = say(s)
    hold(s, wid, "project:town")
    s.life["orion_need_reach"].append(need(BROUGHT, wid, minute=5))
    ref = f"want:{wid}:wantoffer_{BROUGHT[10:]}"

    def line():
        return next(x for x in show(s, wid) if " need: connection reached" in x)

    s.life["prime_thought_attention"] = [{"thought_at": T + timedelta(minutes=30), "event_refs": [ref]}]
    assert "; shown in 1 thought:" in line()                                       # seen, so it does not matter when the records began
    s.life["prime_thought_attention"][0]["event_refs"] = ["want:other"]
    assert "was not recorded then" in line()
    s.life["prime_thought_attention"].append({"thought_at": T - timedelta(days=1), "event_refs": []})
    assert "; in no thought on record:" in line()
    s.life["prime_thought_attention"][0]["event_refs"] = None
    assert "1 thought of that day kept none" in line() and "never shown" not in line()
    s.denied = {"prime_thought_attention"}
    assert "how often it was shown could not be read" in line() and "never shown" not in "\n".join(show(s, wid))


def test_the_refused_rises_of_the_needs_a_want_is_for(s):
    def refused(need_name, reason="day_full", n=1):
        return {"need": need_name, "need_ref": f"{need_name}:{n}", "reason": reason, "first_at": T.isoformat(), "last_at": T.isoformat(), "passes": n}

    plain = say(s)
    wid = do(s, "a longer talk", "--because", "x", "--for", "connection", minute=1) and s.events[-1]["want_id"]     # never held
    s.life["orion_need_refusal"] = [refused("surprise"), *(refused("connection", n=n) for n in range(1, 8))]
    lines = show(s, wid)
    at = lines.index("rises of connection that made no offer (newest 5, 2 more on record):")
    assert "connection [connection:1]: the day's offers were used up (day_full, 1 pass)" in lines[at + 1] and "surprise" not in "\n".join(lines)
    assert "made no offer" not in "\n".join(show(s, plain))
    s.denied = {"orion_need_refusal"}
    [said] = [x for x in show(s, wid) if "NOT READ" in x]
    assert said.startswith("NOT READ: refused rises of connection") and "orion_need_refusal_v1.sql" in said and "does not mean there were none" in said


def test_a_pursuit_that_ended_with_no_answer_is_in_the_story(s):
    wid = say(s)
    hold(s, wid, minute=1)
    s.life["orion_pursuit"] = [{"pursuit_id": "pursuit_aaaaaaaaaaaa", "want_id": wid, "state": "let_go", "opened_at": T.isoformat(),
                                "ended_at": (T + timedelta(minutes=9)).isoformat()}]
    assert any("the pursuit ended and the want has no answer (it was let go) (pursuit_aaaaaaaaaaaa)" in x for x in show(s, wid))
    do(s, "still-open", wid, "--because", "not yet", minute=12)
    assert not any("has no answer" in x for x in show(s, wid))
    s.denied = {"orion_pursuit"}
    assert any(x.startswith("NOT READ: pursuits") for x in show(s, wid))


def test_a_want_with_no_need_is_sent_as_before_and_one_with_a_need_reads_back(s):
    wid = say(s)
    hold(s, wid)
    plain, named = (W.OrionWantEventV1(**{k: v for k, v in s.events[-1].items() if k != "stored_at"} | more)
                    for more in ({}, {"serves": ["learning"], "from_need": OPEN}))
    assert not {"serves", "from_need"} & set(W.wire_payload(plain))
    assert W.OrionWantEventV1(**W.wire_payload(named)) == named and W.wire_payload(named)["serves"] == ["learning"]


def test_the_command_line_reaches_them(s, monkeypatch, tmp_path, capsys):
    import orion.dig.__main__ as M

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv(W.TURN_ENV, CHAT_TURN)
    monkeypatch.setattr(M, "_project_psql", lambda: s)
    monkeypatch.setattr(W, "_publish_bus", lambda ev, *to: s.publish(ev))
    monkeypatch.setattr(W.time, "sleep", lambda _s: None)
    assert main(["want", "a", "talk", "--because", "quiet", "--for", "connection", "--from-need", OPEN]) == 0
    assert main(["wants", "--for", "connection"]) == 0 and s.events[0]["want_id"] in capsys.readouterr().out
    assert main(["wants", "--for", "hunger"]) == 1 and "connection, surprise, learning" in capsys.readouterr().err
    assert main(["want", "help"]) == 0 and "--from-need <reach_id>" in capsys.readouterr().out
    assert "wants --for <need>" in M.HELP
