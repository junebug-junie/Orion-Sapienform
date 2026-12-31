"""Orion's tests on their own mind, in Hub (issue #3291): the desk, the routes, and the two real runs.

The runs are the real ones of scripts/curiosity_investigation.py, up to the prompt they send. Made-up words only."""
from __future__ import annotations

import ast
import asyncio
import logging
import re
import sys
from dataclasses import replace
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.curiosity.now_section import HEADER as NOW_HEADER, format_now_section
from orion.curiosity.self_question_pool import SelfQuestion
from orion.integration.evals.run_now_ablation_eval import ablate
from orion.self_tests import store
from orion.self_tests.card import card_body
from orion.self_tests.never_touch import QUESTIONS, RunFacts, reason
from scripts import self_test_desk as D
from scripts.self_test_routes import router
from test_curiosity_investigation import _FakeBus, _graph_loop
from test_curiosity_self_inquiry import _DefinitionReader, _GrantConn, _self_loop
from test_shown_desk import _choices, _Now, _same

LOOP = _graph_loop(_FakeBus())      # another test may load the module again, so patches go to the one the loops really use
CODE = type(LOOP)._tick.__globals__

HUB = Path(__file__).resolve().parents[1]
T = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
PLAIN = SelfQuestion(question_id="lived.orion.made_up", text="A made-up question?", family="lived", pinned=False, minted_by="orion", status="open",
                     ask_count=0, last_asked_at=None)
LINES = ["investigate", "self_inquiry"]


class _Feed(_Now):
    enabled = True

    def log_not_shown(self, run_id, why):
        return None

    def keep_reason(self, run_id):
        return None

    def take_reason(self, run_id):
        return ""

    async def record_turn_cites(self, *_a, **_kw):
        return None


class _Desk:
    """The desk of a run: it draws what the test says, when the run may draw at all."""

    def __init__(self, lost=None, answer=()) -> None:
        self.lost, self.answer, self.drawn, self.told, self.turns, self.feeds = lost, list(answer), [], [], [], []

    async def draw(self, run_id, facts, *, pinned):
        self.drawn.append((facts, pinned))
        return store.USUAL if self.lost is None or reason(facts) else store.Draw(True, self.lost)

    async def tell(self, run_id):
        self.told.append(run_id)
        return self.answer

    def note_turn(self, run_id, turn_id):
        self.turns.append((run_id, turn_id))

    def note_feed(self, run_id, feed):
        self.feeds.append(feed)


class _Shown:
    def __init__(self, shown=None, unread=False) -> None:
        self.shown, self.fails, self.unread = shown, unread, deque()

    async def for_run(self, run_id, *, question_id=None):
        if self.fails:
            self.unread.append(run_id)
        return self.shown

    async def record_run(self, *_a):
        return None


def _run(line, desk, *, shown=None, question=PLAIN, monkeypatch, force=False):
    bus, feed = _FakeBus(), _Feed()
    if line == "investigate":
        loop = _graph_loop(bus, self_test_desk=desk, shown_desk=shown)
        loop._now_reader = feed
        assert asyncio.run(loop.tick(force=force)) is None
    else:
        monkeypatch.setitem(type(_self_loop(bus))._self_inquire.__globals__, "pick_question", lambda **_kw: question)
        loop = _self_loop(bus, reader=_DefinitionReader(write_definition=False, write_lived_answer=True), conn=_GrantConn(recent_lived_asks=False),
                          kickoff_via_cortex=False, self_test_desk=desk, shown_desk=shown)
        loop._now_reader = feed
        assert asyncio.run(loop.tick_self_inquiry(force=force)) is None
    return loop.seen_prompt, feed


@pytest.mark.parametrize("line", LINES)
def test_switched_off_not_drawn_and_not_lost_are_the_same_prompt(line, monkeypatch):
    usual, feed = _run(line, None, monkeypatch=monkeypatch)
    assert NOW_HEADER in usual and feed.limits == [None]
    outside = _Desk(None)
    assert _same(_run(line, outside, monkeypatch=monkeypatch)[0]) == _same(usual) and len(outside.drawn) == 1
    if line == "self_inquiry":      # an open run in the test also leaves out the pinned questions, see below
        assert _same(_run(line, _Desk(False), monkeypatch=monkeypatch)[0]) == _same(usual)


@pytest.mark.parametrize("line", LINES)
def test_a_run_without_the_feed_gets_the_prompt_that_the_removal_eval_makes(line, monkeypatch):
    """Acceptance check 7: orion/integration/evals/run_now_ablation_eval.py takes each moment out, and nothing else may differ."""
    usual, _ = _run(line, _Desk(False), monkeypatch=monkeypatch)
    without, feed = _run(line, _Desk(True), monkeypatch=monkeypatch)
    assert feed.limits == [], "the feed was read, so its moments would be marked as shown"
    now = asyncio.run(_Now().read_for_kickoff("r"))
    for item in now.items:
        usual = ablate(usual, item.event_id)
    fixed = [ln for ln in format_now_section(now) if not any(i.event_id in ln for i in now.items)]
    assert usual.count("\n".join(fixed) + "\n") == 1        # the heading and the closing text, with nothing between them
    assert _same(usual.replace("\n".join(fixed) + "\n", "")) == _same(without)
    assert NOW_HEADER not in without and "feed" not in re.sub(r"feed(back|s)", "", " ".join(set(without.split()) - set(usual.split())))


def _lived(*ids):
    return [CODE["OpenLivedQuestion"](question_id=i, text=f"made-up {i}", current=None) for i in ids]


def test_pinned_questions_are_left_out_of_every_run_in_the_test_and_of_no_other(monkeypatch):
    ranked = _lived("lived.who_matters", "lived.orion.a", "lived.care", *(f"lived.orion.{x}" for x in "bcde"))

    async def rank(self, run_id):
        return list(ranked)

    monkeypatch.setattr(type(LOOP), "_rank_open_lived_questions", rank)
    usual, _ = _run("investigate", None, monkeypatch=monkeypatch)
    assert "made-up lived.who_matters" in usual and "made-up lived.orion.c" in usual and "made-up lived.orion.d" not in usual
    outside = _run("investigate", _Desk(None), monkeypatch=monkeypatch)[0]
    assert _same(outside) == _same(usual)
    for lost in (True, False):
        desk = _Desk(lost)
        text, _ = _run("investigate", desk, monkeypatch=monkeypatch)
        assert "made-up lived.who_matters" not in text and "made-up lived.care" not in text
        assert all(f"made-up lived.orion.{x}" in text for x in "abcde")      # the next ones move up
        assert desk.drawn[0][1] is True, "it is recorded that one would have been shown"
    ranked[:] = _lived("lived.orion.a")
    desk = _Desk(False)
    _run("investigate", desk, monkeypatch=monkeypatch)
    assert desk.drawn[0][1] is False


@pytest.mark.parametrize("line", LINES)
@pytest.mark.parametrize("why,kw", [
    ("feed_set", {"shown": _Shown(_choices(feed="short"))}), ("feed_set", {"shown": _Shown(_choices(feed="off"))}),
    ("feed_set", {"shown": _Shown(unread=True)}), ("forced", {"force": True}), ("", {"shown": _Shown(_choices(last_runs="off"))}),
    # set, and Hub's switch is off: this run has the usual feed, so a test may take it
    ("", {"shown": _Shown(replace(_choices(feed="off"), levels={}, not_in_force="this is switched off in Hub"))}), ("", {})])
def test_a_run_orion_set_the_feed_for_and_one_somebody_asked_for_never_draw(line, why, kw, monkeypatch):
    desk = _Desk(True)
    text, feed = _run(line, desk, monkeypatch=monkeypatch, **kw)
    (facts, _), = desk.drawn
    assert reason(facts) == why and facts.kind == line
    assert bool(feed.limits) == (why != "" and "off" not in str(getattr(kw.get("shown"), "shown", "") and kw["shown"].shown.level("now")))


def test_a_pinned_question_and_who_am_i_never_draw(monkeypatch):
    for qid in sorted(q for q in QUESTIONS if q.startswith("lived.") and q != "lived.voice"):
        desk = _Desk(True, answer=["MADE-UP ANSWER"])
        text, feed = _run("self_inquiry", desk, question=SelfQuestion(**{**PLAIN.__dict__, "question_id": qid}), monkeypatch=monkeypatch)
        assert reason(desk.drawn[0][0]) and NOW_HEADER in text and feed.limits == [None]
        assert desk.told == [] and "MADE-UP ANSWER" not in text


@pytest.mark.parametrize("focus,why", [
    (dict(origin="juniper", chat_correlation_id="c"), "from_juniper"), (dict(origin="self", chat_correlation_id="prime:1"), "carried_over"),
    (dict(origin="self", chat_correlation_id="self_question_door:x"), "carried_over"), (dict(origin="self", chat_correlation_id="letter_verify:1"), "carried_over"),
    (dict(origin="self", chat_correlation_id="reverie:1"), "")])
def test_juniper_s_question_and_prime_s_never_draw(focus, why, monkeypatch):
    from orion.curiosity.focus import FocusRow

    async def take(self, view, run_id):
        return FocusRow(focus_id="00000000-0000-0000-0000-000000000001", question="made up?", why="made up", status="taken", created_at=T, **focus)

    monkeypatch.setattr(type(LOOP), "_take_focus", take)
    desk = _Desk(True, answer=["MADE-UP ANSWER"])
    text, _ = _run("investigate", desk, monkeypatch=monkeypatch)
    assert reason(desk.drawn[0][0]) == why
    assert ("MADE-UP ANSWER" in text) == (not why), "a run that no test may touch is not shown an answer either"


@pytest.mark.parametrize("line", LINES)
def test_the_answer_is_shown_in_the_run_and_the_turn_is_kept(line, monkeypatch):
    desk = _Desk(None, answer=["MADE-UP ANSWER", ""])
    text, _ = _run(line, desk, monkeypatch=monkeypatch)
    assert text.count("MADE-UP ANSWER") == 1 and len(desk.told) == 1
    (run_id, turn_id), = desk.turns
    assert run_id == desk.told[0] and turn_id


def test_a_forced_run_is_told_nothing(monkeypatch):
    for line in LINES:
        assert "MADE-UP ANSWER" not in _run(line, _Desk(None, ["MADE-UP ANSWER"]), monkeypatch=monkeypatch, force=True)[0]


@pytest.mark.parametrize("line", LINES)
def test_the_log_does_not_tell_a_draw_from_a_feed_that_could_not_be_read(line, monkeypatch, caplog):
    """Orion can read the logs. That a draw left the feed out is hidden until the test has ended (review of 2026-12-30)."""
    from scripts.curiosity_now import CuriosityNow

    def unreachable():
        raise OSError("made up")

    said = {}
    caplog.set_level("INFO")
    for lost, desk in ((True, _Desk(True)), (False, _Desk(False)), (None, None)):
        caplog.clear()
        reader = CuriosityNow(enabled=True, durable_runs_url="http://made.up", pool_provider=lambda: None, client_factory=unreachable)
        monkeypatch.setattr(sys.modules[__name__], "_Feed", lambda r=reader: r)
        _run(line, desk, monkeypatch=monkeypatch)
        said[lost] = [re.sub(r"run=\w+", "run=R", r.getMessage()) for r in caplog.records if "now" in r.getMessage().lower()]
        if lost is not None:
            assert desk.feeds == ["left out by the draw" if lost else "failed: err=OSError: made up"], "the true reason is kept with the draw"
    assert said[True] == said[False] and "curiosity_now_not_shown run=R" in said[True]
    assert any("curiosity_now_unavailable run=R err=OSError" in x for x in said[None]), "with no test the reason is still written"


@pytest.mark.parametrize("line", LINES)
def test_a_run_that_does_not_take_part_still_logs_why_its_feed_failed(line, monkeypatch, caplog):
    """Tests are switched on, and this run is in none: a real failure stays in the log for Juniper."""
    from scripts.curiosity_now import CuriosityNow

    def unreachable():
        raise OSError("made up")

    caplog.set_level("INFO")
    reader = CuriosityNow(enabled=True, durable_runs_url="http://made.up", pool_provider=lambda: None, client_factory=unreachable)
    monkeypatch.setattr(sys.modules[__name__], "_Feed", lambda: reader)
    desk = _Desk(None)
    _run(line, desk, monkeypatch=monkeypatch)
    assert any("curiosity_now_unavailable" in r.getMessage() and "made up" in r.getMessage() for r in caplog.records) and desk.feeds == []


@pytest.mark.parametrize("line", LINES)
def test_a_feed_that_came_is_noted_with_how_many_moments(line, monkeypatch):
    desk = _Desk(False)
    _run(line, desk, monkeypatch=monkeypatch)
    now = asyncio.run(_Now().read_for_kickoff("r"))
    assert desk.feeds == [f"came with {len(now.items)} moments"]


def test_a_refused_feed_request_does_not_name_its_run_in_the_log(monkeypatch, caplog):
    """httpx logs each answered request with its URL, and the run id is in it (second review of 2026-12-30)."""
    import httpx

    from scripts.curiosity_now import CuriosityNow

    def client():
        return httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(500)))

    caplog.set_level("INFO")
    monkeypatch.setattr(logging.getLogger("httpx"), "filters", [])
    for hide in (False, True):
        caplog.clear()
        reader = CuriosityNow(enabled=True, durable_runs_url="http://made.up", pool_provider=lambda: None, client_factory=client)
        if hide:
            reader.hide_requests()
            reader.keep_reason("run-made-up")
        assert asyncio.run(reader.read_for_kickoff("run-made-up")) is None
        named = [r.getMessage() for r in caplog.records if "run-made-up" in r.getMessage()]
        assert named == ["curiosity_now_not_shown run=run-made-up"] if hide else len(named) == 2


def test_the_loop_hides_the_request_only_while_there_is_a_desk(monkeypatch):
    monkeypatch.setattr(logging.getLogger("httpx"), "filters", [])
    _graph_loop(_FakeBus())
    assert logging.getLogger("httpx").filters == []
    _graph_loop(_FakeBus(), self_test_desk=_Desk())
    assert len(logging.getLogger("httpx").filters) == 1


def test_the_trials_question_is_told_nothing(monkeypatch):
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False, self_test_desk=(desk := _Desk(True, ["MADE-UP ANSWER"])))
    loop._now_reader = _Feed()
    assert asyncio.run(loop.tick_self_inquiry()) is None
    assert desk.told == [] and "MADE-UP ANSWER" not in loop.seen_prompt and NOW_HEADER in loop.seen_prompt


# --- the desk -------------------------------------------------------------------------------------


def test_a_run_whose_stop_or_table_cannot_be_read_is_a_usual_run(caplog):
    facts = RunFacts(kind="investigate", question_id="", family="", from_juniper=False, urgent=False, forced=False, carried_over=False, naming=False, feed_set=False)

    async def fail(*_a):
        raise RuntimeError("made up")

    for pool in (None, SimpleNamespace(fetch=fail)):
        desk = D.SelfTestDesk(pool_provider=lambda p=pool: p)
        assert asyncio.run(desk.draw("run-made-up", facts, pinned=False)) == store.USUAL
        assert asyncio.run(desk.tell("run-made-up")) == []
        desk.note_turn("run-made-up", "") if pool else desk.note_turn("run-made-up", "x")
    assert "run-made-up" not in caplog.text


def _row(**kw):
    return {"test_id": "feed-1", "left_out": "feed", "losses": 2, "expects": "down", "because": "made up", "added_by": "orion", "size_sd": 0.4, "needs": [], "few": False, "created_at": T, "yes_at": None,
            "started_at": None, "ends_at": None, "ended_at": None, "stopped_by": None, "words": None, **kw}


def test_the_card_has_five_states_and_no_draw():
    states = [_row(), _row(yes_at=T), _row(yes_at=T, started_at=T, ends_at=T), _row(ended_at=T, stopped_by="orion"), _row(ended_at=T, words='["made up"]')]
    body = card_body(states)
    assert [t["state"] for t in body["tests"]] == ["asked", "waiting", "running", "stopped", "answered"] and body["open"] == 3
    assert not any(re.search("draw|lost|run", k) for t in body["tests"] for k in t), "no draw and no running count leaves Hub"
    assert "orion_self_test_draw" not in D.CARD_SQL


def _client(desk, host="127.0.0.1") -> TestClient:
    app = FastAPI()
    app.state.self_test_desk = desk
    app.include_router(router)

    async def from_host(scope, receive, send):      # CI's Starlette has no ``TestClient(client=...)``
        await app({**scope, "client": (host, 50000)} if scope["type"] == "http" else scope, receive, send)

    return TestClient(from_host)


class _Card:
    def __init__(self, done=True, fail=False) -> None:
        self.done, self.fail, self.said = done, fail, []

    async def card(self):
        return card_body([_row()])

    async def say_yes(self, test_id, size):
        if self.fail:
            raise RuntimeError("made up")
        self.said.append(("yes", test_id, size))
        return [] if self.done else ["made-up lack"]

    async def stop_test(self, test_id):
        self.said.append(("stop", test_id))
        return self.done


def test_the_routes():
    assert _client(None).get("/api/self-tests").json() == {"ok": True, "enabled": False}
    assert _client(None).post("/api/self-tests/feed-1/yes").status_code == 409
    desk = _Card()
    assert _client(desk).get("/api/self-tests").json()["tests"][0]["state"] == "asked"
    assert [_client(desk).post(f"/api/self-tests/feed-1/{x}").json() for x in ("yes?size=0.35", "stop")] == [{"ok": True}] * 2
    assert desk.said == [("yes", "feed-1", 0.35), ("stop", "feed-1")]
    refused = _client(_Card(done=False)).post("/api/self-tests/feed-1/yes")
    assert refused.status_code == 409 and refused.json()["detail"] == "made-up lack", "Juniper reads what is missing"
    assert _client(_Card(done=False)).post("/api/self-tests/feed-1/stop").status_code == 409
    assert _client(_Card(fail=True)).post("/api/self-tests/feed-1/yes").status_code == 503      # not known is never "done"
    assert _client(desk).post("/api/self-tests/Bad%20Name/yes").status_code == 422


def test_orion_s_turns_cannot_say_yes_through_the_page():
    desk = _Card()
    inside = _client(desk, host="172.18.0.9")
    assert [inside.get("/api/self-tests").status_code, inside.post("/api/self-tests/feed-1/yes").status_code] == [403, 403] and desk.said == []


def test_it_ships_off_and_main_builds_the_desk_only_behind_the_switch():
    from app.settings import Settings

    key = "HUB_SELF_TESTS_ENABLED"
    assert Settings.model_fields[key].default is False
    assert re.search(rf"^{key}=false$", (HUB / ".env_example").read_text(), re.M)
    assert re.search(rf"{key}[=:].*\$\{{{key}:-false\}}", (HUB / "docker-compose.yml").read_text())
    src = (HUB / "scripts" / "main.py").read_text()
    guarded = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.If) and key in ast.unparse(n.test)]
    assert guarded and "SelfTestDesk(" in ast.unparse(guarded[0]) and src.count("SelfTestDesk(") == 1
