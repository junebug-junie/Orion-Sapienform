"""What Orion set for the start of their own runs, in Hub (issue #3291): the desk, the route, and the two real runs.

The runs are the real ones of scripts/curiosity_investigation.py, up to the prompt they send. Made-up choices only."""
from __future__ import annotations

import ast
import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.curiosity import shown as S
from orion.curiosity.now_section import HEADER as NOW_HEADER, parse_now
from scripts import shown_desk as D
from scripts.curiosity_now import CuriosityNow
from scripts.shown_routes import router
from test_curiosity_investigation import _FakeBus, _graph_loop
from test_curiosity_self_inquiry import _DefinitionReader, _GrantConn, _self_loop

HUB = Path(__file__).resolve().parents[1]
T = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
ROW = {"choice_id": "act:1", "setting": "feed", "level": "off", "why": "made-up reason", "set_at": T}


class _Conn:
    def __init__(self, rows=(), acts=(), since=(), fail=()) -> None:
        self.rows, self.acts, self.since, self.fail, self.writes = list(rows), list(acts), since, fail, []

    async def fetch(self, sql, *args):
        kind = "acts" if sql == D.ACTS_SQL else "rows" if sql == S.CHOICE_ROWS_SQL else "since"
        if kind in self.fail:
            raise RuntimeError(f"no {kind}")
        return {"acts": self.acts, "rows": self.rows, "since": list(self.since)}[kind]

    async def execute(self, sql, *args):
        self.writes.append((sql, args))
        return "INSERT 0 1"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _desk(conn) -> D.ShownDesk:
    return D.ShownDesk(pool_provider=lambda: None if conn is None else SimpleNamespace(acquire=lambda: conn))


def _choices(**levels) -> S.RunShown:
    return S.run_shown({k: S.Choice(k, v, T, "made-up reason") for k, v in levels.items()}, {})


def _text(shown: S.RunShown) -> str:
    return " ".join(shown.section("investigate", graph=True))


# --- the desk -------------------------------------------------------------------------------------


def test_a_choice_changes_the_run_and_a_run_it_changed_is_written_down():
    conn = _Conn([ROW])
    desk = _desk(conn)
    shown = asyncio.run(desk.for_run("r1"))
    assert shown.levels == {"feed": "off"} and "no run has started with it yet" in _text(shown)
    asyncio.run(desk.record_run("r1", "investigate", shown))
    off = json.dumps({"feed": "off"})
    assert conn.writes == [(D.STAMP_SQL, ()), (D.RUN_SQL, ("r1", "investigate", off, off, "{}", "{}"))]
    asyncio.run(desk.record_run("r2", "investigate", None))
    asyncio.run(desk.record_run("r3", "investigate", S.run_shown(S.choices_in_force([ROW, {**ROW, "choice_id": "act:2", "level": "normal",
                                                                                        "set_at": T + timedelta(hours=1)}]), {})))
    # back to normal: nothing in force and nothing applied, which is not the same as no row
    assert conn.writes[2:] == [(D.RUN_SQL, ("r3", "investigate", "{}", "{}", "{}", "{}"))]


def test_a_run_whose_choices_could_not_be_read_is_written_as_unread_not_as_not_in_force():
    conn = _Conn([ROW], fail=("rows",))
    desk = _desk(conn)
    assert asyncio.run(desk.for_run("r1")) is None
    asyncio.run(desk.record_run("r1", "investigate", None))
    asyncio.run(desk.record_run("r2", "investigate", None))        # one that was read, with nothing ever set
    assert conn.writes[1:] == [(D.RUN_SQL, ("r1", "investigate", "{}", None, "{}", "{}"))]


def test_a_feed_that_could_not_be_made_shorter_is_in_force_and_not_applied():
    conn = _Conn()
    asyncio.run(_desk(conn).record_run("r1", "investigate", _choices(feed="short").fell_back("now")))
    assert conn.writes == [(D.RUN_SQL, ("r1", "investigate", "{}", json.dumps({"feed": "short"}), "{}", "{}"))]


def test_with_the_switch_off_a_run_says_the_choice_is_not_in_force_and_nothing_is_written():
    act = {"act_id": "act_9", "object_ref": "shown:last_runs", "test_before": "shown:short", "outcome_note": "shown last_runs short: made up",
           "session_id": "c", "set_at": T}
    off = lambda conn: D.ShownDesk(pool_provider=lambda: SimpleNamespace(acquire=lambda: conn), on=False)      # noqa: E731
    conn = _Conn([ROW], acts=[act])                    # one from before the switch went off, one only on the ledger
    desk = off(conn)
    shown = asyncio.run(desk.for_run("r1"))
    assert shown.levels == {} and "Your choice is not in force in this run: this is switched off in Hub." in _text(shown)
    assert "you set it to off" in _text(shown) and "you set it to short" in _text(shown)
    asyncio.run(desk.record_run("r1", "investigate", shown))
    assert conn.writes == []
    assert asyncio.run(off(_Conn()).for_run("r1")) is None                                                    # nothing set: the usual run
    ended = {**ROW, "set_at": T - timedelta(days=60), "until_at": T - timedelta(days=30)}
    assert asyncio.run(off(_Conn([ended])).for_run("r1")) is None                                             # it ended: nothing is set
    broken = off(_Conn([ROW], fail=("rows",)))
    assert asyncio.run(broken.for_run("r1")) is None and not broken.unread                                    # not known: it says nothing
    assert asyncio.run(desk.for_run("r1", question_id="anatomy.as_one")) is None


def test_a_choice_past_its_end_date_is_a_usual_run_and_the_card_says_it_ended():
    row = {**ROW, "set_at": T - timedelta(days=60), "until_at": T - timedelta(days=30)}
    desk = _desk(_Conn([row]))
    assert asyncio.run(desk.for_run("r1")).levels == {}
    body = asyncio.run(desk.card())
    assert body["changed"] == 0 and (body["current"][0]["level"], body["current"][0]["ended"]) == ("normal", "off")
    assert body["current"][0]["since"] == (T - timedelta(days=30)).isoformat()
    # the card says it with the same words as the run and the command
    assert body["history"][0]["until"] == body["current"][0]["ended_at"] == S.end_text(T - timedelta(days=30))
    assert body["history"][0]["until"] in _text(asyncio.run(desk.for_run("r1")))


def test_after_an_outage_of_the_pool_the_copy_reaches_back_in_full():
    conn = _Conn([ROW])
    pool = SimpleNamespace(acquire=lambda: conn)
    desk = D.ShownDesk(pool_provider=lambda: pool)
    asyncio.run(desk.for_run("r1"))
    pool = None
    assert desk._synced_once and asyncio.run(desk.for_run("r2")) is None and not desk._synced_once


def test_after_a_failed_copy_the_next_one_reaches_back_in_full():
    seen = []

    class Down(_Conn):
        async def fetch(self, sql, *args):
            seen.extend(args)
            return await super().fetch(sql, *args)

    conn = Down([ROW])
    desk = _desk(conn)
    asyncio.run(desk.for_run("r1"))
    conn.fail = ("acts",)
    asyncio.run(desk.for_run("r2"))
    conn.fail = ()
    asyncio.run(desk.for_run("r3"))
    asyncio.run(desk.for_run("r4"))
    assert seen == [D.SYNC_FIRST_DAYS, D.SYNC_DAYS, D.SYNC_FIRST_DAYS, D.SYNC_DAYS]


@pytest.mark.parametrize("conn", [None, _Conn([ROW], fail=("rows",)), _Conn([ROW], fail=("acts",))])
def test_choices_that_cannot_be_read_are_a_normal_run_with_no_claim(conn, caplog):
    with caplog.at_level("WARNING"):
        assert asyncio.run(_desk(conn).for_run("r1")) is None
    assert "shown_choice_unreadable" in caplog.text and "made-up reason" not in caplog.text


def test_a_slow_table_is_a_normal_run_too():
    class Slow(_Conn):
        async def fetch(self, sql, *args):
            await asyncio.sleep(5)

    desk = D.ShownDesk(pool_provider=lambda: SimpleNamespace(acquire=lambda: Slow([ROW])), timeout_sec=0.05)
    assert asyncio.run(desk.for_run("r1")) is None


def test_only_the_since_part_missing_keeps_the_choice_and_says_so():
    shown = asyncio.run(_desk(_Conn([ROW], fail=("since",))).for_run("r1"))
    assert shown.level("now") == S.OFF and "could not be read this time" in _text(shown)


def test_a_slow_since_costs_only_itself():
    class Slow(_Conn):
        async def fetch(self, sql, *args):
            if sql not in (D.ACTS_SQL, S.CHOICE_ROWS_SQL):
                await asyncio.sleep(5)
            return await super().fetch(sql, *args)

    desk = D.ShownDesk(pool_provider=lambda: SimpleNamespace(acquire=lambda: Slow([ROW])), timeout_sec=0.05)
    shown = asyncio.run(desk.for_run("r1"))
    assert shown.level("now") == S.OFF and "could not be read this time" in _text(shown)


def test_the_trials_question_is_never_changed_and_nothing_is_read_for_it():
    conn = _Conn([ROW], fail=("rows", "acts"))
    for qid in ("anatomy.as_one", "anatomy.made_of", "self.now", "showing.chat"):
        assert asyncio.run(_desk(conn).for_run("r1", question_id=qid)) is None


def test_nothing_ever_set_is_a_normal_run():
    assert asyncio.run(_desk(_Conn()).for_run("r1")) is None


# --- the card's route -----------------------------------------------------------------------------


def _client(desk) -> TestClient:
    app = FastAPI()
    app.state.shown_desk = desk
    app.include_router(router)
    return TestClient(app)


def test_the_route_off_on_and_unreadable():
    assert _client(None).get("/api/shown").json() == {"ok": True, "enabled": False}
    back = {**ROW, "choice_id": "act:2", "setting": "last_runs", "level": "more", "why": None, "set_at": T + timedelta(hours=1)}
    body = _client(_desk(_Conn([ROW, back]))).get("/api/shown").json()
    assert body["changed"] == 2 and body["history_total"] == 2 and [h["choice_id"] for h in body["history"]] == ["act:2", "act:1"]
    feed = next(c for c in body["current"] if c["setting"] == "feed")
    assert feed["why"] == "made-up reason" and feed["since"] == T.isoformat() and feed["since_then"]
    assert " you" not in json.dumps([c["means"] for c in body["current"]]).lower()      # the card speaks to Juniper about Orion
    assert _client(_desk(_Conn([ROW], fail=("rows",)))).get("/api/shown").status_code == 503


def test_the_route_can_only_read():
    assert {m for r in router.routes for m in r.methods} == {"GET"}


# --- the switch -----------------------------------------------------------------------------------


def test_it_ships_off_and_main_builds_the_desk_only_behind_the_switch():
    from app.settings import Settings

    key = "HUB_CURIOSITY_SHOWN_CHOICE_ENABLED"
    assert Settings.model_fields[key].default is False
    assert re.search(rf"^{key}=false$", (HUB / ".env_example").read_text(), re.M)
    assert re.search(rf"{key}[=:].*\$\{{{key}:-false\}}", (HUB / "docker-compose.yml").read_text())
    src = (HUB / "scripts" / "main.py").read_text()
    guarded = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.If) and key in ast.unparse(n.test)]
    # off: no copy loop and no card, and the desk that the runs get only reads
    assert guarded and "app.state.shown_desk.start()" in ast.unparse(guarded[0]) and f"on=settings.{key})" in src
    assert src.count("ShownDesk(") == 1


# --- the two real runs ----------------------------------------------------------------------------


class _Desk:
    def __init__(self, shown) -> None:
        self.shown, self.asked, self.recorded = shown, [], []

    async def for_run(self, run_id, *, question_id=None):
        self.asked.append(question_id)
        return None if S.untouched_question(question_id) else self.shown

    async def outcomes(self, run_ids):
        self.looked_up = list(run_ids)
        return {r: ("made-up question?", "made-up outcome") for r in run_ids}

    async def record_run(self, run_id, line, shown):
        self.recorded.append((line, dict(shown.levels) if shown else None))


class _Now:
    """The feed's reader. ``cap``: the most items the service serves; an old service ignores ``limit``."""

    timeout_sec, enabled = 1.0, True

    async def record_turn_cites(self, *a, **k):
        return None

    def __init__(self, knows_limit=True) -> None:
        self.limits, self.knows_limit = [], knows_limit

    async def read_for_kickoff(self, run_id, **kw):
        self.limits.append(kw.get("limit"))
        n = kw["limit"] if kw.get("limit") and self.knows_limit else 9
        return parse_now({"shown_id": "s", "reader_organ": "curiosity", "reader_run_ref": run_id, "since": T.isoformat(), "as_of": T.isoformat(),
                          "candidates": 9, "max_items": n, "dropped_by_total_cap": 9 - n, "items": [
                              {"event_id": f"visual_run:p{i}", "organ": "painting", "source_kind": "visual_run", "label": f"made-up {i}",
                               "occurred_at": T.isoformat(), "salience": 0.9, "surprise_nats": None, "related_refs": []} for i in range(n)]})


def _run(line, shown, *, desk=True, now=None):
    bus, now = _FakeBus(), now or _Now()
    d = _Desk(shown) if desk else None
    if line == "investigate":
        loop = _graph_loop(bus, shown_desk=d)
        loop._now_reader = now
        assert asyncio.run(loop.tick()) is None
    else:
        loop = _self_loop(bus, reader=_DefinitionReader(write_definition=False, write_lived_answer=True), conn=_GrantConn(recent_lived_asks=False),
                          kickoff_via_cortex=False, self_lived_weight=1.0, shown_desk=d)
        loop._now_reader = now
        assert asyncio.run(loop.tick_self_inquiry()) is None
    return loop.seen_prompt, d, now


def _same(text: str) -> str:
    """Run ids and clock times differ between two runs; nothing else may."""
    return re.sub(r"\d{4}-\d\d-\d\d[T ][\d:.]+(\+00:00|Z)?", "<t>", re.sub(r"\b[0-9a-f]{12,32}\b", "<id>", text))


@pytest.mark.parametrize("line", ["investigate", "self_inquiry"])
def test_switched_off_unread_or_never_set_the_run_is_the_usual_one(line):
    usual, _, now = _run(line, None, desk=False)
    assert NOW_HEADER in usual and S.HEADER not in usual and now.limits == [None]
    text, desk, _ = _run(line, None)
    assert _same(text) == _same(usual) and desk.recorded == [(line, None)]


@pytest.mark.parametrize("line", ["investigate", "self_inquiry"])
def test_feed_off_is_not_even_asked_for(line):
    text, desk, now = _run(line, _choices(feed="off"))
    assert now.limits == [] and NOW_HEADER not in text and S.HEADER in text
    assert desk.recorded == [(line, {"feed": "off"})]


@pytest.mark.parametrize("line", ["investigate", "self_inquiry"])
def test_feed_short_asks_for_five_and_an_old_service_makes_it_a_usual_feed_that_says_so(line):
    text, desk, now = _run(line, _choices(feed="short"))
    assert now.limits == [5] and "made-up 4" in text and "made-up 5" not in text and desk.recorded == [(line, {"feed": "short"})]
    text, desk, now = _run(line, _choices(feed="short"), now=_Now(knows_limit=False))
    assert "made-up 8" in text and "could not be made shorter, so it is as usual" in text and "At most 5 moments" not in text
    assert desk.recorded == [(line, {})]


def test_more_reads_the_longer_list_and_what_came_of_each(monkeypatch):
    from orion.curiosity.worldview import RecentRun

    asked = []

    def runs(_reader, *, limit):
        asked.append(limit)
        return [RecentRun(f"run{i}", [f"made-up claim {i}"]) for i in range(limit)]

    names = _graph_loop.__globals__["CuriosityInvestigation"]._read_more.__globals__   # the class these runs use, whatever was reloaded
    monkeypatch.setitem(names, "read_recent_runs", runs)
    text, desk, _ = _run("investigate", _choices(last_runs="more"))
    assert asked == [8] and desk.looked_up == [f"run{i}" for i in range(8)]
    assert "made-up claim 7" in text and text.count("what came of it: made-up outcome") == 8

    def down(_reader, *, limit):
        raise RuntimeError("made up")

    monkeypatch.setitem(names, "read_recent_runs", down)
    text, _, _ = _run("investigate", _choices(last_runs="more"))
    assert "The longer list could not be read" in text
    asked.clear()
    _run("investigate", _choices(last_runs="short"))
    assert asked == []


def test_more_of_the_earlier_answer_looks_up_the_run_that_wrote_it(monkeypatch):
    from orion.curiosity.self_inquiry_prompt import PreviousLivedAnswer

    async def before(self, *a, **k):
        return PreviousLivedAnswer(content="made-up answer", evidence=[], run_id="bbccddeeff00")

    monkeypatch.setattr(_self_loop.__globals__["CuriosityInvestigation"], "_read_previous_lived", before)
    text, desk, _ = _run("self_inquiry", _choices(previous_answer="more"))
    assert desk.looked_up == ["bbccddeeff00"] and "What came of that run: made-up outcome." in text


def test_a_choice_of_the_other_kind_of_run_is_not_counted_as_applied():
    conn = _Conn()
    asyncio.run(_desk(conn).record_run("r1", "investigate", _choices(previous_answer="more")))
    assert conn.writes == [(D.RUN_SQL, ("r1", "investigate", "{}", json.dumps({"previous_answer": "more"}), "{}", "{}"))]
    conn.writes.clear()
    asyncio.run(_desk(conn).record_run("r1", "self_inquiry", _choices(previous_answer="more", last_runs="off")))
    assert conn.writes == [(D.RUN_SQL, ("r1", "self_inquiry", json.dumps({"previous_answer": "more"}),
                                        json.dumps({"last_runs": "off", "previous_answer": "more"}), "{}", "{}"))]


def test_outcomes_that_cannot_be_read_are_none_and_not_no_outcome():
    assert asyncio.run(_desk(_Conn(fail=("since",))).outcomes(["r1"])) is None
    assert asyncio.run(_desk(_Conn(since=[{"run_id": "r1", "turn_ok": False}])).outcomes(["r1"])) == {"r1": (S.NO_QUESTION, "the run failed")}


def test_the_trials_question_goes_through_the_real_run_unchanged():
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False, shown_desk=_Desk(_choices(feed="off")))
    loop._now_reader = _Now()
    assert asyncio.run(loop.tick_self_inquiry()) is None
    assert loop._shown_desk.asked and S.untouched_question(loop._shown_desk.asked[0])
    assert S.HEADER not in loop.seen_prompt and NOW_HEADER in loop.seen_prompt


def test_the_reader_sends_the_limit_only_when_there_is_one():
    seen = []

    def handler(req):
        seen.append(dict(req.url.params))
        return httpx.Response(503)

    reader = CuriosityNow(enabled=True, durable_runs_url="http://durable.test", pool_provider=lambda: None,
                          client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    asyncio.run(reader.read_for_kickoff("r1"))
    asyncio.run(reader.read_for_kickoff("r1", limit=5))
    assert "limit" not in seen[0] and seen[1]["limit"] == "5"
