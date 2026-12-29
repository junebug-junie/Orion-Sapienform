"""A pursuit's turn end: what live_turns keeps from the governor's answer, and what Hub tells orion-durable-runs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from orion.hub import live_turns
from orion.schemas.harness_finalize import HarnessRunV1
from scripts import pursuit_turn_end as pte


@pytest.fixture(autouse=True)
def _clean():
    live_turns._reset_for_tests()
    yield
    live_turns._reset_for_tests()


def _run(**kw):
    return SimpleNamespace(**{"step_count": 3, "outside_content": [], **kw})


def _ended(during=lambda: None, raises=None):
    told = []
    live_turns.on_ended(told.append)
    try:
        with live_turns.opened("turn-1", browser_turn_outside_docker=False):
            during()
            if raises:
                raise raises
    except type(raises) if raises else ():
        pass
    [turn] = told
    return pte.end_of(turn)


def test_a_turn_that_saw_nothing_outside_says_none_and_one_that_did_says_what():
    assert _ended(lambda: live_turns.saw_run("turn-1", _run())).model_dump() == {
        "turn_id": "turn-1", "outside_sources": [], "second_hand": None, "ran": True, "note": None}
    live_turns._reset_for_tests()
    assert _ended(lambda: live_turns.saw_run("turn-1", _run(outside_content=["Task", "WebFetch"]))).outside_sources == ["Task", "WebFetch"]
    live_turns._reset_for_tests()
    assert _ended(lambda: live_turns.saw_run("turn-1", _run(second_hand=["page:note@1"]))).second_hand == ["page:note@1"]


@pytest.mark.parametrize("during, raises", [
    (lambda: None, None),                                                       # refused before the motor, or no answer
    (lambda: live_turns.saw_run("turn-1", None), None),                         # the governor never answered
    (lambda: live_turns.saw_run("turn-1", SimpleNamespace(step_count=2)), None),  # a governor from before the field
    (lambda: None, asyncio.CancelledError()),
])
def test_when_nobody_saw_the_outside_content_it_is_unknown_and_never_none(during, raises):
    assert _ended(during, raises).outside_sources is None


def test_a_stopped_turn_says_so():
    assert _ended(lambda: live_turns.stop("turn-1")).note == "it was stopped"


def test_the_end_is_told_after_the_turn_left_the_list_and_a_broken_listener_changes_nothing():
    seen = []

    def broken(turn):
        seen.append(live_turns.lookup(turn.correlation_id))
        raise RuntimeError("no")

    live_turns.on_ended(broken)
    with live_turns.opened("turn-1", browser_turn_outside_docker=False):
        pass
    assert seen == [None]


def test_orions_long_turn_is_still_live_for_a_caller_that_asks_for_it():
    clock = [0.0]
    with live_turns.opened("turn-1", browser_turn_outside_docker=False, mono=lambda: clock[0]):
        clock[0] = 40 * 60.0
        assert live_turns.lookup("turn-1", mono=lambda: clock[0]) is None       # a body move: chat turns only
        assert live_turns.lookup("turn-1", max_age_s=live_turns.LONGEST_TURN_S, mono=lambda: clock[0]) is not None
        clock[0] = live_turns.LONGEST_TURN_S + 1
        assert live_turns.lookup("turn-1", max_age_s=live_turns.LONGEST_TURN_S, mono=lambda: clock[0]) is None


def test_it_asks_again_through_a_restart_and_gives_up_on_an_older_service():
    async def go(answers):
        sent, slept = [], []

        async def post(url, body):
            sent.append((url, body))
            a = answers[min(len(sent), len(answers)) - 1]
            if isinstance(a, Exception):
                raise a
            return a

        async def sleep(sec):
            slept.append(sec)

        ok = await pte.TurnEndReporter("http://runs:1/", post=post, sleep=sleep).tell(pte.PursuitTurnEndV1(turn_id="t", outside_sources=[]))
        return ok, sent, slept

    ok, sent, slept = asyncio.run(go([httpx.ConnectError("down"), 503, 200]))
    assert ok and slept == [2.0, 15.0]
    assert sent[0] == ("http://runs:1/pursuits/turns/ended", {"turn_id": "t", "outside_sources": [], "ran": None, "note": None})
    ok, sent, slept = asyncio.run(go([404]))
    assert not ok and len(sent) == 1
    ok, sent, _ = asyncio.run(go([503]))
    assert not ok and len(sent) == 1 + len(pte.RETRY_AFTER_SEC)


def test_a_retry_with_the_same_id_keeps_its_own_end():
    """The first turn still unwinds when the second one runs: its answer is not written on the second, and it tells no end for it."""
    told = []
    live_turns.on_ended(told.append)

    async def go():
        second_up, first_done = asyncio.Event(), asyncio.Event()

        async def first():
            with live_turns.opened("turn-1", browser_turn_outside_docker=False):
                await second_up.wait()
                live_turns.saw_run("turn-1", _run(outside_content=["WebFetch"]))
            first_done.set()

        async def second():
            await asyncio.sleep(0)
            with live_turns.opened("turn-1", browser_turn_outside_docker=False):
                second_up.set()
                await first_done.wait()
                assert told == []
                live_turns.saw_run("turn-1", _run())

        await asyncio.gather(first(), second())

    asyncio.run(go())
    assert [t.outside_content for t in told] == [[]]


def test_at_startup_the_turns_a_restart_cut_are_ended_and_a_new_one_is_left_alone():
    def row(n, turn, since, state):
        return {"pursuit_id": f"pursuit_{n:012x}", "words": "w", "about": "thing", "why": "y", "opened_turn_id": "t", "opening_act_id": "a", "state": state,
                "turn_no": 1, "turns_in_row": 0, "opened_at": since, "state_at": since, "active_turn_id": turn, "active_since": since if turn else None}

    old, new = "2026-12-26T11:00:00Z", "2026-12-26T12:00:05Z"
    listing = {"live": [row(1, "cut", old, "open"), row(2, "running", new, "open"), row(5, "cut", old, "waiting")], "resting": [row(3, None, old, "paused")],
               "ended": [row(4, "stopped-one", old, "let_go")], "turns_start_by_themselves": False, "marked": []}
    answers, asked, sent, slept = [503, listing], [], [], []

    async def get(url):
        asked.append(url)
        return answers.pop(0)

    async def post(url, body):
        sent.append(body)
        return 200

    async def sleep(sec):
        slept.append(sec)

    reporter = pte.TurnEndReporter("http://runs:1/", post=post, get=get, sleep=sleep)
    assert asyncio.run(reporter.end_lost(datetime(2026, 12, 26, 12, tzinfo=timezone.utc))) == ["cut", "stopped-one"]
    assert asked == ["http://runs:1/pursuits?ended=200"] * 2 and slept == [2.0]
    assert [(b["turn_id"], b["outside_sources"], b["note"]) for b in sent] == [
        (t, None, "Hub restarted while it ran") for t in ("cut", "stopped-one")]


def test_it_keeps_asking_for_half_an_hour():
    assert sum(pte.RETRY_AFTER_SEC) >= 1800


def test_a_turn_end_reaches_the_service_without_holding_the_turn():
    async def go():
        sent = []

        async def post(url, body):
            sent.append(body["turn_id"])
            return 200

        live_turns.on_ended(pte.TurnEndReporter("http://runs:1", post=post))
        with live_turns.opened("turn-1", browser_turn_outside_docker=False):
            pass
        assert sent == []
        await asyncio.sleep(0.01)
        return sent

    assert asyncio.run(go()) == ["turn-1"]


def test_the_run_record_says_unknown_when_the_governor_does_not_fill_it():
    assert HarnessRunV1.model_fields["outside_content"].default is None
