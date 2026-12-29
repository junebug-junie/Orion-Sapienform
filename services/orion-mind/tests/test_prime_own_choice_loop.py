"""A concern no adapter claims, and a promise made outside a chat, taken on in the resident loop: offered -> taken on ->
ordered -> delivered -> the act closes 1. Fake bus, model, Hub and durable-runs. Hub's side of the same path:
services/orion-hub/tests/test_intention_order.py."""

from __future__ import annotations

import asyncio
import urllib.error
from datetime import timedelta
from types import SimpleNamespace

import pytest

from orion.prime.acts import settle_concern
from orion.prime.intention_sources import own_choice
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.schemas.intention import IntentionOrderV1, intention_run_id
from test_prime_attention_win_loop import make_acts, think
from test_prime_loop import T0, runtime

A, B = "e474869546ec4641", "a1b2c3d4e5f60718"
TURN = "turn:11111111-2222-4333-8444-555555555555"


def concern(cid, ref, text="the closet fan sounds different", **kw):
    return PrimeConcernV1(concern_id=cid, text=text, event_ref=ref, opened_at=T0, last_evidence_at=T0, **kw)


def take(cid, **move):
    return {"reading": "it still matters", "concerns": {"keep": [cid]},
            "move": {"kind": "take_on", "concern_id": cid, "why": "it still matters", **move}}


def rt_with(*concerns, answer, source, run="running"):
    pages = {f"http://dr:8121/runs/{intention_run_id(A)}": {"status": run}}
    rt = runtime(answer=answer, extra_pages=pages, pending={"origin": "self", "question": "something else"})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.pages, plain = pages, rt.get_json
    rt.get_json = lambda url: pages[url] if url in pages else plain(url)
    rt.state = PrimeStateV1(concerns=list(concerns), pending_changes=["something changed"])
    rt.orders, rt.deliveries = [], []

    def post_json(url, body):
        if url.endswith("/api/intention/run"):
            rt.orders.append(IntentionOrderV1.model_validate(body))
            return {"concern_id": body["concern_id"], "run_id": body["run_id"], "status": "submitted", "source": source,
                    "route": "next_letter", "horizon_at": (rt.clock_box["now"] + timedelta(hours=24)).isoformat()}
        if url.endswith("/api/intention/deliver?reads=found"):
            rt.deliveries.append(body)
            return {"concern_id": body["concern_id"], "status": "already_delivered", "stored": True, "reply_chars": 9}
        raise AssertionError(url)

    rt.post_json = post_json
    return rt


@pytest.mark.parametrize("ref,who,source", [
    ("orion_day_letter:2026-12-19#thread1", None, "own_choice"), ("dream_day:2026-12-19#new0", None, "own_choice"),
    (None, None, "own_choice"), (TURN, "consult", "turn_promise")])
def test_from_the_offer_to_the_closed_act(ref, who, source):
    rt = rt_with(concern(A, ref, turn_who=who), answer=take(A), source=source)
    asyncio.run(rt.tick())
    frame = rt.llm.calls[0]["user_prompt"]
    assert any(A in x and "you can take this on" in x for x in frame.splitlines())
    assert "You cannot send a question now" in frame and "can be taken on instead" in frame   # the slot is full
    [order] = rt.orders
    assert order.event_ref == (ref or f"prime_concern:{A}") and order.why == "it still matters"
    # The words travel only for the general take-on: a promise's come from Hub's own read, and an older Hub refuses the key.
    assert order.concern_text == ("the closet fan sounds different" if source == "own_choice" else None)
    [op] = rt.intentions.open
    assert op.source == source and op.route == "next_letter"
    assert "closet fan" not in rt.intentions.model_dump_json()
    rt.pages[f"http://dr:8121/runs/{intention_run_id(A)}"] = {"status": "completed"}
    rt.clock_box["now"] = T0 + timedelta(minutes=20)
    asyncio.run(rt.tick())
    assert rt.deliveries[-1]["route"] == "next_letter"
    [done] = rt.intentions.done
    assert done.outcome == "carried" and "next daily letter" in done.note
    [closed] = [a for k, a in make_acts(rt) if k == "act_closed"]
    assert closed["object_ref"] == f"intention:{A}" and closed["outcome"]["value"] == 1.0
    assert next(c for c in rt.state.concerns if c.concern_id == A).graded == "settled"


def test_a_second_general_take_on_is_taken_on_and_waits_its_turn_and_a_not_before_past_a_day_is_refused():
    """Over the limit means waits, not no (2026-12-23-prime-gate-and-email-design.md)."""
    rt = rt_with(concern(A, "orion_day_letter:2026-12-19#thread1"), concern(B, "dream_day:2026-12-19#new0"),
                 answer=take(A), source="own_choice")
    asyncio.run(rt.tick())
    think(rt, T0 + timedelta(minutes=10), take(B))
    assert [o.concern_id for o in rt.orders] == [A] and [o.concern_id for o in rt.intentions.open] == [A, B]
    waits = rt.intentions.open[1].order_detail
    assert waits.startswith("waiting: ") and A in waits and "one thing of this kind at a time" in waits
    assert not any("my move was not sent" in x for x in rt.state.recent_outcomes)
    rt.pages[f"http://dr:8121/runs/{intention_run_id(A)}"] = {"status": "completed"}
    for minutes in (20, 22):
        rt.clock_box["now"] = T0 + timedelta(minutes=minutes)
        asyncio.run(rt._intention_upkeep(rt.clock_box["now"]))
    assert [o.concern_id for o in rt.orders] == [A, B] and rt.intentions.done[0].outcome == "carried"  # by itself, with no new thought
    late = rt_with(concern(A, None), answer=take(A, not_before=(T0 + timedelta(days=5)).isoformat()), source="own_choice")
    asyncio.run(late.tick())
    assert late.orders == [] and make_acts(late) == [] and any("too close" in x for x in late.state.recent_outcomes)


# --- an order whose answer was lost, and closes that could leave a run working for nobody ---------------------------------

LETTER, DREAM, RUN = "orion_day_letter:2026-12-19#thread1", "dream_day:2026-12-19#new0", f"http://dr:8121/runs/{intention_run_id(A)}"


def with_runs(rt, *, lose=(), cancel=None, down=lambda: False):
    """Hub and durable-runs that keep the runs they started. ``lose``: the order calls (1, 2, ...) whose answer never arrives,
    although the run started. ``cancel``: what a cancel raises for a run that exists; one that does not is a 404.
    ``rt.starting``: Hub has the order and orion-durable-runs does not know the run yet. ``rt.ended``: how a cancel finds it."""
    rt.runs, rt.cancels, plain = {}, [], rt.post_json
    rt.cancel, rt.starting, rt.ended = cancel, False, "cancelled"

    def post_json(url, body):
        if url.endswith("/cancel"):
            rt.cancels.append(url)
            if rt.starting or url.split("/")[-2] not in rt.runs:
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
            if rt.cancel is not None:
                raise rt.cancel
            return {"status": rt.ended}
        if not url.endswith("/api/intention/run"):
            return plain(url, body)
        if down():
            raise ConnectionError("hub is away")
        order = IntentionOrderV1.model_validate(body)
        rt.orders.append(order)
        exists = order.run_id in rt.runs
        if not exists:
            src = own_choice.adapt(order.event_ref, {"concern_text": order.concern_text or "a win"}, why=order.why, now=rt.clock_box["now"])
            if isinstance(src, str):
                return {"concern_id": order.concern_id, "status": "refused", "detail": src}
            rt.runs[order.run_id] = min(src.horizon_at, order.horizon_at) if order.horizon_at else src.horizon_at
        if len(rt.orders) in lose:
            raise TimeoutError("the answer was lost")
        return {"concern_id": order.concern_id, "run_id": order.run_id, "status": "exists" if exists else "submitted",
                "source": "own_choice", "route": "next_letter", "horizon_at": rt.runs[order.run_id].isoformat()}

    rt.post_json = post_json
    return rt


def drop(cid):
    return {"reading": "enough", "concerns": {"drop": [{"concern_id": cid, "why": "not now"}]}}


def unreadable(rt):
    plain = rt.get_json

    def get_json(url):
        if url == RUN:
            raise ConnectionError("durable-runs is away")
        return plain(url)
    rt.get_json = get_json


def check(rt, minutes):
    rt.clock_box["now"] = T0 + timedelta(minutes=minutes)
    asyncio.run(rt._intention_upkeep(rt.clock_box["now"]))


def test_letting_go_of_an_order_whose_answer_was_lost_cancels_the_run_it_started():
    rt = with_runs(rt_with(concern(A, LETTER), concern(B, DREAM), answer=take(A), source="own_choice"), lose=range(1, 9))
    asyncio.run(rt.tick())
    assert rt.intentions.open[0].order_status == "unavailable" and list(rt.runs) == [intention_run_id(A)]
    think(rt, T0 + timedelta(minutes=10), drop(A))
    assert rt.intentions.open == [] and rt.intentions.done[-1].outcome == "let_go"
    assert rt.cancels == [f"{RUN}/cancel"]


def test_a_concern_prime_wrote_itself_cannot_come_straight_back_under_a_new_id():
    """Let go, then added again in the same words: the real close must save what the wait goes by."""
    rt = with_runs(rt_with(concern(A, None), answer=take(A), source="own_choice"))
    asyncio.run(rt.tick())
    think(rt, T0 + timedelta(minutes=10), drop(A))
    assert rt.intentions.done[-1].outcome == "let_go" and "closet fan" not in rt.intentions.model_dump_json()
    rt.state = rt.state.model_copy(update={"concerns": [concern(B, None)]})
    think(rt, T0 + timedelta(minutes=20), take(B))
    assert rt.intentions.open == [] and len(rt.runs) == 1
    late = T0 + timedelta(hours=25)
    rt.state = rt.state.model_copy(update={"concerns": [concern(B, None).model_copy(update={"opened_at": late, "last_evidence_at": late})]})
    think(rt, late, {**take(B), "reading": "it matters again"})
    assert [o.concern_id for o in rt.intentions.open] == [B] and len(rt.runs) == 2


def test_an_order_that_never_reached_hub_is_cancelled_too_and_the_404_is_quiet(caplog):
    caplog.set_level("INFO")
    rt = with_runs(rt_with(concern(A, LETTER), answer=take(A), source="own_choice"), down=lambda: True)
    asyncio.run(rt.tick())
    think(rt, T0 + timedelta(minutes=10), drop(A))
    assert rt.cancels == [f"{RUN}/cancel"] and rt.intentions.open == []
    assert [r.levelname for r in caplog.records if r.message.startswith("prime_intention_run_cancel")] == ["INFO"]


@pytest.mark.parametrize("cancel", [None, ConnectionError("away"), urllib.error.HTTPError("u", 500, "boom", None, None)])
def test_a_run_nobody_can_read_is_cancelled_when_it_is_given_up_and_a_failed_cancel_does_not_stop_the_close(cancel, caplog):
    rt = with_runs(rt_with(concern(A, LETTER), answer=take(A), source="own_choice"), cancel=cancel)
    asyncio.run(rt.tick())
    unreadable(rt)
    for i in range(1, 32):
        check(rt, 2 * i)
    [done] = rt.intentions.done
    assert rt.intentions.open == [] and done.outcome == "not_carried" and "could not be read" in done.note
    assert set(rt.cancels) == {f"{RUN}/cancel"} and make_acts(rt)[-1][0] == "act_closed"
    assert (done.cancel_until is None and len(rt.cancels) == 1) == (cancel is None)       # what failed is still owed
    assert any("prime_intention_run_cancel_failed" in r.message and r.levelname == "WARNING" for r in caplog.records) == (cancel is not None)


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_a_run_that_ended_is_never_cancelled(status):
    rt = with_runs(rt_with(concern(A, LETTER), answer=take(A), source="own_choice", run="running"))
    asyncio.run(rt.tick())
    rt.pages[RUN] = {"status": status}
    check(rt, 5)
    assert [d.outcome for d in rt.intentions.done] == ["carried" if status == "completed" else "not_carried"] and rt.cancels == []


def test_a_take_on_still_waiting_for_its_own_not_before_has_no_run_to_cancel():
    rt = with_runs(rt_with(concern(A, LETTER), answer=take(A, not_before=(T0 + timedelta(hours=3)).isoformat()), source="own_choice"))
    asyncio.run(rt.tick())
    think(rt, T0 + timedelta(minutes=10), drop(A))
    assert rt.intentions.done[-1].outcome == "let_go" and rt.cancels == [] and rt.orders == []


def answered_and_dropped(**kw):
    """The run answered the concern, Prime tidied it away, and the order's answer never arrived."""
    rt = with_runs(rt_with(concern(A, LETTER), answer=take(A), source="own_choice"), **kw)
    asyncio.run(rt.tick())
    rt.state, _ = settle_concern(rt.state, A, arm="treated", produced=True, now=T0, note="answered in the carry turn")
    think(rt, T0 + timedelta(minutes=10), drop(A))
    assert [c.concern_id for c in rt.state.concerns] == [] and rt.intentions.open[0].detached and rt.cancels == []
    return rt


def test_an_order_sent_again_after_the_concern_is_gone_still_has_its_words_and_delivers_the_reply():
    rt = answered_and_dropped(lose=(1, 2))
    rt.pages[RUN] = {"status": "completed"}
    for i in (13, 15, 17):
        check(rt, i)
    assert {o.concern_text for o in rt.orders} == {"the closet fan sounds different"}
    assert len(rt.deliveries) == 1 and rt.intentions.done[-1].outcome == "carried" and len(rt.runs) == 1
    assert "closet fan" not in rt.intentions.model_dump_json()       # the words stay where they already were


def test_a_detached_take_on_is_not_cancelled_when_its_run_cannot_be_read():
    rt = answered_and_dropped()
    unreadable(rt)
    for i in range(6, 40):
        check(rt, 2 * i)
    assert "could not be read" in rt.intentions.done[-1].note and rt.cancels == []


@pytest.mark.parametrize("ref", [LETTER, "attention_win:11111111-0000-0000-0000-000000000000"])
def test_an_order_answered_hours_late_cannot_give_the_run_a_deadline_past_its_act(ref):
    box = {"down": True}
    rt = with_runs(rt_with(concern(A, ref), answer=take(A), source="own_choice"), down=lambda: box["down"])
    asyncio.run(rt.tick())
    act_end = T0 + timedelta(seconds=rt.intentions.open[0].act_horizon_sec)
    box["down"] = False
    check(rt, 20 * 60)
    [order] = rt.orders
    assert order.horizon_at == T0 + timedelta(hours=24)
    assert rt.runs[intention_run_id(A)] == rt.intentions.open[0].horizon_at == T0 + timedelta(hours=24) < act_end


def test_a_pause_does_not_move_the_deadline_past_the_act_either():
    from orion.prime import presence as pres

    box = {"down": True}
    rt = with_runs(rt_with(concern(A, LETTER), answer=take(A), source="own_choice"), down=lambda: box["down"])
    asyncio.run(rt.tick())
    rt.intentions = pres.stop_intention_clocks(rt.intentions, T0, T0 + timedelta(hours=5))
    box["down"] = False
    check(rt, 6 * 60)
    assert rt.orders[0].horizon_at == T0 + timedelta(hours=24) and rt.intentions.open[0].order_status == "submitted"


def test_a_promise_sends_no_deadline_of_its_own():
    rt = rt_with(concern(A, TURN, turn_who="consult"), answer=take(A), source="turn_promise")
    asyncio.run(rt.tick())
    assert rt.orders[0].horizon_at is None


# --- a cancel nobody confirmed is asked again, and the run counts as open until then --------------------------------------

AWAY = ConnectionError("away")
WIN_A, WIN_B = ("attention_win:{}0000000-0000-0000-0000-000000000001".format(n) for n in (1, 2))


def let_go(*, first=LETTER, second=DREAM, starting=False, **kw):
    """A taken on, ordered, running; ten minutes later Prime lets it go and holds B, of the same kind."""
    rt = with_runs(rt_with(concern(A, first), concern(B, second), answer=take(A), source="own_choice"), **kw)
    asyncio.run(rt.tick())
    rt.starting = starting
    think(rt, T0 + timedelta(minutes=10), {**drop(A), "concerns": {"keep": [B], **drop(A)["concerns"]}})
    [done] = rt.intentions.done
    assert rt.intentions.open == [] and done.outcome == "let_go" and make_acts(rt)[-1][0] == "act_closed"  # at once, as before
    return rt


def refused(rt, minutes):
    """Why B could not start at that minute, or None: Prime's own check holds it back, or it would be taken on and wait."""
    from orion.prime import intention as it

    now = T0 + timedelta(minutes=minutes)
    refusal = it.take_on_refusal(B, rt.state, rt.intentions, now, enabled=True)
    if refusal is not None:
        return refusal
    c = next(c for c in rt.state.concerns if c.concern_id == B)
    act = it.make_act(B, source="own_choice", horizon_sec=3600)
    st = it.take_on(rt.intentions, c, why="w", thought_id="t", act=act, horizon_sec=3600, not_before=None, now=now)
    return it.general_wait(st, st.open[-1], now)


def test_a_general_take_on_waits_until_the_one_before_it_is_known_to_have_stopped():
    rt = let_go(cancel=AWAY)
    think(rt, T0 + timedelta(minutes=12), take(B))
    assert [o.concern_id for o in rt.orders] == [A] and "not confirmed yet" in rt.intentions.open[0].order_detail
    assert "the next one of this kind waits until it is" in rt.llm.calls[-1]["user_prompt"]
    rt.cancel = None
    check(rt, 14)
    check(rt, 16)
    assert [o.concern_id for o in rt.orders] == [A, B] and rt.intentions.done[0].cancel_until is None


def test_a_cancel_that_failed_is_asked_again_and_a_second_win_is_refused_until_then():
    rt = let_go(first=WIN_A, second=WIN_B, cancel=AWAY)
    assert rt.intentions.done[0].cancel_until == T0 + timedelta(hours=24) and len(rt.cancels) == 1
    assert "not confirmed yet" in refused(rt, 11) and A in refused(rt, 11)
    think(rt, T0 + timedelta(minutes=12), take(B))
    assert [o.concern_id for o in rt.orders] == [A] and any("not confirmed yet" in x for x in rt.state.recent_outcomes)
    assert "Its run was told to stop and that is not confirmed yet" in rt.llm.calls[-1]["user_prompt"]
    asked = len(rt.cancels)
    rt.cancel = None
    check(rt, 14)
    assert len(rt.cancels) == asked + 1 and rt.intentions.done[0].cancel_until is None and refused(rt, 14) is None
    check(rt, 16)
    assert len(rt.cancels) == asked + 1 and len(make_acts(rt)) == 2     # confirmed: never asked again, and the act closed once
    think(rt, T0 + timedelta(minutes=20), take(B))
    assert [o.concern_id for o in rt.orders] == [A, B]


def test_the_owed_cancel_is_asked_once_a_minute():
    rt = let_go(cancel=AWAY)
    asked = len(rt.cancels)
    for seconds in (0, 20, 59, 61):
        rt.clock_box["now"] = T0 + timedelta(minutes=15, seconds=seconds)
        asyncio.run(rt._intention_upkeep(rt.clock_box["now"]))
    assert len(rt.cancels) == asked + 2


def test_a_404_is_not_the_end_while_hub_may_still_be_starting_the_run():
    rt = let_go(starting=True)
    assert rt.intentions.done[0].cancel_until is not None
    check(rt, 12)
    assert "not confirmed yet" in refused(rt, 12)
    rt.starting = False                     # the run appears
    check(rt, 14)
    assert rt.intentions.done[0].cancel_until is None and refused(rt, 14) is None and rt.cancels == [f"{RUN}/cancel"] * 3


def test_a_404_is_final_only_when_no_order_can_still_start_the_run():
    from orion.prime import intention as it
    from orion.schemas.intention import ORDER_START_SEC

    assert it.CANCEL_404_FINAL_SEC >= ORDER_START_SEC + 3 * 15 + 60     # the last start, Hub's three waits, and room
    rt = let_go(starting=True)
    final = 10 * 60 + it.CANCEL_404_FINAL_SEC
    check(rt, final / 60 - 1.5)
    assert refused(rt, 18) is not None
    check(rt, final / 60)
    assert rt.intentions.done[0].cancel_until is None and refused(rt, 21) is None


def test_the_owed_cancel_and_the_held_slot_survive_a_restart():
    from orion.prime import intention as it

    rt = let_go(cancel=AWAY)
    saved = rt.bus.redis.kv[it.INTENTIONS_KEY]
    new = with_runs(rt_with(concern(B, DREAM), answer=take(B), source="own_choice"))
    new.runs = rt.runs
    new.bus.redis.kv[it.INTENTIONS_KEY] = saved
    new.intentions = it.PrimeIntentionsStateV1.model_validate_json(saved)
    assert refused(new, 11) is not None
    check(new, 11)
    assert new.cancels == [f"{RUN}/cancel"] and refused(new, 11) is None


def test_the_slot_is_never_held_past_the_runs_latest_deadline(caplog):
    rt = let_go(cancel=AWAY)
    end = 24 * 60
    check(rt, end - 1)
    assert refused(rt, end - 1) is not None and refused(rt, end) is None
    asked = len(rt.cancels)
    check(rt, end)
    assert rt.intentions.done[0].cancel_until is None and len(rt.cancels) == asked
    assert any("prime_intention_run_cancel_given_up" in r.message for r in caplog.records)


@pytest.mark.parametrize("late", [False, True])
def test_a_run_that_finished_before_the_cancel_landed_delivers_nothing_and_the_note_says_so(late):
    rt = with_runs(rt_with(concern(A, LETTER), concern(B, DREAM), answer=take(A), source="own_choice"), cancel=AWAY if late else None)
    asyncio.run(rt.tick())
    rt.ended = "completed"
    think(rt, T0 + timedelta(minutes=10), {**drop(A), "concerns": {"keep": [B], **drop(A)["concerns"]}})
    rt.cancel = None
    check(rt, 12)
    [done] = rt.intentions.done
    assert done.outcome == "let_go" and done.cancel_until is None and rt.deliveries == [] and refused(rt, 12) is None
    assert f"Its run intention-{A} had already finished; its reply was not passed on" in done.note and len(done.note) <= 300
    assert [a["outcome"]["value"] for k, a in make_acts(rt) if k == "act_closed"] == [0.0]


def test_a_promise_whose_cancel_failed_is_asked_again_and_holds_nothing_back():
    rt = with_runs(rt_with(concern(A, TURN, turn_who="consult"), concern(B, DREAM), answer=take(A), source="turn_promise"), cancel=AWAY)
    asyncio.run(rt.tick())
    think(rt, T0 + timedelta(minutes=10), {**drop(A), "concerns": {"keep": [B], **drop(A)["concerns"]}})
    assert rt.intentions.done[0].cancel_until is not None and refused(rt, 11) is None
    rt.cancel = None
    check(rt, 12)
    assert rt.intentions.done[0].cancel_until is None


def test_every_order_names_the_last_moment_its_run_may_start():
    from orion.schemas.intention import ORDER_START_SEC

    rt = with_runs(rt_with(concern(A, LETTER), answer=take(A), source="own_choice"), lose=(1,))
    asyncio.run(rt.tick())
    check(rt, 7)
    assert [o.start_by for o in rt.orders] == [T0 + timedelta(minutes=m, seconds=ORDER_START_SEC) for m in (0, 7)]


def test_an_answer_that_is_not_an_end_leaves_the_cancel_owed():
    rt = with_runs(rt_with(concern(A, LETTER), concern(B, DREAM), answer=take(A), source="own_choice"))
    asyncio.run(rt.tick())
    rt.ended = "running"
    think(rt, T0 + timedelta(minutes=10), {**drop(A), "concerns": {"keep": [B], **drop(A)["concerns"]}})
    check(rt, 12)
    assert rt.intentions.done[0].cancel_until is not None and refused(rt, 12) is not None and len(rt.cancels) == 2
    rt.ended = "failed"
    check(rt, 14)
    assert rt.intentions.done[0].cancel_until is None and refused(rt, 14) is None


@pytest.mark.parametrize("ref,source", [("project:proj_aaaaaaaaaaaa", "project_step"), ("project_choice:1", "project_choice")])
@pytest.mark.parametrize("status,late", [("unavailable", True), (None, True), ("submitted", False)])
def test_an_unanswered_project_order_owes_its_cancel_until_the_last_run_it_may_have_started_ends(ref, source, status, late):
    """Hub counts these deadlines from the order, so the order of just now may have started a run that outlives the horizon."""
    from orion.prime import intention as it

    rt = with_runs(rt_with(answer=drop(A), source=source), cancel=AWAY)
    act = it.make_act(A, source=source, horizon_sec=8 * 86400)
    st = it.take_on(rt.intentions, concern(A, ref), why="w", thought_id="t", act=act, horizon_sec=8 * 86400, not_before=None, now=T0)
    horizon, now = T0 + timedelta(days=7), T0 + timedelta(days=2)
    op = st.open[0].model_copy(update={"horizon_at": horizon, "order_status": status})
    rt.intentions = st.model_copy(update={"open": [op]})
    asyncio.run(rt._close_intention(op, now, outcome="let_go", produced=False, note="let go: x"))
    assert rt.intentions.done[0].cancel_until == (now + timedelta(days=7) if late else horizon)


def off(rt, value):
    from orion.schemas.presence import PRIME_PRESENCE_SWITCH_KEY, PrimePresenceSwitchV1
    from test_prime_presence_loop import calm

    rt.s.PRIME_PRESENCE_ENABLED = True
    rt.bus.redis.kv["orion:regulation:latest"] = calm(T0)
    rt.bus.redis.kv[PRIME_PRESENCE_SWITCH_KEY] = PrimePresenceSwitchV1(off=value, at=T0).model_dump_json()


def test_while_prime_is_off_only_the_owed_cancel_is_asked_again_and_its_end_is_saved():
    from orion.prime import intention as it

    rt = let_go(cancel=AWAY)
    st = it.take_on(rt.intentions, concern("c" * 16, TURN, turn_who="consult"), why="w", thought_id="t",
                    act=it.make_act("c" * 16, source="turn_promise", horizon_sec=86400), horizon_sec=86400, not_before=None, now=T0)
    rt.intentions = st          # an order that is due, and stays unsent
    off(rt, True)
    before = (len(rt.orders), len(rt.deliveries), len(rt.llm.calls), len(make_acts(rt)), len(rt.cancels))
    rt.state = rt.state.model_copy(update={"pending_changes": ["something changed"]})

    async def ticks():
        await rt.load()
        rt.intentions = st
        for minute in (15, 17):
            rt.clock_box["now"] = T0 + timedelta(minutes=minute)
            await rt.tick()
            rt.cancel = None
    asyncio.run(ticks())
    assert (len(rt.orders), len(rt.deliveries), len(rt.llm.calls), len(make_acts(rt)), len(rt.cancels)) == (*before[:4], before[4] + 2)
    saved = it.PrimeIntentionsStateV1.model_validate_json(rt.bus.redis.kv[it.INTENTIONS_KEY])
    assert saved.done[0].cancel_until is None and saved.open[0].order_status is None and rt.presence.presence == "off"
