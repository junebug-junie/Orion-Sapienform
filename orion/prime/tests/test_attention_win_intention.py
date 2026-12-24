"""Attention wins as intentions (docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md): the adapter, the
one-at-a-time rule, and the frame while it holds. The loop's own tests are in services/orion-mind/tests."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from orion.attention.win_offers import offer_ref, win_id_for
from orion.prime import intention as it
from orion.prime.intention_sources import attention_win as aw
from orion.prime.presence import stop_clocks
from orion.prime.slots import seat_or_wait
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.prime.thought import FrameInputs, build_frame, system_prompt
from orion.schemas.intention import IntentionSourceV1

T0 = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
# Two wins of ONE source, and one of another. The ids are hashes, so nothing here shows which is which.
SAME_1, SAME_2 = win_id_for("node:office_env", T0), win_id_for("node:office_env", T0 + 7 * H)
OTHER = win_id_for("node:closet", T0 + 7 * H)
ROW = {"win_id": SAME_1, "source": "node:office_env", "won_at": T0, "what_happened": "humidity missed its forecast",
       "evidence_ref": "prediction_forecast:9", "salience": 0.97}


def win(cid, wid, opened=T0):
    return PrimeConcernV1(concern_id=cid * 16, text="what woke me", event_ref=offer_ref(wid), opened_at=opened,
                          last_evidence_at=opened)


def promise(cid="d"):
    return PrimeConcernV1(concern_id=cid * 16, text="a thread I opened in a chat with Juniper",
                          event_ref="turn:a129b72f-e698-425a-a435-3388cd7cd759", opened_at=T0, last_evidence_at=T0)


def taken(concern, now=T0):
    act = it.make_act(concern.concern_id, source=aw.SOURCE, horizon_sec=3600)
    return it.take_on(it.PrimeIntentionsStateV1(), concern, why="w", thought_id="t", act=act, horizon_sec=3600,
                      not_before=None, now=now)


def test_the_adapter_hands_over_what_won_and_sends_the_reply_to_the_next_letter():
    src = aw.adapt(offer_ref(SAME_1), ROW, why="it woke me", now=T0 + H)
    assert isinstance(src, IntentionSourceV1)
    assert src.source == "attention_win" and src.route == "next_letter" and src.route_target is None
    assert src.horizon_at == T0 + 25 * H and src.promised_at == T0 and src.quote_ref == offer_ref(SAME_1)
    for words in ("node:office_env", "humidity missed its forecast", "prediction_forecast:9", "it woke me"):
        assert words in src.prompt


@pytest.mark.parametrize("ref,row,words", [
    (offer_ref(SAME_1), None, "no offered win"),
    (offer_ref(SAME_1), {**ROW, "what_happened": " "}, "does not say what happened"),
    ("attention_win:nonsense", ROW, "not an attention win"),
])
def test_the_adapter_refuses_with_a_plain_reason(ref, row, words):
    out = aw.adapt(ref, row, why="w", now=T0)
    assert isinstance(out, str) and words in out


def test_fetch_reads_the_offered_view_only():
    class Conn:
        async def fetchrow(self, sql, *args):
            self.call = (sql, args)
            return None

    conn = Conn()
    assert asyncio.run(aw.fetch(conn, offer_ref(SAME_1))) is None
    assert conn.call[1] == (SAME_1,) and "FROM attention_win_offered\n" in conn.call[0]


@pytest.mark.parametrize("tail", ["", "nonsense", SAME_1 + "#thread1", SAME_1.upper()])
def test_a_ref_that_names_no_win_is_refused_before_any_act_and_never_offered(tail):
    c = win("a", SAME_1).model_copy(update={"event_ref": f"attention_win:{tail}"})
    state = PrimeStateV1(concerns=[c])
    refusal = it.take_on_refusal(c.concern_id, state, it.PrimeIntentionsStateV1(), T0, enabled=True)
    assert "does not name a win" in refusal
    assert "you can take this on" not in build_frame(state, FrameInputs(now=T0, take_on=True))


def opened_at_once():
    return PrimeStateV1(concerns=[win("a", SAME_1)])


def presence_was_off():
    return stop_clocks(opened_at_once(), T0 + H, T0 + 11 * H)


def waited_for_a_slot():
    state, seated = seat_or_wait(PrimeStateV1(waiting=[]), win("a", SAME_1), T0 + 9 * H)
    assert seated
    return state


@pytest.mark.parametrize("state,opened", [
    (opened_at_once, T0), (presence_was_off, T0 + 10 * H), (waited_for_a_slot, T0 + 9 * H)])
def test_hub_has_room_for_every_order_prime_would_still_allow(state, opened):
    """Prime counts from the concern's opening, which a pause or a wait for a slot moves. Counted from the win, Hub refused
    such an order and the concern's one run was lost."""
    state = state()
    [c] = state.concerns
    assert c.opened_at == opened
    last = it.horizon_for(c) - timedelta(seconds=it.MIN_RUN_ROOM_SEC + 1)
    assert it.take_on_refusal(c.concern_id, state, it.PrimeIntentionsStateV1(), last, enabled=True) is None
    src = aw.adapt(c.event_ref, ROW, why="w", now=last)
    assert last < src.horizon_at - timedelta(seconds=it.MIN_RUN_ROOM_SEC)
    # The act outlives the run it orders.
    assert it.order_horizon_for(c, last) == src.horizon_at
    assert last + timedelta(seconds=it.act_horizon_sec(src.horizon_at, last)) > src.horizon_at


@pytest.mark.parametrize("second", [SAME_2, OTHER])   # not per source: Prime cannot see a win's source
def test_a_second_win_waits_while_one_is_open_and_is_not_spent(second):
    first, waiting = win("a", SAME_1), win("b", second)
    state = PrimeStateV1(concerns=[first, waiting, promise()])
    st = taken(first)
    refusal = it.take_on_refusal(waiting.concern_id, state, st, T0 + H, enabled=True)
    assert first.concern_id in refusal and "one at a time" in refusal and "frees the slot" in refusal
    assert waiting.concern_id not in {d.concern_id for d in st.done}
    assert it.take_on_refusal("d" * 16, state, st, T0 + H, enabled=True) is None   # a promise is not held back


def test_a_carried_promise_does_not_hold_back_a_win():
    act = it.make_act("d" * 16, source="turn_promise", horizon_sec=3600)
    st = it.take_on(it.PrimeIntentionsStateV1(), promise(), why="w", thought_id="t", act=act, horizon_sec=3600,
                    not_before=None, now=T0)
    c = win("a", SAME_1)
    assert it.take_on_refusal(c.concern_id, PrimeStateV1(concerns=[c, promise()]), st, T0, enabled=True) is None
    assert c.concern_id not in it.no_take_on_ids(st, [c], T0)


def test_the_frame_offers_no_second_win_while_one_is_open_and_offers_it_again_after():
    first, waiting = win("a", SAME_1), win("b", SAME_2)
    state = PrimeStateV1(concerns=[first, waiting, promise()])

    def offered(st):
        frame = build_frame(state, FrameInputs(now=T0, take_on=True, no_take_on=it.no_take_on_ids(st, state.concerns, T0)))
        lines = [line for line in frame.splitlines() if "you can take this on" in line]
        return {c.concern_id for c in state.concerns if any(c.concern_id in line for line in lines)}

    st = taken(first)
    assert offered(st) == {"d" * 16}
    st = it.finish(st, st.open[0], outcome="carried", note="x", now=T0)
    assert offered(st) == {"b" * 16, "d" * 16}


def test_what_prime_is_told_about_taking_on_is_true_of_a_win():
    """The mark also goes on a win now, so the instructions must not say every marked concern is a chat promise."""
    said = " ".join(system_prompt(None, events=True, take_on=True).split())
    assert "attention_win: is something that won your attention" in said
    assert "the reply is put in front of you when you write your next daily letter" in said
    assert "those are marked" not in said and "one turn of your own runs it, and the reply goes back into the chat" not in said


def test_a_win_with_no_readable_id_is_refused_and_not_carried_by_the_general_take_on():
    c = win("a", SAME_1).model_copy(update={"event_ref": "attention_win:not-an-id"})
    assert it.adapter_for(c.event_ref) is it.ADAPTERS["attention_win:"]
    assert it.take_on_refusal(c.concern_id, PrimeStateV1(concerns=[c]), it.PrimeIntentionsStateV1(), T0, enabled=True) is not None
