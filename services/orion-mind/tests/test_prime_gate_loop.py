"""What Prime tells Hub's gate from the resident loop (app/prime_gate_side.py; design 2026-12-23-prime-gate-and-email-design.md).
Fake bus, model, Hub and durable-runs. Hub's side: services/orion-hub/tests/test_prime_gate_pg.py."""

from __future__ import annotations

import asyncio
import json
import urllib.error
from datetime import timedelta
from types import SimpleNamespace

import pytest

from orion.prime import gate
from orion.schemas.intention import IntentionOrderV1
from orion.schemas.prime_gate import PrimeGateRequestV1
from test_prime_attention_win_loop import think
from test_prime_loop import MOVE, PENDING_FOCUS_PATH, T0
from test_prime_own_choice_loop import A, B, DREAM, LETTER, concern, drop, rt_with, take

WORDS = {"subject": "the fan", "text": "It is louder today.\nI want to look."}


class Hub:
    """Hub's order route and its gate. ``gate``: how POST /api/prime/gate answers, ``order``: how an order does."""

    def __init__(self):
        self.asked, self.orders, self.cancels, self.log = [], [], [], []
        self.gate, self.order, self.stored, self.chars = "stored", "submitted", True, None

    def __call__(self, url, body):
        if url.endswith("/api/prime/gate"):
            req = PrimeGateRequestV1.model_validate(body)
            if isinstance(self.gate, BaseException):
                raise self.gate
            if callable(self.gate):
                self.gate(req)
            if self.gate == "unavailable":
                self.log.append("unavailable")
                return {"gate_id": req.gate_id, "status": "unavailable", "detail": "no table"}
            self.asked.append(req)
            self.log.append(req.what)
            return {"gate_id": req.gate_id, "status": "stored", "to_juniper_chars": len(req.to_juniper.text) if req.to_juniper else 0}
        if url.endswith("/cancel"):
            self.log.append("cancel")
            return {"status": "cancelled"}
        if url.endswith("/api/intention/run"):
            order = IntentionOrderV1.model_validate(body)
            self.orders.append(order)
            if isinstance(self.order, BaseException):
                raise self.order
            words = order.gate.to_juniper if order.gate else None
            return {"concern_id": order.concern_id, "run_id": order.run_id, "status": self.order, "detail": "Hub said so", "source": "own_choice",
                    "route": "next_letter", "horizon_at": (T0 + timedelta(hours=24)).isoformat(),
                    "gate": {"stored": self.stored, "state": "refused" if self.order == "refused" else "starting",
                             "to_juniper_chars": self.chars if self.chars is not None else len(words.text) if words else 0}}
        raise AssertionError(url)


def world(*concerns, answer, on=True, **kw):
    rt = rt_with(*concerns, answer=answer, source="own_choice", **kw)
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_GATE_ENABLED": on})
    rt.pages["http://hub:8080/api/prime/gate/today"] = {"day": "2026-10-30", "emails_sent": 4, "chat_sends_on_the_cap": 1}
    rt.hub = rt.post_json = Hub()
    return rt


def tick(rt, minutes=0):
    rt.clock_box["now"] = T0 + timedelta(minutes=minutes)
    asyncio.run(rt.tick())


def upkeep(rt, minutes):
    rt.clock_box["now"] = T0 + timedelta(minutes=minutes)
    asyncio.run(rt._gate_upkeep(rt.clock_box["now"]))


SAY = {"reading": "a clear night", "to_juniper": WORDS}


def test_the_words_go_with_the_take_ons_order_and_nowhere_else():
    rt = world(concern(A, LETTER), answer={**take(A), "to_juniper": WORDS})
    tick(rt)
    [order] = rt.hub.orders
    assert order.gate.to_juniper.model_dump() == WORDS and order.gate.concern_name == "the closet fan sounds different" and order.gate.thought_id
    assert rt.hub.asked == [] and rt.told.pending == [] and rt.told.words == {}
    prompt = rt.llm.calls[0]["user_prompt"] + str(rt.llm.calls[0])
    assert '"to_juniper"' in prompt and "4" in prompt.split("WHAT YOU TOLD JUNIPER TODAY")[1][:300]


def test_with_the_gate_off_nothing_is_offered_sent_or_shown():
    rt = world(concern(A, LETTER), answer={**take(A), "to_juniper": WORDS}, on=False)
    tick(rt)
    assert rt.hub.orders[0].gate is None and rt.hub.asked == [] and "to_juniper" not in str(rt.llm.calls[0])
    assert "WHAT YOU TOLD JUNIPER TODAY" not in str(rt.llm.calls[0]) and not any("/api/prime/gate" in u for u in rt.urls)


def test_a_message_with_no_move_is_an_act_of_its_own():
    rt = world(answer=SAY)
    tick(rt)
    [req] = rt.hub.asked
    assert (req.what, req.kind, req.beside_move) == ("start", "tell_juniper", False) and req.to_juniper.model_dump() == WORDS
    assert req.gate_id.startswith("tell_") and rt.told.pending == []


def asking():
    """No question waits, so a new one can go."""
    rt = world(answer={**MOVE, "to_juniper": WORDS})
    rt.get_json = lambda url, plain=rt.get_json: {"available": True, "focus": None, "enabled": True} if url.endswith(PENDING_FOCUS_PATH) else plain(url)
    return rt


def test_a_message_beside_a_question_is_sent_with_it():
    rt = asking()
    tick(rt)
    [req] = rt.hub.asked
    assert req.kind == "tell_juniper" and req.beside_move is True and len(rt.bus.rpcs) == 1


def test_a_refused_move_is_written_down_and_its_words_still_go():
    rt = asking()
    rt.bus.focus_reply = {"ok": False, "error": "the queue is full"}
    tick(rt)
    refused, said = rt.hub.asked
    assert (refused.what, refused.kind, refused.why) == ("refused", "curiosity_focus", "afternoon heat") and "the queue is full" in refused.reason
    assert said.kind == "tell_juniper" and said.beside_move is False


def test_a_take_on_prime_may_not_have_is_a_refused_row():
    rt = world(concern(A, LETTER), answer=take(A, not_before=(T0 + timedelta(days=5)).isoformat()))
    tick(rt)
    [req] = rt.hub.asked
    assert rt.hub.orders == [] and (req.what, req.kind, req.concern_id, req.event_ref) == ("refused", "take_on", A, LETTER) and "too close" in req.reason


def test_an_id_that_is_no_concern_is_an_answer_to_repair_and_no_refusal():
    rt = world(concern(A, LETTER), answer=take(B))
    tick(rt)
    assert rt.hub.orders == [] and rt.hub.asked == []


def test_a_malformed_move_is_no_refusal():
    rt = world(answer={"reading": "x", "move": {"kind": "fly"}})
    tick(rt)
    assert rt.hub.asked == []


def test_a_take_on_hub_refuses_sends_its_words_alone():
    rt = world(concern(A, LETTER), answer={**take(A), "to_juniper": WORDS})
    rt.hub.order = "refused"
    tick(rt)
    assert [(r.what, r.kind) for r in rt.hub.asked] == [("start", "tell_juniper"), ("ended", "take_on")] and rt.told.words == {}


def test_a_refusal_hub_could_not_write_down_is_told_again():
    rt = world(concern(A, LETTER), answer=take(A))
    rt.hub.order, rt.hub.stored = "refused", False
    tick(rt)
    assert [(r.what, r.kind, r.reason) for r in rt.hub.asked][0] == ("refused", "take_on", "Hub said so")


def test_a_run_hub_could_not_write_down_is_told_until_it_can():
    rt = world(concern(A, LETTER), answer={**take(A), "to_juniper": WORDS})
    rt.hub.stored, rt.hub.gate = False, "unavailable"
    tick(rt)
    [waits] = rt.told.pending
    assert waits.what == "started" and waits.run_id == rt.hub.orders[0].run_id and waits.to_juniper.model_dump() == WORDS and waits.at == T0
    rt.hub.gate = "stored"
    upkeep(rt, 5)
    [req] = rt.hub.asked
    assert req.gate_id == rt.intentions.open[0].act_id and rt.told.pending == [] and len(rt.hub.orders) == 1


def test_an_order_hub_never_got_keeps_its_words_for_the_next_try_even_after_a_restart():
    rt = world(concern(A, LETTER), answer={**take(A), "to_juniper": WORDS})
    rt.hub.order = ConnectionError("hub is away")
    tick(rt)
    assert list(rt.told.words) == [rt.intentions.open[0].act_id]
    saved = json.loads(asyncio.run(rt.bus.redis.get(gate.STATE_KEY)))
    rt.told = gate.PrimeGateStateV1()
    asyncio.run(rt._load_told())
    assert json.loads(rt.told.model_dump_json()) == saved
    rt.hub.order = "submitted"
    rt.clock_box["now"] = T0 + timedelta(minutes=5)
    asyncio.run(rt._intention_upkeep(rt.clock_box["now"]))
    assert rt.hub.orders[-1].gate.to_juniper.model_dump() == WORDS and rt.told.words == {}


@pytest.mark.parametrize("why", [urllib.error.HTTPError("u", 404, "Not Found", None, None), ConnectionError("away"), "unavailable"])
def test_what_hub_does_not_take_is_kept_over_a_restart_and_sent_again(why):
    rt = world(answer=SAY)
    rt.hub.gate = why
    tick(rt)
    assert len(rt.told.pending) == 1
    again = world(answer=SAY)
    again.bus = rt.bus
    asyncio.run(again._load_told())
    upkeep(again, 2)
    assert [r.to_juniper.model_dump() for r in again.hub.asked] == [WORDS] and again.told.pending == []
    upkeep(again, 4)
    assert len(again.hub.asked) == 1


def _three(rt):
    for n in range(8):
        rt.told, _ = gate.queue(rt.told, PrimeGateRequestV1(gate_id=f"tell_00000{n}", what="start", kind="tell_juniper", thought_id="t", at=T0))


def test_one_that_hub_can_not_read_does_not_hold_back_the_rest():
    rt = world(answer=SAY)
    _three(rt)

    def picky(req):
        if req.gate_id == "tell_000000":
            raise urllib.error.HTTPError("u", 422, "Unprocessable", None, None)
    rt.hub.gate = picky
    upkeep(rt, 1)
    assert len(rt.hub.asked) == 7 and [p.gate_id for p in rt.told.pending] == ["tell_000000"]


def test_three_that_hub_never_stores_do_not_hold_back_the_rest():
    rt = world(answer=SAY)
    _three(rt)
    bad = {"tell_000000", "tell_000001", "tell_000002"}
    plain = type(rt.hub).__call__

    class Picky(type(rt.hub)):
        def __call__(self, url, body):
            self.gate = "unavailable" if body["gate_id"] in bad else "stored"
            return plain(self, url, body)
    rt.hub.__class__ = Picky
    upkeep(rt, 1)
    assert rt.hub.asked == []
    upkeep(rt, 10)
    assert len(rt.hub.asked) == 5 and {p.gate_id for p in rt.told.pending} == bad


def test_half_an_emoji_in_orions_words_reaches_hub():
    rt = world(answer={**SAY, "reading": "clear " + chr(0xD83D), "to_juniper": {"text": "look " + chr(0xD83D)}})
    tick(rt)
    assert rt.hub.asked[0].to_juniper.text == "look " + chr(0xFFFD) and rt.told.pending == []


def test_a_hub_with_no_database_costs_prime_a_few_calls_a_minute():
    rt = world(answer=SAY)
    _three(rt)
    rt.hub.gate = "unavailable"
    upkeep(rt, 1)
    rt._told_tried_at = T0 + timedelta(minutes=1)
    upkeep(rt, 1.5)
    assert rt.hub.log == ["unavailable"] * 3 and len(rt.told.pending) == 8


def test_a_start_put_off_is_told_as_waiting_before_anything_is_ordered():
    rt = world(concern(A, LETTER), answer={**take(A, not_before=(T0 + timedelta(hours=3)).isoformat()), "to_juniper": WORDS})
    tick(rt)
    [req] = rt.hub.asked
    assert (req.what, rt.hub.orders) == ("waiting", []) and "not to start before" in req.reason and req.to_juniper.model_dump() == WORDS
    assert req.deadline_at == rt.intentions.open[0].horizon_at


def test_the_second_general_take_on_tells_hub_what_it_waits_for():
    rt = world(concern(A, LETTER), concern(B, DREAM), answer=take(A))
    tick(rt)
    think(rt, T0 + timedelta(minutes=10), take(B))
    assert [bool(o.gate.waits_for) for o in rt.hub.orders] == [False, True] and A in rt.hub.orders[1].gate.waits_for


def test_a_second_take_on_whose_waiting_answer_was_lost_still_waits():
    rt = world(concern(A, LETTER), concern(B, DREAM), answer=take(A))
    tick(rt)
    rt.hub.order = ConnectionError("hub is away")
    think(rt, T0 + timedelta(minutes=10), take(B))
    assert rt.intentions.open[1].order_detail.startswith("waiting: ")
    rt.hub.order = "submitted"
    rt.clock_box["now"] = T0 + timedelta(minutes=20)
    asyncio.run(rt._intention_upkeep(rt.clock_box["now"]))
    assert rt.hub.orders[-1].concern_id == B and rt.hub.orders[-1].gate.waits_for        # sent again, and it still says that it waits


PUT_OFF = {**take(A, not_before=(T0 + timedelta(hours=3)).isoformat()), "to_juniper": WORDS}


@pytest.mark.parametrize("away", [False, True])
def test_the_words_of_a_start_put_off_go_once_when_it_is_let_go(away):
    rt = world(concern(A, LETTER), answer=PUT_OFF)
    rt.hub.gate = "unavailable" if away else "stored"
    tick(rt)
    rt.hub.gate = "stored"
    think(rt, T0 + timedelta(minutes=10), drop(A))
    assert [(r.what, r.to_juniper is not None) for r in rt.hub.asked] == [("waiting", True), ("ended", False)]     # and the older one first
    assert rt.told.words == {} and rt.told.pending == []


def test_a_newer_notice_never_overtakes_an_older_one_of_the_same_act():
    rt = world(answer=SAY)
    for what in ("waiting", "ended"):
        rt.told, _ = gate.queue(rt.told, PrimeGateRequestV1(gate_id="act_000001", what=what, kind="take_on", thought_id="t", at=T0))

    def picky(req):
        if req.what == "waiting" and not rt.hub.asked:
            raise urllib.error.HTTPError("u", 422, "Unprocessable", None, None)
    rt.hub.gate = picky
    upkeep(rt, 1)
    assert rt.hub.asked == [] and len(rt.told.pending) == 2


def test_a_new_notice_takes_the_waiting_one_of_the_same_act_with_it():
    rt = world(answer=SAY)
    waiting, ended = (PrimeGateRequestV1(gate_id="act_000001", what=what, kind="take_on", thought_id="t", at=T0) for what in ("waiting", "ended"))
    rt.told, _ = gate.queue(rt.told, waiting)
    asyncio.run(rt._tell_gate(ended))
    assert [r.what for r in rt.hub.asked] == ["waiting", "ended"] and rt.told.pending == []


def test_letting_go_tells_the_reason_before_the_run_is_cancelled():
    rt = world(concern(A, LETTER), answer=take(A))
    tick(rt)
    think(rt, T0 + timedelta(minutes=10), drop(A))
    assert rt.hub.log == ["ended", "cancel"] and rt.hub.asked[0].let_go is True and "not now" in rt.hub.asked[0].reason


def test_a_take_on_that_ended_by_itself_is_hubs_to_tell():
    rt = world(concern(A, LETTER), answer=take(A))
    tick(rt)
    rt.pages[next(iter(rt.pages))] = {"status": "failed"}
    rt.clock_box["now"] = T0 + timedelta(minutes=20)
    asyncio.run(rt._intention_upkeep(rt.clock_box["now"]))
    assert rt.intentions.done and rt.hub.asked == []


def test_words_hub_stored_short_are_an_error_in_the_log(caplog):
    rt = world(concern(A, LETTER), answer={**take(A), "to_juniper": WORDS})
    rt.hub.chars = 5
    tick(rt)
    [rec] = [r for r in caplog.records if r.message.startswith("prime_gate_words_mismatch")]
    assert rec.levelname == "ERROR" and "stored_chars=5" in rec.message


def test_a_day_that_can_not_be_read_is_said_as_that():
    rt = world(answer=SAY)
    del rt.pages["http://hub:8080/api/prime/gate/today"]
    tick(rt)
    part = rt.llm.calls[0]["user_prompt"].split("WHAT YOU TOLD JUNIPER TODAY")[1][:300]
    assert "(unavailable: " in part and "404" in part and "emails about your acts" not in part
