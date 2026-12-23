"""One fix from a written daily letter in Prime's loop: the offer, the no, and how the take-on act closes.

Fake bus, model, Hub and durable-runs; no network."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest

from orion.chores import letter_chore as lc
from orion.chores.turn import denver_day
from orion.prime.state import MAX_CONCERNS, PrimeConcernV1, PrimeStateV1
from orion.schemas.intention import intention_run_id
from test_prime_loop import T0, runtime

DAY = (T0 - timedelta(days=1)).astimezone(__import__("zoneinfo").ZoneInfo("America/Denver")).date().isoformat()
CID = lc.concern_id_for(DAY)
STATUS = "http://hub:8080/api/chores/letter/status"
LIVED = "http://hub:8080/api/chores/letter/lived"
RUN = f"http://dr:8121/runs/{intention_run_id(CID)}"
URL = "https://github.com/junebug-junie/Orion-Sapienform/pull/5800"
QUIET = {"reading": "a quiet hour", "concerns": {"keep": [CID]}, "move": None}
YES = {"reading": "the letter names a gate", "concerns": {"keep": [CID]},
       "move": {"kind": "take_on", "concern_id": CID, "why": "I want to look"}}
NO = {"reading": "not this one", "concerns": {"drop": [{"concern_id": CID, "why": "I would rather not"}]}, "move": None}


def make(answer=QUIET, *, held=True, on=True, lived=None, order="submitted", deliver=None):
    pages = {STATUS: {"day": DAY, "error": None, "offered_days": [], "refused_days": [], "taken_days": []}}
    rt = runtime(answer=answer, extra_pages=pages)
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True, "PRIME_LETTER_CHORE_ENABLED": on})
    plain_get = rt.get_json
    rt.get_json = lambda url: pages[url] if url in pages else plain_get(url)
    rt.pages, rt.lived, rt.orders = pages, [], []
    if held:
        rt.state = PrimeStateV1(concerns=[lc.concern_for(DAY, T0 - timedelta(hours=2))], pending_changes=["a letter was offered"])

    def post_json(url, body):
        if url == LIVED:
            rt.lived.append(body)
            answer_ = (lived or (lambda b: {"stored": True}))(body)
            if answer_ is None:
                raise TimeoutError("hub slow")
            return answer_
        if url.endswith("/api/intention/run"):
            rt.orders.append(body)
            detail = "cortex_durable_admission_disabled" if order == "unavailable" else None
            return {"concern_id": CID, "status": order, "detail": detail, "run_id": body["run_id"] if order == "submitted" else None,
                    **({"source": "letter_chore", "horizon_at": (T0 + timedelta(hours=24)).isoformat(),
                        "route": "letter_chore_pr", "route_target": DAY} if order == "submitted" else {})}
        if url.endswith("/api/intention/deliver"):
            return {"concern_id": CID, **deliver}
        raise AssertionError(url)

    rt.post_json = post_json
    return rt


def at(rt, minutes):
    rt.clock_box["now"] = T0 + timedelta(minutes=minutes)
    asyncio.run(rt.tick())


def verbs(rt):
    return [b["verb"] for b in rt.lived]


def closed(rt):
    return [a["outcome"] for kind, a in rt.bus.acts() if kind == "act_closed" and a["verb"] == "make"]


def test_a_written_letter_is_offered_once_in_one_slot():
    rt = make(held=False)
    asyncio.run(rt._letter_chore_offer(T0))
    [c] = [c for c in rt.state.concerns if (c.event_ref or "").startswith("letter_fix:")]
    assert c.event_ref == f"letter_fix:{DAY}" and c.concern_id == CID
    assert rt.lived == [{"verb": "offered", "day": DAY, "concern_id": CID, "seated": True}]
    rt.pages[STATUS]["offered_days"] = [DAY]
    asyncio.run(rt._letter_chore_offer(T0 + timedelta(minutes=16)))
    assert len(rt.lived) == 1


def test_the_offer_never_takes_a_second_slot_and_waits_when_all_are_full():
    rt = make(held=False)
    rt.state = rt.state.model_copy(update={"concerns": [
        PrimeConcernV1(concern_id=f"{i:016x}", text=f"concern {i}", opened_at=T0, last_evidence_at=T0) for i in range(MAX_CONCERNS)]})
    asyncio.run(rt._letter_chore_offer(T0))
    assert [c.event_ref for c in rt.state.waiting] == [f"letter_fix:{DAY}"] and rt.lived[0]["seated"] is False
    rt.pages[STATUS]["day"] = (T0 - timedelta(days=2)).date().isoformat()
    rt._letter_offer_checked_at = None
    asyncio.run(rt._letter_chore_offer(T0))
    assert len(rt.state.waiting) == 1


def test_the_switch_off_asks_nothing():
    rt = make(on=False, held=False)
    asyncio.run(rt.tick())
    assert rt.lived == [] and not any((c.event_ref or "").startswith("letter_fix:") for c in rt.state.concerns)


def test_an_unread_status_offers_nothing():
    rt = make(held=False)
    rt.pages[STATUS]["error"] = "letter progress unread"
    asyncio.run(rt._letter_chore_offer(T0))
    assert rt.lived == [] and rt.state.concerns == []


def test_dropping_it_is_a_no_that_is_stored_and_never_offered_again():
    rt = make(NO)
    rt.pages[STATUS]["offered_days"] = [DAY]
    at(rt, 0)
    assert verbs(rt) == ["refused"] and rt.orders == []
    # Even when Hub forgets everything, Prime's own record keeps the no.
    rt.pages[STATUS]["offered_days"] = []
    rt._letter_offer_checked_at = None
    asyncio.run(rt._letter_chore_offer(T0 + timedelta(minutes=20)))
    assert verbs(rt) == ["refused"] and not any(c.concern_id == CID for c in (*rt.state.concerns, *rt.state.waiting))


def test_a_no_hub_did_not_store_is_sent_again():
    answers = iter([None, {"stored": True}])
    rt = make(NO, lived=lambda b: next(answers))
    rt.pages[STATUS]["offered_days"] = [DAY]
    at(rt, 0)
    assert rt._letter_lived_pending == [("refused", DAY)]
    asyncio.run(rt._letter_chore_offer(T0 + timedelta(minutes=1)))
    assert verbs(rt) == ["refused", "refused"] and rt._letter_lived_pending == []


def test_ageing_out_is_not_a_no():
    rt = make()
    rt.pages[STATUS]["offered_days"] = [DAY]
    at(rt, 23 * 60)
    assert not any(c.concern_id == CID for c in rt.state.concerns) and "refused" not in verbs(rt)


@pytest.mark.parametrize("detail, value, outcome", [
    (f"pull request {URL}", 1.0, "carried"), ("nothing to fix: it is all fixed", 1.0, "carried"),
    ("blocked: no rights", 0.0, "carried"), ("unclear: 2 of 6 letter parts were read whole", 0.0, "not_carried")])
def test_the_act_closes_with_the_verdict_in_its_first_words(detail, value, outcome):
    rt = make(YES, deliver={"status": "already_delivered", "stored": True, "detail": detail})
    rt.pages[RUN] = {"status": "completed"}
    at(rt, 0)
    assert rt.orders[0]["timeout_sec"] == 7200.0 and rt.orders[0]["event_ref"] == f"letter_fix:{DAY}"
    at(rt, 2)
    [out] = closed(rt)
    assert (out["value"], out["note"]) == (value, detail)
    assert rt.intentions.done[-1].outcome == outcome and "refused" not in verbs(rt)


def test_a_run_that_never_got_a_gpu_closes_never_ran_and_is_not_a_no():
    rt = make(YES, lived=lambda b: {"stored": True, "ran": False, "reason": "held by the body economy (outbid)"})
    rt.pages[RUN] = {"status": "failed", "error": "workflow_deadline"}
    at(rt, 0)
    at(rt, 2)
    [out] = closed(rt)
    assert (out["value"], out["note"]) == (0.0, "never ran: held by the body economy (outbid)")
    assert rt.intentions.done[-1].outcome == "not_carried" and "refused" not in verbs(rt) and "never_ran" in verbs(rt)


def test_a_run_that_ran_and_failed_says_so():
    rt = make(YES, lived=lambda b: {"stored": False, "ran": True} if b["verb"] == "never_ran" else {"stored": True})
    rt.pages[RUN] = {"status": "failed", "error": "attempts spent"}
    at(rt, 0)
    at(rt, 2)
    assert "attempts spent" in closed(rt)[0]["note"]


def test_the_close_waits_until_hub_can_say_whether_it_ran():
    rt = make(YES, lived=lambda b: None if b["verb"] == "never_ran" else {"stored": True})
    rt.pages[RUN] = {"status": "failed", "error": "workflow_deadline"}
    at(rt, 0)
    at(rt, 2)
    assert closed(rt) == [] and len(rt.intentions.open) == 1


def test_disabled_admission_is_logged_and_the_yes_is_kept(caplog):
    rt = make(YES, order="unavailable")
    with caplog.at_level("WARNING"):
        at(rt, 0)
    assert "prime_intention_cortex_admission_disabled" in caplog.text
    assert closed(rt) == [] and len(rt.intentions.open) == 1 and "refused" not in verbs(rt)


def test_the_act_outlasts_a_run_that_waits_most_of_a_day():
    rt = make(YES)
    at(rt, 0)
    [op] = rt.intentions.open
    assert op.act_horizon_sec >= 24 * 3600


def test_the_order_carries_the_deadline_the_act_can_wait_for():
    rt = make(YES, order="unavailable")
    at(rt, 0)
    at(rt, 5 * 60)  # Cortex still off five hours later: the same deadline, not a new day
    assert len(rt.orders) >= 2
    from datetime import datetime
    assert {datetime.fromisoformat(o["horizon_at"].replace("Z", "+00:00")) for o in rt.orders} == {T0 + timedelta(hours=24)}


def test_letting_go_of_a_run_tells_hub_how_the_letter_ended():
    rt = make(YES)
    rt.pages[RUN] = {"status": "running"}
    at(rt, 0)
    rt.state = rt.state.model_copy(update={"concerns": []})
    asyncio.run(rt._let_go_dropped(SimpleNamespace(concerns=SimpleNamespace(
        drop=[SimpleNamespace(concern_id=CID, why="enough")])), T0 + timedelta(minutes=3)))
    assert verbs(rt)[-1] == "never_ran" and "refused" not in verbs(rt)


def test_t0_is_the_day_after_the_letter():
    assert lc.in_offer_window(DAY, T0) and denver_day(T0) != DAY
