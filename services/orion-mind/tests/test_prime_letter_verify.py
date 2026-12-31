"""The live check of a merged letter fix in Prime's loop: the offer, the no, what Hub is told, and how its act closes."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from test_prime_letter_chore import DAY, STATUS, at, closed, make
from test_prime_loop import T0

from orion.chores import letter_chore as lc
from orion.chores import letter_verify as lv
from orion.prime.state import PrimeStateV1
from orion.schemas.intention import intention_run_id

REF = lv.event_ref(DAY, 5800, 1)
CID = lv.concern_id_for(DAY, 5800, 1)
RUN = f"http://dr:8121/runs/{intention_run_id(CID)}"
YES = {"reading": "it is merged", "concerns": {"keep": [CID]}, "move": {"kind": "take_on", "concern_id": CID, "why": "I want to know"}}
NO = {"reading": "not now", "concerns": {"drop": [{"concern_id": CID, "why": "I would rather not"}]}, "move": None}


def check(answer=YES, *, held=True, deliver=None, lived=None):
    rt = make(answer, held=False, lived=lived, deliver=deliver)
    rt.pages[STATUS]["verify"] = None if held else REF
    if held:
        rt.state = PrimeStateV1(concerns=[lv.concern_for(REF, T0 - timedelta(hours=1))], pending_changes=["a check was offered"])
    usual, rt.answers = rt.post_json, deliver if isinstance(deliver, list) else [deliver]

    def post_json(url, body):
        if url.endswith("/api/intention/run"):
            rt.orders.append(body)
            return {"concern_id": CID, "status": "submitted", "run_id": body["run_id"], "source": "letter_verify",
                    "horizon_at": (T0 + timedelta(hours=24)).isoformat(), "route": "letter_verify_chat", "route_target": "tab"}
        if url.endswith("/api/intention/deliver?reads=found"):
            return {"concern_id": CID, **(rt.answers.pop(0) if len(rt.answers) > 1 else rt.answers[0])}
        return {} if url == f"{RUN}/cancel" else usual(url, body)

    rt.post_json = post_json
    return rt


def test_a_check_is_offered_before_a_fix_and_the_two_share_one_place():
    rt = check(held=False)
    asyncio.run(rt._letter_chore_offer(T0))
    assert [c.event_ref for c in rt.state.concerns] == [REF]
    assert rt.lived == [{"verb": "verify_offered", "day": DAY, "ref": REF, "concern_id": CID, "seated": True}]
    # Hub still offers it: it missed the offer, so it is told again and nothing new is seated.
    rt._letter_offer_checked_at = None
    asyncio.run(rt._letter_chore_offer(T0))
    assert [b["verb"] for b in rt.lived] == ["verify_offered"] * 2 and len(rt.state.concerns) == 1


def test_a_no_is_told_with_its_reference_and_the_check_is_not_offered_again():
    rt = check(NO)
    at(rt, 0)
    assert rt.lived[-1] == {"verb": "verify_refused", "day": DAY, "ref": REF} and rt.orders == []
    rt.pages[STATUS].update(verify=REF, offered_days=[DAY])
    rt._letter_offer_checked_at = None
    asyncio.run(rt._letter_chore_offer(T0 + timedelta(minutes=20)))
    assert not any(c.event_ref == REF for c in (*rt.state.concerns, *rt.state.waiting))
    assert rt.lived[-1]["verb"] == "verify_refused"


def test_a_check_waits_while_prime_holds_a_fix():
    rt = check(held=False)
    rt.state = PrimeStateV1(concerns=[lc.concern_for("2026-12-20", T0)])
    asyncio.run(rt._letter_chore_offer(T0))
    assert [c.event_ref for c in (*rt.state.concerns, *rt.state.waiting)] == ["letter_fix:2026-12-20"]
    assert not any(b["verb"].startswith("verify_") for b in rt.lived)


def test_an_answer_hub_did_not_store_is_sent_for_three_days():
    rt = check(lived=lambda b: None)
    for hours in (0, 71):
        asyncio.run(rt._remember_letter_lived("refused", REF, T0 + timedelta(hours=hours)))
        assert rt._letter_lived_pending == [("refused", REF)]
    asyncio.run(rt._remember_letter_lived("refused", REF, T0 + timedelta(hours=72)))
    assert rt._letter_lived_pending == [] and rt._letter_lived_since == {}


@pytest.mark.parametrize("detail, value, outcome", [
    ("verified fixed: ok", 1.0, "carried"), ("still broken: same", 1.0, "carried"),
    ("not deployed (attempt 1): old image", 0.0, "not_carried"), ("unclear: no evidence", 0.0, "not_carried")])
def test_the_act_waits_for_the_chat_and_closes_with_the_verdict(detail, value, outcome):
    rt = check(deliver=[{"status": "published", "pinged": True}, {"status": "not_ready", "detail": "no record"},
                        {"status": "already_delivered", "stored": True, "detail": detail}])
    rt.pages[RUN] = {"status": "completed"}
    at(rt, 0)
    assert rt.orders[0]["timeout_sec"] == 3600.0 and rt.orders[0]["horizon_at"]
    at(rt, 2)
    at(rt, 4)
    assert closed(rt) == [] and rt.intentions.open[0].deliver_status == "published"
    at(rt, 6)
    [out] = closed(rt)
    assert (out["value"], out["note"], rt.intentions.done[-1].outcome) == (value, detail, outcome)
    assert rt.intentions.done[-1].pinged is True and "verify_ended" not in [b["verb"] for b in rt.lived]


@pytest.mark.parametrize("run, deliver", [({"status": "failed", "error": "Zebulon"}, None),
                                          ({"status": "completed"}, {"status": "failed", "detail": "no reply text"})])
def test_a_check_that_ends_without_a_verdict_tells_hub(run, deliver):
    rt = check(deliver=deliver, lived=lambda b: {"stored": False, "ran": True})
    rt.pages[RUN] = run
    at(rt, 0)
    at(rt, 2)
    assert {"verb": "verify_ended", "day": DAY, "ref": REF} in rt.lived and "Zebulon" not in closed(rt)[0]["note"]
    assert rt.intentions.done[-1].outcome == "not_carried"


def test_the_first_letter_words_are_unchanged():
    assert lc.letter_day(REF) is None
