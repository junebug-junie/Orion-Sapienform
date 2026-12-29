"""The gate's routes and pages (scripts/prime_gate_routes.py), and how the order and delivery desk uses the gate
(scripts/intention_order.py). The gate itself: tests/test_prime_gate_pg.py."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.prime.intention import WAITING_PREFIX
from orion.schemas.intention import IntentionOrderResultV1
from orion.schemas.prime_gate import (PRIME_GATE_CURIOSITY_PATH, PRIME_GATE_PATH, PRIME_GATE_TODAY_PATH, PrimeGateAnswerV1, PrimeGateCuriosityV1,
                                      PrimeGateNoticeV1, PrimeGateResultV1, PrimeGateTodayV1, PrimeGateWordsV1)
from scripts.intention_order import IntentionDesk, build_intention_router
from scripts.prime_gate_routes import build_prime_gate_router
from test_intention_order import NOW, ROW, Conn, Durable, Pool, deliver_req, order

T0 = datetime(2026, 12, 24, 5, 30, tzinfo=timezone.utc)
PAGE = {"X-Requested-With": "orion-hub"}
EVIL = '<script>alert("x")</script>'


class Gate:
    def __init__(self, stop=False, stored=True):
        self.stop_asked, self.stored, self.calls, self.stops = stop, stored, [], []

    async def stopped(self, o):
        return self.stop_asked

    async def record_take_on(self, o, result, *, waiting=None):
        self.calls.append((result.status, waiting, result.source))
        return PrimeGateAnswerV1(stored=self.stored, state="starting", to_juniper_chars=4)

    async def delivered(self, req, result):
        self.calls.append(("delivered", result.status, req.run_id))

    async def ask(self, req):
        return PrimeGateResultV1(gate_id=req.gate_id, status="stored", state="done", to_juniper_chars=len(req.to_juniper.text))

    async def today(self):
        return PrimeGateTodayV1(day="2026-12-23", emails_sent=2, chat_sends_on_the_cap=1)

    async def stop(self, gate_id):
        if gate_id != "act_1":
            raise KeyError(gate_id)
        self.stops.append(gate_id)
        return "stopped", "Stopped."

    async def record(self, gate_id):
        if gate_id != "act_1":
            return None
        row = dict.fromkeys(("actor", "thought_id", "concern_id", "act_id", "subject", "source", "event_ref", "run_id", "ask", "door_fact", "deadline_at",
                             "started_at", "stop_asked_at", "ended_at"))
        return {**row, "gate_id": "act_1", "kind": "take_on", "state": "starting", "reason": "accepted", "why": EVIL, "to_juniper": EVIL + "\nline two",
                "concern_name": EVIL, "decided_at": T0,
                "emails": [{"gate_id": "act_1", "step": "starting", "status": "unknown", "title": EVIL, "detail": EVIL, "sent_at": None, "claimed_at": T0, "created_at": T0}]}

    async def names(self):
        return {"intention-1": {"name": EVIL, "url": "/prime/gate/act_1"}}

    async def recent(self):
        rec = await self.record("act_1")
        return [rec], rec["emails"]


def client(gate, host="100.64.0.9"):
    app = FastAPI()
    app.include_router(build_prime_gate_router(lambda: gate))

    async def from_host(scope, receive, send):
        await app({**scope, "client": (host, 5)}, receive, send)
    return TestClient(from_host)


# --- the pages and the stop ---------------------------------------------------------------------------------------------

def test_opening_a_page_changes_nothing_and_orions_words_are_escaped():
    gate = Gate()
    for url in ("/prime/gate/act_1", "/prime/gate"):
        got = client(gate).get(url)
        assert got.status_code == 200 and "<script>alert" not in got.text and "&lt;script&gt;alert" in got.text
    assert gate.stops == [] and client(gate).get("/api/prime/gate/act_1/stop").status_code == 405
    assert "not known" in client(gate).get("/prime/gate/act_1").text and client(gate).get("/prime/gate/act_2").status_code == 404


@pytest.mark.parametrize("headers,kw", [({}, {"json": {}}), (PAGE, {"data": {"a": "b"}}), (PAGE, {}), ({"X-Requested-With": "other"}, {"json": {}})])
def test_a_stop_not_sent_by_a_hub_page_is_refused(headers, kw):
    gate = Gate()
    assert client(gate).post("/api/prime/gate/act_1/stop", headers=headers, **kw).status_code in (403, 422) and gate.stops == []


def test_the_names_of_the_runs_are_for_the_private_network_only():
    assert client(Gate()).get("/api/prime/gate/names").json()["intention-1"]["url"] == "/prime/gate/act_1"
    assert client(Gate(), "192.168.1.9").get("/api/prime/gate/names").status_code == 403


def test_the_button_stops_it_and_only_from_the_private_network():
    gate = Gate()
    assert client(gate, "192.168.1.9").post("/api/prime/gate/act_1/stop", headers=PAGE, json={}).status_code == 403 and gate.stops == []
    got = client(gate).post("/api/prime/gate/act_1/stop", headers=PAGE, json={})
    assert got.json() == {"gate_id": "act_1", "state": "stopped", "said": "Stopped."} and gate.stops == ["act_1"]
    assert client(gate).post("/api/prime/gate/act_2/stop", headers=PAGE, json={}).status_code == 404
    assert client(gate, "192.168.1.9").get("/prime/gate/act_1").status_code == 403


def test_primes_requests_are_strict_and_a_hub_that_is_starting_says_so():
    body = {"gate_id": "tell_000001", "what": "start", "kind": "tell_juniper", "thought_id": "t", "at": T0.isoformat(), "to_juniper": {"text": "four"}}
    assert client(Gate()).post(PRIME_GATE_PATH, json=body).json()["to_juniper_chars"] == 4
    assert client(Gate()).post(PRIME_GATE_PATH, json={**body, "to_junper": {"text": "x"}}).status_code == 422
    assert client(None).post(PRIME_GATE_PATH, json=body).json()["status"] == "unavailable"
    assert client(Gate()).get(PRIME_GATE_TODAY_PATH).json() == {"day": "2026-12-23", "emails_sent": 2, "emails_unclear": 0, "emails_unclear_recent": 0, "chat_sends_on_the_cap": 1}
    assert client(None).get(PRIME_GATE_TODAY_PATH).status_code == 503


def test_a_run_now_has_its_own_read_and_its_page_shows_the_question_escaped():
    gate = Gate()

    async def view():
        return PrimeGateCuriosityV1(enabled=True, per_day=2, started_today=1, hold="Orion is tired")

    plain = gate.record

    async def record(gate_id):
        return {**await plain(gate_id), "kind": "curiosity_now", "question": EVIL, "asked": {
            "focus_id": "11111111-0000-4000-8000-000000000000", "disposition": "explored", "disposition_raw": None}}

    gate.run_now, gate.record = SimpleNamespace(view=view), record
    got = client(gate).get(PRIME_GATE_CURIOSITY_PATH).json()
    assert (got["per_day"], got["started_today"], got["hold"]) == (2, 1, "Orion is tired") and client(None).get(PRIME_GATE_CURIOSITY_PATH).status_code == 503
    page = client(gate).get("/prime/gate/act_1").text
    assert "The question, in Orion's words" in page.replace("&#x27;", "'") and "explored" in page and "11111111-0000" in page and "<script>alert" not in page


# --- the desk ---------------------------------------------------------------------------------------------------------------

def notice(**kw):
    return PrimeGateNoticeV1(thought_id="t", to_juniper=PrimeGateWordsV1(text="four"), **kw)


def desk(gate, *, run=None, submit_status=202, row=ROW, provider=True):
    conn = Conn(row)
    d = IntentionDesk(pool_provider=lambda: Pool(conn), durable=Durable(run, submit_status), outreach_provider=lambda: None, clock=lambda: NOW,
                      **({"gate_provider": lambda: gate} if provider else {}))
    d.conn = conn
    return d


@pytest.mark.parametrize("run,submit_status,row,status", [
    (None, 202, ROW, "submitted"), ({"status": "running"}, 202, ROW, "exists"), (None, 503, ROW, "unavailable"), (None, 400, ROW, "refused"),
    (None, 202, {**ROW, "session_id": "orion_intention"}, "refused")])
def test_every_answer_reaches_the_gate_once_and_is_not_changed_by_it(run, submit_status, row, status):
    gate = Gate()
    d = desk(gate, run=run, submit_status=submit_status, row=row)
    res = asyncio.run(d.order(order(gate=notice())))
    bare = asyncio.run(desk(None, run=run, submit_status=submit_status, row=row).order(order()))
    assert res.status == status and [c[:2] for c in gate.calls] == [(status, None)]
    assert res.model_copy(update={"gate": None}) == bare and res.gate.to_juniper_chars == 4


@pytest.mark.parametrize("told", [True, False])
def test_an_order_that_came_too_late_writes_no_row(told):
    """Prime may have let the act go since. A row for it would tell her of a start, and later of an end, of something that is over."""
    gate = Gate()
    d = desk(gate)
    res = asyncio.run(d.order(order(start_by=NOW - timedelta(seconds=1), **({"gate": notice()} if told else {}))))
    assert res.status == "unavailable" and "send it again" in res.detail and gate.calls == [] and d.durable.submitted == []
    assert (res.gate.stored is False) if told else (res.gate is None)       # not stored: Prime keeps the words for the next order


def test_a_prime_from_before_the_gate_gets_an_answer_it_can_read():
    gate = Gate()
    app = FastAPI()
    app.include_router(build_intention_router(lambda: desk(gate)))
    old = TestClient(app).post("/api/intention/run", json=order().model_dump(mode="json", exclude_none=True))
    assert old.json()["status"] == "submitted" and "gate" not in old.json() and len(gate.calls) == 1    # and it is recorded all the same


def test_an_act_juniper_stopped_is_never_ordered():
    gate = Gate(stop=True)
    d = desk(gate)
    res = asyncio.run(d.order(order(gate=notice())))
    assert res.status == "refused" and res.detail == "Juniper stopped it" and d.durable.submitted == []


@pytest.mark.parametrize("gate", [Gate(), None])
def test_a_take_on_that_waits_its_turn_starts_nothing(gate):
    d = desk(gate)
    res = asyncio.run(d.order(order(gate=notice(waits_for="another one runs"))))
    assert res.status == "unavailable" and res.detail == f"{WAITING_PREFIX}another one runs" and d.durable.submitted == []
    assert gate is None or gate.calls == [("unavailable", "another one runs", None)]


@pytest.mark.parametrize("source,detail,held", [("project_step", "hecate session s is waking", True), ("project_step", "ConnectError", False),
                                                ("own_choice", "hecate is hot", False), (None, "no pool", False)])
def test_only_a_hecate_hold_reads_as_waiting(source, detail, held):
    res = IntentionOrderResultV1(concern_id="1" * 16, status="unavailable", detail=detail, source=source)
    assert (IntentionDesk._held(None, res) == detail) == held


def test_a_delivery_tells_the_gate():
    gate = Gate()
    d = desk(gate, run=None)
    assert asyncio.run(d.deliver(deliver_req())).status == "failed" and gate.calls == [("delivered", "failed", deliver_req().run_id)]


def test_every_state_has_words_and_the_table_takes_every_state():
    from pathlib import Path
    from typing import get_args

    from orion.schemas.prime_gate import GateState, GateStep
    from scripts.prime_gate_email import PREFIX
    from scripts.prime_gate_routes import EMAIL_WORDS, STATE_WORDS

    sql = (Path(__file__).resolve().parents[3] / "services/orion-sql-db/manual_migration_prime_gate_v1.sql").read_text()
    allowed = sql.split("state text NOT NULL CHECK (state IN (", 1)[1].split("))", 1)[0]
    mails = sql.split("status text NOT NULL CHECK (status IN (", 1)[1].split("))", 1)[0]
    wider = (Path(__file__).resolve().parents[3] / "services/orion-sql-db/manual_migration_prime_gate_v3_found_and_gpu.sql").read_text()
    steps = {s.strip().strip("'") for s in wider.split("CHECK (step IN (", 1)[1].split("))", 1)[0].split(",")}
    assert steps == set(get_args(GateStep)) == set(PREFIX)
    assert set(EMAIL_WORDS) == {s.strip().strip("'") for s in mails.split(",")}
    assert set(get_args(GateState)) == set(STATE_WORDS) == {s.strip().strip("'") for s in allowed.split(",")}
