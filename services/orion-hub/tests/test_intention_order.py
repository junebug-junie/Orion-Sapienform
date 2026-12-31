"""Intentions Prime takes on: Hub's order and delivery desk (scripts/intention_order.py; choice-as-EFE Step -1).

Order: the promise adapter reads the source rows, Hub submits ONE intention.carry run whose prompt cites the concern
and whose admission deadline is the promise's horizon. Delivery: one live send into the originating thread through
the normal outreach gates; when it is held, the reply is still written into that thread's history (S-1.6).
Fake pool, durable-runs and outreach; no network."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.intention_order import (
    DELIVERED_SQL, LETTER_INPUT_INSERT_SQL, LETTER_INPUT_STORED_SQL, RUN_TOOLS_SQL, IntentionDesk, build_carry_request,
)
from scripts.orion_day_order import DurableUnavailable
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.intention import IntentionDeliverV1, IntentionOrderV1, intention_correlation_id, intention_run_id

CID = "d8db9d7b1bba4cf7"
CORR = "a129b72f-e698-425a-a435-3388cd7cd759"
SESSION = "9c91d646-cbd0-4977-8cdd-d2c82045c7f9"
QUOTE = "While you're off in Hyrule I'll take a lazy browse through the last 24 hours"
PROMISED = datetime(2026, 11, 12, 7, 8, 40)          # naive, as Postgres stores it
NOW = datetime(2026, 11, 13, 8, 0, tzinfo=timezone.utc)
ROW = {"promised_at": PROMISED, "promises_made": [{"offer": False, "quote": QUOTE}], "session_id": SESSION,
       "prompt": "have a look at the PRs", "response": f"Accepted, lightly. {QUOTE}."}


class Record:
    """Like asyncpg's: reads by name, iterates its VALUES, and is not a ``Mapping``."""

    def __init__(self, data):
        self._data = dict(data)

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data.values())

    def keys(self):
        return self._data.keys()

    def get(self, key, default=None):
        return self._data.get(key, default)


class Conn:
    def __init__(self, row, delivered=False):
        self.row, self.delivered, self.calls = row, delivered, []

    async def fetchrow(self, sql, *args):
        self.calls.append(("fetchrow", args))
        return self.row

    async def fetchval(self, sql, *args):
        self.calls.append(("fetchval", sql, args))
        return 1 if self.delivered else None

    async def fetch(self, sql, *args):
        self.calls.append(("fetch", sql, args))
        return [Record(r) for r in getattr(self, "ledger_rows", None) or []]

    def transaction(self):
        conn = self

        class _Tx:
            async def __aenter__(self):
                return conn

            async def __aexit__(self, *a):
                return False

        return _Tx()

    async def execute(self, sql, *args):
        self.calls.append(("execute", sql, args))


class Pool:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                return pool.conn

            async def __aexit__(self, *a):
                return False
        return _Ctx()


class Durable:
    def __init__(self, run=None, submit_status=202, down=False):
        self.run, self.submit_status, self.down, self.submitted = run, submit_status, down, []

    async def get_run(self, run_id):
        if self.down:
            raise DurableUnavailable("ConnectError")
        return self.run

    async def submit(self, body):
        self.submitted.append(body)
        return self.submit_status, ""


class Outreach:
    def __init__(self, *, admit=True, sent=True, reason="sent"):
        self.admit, self.sent, self.reason = admit, sent, reason
        self.offers, self.recorded, self.done = [], [], []

    async def economy_admit(self, *, door, key, **kw):
        return self.admit, {}

    async def economy_done(self, *, door, key, sent):
        self.done.append((door, key, sent))

    async def offer_message(self, **kw):
        self.offers.append(kw)
        return {"outreach": self.sent, "reason": self.reason}

    async def record_in_thread(self, **kw):
        self.recorded.append(kw)
        return True


def desk(*, row=ROW, run=None, submit_status=202, outreach=None, delivered=False, durable=None,
         durable_runs_url="", now_reader=None):
    conn = Conn(row, delivered)
    d = IntentionDesk(pool_provider=lambda: Pool(conn), durable=durable or Durable(run, submit_status),
                      outreach_provider=lambda: outreach, clock=lambda: NOW,
                      durable_runs_url=durable_runs_url, now_reader=now_reader)
    d.conn = conn
    return d


def order(**kw):
    base = {"concern_id": CID, "event_ref": f"turn:{CORR}", "run_id": intention_run_id(CID),
            "correlation_id": intention_correlation_id(CID), "prime_act_id": "act_take_on", "why": "I said I would"}
    return IntentionOrderV1(**{**base, **kw})


def deliver_req():
    return IntentionDeliverV1(concern_id=CID, run_id=intention_run_id(CID), correlation_id=intention_correlation_id(CID),
                              route="chat_thread", route_target=SESSION)


COMPLETED = {"status": "completed", "harness_steps": {"carry": {"text": "I browsed the PRs; two stand out."}}}


# --- order -----------------------------------------------------------------------------------------------------

def test_an_order_submits_one_carry_run_citing_the_concern_with_the_horizon_as_deadline():
    d = desk()
    res = asyncio.run(d.order(order()))
    assert res.status == "submitted" and res.run_id == f"intention-{CID}"
    assert res.route == "chat_thread" and res.route_target == SESSION and res.source == "turn_promise"
    assert res.horizon_at == datetime(2026, 11, 15, 7, 8, 40, tzinfo=timezone.utc)
    [body] = d.durable.submitted
    req = DurableRunRequestV1.model_validate(body)
    assert req.workflow == "intention.carry" and req.run_id == f"intention-{CID}"
    assert req.brief.prompt.startswith(f"prime_concern:{CID}\n\n") and f'"{QUOTE}"' in req.brief.prompt
    assert req.admission.deadline_at == res.horizon_at and req.admission.preferred_lane == "agent"
    assert req.brief.prime_act_id == "act_take_on" and d.conn.calls[0] == ("fetchrow", (CORR,))


def test_an_order_for_an_existing_run_answers_exists_and_submits_nothing():
    d = desk(run={"status": "waiting_resource"})
    res = asyncio.run(d.order(order()))
    assert res.status == "exists" and d.durable.submitted == [] and res.route_target == SESSION


def test_orders_are_refused_with_a_reason_or_unavailable_when_transient():
    unsaid = asyncio.run(desk().order(order(event_ref="orion_day_letter:2026-11-12#thread1")))   # no concern_text
    assert unsaid.status == "refused" and "did not say what the concern is" in unsaid.detail
    res = asyncio.run(desk(row={**ROW, "session_id": "orion_intention"}).order(order()))
    assert res.status == "refused" and "loop guard" in res.detail
    late = IntentionDesk(pool_provider=lambda: Pool(Conn(ROW)), durable=Durable(), outreach_provider=lambda: None,
                         clock=lambda: datetime(2026, 11, 15, 6, 0, tzinfo=timezone.utc))
    assert "no room" in asyncio.run(late.order(order())).detail
    assert asyncio.run(desk(submit_status=400).order(order())).status == "refused"
    assert asyncio.run(desk(submit_status=503).order(order())).status == "unavailable"
    assert asyncio.run(desk(submit_status=422).order(order())).status == "unavailable"   # older durable-runs
    assert asyncio.run(desk(durable=Durable(down=True)).order(order())).status == "unavailable"
    no_pool = IntentionDesk(pool_provider=lambda: None, durable=Durable(), outreach_provider=lambda: None)
    assert asyncio.run(no_pool.order(order())).status == "unavailable"


# --- delivery --------------------------------------------------------------------------------------------------

def test_a_sent_reply_goes_into_the_originating_thread_through_the_normal_gates_once():
    out = Outreach()
    res = asyncio.run(desk(run=COMPLETED, outreach=out).deliver(deliver_req()))
    assert res.status == "published" and not res.stored and res.pinged and res.reply_chars > 0
    [offer] = out.offers
    assert offer["session_id"] == SESSION and offer["text"] == "I browsed the PRs; two stand out."
    assert offer["skip_rate_gates"] is True and offer.get("skip_schedule_gates", False) is False   # quiet hours hold
    assert offer["correlation_id"] == intention_correlation_id(CID) and offer["finding_key"] == f"intention:{CID}"
    assert out.recorded == [] and out.done == [("intention", CID, True)]   # the send wrote the history itself


def test_a_reply_held_by_quiet_hours_still_lands_in_the_thread_history():
    # S-1.6: a blocked ping does not lose the reply.
    out = Outreach(sent=False, reason="quiet_hours")
    res = asyncio.run(desk(run=COMPLETED, outreach=out).deliver(deliver_req()))
    assert res.status == "published" and not res.stored and not res.pinged and res.ping_reason == "quiet_hours"
    [rec] = out.recorded
    assert rec["session_id"] == SESSION and rec["text"] == "I browsed the PRs; two stand out."
    assert rec["correlation_id"] == intention_correlation_id(CID)


def test_an_economy_hold_skips_the_ping_but_still_writes_the_thread():
    out = Outreach(admit=False)
    res = asyncio.run(desk(run=COMPLETED, outreach=out).deliver(deliver_req()))
    assert res.status == "published" and not res.pinged and res.ping_reason == "economy_held" and out.offers == []
    assert len(out.recorded) == 1


def test_delivery_is_idempotent_and_waits_for_the_run():
    out = Outreach()
    d = desk(run=COMPLETED, outreach=out, delivered=True)
    res = asyncio.run(d.deliver(deliver_req()))
    assert res.status == "already_delivered" and res.stored and out.offers == [] and out.recorded == []
    assert d.conn.calls[-1] == ("fetchval", DELIVERED_SQL, (intention_correlation_id(CID), SESSION))
    assert asyncio.run(desk(run={"status": "running"}, outreach=out).deliver(deliver_req())).status == "not_ready"
    assert asyncio.run(desk(run={"status": "failed", "error": "x"}, outreach=out).deliver(deliver_req())).status == "failed"
    empty = {"status": "completed", "harness_steps": {"carry": {"text": " "}}}
    assert asyncio.run(desk(run=empty, outreach=out).deliver(deliver_req())).status == "failed"
    assert asyncio.run(desk(run=COMPLETED, outreach=None).deliver(deliver_req())).status == "unavailable"


def test_build_carry_request_is_a_valid_durable_request():
    from orion.prime.intention_sources import turn_promise

    src = turn_promise.adapt(f"turn:{CORR}", ROW, why="w")
    req = build_carry_request(order(), src)
    assert req.admission.deadline_at == src.horizon_at == datetime(2026, 11, 15, 7, 8, 40, tzinfo=timezone.utc)
    assert DurableRunRequestV1.model_validate(req.model_dump(mode="json")).brief.route_target == SESSION
    assert src.horizon_at - NOW > timedelta(hours=40)
    # #3354: the carry turn's budget is the order's (3600 s by default), not a generic turn limit.
    assert req.brief.timeout_sec == 3600.0
    assert req.admission.priority == "background"
    assert build_carry_request(order().model_copy(update={"timeout_sec": 2400.0}), src).brief.timeout_sec == 2400.0


def test_a_content_guard_refusal_is_never_written_into_the_thread():
    # Review M4: a PASS or an ungrounded-signal claim is not bypassed through the history write.
    for reason in ("orion_passed", "named_ungrounded_signal", "empty_generation"):
        out = Outreach(sent=False, reason=reason)
        res = asyncio.run(desk(run=COMPLETED, outreach=out).deliver(deliver_req()))
        assert res.status == "failed" and not res.stored and out.recorded == [] and reason in res.detail


def test_a_repeat_call_after_publishing_never_sends_or_writes_again():
    out = Outreach(sent=False, reason="quiet_hours")
    d = desk(run=COMPLETED, outreach=out)
    first = asyncio.run(d.deliver(deliver_req()))
    second = asyncio.run(d.deliver(deliver_req()))
    assert first.status == second.status == "published" and len(out.recorded) == 1 and len(out.offers) == 1
    d.conn.delivered = True                      # sql-writer wrote the row: now it is proof
    assert asyncio.run(d.deliver(deliver_req())).status == "already_delivered"


def test_a_re_sent_order_near_the_horizon_follows_the_existing_run():
    # Review m3: Hub took the first order, Prime never heard; the re-send must not be refused at the horizon.
    late = IntentionDesk(pool_provider=lambda: Pool(Conn(ROW)), durable=Durable(run={"status": "running"}),
                         outreach_provider=lambda: None, clock=lambda: datetime(2026, 11, 15, 6, 0, tzinfo=timezone.utc))
    assert asyncio.run(late.order(order())).status == "exists"


def test_the_submitted_brief_carries_the_promise_time_for_the_bid_3640():
    """#3640: the carry run's want opens at the promise's time (harness_turn_trace.created_at), so the brief Hub
    submits carries it; the body economy ranks the take-on by the promise's age."""
    d = desk()
    asyncio.run(d.order(order()))
    [body] = d.durable.submitted
    assert body["brief"]["promised_at"].startswith("2026-11-12T07:08:40")
    req = DurableRunRequestV1.model_validate(body)
    assert req.brief.promised_at == PROMISED.replace(tzinfo=timezone.utc)


def test_build_carry_request_copies_the_project_workdir_and_omits_it_when_unset():
    """A project step's folder rides the brief. A promise carry leaves the key off the wire."""
    from pydantic import ValidationError

    from orion.prime.intention_sources import turn_promise
    from orion.schemas.intention import IntentionSourceV1

    src = turn_promise.adapt(f"turn:{CORR}", ROW, why="w")
    plain = build_carry_request(order(), src)
    assert plain.brief.workdir is None
    assert "workdir" not in plain.model_dump(mode="json")["brief"]

    folder = "/mnt/orion-fcc/projects/proj_abc"
    project = IntentionSourceV1(
        source="project_step", horizon_at=src.horizon_at, prompt="take the next step",
        route="notes_only", workdir=folder,
    )
    carried = build_carry_request(order(), project)
    assert carried.brief.workdir == folder
    assert carried.model_dump(mode="json")["brief"]["workdir"] == folder
    try:
        IntentionSourceV1(
            source="project_step", horizon_at=src.horizon_at, prompt="take the next step",
            route="notes_only", workdir="x" * 501,
        )
    except ValidationError:
        pass
    else:
        raise AssertionError("workdir longer than 500 must be refused")
    dumped = plain.model_dump(mode="json")["brief"]
    assert "head_before" not in dumped and "head_before_ok" not in dumped
    marked = build_carry_request(order(), project, head_before="abc1234", head_before_ok=False)
    marked_brief = marked.model_dump(mode="json")["brief"]
    assert marked_brief["head_before"] == "abc1234" and marked_brief["head_before_ok"] is False
    lived = build_carry_request(order(), project, lived={"lived": ["I committed the map"]})
    assert "Already lived (projects now):" in lived.brief.prompt
    assert "I committed the map" in lived.brief.prompt
    assert lived.brief.lived_source == "now_cites"
    assert lived.model_dump(mode="json")["brief"]["lived_source"] == "now_cites"
    empty = build_carry_request(order(), project, lived={"lived": []})
    assert "Already lived (projects now): none." in empty.brief.prompt
    assert empty.brief.lived_source is None
    assert "lived_source" not in empty.model_dump(mode="json")["brief"]
    ledger = build_carry_request(order(), project, lived={
        "lived": [], "cites": [],
        "ledger": {"lines": ["Ridge — map the ridge; produced 1"], "unread": False},
    })
    assert ledger.brief.lived_source == "ledger"
    cited = build_carry_request(order(), project, lived={
        "cites": ["project_step:step_old"], "lived": ["Ridge: commit abc"],
    })
    assert cited.brief.lived_source == "now_cites"


PID = "proj_aaaaaaaaaaaa"
FOLDER = f"/mnt/orion-fcc/projects/{PID}"


def _project_store():
    from orion.dig.project import MemoryStore, ProjectRow

    store = MemoryStore()
    store.insert(ProjectRow(
        project_id=PID, title="Ridge", why="map the ridge well", status="active",
        workdir=FOLDER, opened_at="2026-12-01T00:00:00+00:00"))
    return store


def _notes_req():
    return IntentionDeliverV1(
        concern_id=CID, run_id=intention_run_id(CID), correlation_id=CORR, route="notes_only")


def _carry(**kw):
    facts = {
        "source": "project_step", "route": "notes_only", "workdir": FOLDER,
        "quote_ref": f"orion_project:{PID}", "head_before": "aaa1111", "head_before_ok": True,
        "concern_id": CID,
    }
    facts.update(kw)
    return {"status": "completed", "carry": facts}


def test_notes_only_project_step_closes_from_heads_and_does_not_ping():
    store = _project_store()
    calls = []
    out = Outreach()
    d = desk(run=_carry(), outreach=out)
    d._project_store = store
    d._head_reader = lambda path: calls.append(path) or "bbb2222"
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "already_delivered" and res.stored and res.pinged is False and res.step_produced is True
    assert "no chat ping" in (res.detail or "")
    assert store.steps[0].artifact == "bbb2222" and store.steps[0].produced == 1
    assert store.steps[0].correlation_id == CORR
    assert store.steps[0].workdir == FOLDER
    assert calls == [FOLDER] and out.offers == [] and out.recorded == []
    res2 = asyncio.run(d.deliver(_notes_req()))
    assert res2.stored and res2.step_produced is True and len(store.steps) == 1 and calls == [FOLDER]


def test_notes_only_with_no_captured_head_uses_the_last_artifact():
    store = _project_store()
    from orion.dig.project import close_project_step

    close_project_step(store, PID, "older", "aaa1111", "ccc3333")
    out = Outreach()
    d = desk(run=_carry(head_before=None), outreach=out)
    d._project_store = store
    d._head_reader = lambda path: "ccc3333"
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.stored and res.step_produced is False and res.pinged is False
    assert store.steps[-1].note == "no lasting trace"
    assert out.offers == []


def test_notes_only_without_a_project_step_source_is_still_refused():
    out = Outreach()
    d = desk(run={"status": "completed", "carry": {"source": "turn_promise"}}, outreach=out)
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "refused" and "project_step" in (res.detail or "")
    assert out.offers == []


WIN = "6f1f7a52-0c1e-5b7e-9a53-0c8a6f0f3a11"
WIN_ROW = {"win_id": WIN, "source": "node:office_env", "won_at": NOW - timedelta(hours=1),
           "what_happened": "humidity missed its forecast", "evidence_ref": None, "salience": 0.97}


class LetterConn(Conn):
    """orion_letter_input as a dict: one row per correlation id."""

    def __init__(self, row=None, fail=None):
        super().__init__(row)
        self.inputs, self.fail, self.turn = {}, fail, {"turns": 1, "last_steps": 46, "tools": 13}

    async def execute(self, sql, *args):
        assert sql == LETTER_INPUT_INSERT_SQL
        if self.fail is not None:
            raise self.fail
        self.inputs.setdefault(args[0], args)

    async def fetchval(self, sql, *args):
        raise AssertionError(sql)

    async def fetchrow(self, sql, *args):
        if sql == LETTER_INPUT_STORED_SQL:
            return {"tool_calls": self.inputs[args[0]][4]} if args[0] in self.inputs else None
        if sql != RUN_TOOLS_SQL:
            return await super().fetchrow(sql, *args)
        assert args == (TURN_ID, intention_run_id(CID))
        if isinstance(self.turn, Exception):
            raise self.turn
        return self.turn


def _letter_desk(run, **kw):
    out = Outreach()
    d = desk(run=run, outreach=out)
    d.conn = LetterConn(**kw)
    d._pool_provider = lambda: Pool(d.conn)
    return d, out


def _letter_req():
    return IntentionDeliverV1(concern_id=CID, run_id=intention_run_id(CID),
                              correlation_id=intention_correlation_id(CID), route="next_letter")


TURN_ID = "74f952f0-16b7-5481-a385-5488f98fcfe5"
CARRIED_WIN = {**COMPLETED, "harness_steps": {"carry": {**COMPLETED["harness_steps"]["carry"], "turn_correlation_id": TURN_ID,
                                                        "debug": {"harness_step_count": 46}}},
               "carry": {"source": "attention_win", "route": "next_letter", "quote_ref": f"attention_win:{WIN}"}}


def test_an_attention_win_order_submits_one_run_for_the_next_letter():
    d, _ = _letter_desk(None, row=WIN_ROW)
    res = asyncio.run(d.order(order(event_ref=f"attention_win:{WIN}")))
    assert res.status == "submitted" and res.source == "attention_win" and res.route == "next_letter"
    assert res.route_target is None and res.horizon_at == NOW + timedelta(hours=24)
    req = DurableRunRequestV1.model_validate(d.durable.submitted[0])
    assert req.brief.source == "attention_win" and "humidity missed its forecast" in req.brief.prompt


@pytest.mark.parametrize("won_ago", [21, 23, 40])   # both sides of win + 22 h, and long after the win
def test_a_late_win_order_runs_and_a_resend_keeps_its_first_deadline(won_ago):
    row = {**WIN_ROW, "won_at": NOW - timedelta(hours=won_ago)}
    d, _ = _letter_desk(None, row=row)
    first = asyncio.run(d.order(order(event_ref=f"attention_win:{WIN}")))
    assert first.status == "submitted" and first.horizon_at == NOW + timedelta(hours=24)
    again, _ = _letter_desk({"status": "running", "created_at": NOW.isoformat()}, row=row)
    again._clock = lambda: NOW + timedelta(hours=3)
    res = asyncio.run(again.order(order(event_ref=f"attention_win:{WIN}")))
    assert res.status == "exists" and res.horizon_at == first.horizon_at and again.durable.submitted == []


def test_a_win_with_no_offered_row_is_refused_and_nothing_runs():
    d, _ = _letter_desk(None, row=None)
    res = asyncio.run(d.order(order(event_ref=f"attention_win:{WIN}")))
    assert res.status == "refused" and "no offered win" in res.detail and d.durable.submitted == []


def test_next_letter_stores_the_reply_once_and_answers_with_the_row_as_proof():
    d, out = _letter_desk(CARRIED_WIN)
    for _ in range(2):
        res = asyncio.run(d.deliver(_letter_req()))
        assert res.status == "already_delivered" and res.stored and res.pinged is False and res.reply_chars > 0
    corr = intention_correlation_id(CID)
    assert d.conn.inputs == {corr: (corr, "attention_win", f"intention:{CID}", f"attention_win:{WIN}", 13, "I browsed the PRs; two stand out.", NOW)}
    assert out.offers == [] and out.recorded == []
    assert "begins:) I browsed the PRs" in res.found


def test_a_prime_that_did_not_say_it_reads_a_finding_gets_the_answer_without_it():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from orion.schemas.intention import INTENTION_DELIVER_PATH
    from scripts import intention_order as io

    class Desk:
        async def deliver(self, req):
            return io.IntentionDeliverResultV1(concern_id=req.concern_id, status="already_delivered", stored=True, found="a worn bearing")

    app = FastAPI()
    app.include_router(io.build_intention_router(lambda: Desk()))
    body = _letter_req().model_dump(mode="json")
    old = TestClient(app).post(INTENTION_DELIVER_PATH, json=body).json()
    new = TestClient(app).post(f"{INTENTION_DELIVER_PATH}?reads=found", json=body).json()
    assert "found" not in old and old["stored"] is True and new["found"] == "a worn bearing"


def test_the_delivery_brings_back_what_the_run_found_and_an_older_prime_never_sees_an_empty_key():
    step = {**CARRIED_WIN["harness_steps"]["carry"], "text": "I browsed the PRs.\nFOUND: two stand out."}
    d, _ = _letter_desk({**CARRIED_WIN, "harness_steps": {"carry": step}})
    assert asyncio.run(d.deliver(_letter_req())).found == "two stand out."
    d._found = lambda run_id: asyncio.sleep(0)
    assert "found" not in asyncio.run(d.deliver(_letter_req())).model_dump(mode="json")


ELSEWHERE_ROW = {**ROW, "session_id": None, "prompt": None, "response": None, "turn_id": CORR, "workflow": None,
                 "final_text": "I will measure the fan. It is loud today.", "ingress_session_id": "consult-1",
                 "promises_made": [{"offer": False, "quote": "I will measure the fan"}]}


@pytest.mark.parametrize("ref,text,row,source,said", [
    ("orion_day_letter:2026-11-12#thread1", "a thread from my letter: the fan", None, "own_choice", "a thread from my letter: the fan"),
    ("dream_day:2026-11-12#new0", "a dream of the fan", None, "own_choice", "a dream of the fan"),
    (f"prime_concern:{CID}", "the fan sounds different", None, "own_choice", "the fan sounds different"),
    (f"turn:{CORR}", None, ELSEWHERE_ROW, "turn_promise", '"I will measure the fan"'),
])
def test_a_take_on_with_no_chat_thread_runs_from_the_order_to_a_stored_letter_input(ref, text, row, source, said, caplog):
    """The run Hub submits, and the row its reply becomes: what the next daily letter reads."""
    caplog.set_level("INFO")
    d, out = _letter_desk(None, row=row)
    res = asyncio.run(d.order(order(event_ref=ref, concern_text=text)))
    assert res.status == "submitted" and res.source == source and res.route == "next_letter" and res.route_target is None
    # The general one reads nothing: no letter, no dream, no table.
    assert [c for c in d.conn.calls if c[0] == "fetchrow"] == ([] if source == "own_choice" else [("fetchrow", (CORR,))])
    assert len([r for r in caplog.records if r.message.startswith("intention_submitted")]) == 1
    brief = DurableRunRequestV1.model_validate(d.durable.submitted[0]).brief
    assert brief.source == source and brief.prompt.startswith(f"prime_concern:{CID}\n\n") and said in brief.prompt
    done = {**CARRIED_WIN, "carry": {"source": brief.source, "route": brief.route, "quote_ref": brief.quote_ref}}
    d2, out2 = _letter_desk(done)
    told = asyncio.run(d2.deliver(_letter_req()))
    assert told.status == "already_delivered" and told.stored and out2.offers == [] and out2.recorded == []
    [stored] = d2.conn.inputs.values()
    assert stored[1] == source and stored[2] == f"intention:{CID}" and stored[3] == brief.quote_ref


@pytest.mark.parametrize("for_need", [None, "connection"])
def test_the_turn_of_a_want_a_silence_brought_is_told_it_is_no_order_to_write(for_need):
    d, _ = _letter_desk(None, row=None)
    ref = "want:want_0123456789ab:wantoffer_000000000001"
    assert asyncio.run(d.order(order(event_ref=ref, concern_text="a town", for_need=for_need))).status == "submitted"
    prompt = DurableRunRequestV1.model_validate(d.durable.submitted[0]).brief.prompt
    assert ("no order to write to anyone" in prompt) is (for_need is not None)


def test_a_general_order_with_no_pool_still_runs_and_a_resend_starts_nothing():
    no_pool = IntentionDesk(pool_provider=lambda: None, durable=Durable(), outreach_provider=lambda: None, clock=lambda: NOW)
    asked = order(event_ref="dream_day:2026-11-12#new0", concern_text="the fan")
    assert asyncio.run(no_pool.order(asked)).status == "submitted"
    d, _ = _letter_desk({"status": "running", "created_at": (NOW - timedelta(hours=3)).isoformat()})
    res = asyncio.run(d.order(asked))
    assert res.status == "exists" and res.horizon_at == NOW + timedelta(hours=21) and d.durable.submitted == []


FIRST = NOW - timedelta(hours=3)


@pytest.mark.parametrize("ref,text,row,refusal,carry,horizon", [
    ("orion_day_letter:2026-11-12#thread1", None, None, "did not say what the concern is",
     {"source": "own_choice", "route": "next_letter"}, FIRST + timedelta(hours=24)),
    (f"attention_win:{WIN}", None, None, "no offered win",
     {"source": "attention_win", "route": "next_letter", "horizon_at": (FIRST + timedelta(hours=20)).isoformat()}, FIRST + timedelta(hours=20)),
    (f"turn:{CORR}", None, None, "", {"source": "turn_promise", "route": "chat_thread", "route_target": SESSION,
                                      "horizon_at": "2026-11-15T07:08:40Z"}, datetime(2026, 11, 15, 7, 8, 40, tzinfo=timezone.utc)),
    (f"turn:{CORR}", None, {**ROW, "session_id": "orion_intention"}, "loop guard", {"source": "turn_promise", "route": "next_letter"}, None),
    ("project:proj_aaaaaaaaaaaa", None, None, "", {"source": "project_step", "route": "notes_only"}, FIRST + timedelta(days=7)),
])
def test_an_order_for_a_run_that_exists_follows_it_even_when_the_adapter_would_refuse(ref, text, row, refusal, carry, horizon):
    """The first answer was lost. A refusal now would throw away a reply that may be finished."""
    asked = order(event_ref=ref, concern_text=text)
    none, _ = _letter_desk(None, row=row)
    refused = asyncio.run(none.order(asked))
    assert refused.status == "refused" and refusal in refused.detail and none.durable.submitted == []   # no run: still refused
    d, _ = _letter_desk({"status": "completed", "created_at": FIRST.isoformat(), "carry": carry}, row=row)
    res = asyncio.run(d.order(asked))
    assert (res.status, res.run_id, res.source, res.route) == ("exists", intention_run_id(CID), carry["source"], carry["route"])
    assert res.route_target == carry.get("route_target") and res.horizon_at == horizon and d.durable.submitted == []


def test_a_run_that_cannot_say_where_its_reply_goes_is_asked_again_and_never_refused():
    d, _ = _letter_desk({"status": "completed", "carry": {"source": "turn_promise", "route": "chat_thread"}}, row=None)
    res = asyncio.run(d.order(order()))      # an orion-durable-runs from before route_target was in the view
    assert res.status == "unavailable" and "does not say where its reply goes" in res.detail
    down = desk(row=None, durable=Durable(down=True))
    assert asyncio.run(down.order(order())).status == "unavailable"      # whether a run exists is not known: no refusal yet


def test_the_exists_answer_says_the_route_the_run_was_ordered_with():
    """The adapter can read the source differently later. The run keeps the way it was sent."""
    d = desk(run={"status": "completed", "created_at": FIRST.isoformat(), "carry": {"source": "turn_promise", "route": "next_letter"}})
    res = asyncio.run(d.order(order()))
    assert res.status == "exists" and res.route == "next_letter" and res.route_target is None


@pytest.mark.parametrize("ref,row", [("dream_day:2026-11-12#new0", None), (f"attention_win:{WIN}", WIN_ROW)])
def test_the_run_never_gets_a_later_deadline_than_the_order_allows(ref, row):
    latest = NOW + timedelta(hours=5)
    asked = order(event_ref=ref, concern_text="the fan", horizon_at=latest)
    d, _ = _letter_desk(None, row=row)
    res = asyncio.run(d.order(asked))
    req = DurableRunRequestV1.model_validate(d.durable.submitted[0])
    assert res.status == "submitted" and res.horizon_at == req.brief.horizon_at == req.admission.deadline_at == latest
    late = {"status": "running", "created_at": NOW.isoformat(), "carry": {"source": "x", "route": "next_letter",
                                                                         "horizon_at": (latest + timedelta(hours=9)).isoformat()}}
    again, _ = _letter_desk(late, row=row)
    assert asyncio.run(again.order(asked)).horizon_at == latest
    full, _ = _letter_desk(None, row=row)
    assert "no room" in asyncio.run(full.order(asked.model_copy(update={"horizon_at": NOW + timedelta(hours=1)}))).detail


@pytest.mark.parametrize("waited,status", [(120, "submitted"), (121, "unavailable")])
def test_an_order_that_waited_too_long_in_hub_starts_no_run(waited, status):
    """Prime may have closed the take-on since, and read "no such run" as the end of it."""
    d, _ = _letter_desk(None)
    clock = {"now": NOW}
    d._clock = lambda: clock["now"]
    read = d.durable.get_run

    async def slow(run_id):
        clock["now"] = NOW + timedelta(seconds=waited)
        return await read(run_id)

    d.durable.get_run = slow
    res = asyncio.run(d.order(order(event_ref="dream_day:2026-11-12#new0", concern_text="the fan", start_by=NOW + timedelta(seconds=120))))
    assert res.status == status and len(d.durable.submitted) == (status == "submitted")


def test_a_brief_that_breaks_its_contract_does_not_quote_what_orion_wrote(monkeypatch):
    _patch_desk_global(monkeypatch, "carry_prompt", lambda cid, body, source: body * 20)   # over the brief's 20,000 characters
    d, _ = _letter_desk(None)
    res = asyncio.run(d.order(order(event_ref="dream_day:2026-11-12#new0", concern_text="a private line about the fan")))
    assert res.status == "refused" and "does not fit its contract" in res.detail
    assert "string_too_long" in res.detail and "I am following up" not in res.detail and "input_value" not in res.detail


def test_next_letter_stores_nothing_without_a_finished_reply():
    for run, status in (({"status": "running"}, "not_ready"), ({"status": "failed", "error": "x"}, "failed"), (None, "failed"),
                        ({**CARRIED_WIN, "harness_steps": {"carry": {"text": " "}}}, "failed"),
                        ({**CARRIED_WIN, "harness_steps": {"carry": {"text": "PASS"}}}, "failed"),
                        ({**CARRIED_WIN, "harness_steps": {"carry": {"text": "**PASS.**\n"}}}, "failed"),
                        # A reply nobody can join to its win is an error, not a row with a hole in it.
                        ({**CARRIED_WIN, "carry": {"source": "attention_win", "route": "next_letter"}}, "failed"),
                        ({**CARRIED_WIN, "carry": {}}, "unavailable")):
        d, _ = _letter_desk(run)
        assert asyncio.run(d.deliver(_letter_req())).status == status
        assert d.conn.inputs == {}


def test_next_letter_keeps_a_report_that_has_a_pass_line_in_it():
    """The carry prompt never offers PASS as an answer. A line that says a check passed is part of what Orion found."""
    for text in ("Sensor self-check:\nPASS\n\nThe reading held for two hours.",
                 "## Pass\nI compared both runs.", "I looked at both runs. The second came back clean. PASS",
                 # The prompt asks Orion to say so when they found nothing. That is their reply, with its why.
                 "I found nothing: the reading was back to normal before I looked.\n\nPASS"):
        d, _ = _letter_desk({**CARRIED_WIN, "harness_steps": {"carry": {"text": text}}})
        res = asyncio.run(d.deliver(_letter_req()))
        assert res.status == "already_delivered" and res.stored
        assert [row[5] for row in d.conn.inputs.values()] == [text]


def test_next_letter_says_how_much_the_turn_looked_up_and_a_zero_only_when_every_step_was_stored():
    def counted(turns, last_steps, tools):
        return {"turns": turns, "last_steps": last_steps, "tools": tools}
    for turn, stored, said in ((counted(1, 46, 0), 0, "0"), (counted(1, 45, 0), None, "not known"), (counted(1, 0, 0), None, "not known"),
                               # The second try only wrote up what the first one found.
                               (counted(2, 46, 40), 40, "40"), (counted(2, 46, 0), None, "not known"), (OSError("down"), None, "not known")):
        d, _ = _letter_desk(CARRIED_WIN)
        d.conn.turn = turn
        res = asyncio.run(d.deliver(_letter_req()))
        assert res.status == "already_delivered" and res.detail == f"tool calls in that run: {said}"
        assert [row[4] for row in d.conn.inputs.values()] == [stored]
        d.conn.turn = counted(1, 46, 13)   # a repeat call says what the row says, not a fresh count
        assert asyncio.run(d.deliver(_letter_req())).detail == res.detail


def test_next_letter_waits_for_a_missing_table_and_fails_on_a_refused_value():
    class Missing(Exception):
        sqlstate = "42P01"

    class DataError(Exception):
        sqlstate = "22021"

    for exc, status in ((Missing("no table"), "unavailable"), (DataError("bad"), "failed"), (OSError("down"), "unavailable")):
        d, _ = _letter_desk(CARRIED_WIN, fail=exc)
        res = asyncio.run(d.deliver(_letter_req()))
        assert res.status == status and not res.stored


def test_notes_only_project_choice_reads_the_choice_row():
    d = desk(run={"status": "completed", "carry": {"source": "project_choice"}}, row={"changed": True})
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "already_delivered" and res.stored is True and res.pinged is False
    assert res.detail == "choice recorded; changed=1"


def test_notes_only_project_choice_with_no_row_is_not_a_success():
    d = desk(run={"status": "completed", "carry": {"source": "project_choice"}}, row=None)
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "failed" and res.stored is False
    assert res.detail == "no choice row; changed=0"


def test_notes_only_project_choice_trusts_a_landed_start_over_a_false_flag():
    class _Conn(Conn):
        async def fetchrow(self, sql, *args):
            self.calls.append(("fetchrow", sql, args))
            if "orion_project_choice" in sql:
                return Record({"changed": False})
            return Record({"hit": 1})

    d = desk(run={"status": "completed", "carry": {"source": "project_choice"}}, row=None)
    d.conn = _Conn(None)
    d._pool_provider = lambda: Pool(d.conn)
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "already_delivered" and res.stored is True
    assert res.detail == "choice recorded; changed=1"


def test_notes_only_project_choice_counts_a_start_when_the_row_is_missing():
    class _Conn(Conn):
        async def fetchrow(self, sql, *args):
            self.calls.append(("fetchrow", sql, args))
            if "orion_project_choice" in sql:
                return None
            return Record({"hit": 1})

    d = desk(run={"status": "completed", "carry": {"source": "project_choice"}}, row=None)
    d.conn = _Conn(None)
    d._pool_provider = lambda: Pool(d.conn)
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "failed" and res.stored is False
    assert res.detail == "no choice row; changed=1"


def test_order_captures_head_before_the_project_step_is_spawned(monkeypatch, tmp_path):
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    folder = tmp_path / PID
    folder.mkdir()
    opened = datetime(2026, 11, 12, tzinfo=timezone.utc)
    row = {"project_id": PID, "title": "Ridge", "why": "map the ridge", "status": "active",
           "workdir": str(folder), "opened_at": opened, "closed_at": None, "last_step_corr": None}
    d = desk(row=row)
    d._head_reader = lambda path: "abc1234"
    res = asyncio.run(d.order(order(event_ref=f"project:{PID}")))
    assert res.status == "submitted" and res.route == "notes_only" and res.source == "project_step"
    brief = d.durable.submitted[0]["brief"]
    assert brief["head_before"] == "abc1234" and brief["workdir"] == str(folder)
    assert brief["head_before_ok"] is True
    assert brief["route"] == "notes_only"
    assert "Already lived (projects now): could not be read." in brief["prompt"]


def test_a_project_opened_30_days_ago_still_gets_a_step_and_a_resend_keeps_its_deadline(monkeypatch, tmp_path):
    """Issue #5258: the deadline was the project's opened_at + 7 days, so Hub refused every later step."""
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    folder = tmp_path / PID
    folder.mkdir()
    row = {"project_id": PID, "title": "Ridge", "why": "map the ridge", "status": "active", "workdir": str(folder),
           "opened_at": NOW - timedelta(days=30), "closed_at": None, "last_step_corr": None}
    d = desk(row=row)
    d._head_reader = lambda path: "abc1234"
    res = asyncio.run(d.order(order(event_ref=f"project:{PID}")))
    assert res.status == "submitted" and res.horizon_at == NOW + timedelta(days=7)
    assert d.durable.submitted[0]["brief"]["horizon_at"] == d.durable.submitted[0]["admission"]["deadline_at"]
    # Prime lost the answer and sends the order again two days later: the run keeps its first deadline.
    again = desk(row=row, run={"status": "running", "created_at": (NOW - timedelta(days=2)).isoformat()})
    res = asyncio.run(again.order(order(event_ref=f"project:{PID}")))
    assert res.status == "exists" and res.horizon_at == NOW + timedelta(days=5)


def test_order_marks_an_unreadable_before_head(monkeypatch, tmp_path):
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    monkeypatch.setattr("scripts.intention_order.git_head_status", lambda workdir: ("error", None))
    folder = tmp_path / PID
    folder.mkdir()
    opened = datetime(2026, 11, 12, tzinfo=timezone.utc)
    row = {"project_id": PID, "title": "Ridge", "why": "map the ridge", "status": "active",
           "workdir": str(folder), "opened_at": opened, "closed_at": None, "last_step_corr": None}
    d = desk(row=row)
    res = asyncio.run(d.order(order(event_ref=f"project:{PID}")))
    assert res.status == "submitted"
    brief = d.durable.submitted[0]["brief"]
    assert "head_before" not in brief and brief["head_before_ok"] is False


def test_notes_only_unread_before_head_is_not_credited():
    store = _project_store()
    d = desk(run=_carry(head_before=None, head_before_ok=False))
    d._project_store = store
    d._head_reader = lambda path: "fff9999"
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.stored and res.step_produced is False
    assert store.steps[-1].note == "before head unread"


# --- #4707 / #4714: the commit is read, and credited only inside the run's window --------------

_WINDOW_RUN = {
    "created_at": "2026-12-08T16:00:00+00:00",
    "history": [{"event": "run.started", "generated_at": "2026-12-08T16:01:00+00:00"},
                {"event": "run.completed", "generated_at": "2026-12-08T16:30:00+00:00"}],
}


def _patch_desk_global(monkeypatch, name, value):
    """Patch a name in the module IntentionDesk actually runs in. This suite's conftest clears
    sys.modules['scripts.*'] before every test, so a string target like
    "scripts.intention_order.read_commit_info" imports a fresh module the desk never reads."""
    monkeypatch.setitem(IntentionDesk.deliver.__globals__, name, value)


def _carry_windowed() -> dict:
    run = _carry()
    run.update(_WINDOW_RUN)
    return run


def test_notes_only_credits_a_commit_inside_the_run_window_with_its_subject(monkeypatch):
    """#4707 Done-when: a produced=1 row carries the commit subject as its note."""
    store = _project_store()
    d = desk(run=_carry_windowed())
    d._project_store = store
    d._head_reader = lambda path: "bbb2222"
    _patch_desk_global(monkeypatch, "read_commit_info",
        lambda workdir, sha: {"subject": "vision game: three round kinds",
                              "committer_at": datetime(2026, 12, 8, 16, 12, tzinfo=timezone.utc)},
    )
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.stored and res.step_produced is True
    step = store.steps[-1]
    assert step.produced == 1 and step.artifact == "bbb2222"
    # The subject is quoted and labeled as the commit's words, in the row and in Prime's close.
    assert step.note == 'commit: "vision game: three round kinds" (files unread)'  # the commits here are made up
    assert 'commit: "vision game: three round kinds"' in (res.detail or "")


def test_notes_only_does_not_credit_a_commit_made_before_the_run(monkeypatch):
    """#4714 Done-when: a commit made before the run started is not credited to the step."""
    store = _project_store()
    d = desk(run=_carry_windowed())
    d._project_store = store
    d._head_reader = lambda path: "bbb2222"
    _patch_desk_global(monkeypatch, "read_commit_info",
        lambda workdir, sha: {"subject": "another turn's work",
                              "committer_at": datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)},
    )
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.stored and res.step_produced is False
    step = store.steps[-1]
    assert step.produced == 0 and step.artifact is None
    # The note names the refused commit, its clock and the window, so the row can be checked
    # without the run tables (issue #4171) and re-judged later (issue #4800).
    assert step.note == ("outside: bbb2222 clocked 2026-12-08T15:00:00Z; "
                         "window 2026-12-08T16:00:00Z to 2026-12-08T16:30:00Z")
    assert step.note in (res.detail or "")


def test_notes_only_unread_commit_still_closes_with_an_honest_note(monkeypatch):
    """A commit Hub cannot read closes the step, but the note says the credit was unverified."""
    store = _project_store()
    d = desk(run=_carry_windowed())
    d._project_store = store
    d._head_reader = lambda path: "bbb2222"
    _patch_desk_global(monkeypatch, "read_commit_info", lambda workdir, sha: None)
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.stored and res.step_produced is True
    step = store.steps[-1]
    assert step.produced == 1 and step.artifact == "bbb2222"
    # The note says the credit rests on the head change alone — no commit clock was read.
    assert "credited on head change alone" in (step.note or "")


def test_run_window_reads_the_run_record():
    d = desk(run=_carry())
    start, end = d._run_window(_WINDOW_RUN)
    assert start == datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    assert end == datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc)
    # Live stamps are timestamptz (durable_admission_runs.created_at, durable_resource_events.
    # generated_at) and arrive as ISO with an offset; a non-UTC offset is converted, not dropped.
    mt = d._run_window({"created_at": "2026-12-08T09:00:00-07:00",
                        "history": [{"generated_at": "2026-12-08T09:30:00-07:00"}]})
    assert mt == (datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc),
                  datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc))
    # A naive stamp is read as UTC (no producer writes one today; pinned so the choice is visible).
    assert d._run_window({"created_at": "2026-12-08T16:00:00"})[0] == datetime(
        2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    # A run with no timestamps has no window: never assume a commit is inside it.
    assert d._run_window({"status": "completed"}) == (None, None)


def test_run_window_replays_a_captured_live_run_record():
    """Orion r2 on PR #4776, q3: the window reader against a real ``GET /runs/{id}`` answer.

    The fixture is durable-runs' answer for run intention-621417804fac9c41, captured 2026-12-09.
    That run is behind the only live step row then (step_6bd466ca3bbf4c0e). Each event's
    ``detail`` is emptied and keys the reader does not use are dropped; nothing else is changed.
    """
    from orion.dig.project import credit_commit_in_window
    from orion.schemas.resource_admission import ResourceEventV1

    run = json.loads((Path(__file__).parent / "fixtures" / "durable_run_status_project_step.json").read_text())
    assert run["status"] == "completed" and len(run["history"]) == 12
    # The stored lines still fit the model the store writes them through (extra="forbid"):
    # a renamed field fails here, not as a silent "window unchecked" on every step.
    for event in run["history"]:
        ResourceEventV1.model_validate(event)
    start, end = desk(run=_carry())._run_window(run)
    assert start == datetime(2026, 12, 8, 3, 43, 54, 189385, tzinfo=timezone.utc)
    assert end == datetime(2026, 12, 8, 4, 30, 19, 656201, tzinfo=timezone.utc)  # its run.completed line
    # That step's real commit (93b4195f, committer clock read from the folder's loose object)
    # sits inside the window: the live row would have been credited under this rule.
    real_commit = datetime(2026, 12, 8, 4, 27, 48, tzinfo=timezone.utc)
    assert credit_commit_in_window(real_commit, window_start=start, window_end=end) == "credit"


def test_run_window_reads_lines_built_the_way_the_run_store_builds_them():
    """The run store writes each history line as ``ResourceEventV1(...).model_dump(mode="json")``
    (orion/durable_runs/registry_store.py ``_event``). Built the same way here, so a renamed
    ``event`` or ``generated_at`` breaks this test."""
    from orion.schemas.resource_admission import ResourceEventV1

    def stored(event: str, at: datetime) -> dict:
        return ResourceEventV1.model_validate({
            "schema_version": "durable.resource.event.v1", "entry_id": f"e:{event}", "event": event,
            "run_id": "r1", "thread_id": "r1", "correlation_id": CORR,
            "generated_at": at.isoformat(), "detail": {"session_id": None},
        }).model_dump(mode="json")

    created = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    done = created + timedelta(minutes=30)
    run = {"created_at": created.isoformat(),
           "history": [stored("run.accepted", created), stored("run.started", created + timedelta(minutes=1)),
                       stored("run.completed", done), stored("run.listener_wait", done + timedelta(hours=1))]}
    assert desk(run=_carry())._run_window(run) == (created, done)


def _deliver_step(store, run, head, correlation_id=CORR):
    d = desk(run=run)
    d._project_store = store
    d._head_reader = lambda path: head
    req = IntentionDeliverV1(concern_id=CID, run_id=intention_run_id(CID), correlation_id=correlation_id,
                             route="notes_only")
    return asyncio.run(d.deliver(req)), store.steps[-1]


def _next_day_run(**carry) -> dict:
    run = _carry(**carry)
    run.update({"created_at": "2026-12-09T16:00:00+00:00",
                "history": [{"event": "run.completed", "generated_at": "2026-12-09T16:30:00+00:00"}]})
    return run


_COMMITS = {
    "bbb2222": {"subject": "another turn's work", "committer_at": datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)},
    "ccc3333": {"subject": "step B's own work", "committer_at": datetime(2026, 12, 9, 16, 10, tzinfo=timezone.utc)},
}


def _chain_with_a_refused_commit(monkeypatch):
    """An earlier credited step (aaa1111), then step A refuses bbb2222 as outside its window."""
    store = _project_store()
    store.record_step(PID, "corr-earlier", 1, "aaa1111", None, workdir=FOLDER)
    _patch_desk_global(monkeypatch, "read_commit_info", lambda workdir, sha: _COMMITS.get(sha))
    _res, step_a = _deliver_step(store, _carry_windowed(), "bbb2222")
    assert step_a.produced == 0 and step_a.artifact is None
    # The refused step has no artifact, so the carry chain still points at the older head.
    assert store.last_artifact(PID) == "aaa1111"
    return store


def test_a_refused_commit_stays_refused_when_the_next_step_falls_back_to_the_last_artifact(monkeypatch):
    """Orion r2 on PR #4776, q5. Step B's own before-head capture failed, so its before head is
    the older artifact and HEAD (the refused commit) looks new. The window check still refuses
    it: the commit is clocked a day before B's run."""
    store = _chain_with_a_refused_commit(monkeypatch)
    res, step_b = _deliver_step(store, _next_day_run(head_before=None, head_before_ok=False), "bbb2222", "corr-b")
    assert res.step_produced is False and step_b.correlation_id == "corr-b"
    assert step_b.produced == 0 and step_b.artifact is None
    assert step_b.note.startswith("outside: bbb2222 clocked 2026-12-08T15:00:00Z")
    assert store.last_artifact(PID) == "aaa1111"


def test_a_step_after_a_refused_commit_is_credited_with_its_own_commit_only(monkeypatch):
    """Same chain, but step B commits. Its row names its own commit and subject; the refused
    commit under it is named by no credited row."""
    store = _chain_with_a_refused_commit(monkeypatch)
    res, step_b = _deliver_step(store, _next_day_run(head_before=None, head_before_ok=False), "ccc3333", "corr-b")
    assert res.step_produced is True
    assert step_b.produced == 1 and step_b.artifact == "ccc3333"
    assert step_b.note == 'commit: "step B\'s own work" (files unread)'
    assert [s.artifact for s in store.steps if s.produced == 1] == ["aaa1111", "ccc3333"]


def test_a_refused_commit_inside_the_next_runs_start_slack_is_credited_through_the_fallback(monkeypatch):
    """KNOWN WRONG, pinned so it is visible (issue #4840). The refused commit is clocked 10 minutes
    before step B's run was created, inside the 15 minute start slack. B's before-head capture
    failed and B committed nothing, yet B is credited with it. When issue #4840 is fixed this
    flips to produced == 0."""
    store = _chain_with_a_refused_commit(monkeypatch)
    _patch_desk_global(monkeypatch, "read_commit_info", lambda workdir, sha: {
        "subject": "another turn's work", "committer_at": datetime(2026, 12, 9, 15, 50, tzinfo=timezone.utc)})
    _res, step_b = _deliver_step(store, _next_day_run(head_before=None, head_before_ok=False), "bbb2222", "corr-b")
    assert step_b.produced == 1 and step_b.artifact == "bbb2222"
    # With a good capture the same commit is not credited: before == after, no lasting trace.
    _res, step_c = _deliver_step(store, _next_day_run(head_before="bbb2222"), "bbb2222", "corr-c")
    assert step_c.produced == 0 and step_c.note == "no lasting trace"


def test_run_window_ends_at_the_first_terminal_event_not_a_later_line():
    # Review finding on PR #4776: a line written after the run finished (a delivery receipt)
    # must not stretch the window over another turn's commit.
    d = desk(run=_carry())
    run = {"created_at": "2026-12-08T16:00:00+00:00",
           "history": [{"event": "run.started", "generated_at": "2026-12-08T16:01:00+00:00"},
                       {"event": "run.completed", "generated_at": "2026-12-08T16:30:00+00:00"},
                       {"event": "run.listener_wait", "generated_at": "2026-12-08T17:45:00+00:00"}]}
    assert d._run_window(run)[1] == datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc)


def test_order_reads_the_projects_now_before_a_project_step(monkeypatch, tmp_path):
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    folder = tmp_path / PID
    folder.mkdir()
    opened = datetime(2026, 11, 12, tzinfo=timezone.utc)
    row = {"project_id": PID, "title": "Ridge", "why": "map the ridge", "status": "active",
           "workdir": str(folder), "opened_at": opened, "closed_at": None, "last_step_corr": None}
    seen = []

    def fake_now(base_url, *, project_id, step_ref, http=None):
        seen.append((base_url, project_id, step_ref))
        return {"shown_id": "s1", "items": 0, "cites": [], "use_status": 200}

    d = desk(row=row, durable_runs_url="http://durable.test:8124", now_reader=fake_now)
    d._head_reader = lambda path: None
    res = asyncio.run(d.order(order(event_ref=f"project:{PID}")))
    assert res.status == "submitted"
    assert seen == [("http://durable.test:8124", PID, intention_correlation_id(CID))]
    prompt = d.durable.submitted[0]["brief"]["prompt"]
    assert "Already lived (projects now): none." in prompt
    assert "Already lived (project ledger):" not in prompt
    assert any(call[0] == "fetch" and "orion_project_step" in call[1] for call in d.conn.calls)


def test_order_appends_the_step_ledger_when_the_now_cites_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    folder = tmp_path / PID
    folder.mkdir()
    opened = datetime(2026, 11, 12, tzinfo=timezone.utc)
    row = {"project_id": PID, "title": "Ridge", "why": "map the ridge", "status": "active",
           "workdir": str(folder), "opened_at": opened, "closed_at": None, "last_step_corr": None}

    def fake_now(base_url, *, project_id, step_ref, http=None):
        return {"shown_id": "s1", "items": 2, "cites": [], "lived": [], "use_status": 200}

    d = desk(row=row, durable_runs_url="http://durable.test:8124", now_reader=fake_now)
    d.conn.ledger_rows = [{
        "produced": 1, "artifact": "abc1234def56789", "note": "left a map",
        "closed_at": datetime(2026, 11, 11, 9, 30, tzinfo=timezone.utc), "closed_steps": 1,
    }]
    d._head_reader = lambda path: None
    res = asyncio.run(d.order(order(event_ref=f"project:{PID}")))
    assert res.status == "submitted"
    prompt = d.durable.submitted[0]["brief"]["prompt"]
    assert "Already lived (projects now): none." in prompt
    assert "Already lived (project ledger):" in prompt
    # The title and the why are already in the prompt, so the line spends its room on the step (issue #5000).
    assert "- step closed 2026-11-11 09:30Z; produced 1; artifact abc1234def56; left a map" in prompt
    assert d.durable.submitted[0]["brief"]["lived_source"] == "ledger"


def test_order_shows_the_ledger_even_when_the_now_cited_the_project(monkeypatch, tmp_path):
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    folder = tmp_path / PID
    folder.mkdir()
    opened = datetime(2026, 11, 12, tzinfo=timezone.utc)
    row = {"project_id": PID, "title": "Ridge", "why": "map the ridge", "status": "active",
           "workdir": str(folder), "opened_at": opened, "closed_at": None, "last_step_corr": None}

    def fake_now(base_url, *, project_id, step_ref, http=None):
        return {"shown_id": "s1", "items": 1, "cites": ["project_step:step_old"],
                "lived": ["Ridge: commit abc"], "use_status": 200}

    d = desk(row=row, durable_runs_url="http://durable.test:8124", now_reader=fake_now)
    d.conn.ledger_rows = [{"produced": 1, "artifact": "abc1234", "note": "left a map", "closed_steps": 1}]
    d._head_reader = lambda path: None
    res = asyncio.run(d.order(order(event_ref=f"project:{PID}")))
    assert res.status == "submitted"
    prompt = d.durable.submitted[0]["brief"]["prompt"]
    assert "Ridge: commit abc" in prompt
    assert "Already lived (project ledger):" in prompt and "left a map" in prompt
    assert d.durable.submitted[0]["brief"]["lived_source"] == "now_cites"


def _project_prompt(monkeypatch, tmp_path, *, ledger_rows=(), plan=None, why="map the ridge well"):
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    folder = tmp_path / PID
    folder.mkdir(exist_ok=True)
    if plan is not None:
        (folder / "PLAN.md").write_text(plan)
    row = {"project_id": PID, "title": "Ridge", "why": why, "status": "active", "workdir": str(folder),
           "opened_at": datetime(2026, 11, 12, tzinfo=timezone.utc), "closed_at": None, "last_step_corr": None}
    d = desk(row=row)
    d.conn.ledger_rows = list(ledger_rows)
    d._head_reader = lambda path: None
    res = asyncio.run(d.order(order(event_ref=f"project:{PID}")))
    assert res.status == "submitted", res.detail
    return d.durable.submitted[0]["brief"]["prompt"]


def _closed(n, **kw):
    return {"produced": 1, "artifact": "abc1234", "note": "left a map", "closed_steps": n, **kw}


def test_step_prompt_shows_the_plan_or_says_there_is_none(monkeypatch, tmp_path):
    prompt = _project_prompt(monkeypatch, tmp_path)
    assert "has no PLAN.md yet" in prompt and "also do one piece of the work" in prompt
    prompt = _project_prompt(monkeypatch, tmp_path, plan="Next step: draw the north face")
    assert "Next step: draw the north face" in prompt and "has no PLAN.md" not in prompt
    assert "The plan is behind" not in prompt and "REVIEW.json" not in prompt


def test_step_prompt_says_the_plan_is_behind_from_the_newest_step_that_knows(monkeypatch, tmp_path):
    behind = [_closed(3, plan_updated=None), _closed(3, plan_updated=False), _closed(3, plan_updated=True)]
    prompt = _project_prompt(monkeypatch, tmp_path, plan="Next: x", ledger_rows=behind)
    assert "The plan is behind" in prompt and "plan not updated" in prompt
    caught_up = [_closed(3, plan_updated=True), _closed(3, plan_updated=False)]
    assert "The plan is behind" not in _project_prompt(monkeypatch, tmp_path, ledger_rows=caught_up)


def test_every_5th_step_prompt_asks_for_a_review(monkeypatch, tmp_path):
    assert "REVIEW.json" not in _project_prompt(monkeypatch, tmp_path, ledger_rows=[_closed(3)])
    prompt = _project_prompt(monkeypatch, tmp_path, ledger_rows=[_closed(4)])
    assert '"step": 5' in prompt and f"dig project close {PID}" in prompt


def test_a_verdict_is_shown_as_unchecked_and_a_stop_is_repeated_until_it_is_settled(monkeypatch, tmp_path):
    """PR #5271 review, questions 6 and 7: the ledger line must not read as fact, and a stop must not be lost."""
    prompt = _project_prompt(monkeypatch, tmp_path, ledger_rows=[
        _closed(5, review_verdict="on_purpose", last_verdict="on_purpose")])
    assert "your review said on_purpose (your own judgement, not checked)" in prompt
    assert "Your last recorded review" not in prompt
    # The stop is older than the three rows shown.
    prompt = _project_prompt(monkeypatch, tmp_path, plan="p" * 50000, ledger_rows=[_closed(9, last_verdict="stop")])
    assert "said stop, and the project is still open" in prompt and "why it goes on" in prompt
    assert '"step": 10' in prompt and len(prompt) <= 20000


def test_unread_changed_files_are_logged_and_marked_on_the_row(tmp_path, caplog):
    store = _project_store()
    d = desk(run=_carry(workdir=str(tmp_path)))  # no commits to read in this folder
    d._project_store = store
    d._head_reader = lambda path: "bbb2222"
    with caplog.at_level("WARNING"):
        assert asyncio.run(d.deliver(_notes_req())).step_produced is True
    assert store.steps[-1].note.endswith("(files unread)") and store.steps[-1].plan_updated is None
    assert "project_step_files_unread" in caplog.text


def test_a_huge_plan_never_breaks_the_brief_limit(monkeypatch, tmp_path):
    prompt = _project_prompt(monkeypatch, tmp_path, plan="x" * 50000, why="w" * 12000, ledger_rows=[_closed(4)])
    assert len(prompt) <= 20000 and "only its start is above" in prompt and '"step": 5' in prompt


def test_a_refused_steps_window_end_survives_the_ledger_line():
    from orion.dig.project import out_of_window_note
    from scripts.intention_order import _ledger_line, already_lived_block

    at = datetime(2026, 11, 11, 9, 30, tzinfo=timezone.utc)
    note = out_of_window_note("a" * 40, at, at + timedelta(hours=1), at + timedelta(hours=2))
    line = _ledger_line({"produced": 0, "note": note, "closed_at": at, "review_refused": "the quote is not in the why"})
    assert note in already_lived_block({"lived": [], "ledger": {"lines": [line]}})


def test_delivery_judges_real_commits_and_stores_the_review(tmp_path):
    """Real git folder, real delivery path: plan-only closes 0, work without the plan is marked, step 5 is reviewed."""
    import subprocess

    folder = tmp_path / PID
    folder.mkdir()

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                               "-C", str(folder), *args], capture_output=True, text=True, check=True).stdout.strip()

    def commit(**files):
        for key, text in files.items():
            (folder / key.replace("__", ".")).write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", "step")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    store = _project_store()
    before = None

    def close(corr, asked=0):
        run = _carry(workdir=str(folder), head_before=before, head_before_ok=True)
        d = desk(run=run)
        d._project_store = store
        d._carry_facts[intention_run_id(CID)] = {"review_step": asked}
        res = asyncio.run(d.deliver(_notes_req().model_copy(update={"correlation_id": corr})))
        assert res.status == "already_delivered", res.detail
        return store.steps[-1], res

    before_sha = commit(PLAN__md="Next: draw")
    step, res = close("c1")
    assert (step.produced, step.note, step.plan_updated) == (0, "plan only", True)
    assert res.step_produced is False and "plan only" in res.detail
    before, _ = before_sha, commit(map__py="1")
    step, _res = close("c2")
    assert (step.produced, step.plan_updated, step.review_verdict, step.review_refused) == (1, False, None, None)
    store.record_step(PID, "c3", 0, note="no lasting trace")
    store.record_step(PID, "c4", 0, note="no lasting trace")
    before = git("rev-parse", "HEAD")
    review = {"step": 5, "verdict": "drifted", "quote": "map the ridge well", "commits": [before]}
    commit(map__py="2", PLAN__md="Next: north", REVIEW__json=json.dumps(review))
    step, _res = close("c5", asked=5)
    assert (step.produced, step.plan_updated) == (1, True)
    assert (step.review_verdict, step.review_quote, step.review_commits) == ("drifted", "map the ridge well", (before,))


def _step_5(tmp_path, *, asked):
    """Closes step 5 with no REVIEW.json in the folder. ``asked``: what Hub remembers of the prompt."""
    store = _project_store()
    for n in range(4):
        store.record_step(PID, f"old{n}", 0, note="no lasting trace")
    d = desk(run=_carry(workdir=str(tmp_path)))
    d._project_store = store
    d._head_reader = lambda path: "bbb2222"
    if asked is not None:
        d._carry_facts[intention_run_id(CID)] = {"review_step": asked}
    assert asyncio.run(d.deliver(_notes_req())).status == "already_delivered"
    return store.steps[-1]


def test_a_step_is_never_marked_for_skipping_a_review_it_was_not_asked_for(tmp_path):
    assert _step_5(tmp_path, asked=0).review_refused is None
    assert _step_5(tmp_path, asked=5).review_refused == "REVIEW.json missing"
    assert _step_5(tmp_path, asked=None).review_refused == (
        "may not have been asked (Hub restarted): REVIEW.json missing")


def _project_desk(monkeypatch, tmp_path, why="map the ridge"):
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path))
    folder = tmp_path / PID
    folder.mkdir(exist_ok=True)
    return desk(row={"project_id": PID, "title": "Ridge", "why": why, "status": "active", "workdir": str(folder),
                     "opened_at": NOW, "closed_at": None, "last_step_corr": None})


def test_order_remembers_whether_it_asked_for_a_review(monkeypatch, tmp_path):
    for closed, step in ((4, 5), (3, 0), (None, 0)):
        d = _project_desk(monkeypatch, tmp_path)
        if closed is not None:
            d.conn.ledger_rows = [_closed(closed)]
        else:
            async def down(*_a):
                raise RuntimeError("down")
            d.conn.fetch = down
        assert asyncio.run(d.order(order(event_ref=f"project:{PID}"))).status == "submitted"
        assert d._carry_facts[intention_run_id(CID)]["review_step"] == step


def test_a_why_too_long_for_the_contract_is_refused_not_raised(monkeypatch, tmp_path):
    d = _project_desk(monkeypatch, tmp_path, why="w" * 19500)
    res = asyncio.run(d.order(order(event_ref=f"project:{PID}")))
    assert res.status == "refused" and "contract" in res.detail and d.durable.submitted == []


def test_the_pool_close_stores_the_plan_and_the_review(monkeypatch, tmp_path):
    """Live Hub closes through the asyncpg pool, not a project store: every new column reaches that insert."""
    from orion.dig.project import _STEP_COLS, StepReview

    class StepConn(Conn):
        async def fetchrow(self, sql, *args):
            return {"why": "map the ridge well", "closed_steps": 4} if "closed_steps" in sql else None

        async def fetchval(self, sql, *args):
            return 1

    conn = StepConn(None)
    d = desk(run=_carry(workdir=str(tmp_path)))
    d._pool_provider = lambda: Pool(conn)
    d._head_reader = lambda path: "bbb2222"
    d._carry_facts[intention_run_id(CID)] = {"review_step": 5}
    _patch_desk_global(monkeypatch, "changed_names", lambda *_a: {"map.py": True})
    _patch_desk_global(monkeypatch, "read_review", lambda folder, why, step: StepReview(
        "drifted", f"{why}/{step}", ("c" * 40,)))
    assert asyncio.run(d.deliver(_notes_req())).step_produced is True
    [args] = [call[2] for call in conn.calls if call[0] == "execute" and "INSERT INTO orion_project_step" in call[1]]
    row = dict(zip(_STEP_COLS.split(", "), args))
    assert (row["produced"], row["plan_updated"], row["review_verdict"], row["review_quote"], row["review_commits"],
            row["review_refused"]) == (1, False, "drifted", "map the ridge well/5", ["c" * 40], None)


def test_a_value_postgres_refuses_fails_closed():
    from scripts.intention_order import _step_close_is_programming_error

    class CharacterNotInRepertoireError(Exception):
        sqlstate = "22021"

    assert _step_close_is_programming_error(CharacterNotInRepertoireError("invalid byte sequence"))


def test_a_missing_migration_or_grant_retries_and_a_wrong_statement_does_not():
    """Orion's third review of PR #5271: a late migration v5 must still land the step row."""
    from scripts.intention_order import _step_close_is_programming_error

    def pg(code):
        return type("PgError", (Exception,), {"sqlstate": code})("x")

    assert [_step_close_is_programming_error(pg(c)) for c in ("42703", "42P01", "42501")] == [False] * 3
    assert [_step_close_is_programming_error(pg(c)) for c in ("42601", "42804", "42883")] == [True] * 3


def test_notes_only_missing_head_before_ok_is_unknown():
    """A project step brief that omits head_before_ok must not be treated as a good capture."""
    store = _project_store()
    run = _carry()
    run["carry"].pop("head_before_ok")
    d = desk(run=run)
    d._project_store = store
    d._head_reader = lambda path: "fff9999"
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.stored and res.step_produced is False
    assert store.steps[-1].note == "before head unread"


def test_notes_only_git_error_after_head_does_not_write_no_trace(monkeypatch):
    monkeypatch.setattr("scripts.intention_order.git_head_status", lambda workdir: ("error", None))
    store = _project_store()
    d = desk(run=_carry())
    d._project_store = store
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "unavailable"
    assert "unread" in (res.detail or "")
    assert "no lasting trace" not in (res.detail or "")
    assert store.steps == []


def test_notes_only_close_uses_the_hub_pool_not_a_mesh_dsn():
    """Live close writes through the adapter's asyncpg pool. It does not open PsqlStore."""
    class _Unique(Exception):
        sqlstate = "23505"

    class StepConn:
        def __init__(self):
            self.executed = []
            self.by_corr = None
            self.corr_reads = 0

        def transaction(self):
            conn = self

            class _Tx:
                async def __aenter__(self_):
                    return conn

                async def __aexit__(self_, *a):
                    return False

            return _Tx()

        async def fetchval(self, sql, *args):
            return 1

        async def fetchrow(self, sql, *args):
            if "correlation_id" in sql:
                self.corr_reads += 1
                if self.by_corr is None or self.corr_reads == 1:
                    return None
                return self.by_corr
            return None

        async def execute(self, sql, *args):
            self.executed.append(sql)
            if "INSERT INTO orion_project_step" in sql:
                if getattr(self, "raise_unique", False):
                    raise _Unique("duplicate key value violates unique constraint")
                self.by_corr = {
                    "step_id": args[0], "project_id": args[1], "correlation_id": args[2],
                    "produced": args[3], "artifact": args[4], "note": args[5],
                    "closed_at": args[6], "workdir": args[7],
                }

    conn = StepConn()
    d = IntentionDesk(
        pool_provider=lambda: Pool(conn), durable=Durable(run=_carry()),
        outreach_provider=lambda: Outreach(), clock=lambda: NOW)
    d._head_reader = lambda path: "bbb2222"
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "already_delivered" and res.step_produced is True
    assert any("INSERT INTO orion_project_step" in sql for sql in conn.executed)
    assert any("last_step_corr" in sql for sql in conn.executed)

    conn.raise_unique = True
    conn.by_corr = {
        "step_id": "step_old", "project_id": PID, "correlation_id": CORR,
        "produced": 1, "artifact": "bbb2222", "note": None,
        "closed_at": "2026-12-06T00:00:00+00:00", "workdir": FOLDER,
    }
    # First correlation read in the desk misses (race); the insert then hits the unique index
    # and the follow-up read returns the row that won.
    conn.corr_reads = 0
    conn.by_corr_reads_return_existing_after = 1
    res2 = asyncio.run(d.deliver(_notes_req()))
    assert res2.status == "already_delivered" and res2.step_produced is True


def test_notes_only_data_error_fails_closed_not_unavailable():
    """asyncpg DataError is a bind bug. failed (not unavailable) so Prime does not re-send
    until the concern horizon (Orion PR #4526 r3 Q1)."""
    class DataError(Exception):
        pass

    store = _project_store()
    d = desk(run=_carry())
    d._project_store = store
    d._head_reader = lambda path: "bbb2222"

    async def boom(*_a, **_k):
        raise DataError("invalid input for query argument $7: expected datetime got 'str'")

    d._record_closed_step = boom  # type: ignore[method-assign]
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "failed"
    assert "DataError" in (res.detail or "")
    assert store.steps == []


def test_notes_only_outage_stays_unavailable():
    store = _project_store()
    d = desk(run=_carry())
    d._project_store = store
    d._head_reader = lambda path: "bbb2222"

    async def boom(*_a, **_k):
        raise OSError("connection reset")

    d._record_closed_step = boom  # type: ignore[method-assign]
    res = asyncio.run(d.deliver(_notes_req()))
    assert res.status == "unavailable"
    assert "OSError" in (res.detail or "")


def test_step_close_programming_error_helper():
    from scripts.intention_order import _step_close_is_programming_error

    class DataError(Exception):
        pass

    assert _step_close_is_programming_error(DataError("x")) is True
    assert _step_close_is_programming_error(TypeError("x")) is True
    assert _step_close_is_programming_error(OSError("x")) is False
    assert _step_close_is_programming_error(RuntimeError("x")) is False
