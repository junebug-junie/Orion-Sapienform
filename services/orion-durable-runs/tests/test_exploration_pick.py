"""The picker's order and its bill (issue #5619): counter, body, cortex, and a place given back when no model ran."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_call_budget_sweeper import _durable_runs_grants, counter_db, needs_postgres  # noqa: E402
from test_experience_now_postgres import DSN  # noqa: E402
from test_physiology_bid import _acts, _market, _Pool, _state  # noqa: E402

from app.exploration_pick import ExplorationPicker  # noqa: E402
from app.prime_presence import pick_refusal_now  # noqa: E402
from orion.core.bus.async_service import RpcNoListener, RpcPublishedToNobody  # noqa: E402
from orion.exploration.call_budget import InMemoryCallBudget, PostgresCallBudget  # noqa: E402
from orion.physiology.binding import BINDING_PRODUCERS  # noqa: E402
from orion.schemas.exploration import ExplorationPickRequestV1  # noqa: E402
from orion.schemas.physiology import PhysiologyConstraintReadingV1, PhysiologyStateV1  # noqa: E402
from orion.schemas.presence import PrimePresenceV1  # noqa: E402

T0 = datetime(2026, 12, 22, 3, tzinfo=timezone.utc)
ASK = ExplorationPickRequestV1(pick_id="a" * 32, start={"ref": "memory_episode:s", "kind": "memory", "label": "start"},
                               options=[{"ref": f"memory_episode:{x}", "kind": "memory", "label": f"about {x}"} for x in "abc"])
FUNDED = SimpleNamespace(outcome="funded", reason="net_positive", net=0.4)


def reply(text='{"choice": 2}', *, ok=True, raw=None, served_by="fast-1"):
    return {"ok": ok, "status": "success" if ok else "fail", "final_text": text,
            "steps": [{"result": {"LLMGatewayService": {"raw": raw if raw is not None else {"choices": [1]}, "meta": {"served_by": served_by}}}}]}


class Rig:
    def __init__(self, *, share=80, decision=FUNDED, answer=None, market=True, after_bid=None):
        self.prime_no, self.after_bid = None, after_bid     # why Prime's state refuses a pick, before the bid and after it
        self.at, self.bids, self.calls, self.released = T0, [], [], []
        self.budget = None
        self.decision, self.answer = decision, answer if answer is not None else reply()

        def budget(conn, config):
            self.budget = self.budget or InMemoryCallBudget(config)
            return self.budget
        self.picker = ExplorationPicker(lambda: "dsn", share, market=lambda: self if market else None, call=self.call, prime_no=self.read_prime,
                                        connect=lambda dsn: nullcontext(SimpleNamespace(execute=lambda sql: None)), budget=budget,
                                        now=lambda: self.at)
        self.at = T0 + timedelta(hours=1)

    async def bid(self, want):
        self.bids.append(want)
        self.prime_no = self.after_bid
        return self.decision

    async def read_prime(self):
        return self.prime_no

    def release(self, want_id):
        self.released.append(want_id)

    async def call(self, verb, metadata, route, **kw):
        self.calls.append((verb, metadata, route, kw))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def pick(self):
        return asyncio.run(self.picker.pick(ASK))

    def used(self):
        return self.budget.snapshot(self.at).explorer_used_24h


def test_a_pick_is_counted_once_and_the_next_one_waits_its_turn():
    rig = Rig()
    got = rig.pick()
    assert (got.outcome, got.ref, got.served_by) == ("picked", "memory_episode:b", "fast-1")
    assert rig.used() == 1 and rig.released == [ASK.pick_id] and rig.bids[0].producer in BINDING_PRODUCERS
    assert rig.bids[0].verb == "explore_next_step"      # want_ledger.verb: Orion counts these apart from other looks
    assert rig.bids[0].opened_at == T0          # the want is as old as the wait, or it would rank 0 for ever
    verb, metadata, route, kw = rig.calls[0]
    assert (verb, route) == ("explore_next_step", "quick_background") and "ref" not in metadata["options"][0]
    rig.at += timedelta(minutes=17)
    assert rig.pick().reason == "paced" and len(rig.calls) == 1
    rig.at += timedelta(minutes=2)
    assert rig.pick().outcome == "picked" and rig.used() == 2


@pytest.mark.parametrize("why", ["prime: wake", "prime: body strained", "prime: unread"])
def test_a_thought_or_a_strain_that_begins_while_the_pick_is_admitted_stops_the_call(why):
    rig = Rig(after_bid=why)
    got = rig.pick()
    assert (got.outcome, got.reason) == ("refused", why)
    assert len(rig.bids) == 1 and rig.calls == [] and rig.used() == 0 and rig.released == [ASK.pick_id]


@pytest.mark.parametrize("age_sec, body, want", [(0, "idle", None), (0, "strained", "prime: body strained"), (3600, "idle", "prime: off"),
                                                 (None, None, "prime: off"), ("down", None, "prime: unread")])
def test_primes_state_is_read_as_it_was_saved_and_an_old_or_missing_one_is_a_no(age_sec, body, want):
    async def get(key):
        if age_sec == "down":
            raise ConnectionError("redis is down")
        if age_sec is None:
            return None
        at = datetime.now(timezone.utc) - timedelta(seconds=age_sec)
        return PrimePresenceV1(body=body, since=at, as_of=at, tick_sec=30, epoch="e").model_dump_json()
    assert asyncio.run(pick_refusal_now(lambda: SimpleNamespace(get=get))) == want


def test_a_share_of_zero_touches_nothing():
    rig = Rig(share=0)
    assert rig.pick().reason == "exploration_share_zero" and rig.budget is None and not rig.bids and not rig.calls


@pytest.mark.parametrize("decision", [None, SimpleNamespace(outcome="deferred", reason="price", net=-0.1),
                                      SimpleNamespace(outcome="deferred", reason="capacity_reserved", net=0.4),     # worth it, on a full lane
                                      SimpleNamespace(outcome="deferred", reason="physiology_unavailable", net=None)])
def test_a_no_from_the_body_gives_the_place_back_and_sends_nothing(decision):
    rig = Rig(decision=decision)
    assert rig.pick().reason.startswith("body: ") and not rig.calls and rig.used() == 0
    assert rig.pick().reason == "paced"         # not asked again at once
    rig.at += timedelta(minutes=3)
    rig.decision = FUNDED
    assert rig.pick().outcome == "picked"       # the refusal did not restart the 18 minutes


def test_no_card_is_given_back_and_an_unknown_end_is_counted():
    rig = Rig(answer=reply(ok=False, raw={"error": "gpu_pool_unavailable"}, served_by=None))
    assert rig.pick().reason.startswith("no_model") and rig.used() == 0
    rig = Rig(answer=TimeoutError("no reply"))
    assert rig.pick().reason.startswith("failed: TimeoutError") and rig.used() == 1 and rig.released


def test_a_call_no_worker_received_is_given_back_and_one_that_was_lost_later_is_counted():
    rig = Rig(answer=RpcPublishedToNobody("nobody"))
    assert rig.pick().reason.startswith("not_sent") and rig.used() == 0 and rig.released
    rig = Rig(answer=RpcNoListener("gone while awaiting its reply"))
    assert rig.pick().reason.startswith("failed: RpcNoListener") and rig.used() == 1


def test_a_slow_database_does_not_stop_the_service():
    rig = Rig()
    connect = rig.picker._connect

    def slow(dsn):
        time.sleep(0.5)
        return connect(dsn)
    rig.picker._connect = slow

    async def go():
        picking, longest, last = asyncio.ensure_future(rig.picker.pick(ASK)), 0.0, time.monotonic()
        while not picking.done():
            await asyncio.sleep(0.01)
            longest, last = max(longest, time.monotonic() - last), time.monotonic()
        return (await picking).outcome, longest
    outcome, longest = asyncio.run(go())
    assert outcome == "picked" and longest < 0.45   # a blocked loop waits the whole 0.5 s; a slow CI runner took 0.33


def test_a_request_cancelled_while_it_reserves_leaves_no_place_held():
    rig, inside, go_on = Rig(), threading.Event(), threading.Event()
    made = rig.picker._budget

    def budget(conn, config):
        got = made(conn, config)
        reserve = got.reserve_call

        def slow(*a, **kw):
            inside.set()
            go_on.wait(5)
            return reserve(*a, **kw)
        got.reserve_call = slow
        return got
    rig.picker._budget = budget

    async def go():
        picking = asyncio.ensure_future(rig.picker.pick(ASK))
        await asyncio.to_thread(inside.wait, 5)
        picking.cancel()
        await asyncio.sleep(0.05)
        go_on.set()
        with pytest.raises(asyncio.CancelledError):
            await picking
    asyncio.run(go())
    assert rig.used() == 0 and not rig.calls and not rig.bids


@pytest.mark.parametrize("text", ["", "b", '{"choice": 4}', '{"choice": true}', "[]"])
def test_an_unusable_answer_is_a_counted_refusal(text):
    rig = Rig(answer=reply(text))
    assert rig.pick().reason.startswith("unusable_answer") and rig.used() == 1


def test_zero_is_stop():
    assert Rig(answer=reply('{"choice": 0}')).pick().outcome == "stopped"


# --- the real market, with the live families.yaml ----------------------------------------------------------------


def body_with_fast_lane(at, used):
    state = _state(at)
    state.constraints.append(PhysiologyConstraintReadingV1(
        constraint="lane:fast", unit="slot_s", level=used, budget=3600.0, budget_kind="capacity",
        detail={"slots": 1, "window_sec": 3600.0, "deferrable_queued": 0, "deferrable_waiting_sec": 0.0},
        price={"value": 0.0, "ceiling": 1.0, "bind_state": "slack", "horizon_sec": 3600.0, "why": ""}))
    return state.model_dump_json()


@pytest.mark.parametrize("used, outcome", [(600.0, "picked"), (3500.0, "picked"), (3590.0, "refused")])
def test_the_real_market_funds_the_first_pick_after_its_wait_unless_the_lane_is_full(used, outcome):
    """hub.retro_commentary once ranked 0 on every bid. This one must be worth something when it bids, and must not read as a full hour
    of the lane: the market has no history of it (``_acts`` holds another family), and never will have."""
    rig, decisions = Rig(), []
    rig.at = T0 + timedelta(minutes=18)
    market = _market(body_with_fast_lane(rig.at, used), _Pool(acts=_acts()), [])

    async def bid(want):
        decisions.append(await market.bid(want, rig.at))
        return decisions[-1]
    rig.bid = bid
    got = rig.pick()
    assert got.outcome == outcome, (got.reason, decisions[-1].why)
    assert decisions[0].value_rank == pytest.approx(0.632, abs=0.001)
    assert decisions[-1].net > 0 and decisions[-1].cost_frac["lane:fast"] == pytest.approx(60 / 3600, abs=1e-4), decisions[-1].why
    assert rig.used() == (1 if outcome == "picked" else 0)


def test_the_real_market_funds_a_pick_when_junipers_message_cap_is_spent():
    """Juniper's daily message cap is a line a bid can hit, but only for a want that counts a message to her. The pick's want states
    one cost, 60 s on a lane, so a spent cap is not a no for it (Orion's second review of PR #5772, question 2)."""
    rig, decisions = Rig(), []
    rig.at = T0 + timedelta(minutes=18)
    state = PhysiologyStateV1.model_validate_json(body_with_fast_lane(rig.at, 600.0))
    cap = next(c for c in state.constraints if c.constraint == "attention:juniper")
    cap.level, cap.price.value = cap.budget, 1.0
    market = _market(state.model_dump_json(), _Pool(acts=_acts()), [])

    async def bid(want):
        decisions.append(await market.bid(want, rig.at))
        return decisions[-1]
    rig.bid = bid
    got = rig.pick()
    assert got.outcome == "picked", (got.reason, decisions[-1].why)
    assert "attention:juniper" not in decisions[-1].cost_frac and "attention:juniper" not in decisions[-1].reserved
    assert sorted(decisions[-1].cost_frac) == ["lane:fast"]


# --- the real counter --------------------------------------------------------------------------------------------


@needs_postgres
def test_real_postgres_as_the_service_a_pick_is_one_row_and_a_no_gives_the_place_back():
    with counter_db() as (conn, connect):
        schema = conn.execute("SELECT current_schema()").fetchone()[0]
        conn.execute("DO $$ BEGIN CREATE ROLE orion_durable_runs; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        for sql in (f"GRANT USAGE ON SCHEMA {schema} TO orion_durable_runs", *_durable_runs_grants(schema)):
            conn.execute(sql)

        class AsTheService:
            """The picker enters and leaves this by hand, in worker threads, like its own connection."""
            def __init__(self, dsn):
                self.cm = connect(DSN)

            def __enter__(self):
                own = self.cm.__enter__()
                own.execute("SET ROLE orion_durable_runs")
                return own

            def __exit__(self, *exc):
                return self.cm.__exit__(*exc)

        def rig(share, **kw):
            made = Rig(share=share, **kw)
            made.picker._connect, made.picker._budget = AsTheService, PostgresCallBudget
            made.at = T0 + timedelta(days=1)
            return made

        def rows():
            return conn.execute("SELECT use_kind, band, status, refund_reason, caller_ref FROM model_call_budget_event ORDER BY status DESC").fetchall()

        assert rig(1, decision=None).pick().reason == "body: no_answer"
        assert rows() == [("explorer", 2, "refunded", "body: no_answer", f"explorer:{ASK.pick_id}")]
        first = rig(1)
        assert first.pick().outcome == "picked"
        assert [r[2:4] for r in rows()] == [("refunded", "body: no_answer"), ("consumed", None)]
        # A second process has its own clock, so only the counter stands between it and one call too many.
        second = rig(1)
        second.at += timedelta(minutes=1)
        assert second.pick().outcome == "refused" and not second.calls and not second.bids
        assert len(rows()) == 2
