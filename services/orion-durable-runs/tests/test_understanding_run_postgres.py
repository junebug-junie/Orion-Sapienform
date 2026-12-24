"""mind.understanding through the real AdmissionRuntime: real checkpoints, registry and GPU pool, the real five tables.
Only the model and Prime's saved state are faked. Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_durable_run_resume_trace_postgres import _kill, _state_rows
from test_harness_smoke_postgres import drive_until_terminal
from understanding_world import (
    MINUTE, PRIME_STATE, Model, add_event, add_turn, brief, bus, claim, counts, make_tables, now_utc, rows,
)

from app import understanding_store as store_mod
from app.temporal_self_sources import QUERIES
from app.understanding_poll import run_ids
from orion.gpu_pool.client import durable_run_holder
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.understanding import UNDERSTANDING_WORKFLOW, UnderstandingRunBriefV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")


def request(run_id, trigger_ref, at):
    return DurableRunRequestV1.model_validate({
        "run_id": run_id, "workflow": UNDERSTANDING_WORKFLOW, "correlation_id": "trace-" + run_id,
        "brief": brief(trigger_ref, at),
        "admission": {"resource": "llm.route.metacog_background", "preferred_lane": "metacog_background",
                      "priority": "background"}})


def boot(pool, saver, store, gpu, model, state=None):
    rt = runtime(pool, saver, store, gpu=gpu)
    rt.runner._bus = bus(*([state] if state is not None else []))
    rt.runner._call_verb_reply = model
    return rt


async def run(rt, store, run_id, trigger_ref, at):
    await rt.submit(request(run_id, trigger_ref, at))
    row = await drive_until_terminal(rt, store, run_id)
    return row["terminal"]


def test_a_version_then_a_change_then_a_miss_that_ends_the_picture():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t0 = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t0 - 30 * MINUTE)
        model = Model({"claims": [claim()]})
        rt = boot(pool, saver, store, gpu, model)
        assert await run(rt, store, "mind-understanding-1", first, t0 - 30 * MINUTE) == "completed"
        [call] = model.calls
        [hold] = gpu.leases(holder="durable-runs:mind-understanding-1", kind="hold")
        assert call.gpu_lease.lease_id == hold["lease_id"] and call.route == "metacog_background"
        assert (await gpu.lease(hold["lease_id"]))["status"] == "released"
        assert "fan noise" in call.prompt
        [version] = await rows(pool, "SELECT * FROM understanding_version")
        [stored] = await rows(pool, "SELECT * FROM understanding_claim")
        assert version["model_id"] == "qwen-9b" and version["prime_state_ref"] == "prime_thought:p1"
        assert [c["event_id"] for c in stored["citations_json"]] == [first] and version["gathered_by_kind"] == {"chat_turn": 1}

        # The next window starts where this one ended, so the first turn is an older event now, not a new one.
        second = await add_turn(pool, "t2", at=now_utc(), message="Did you hear the fan?", reply="Yes, it rattles.")
        model.answers = [{"dropped": [{"claim": "P1", "reason": "resolved"}]}]
        assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
        assert "Did you hear the fan?" in model.calls[-1].prompt.split("New events:")[1]
        assert "Can you look" not in model.calls[-1].prompt.split("New events:")[1]
        [miss] = await rows(pool, "SELECT * FROM understanding_miss")
        assert miss["outcome"] == "no_valid_claims" and [d["reason"] for d in miss["dropped_claims"]] == ["resolved"]
        async with pool.connection() as conn:
            parent, picture = await store_mod.read_picture(conn)
        assert parent["version_id"] == version["version_id"] and picture == []

        # Shadow: no event, no act.
        assert (await counts(pool))["temporal_self_event"] == 2
        assert [k for k, _ in rt.runner.events if k == "grammar.event.v1"] == []
        await rt.close()
    asyncio.run(with_database(scenario))


def test_no_new_event_asks_no_model_and_holds_no_gpu():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, model = await InProcessPool().boot(), Model()
        rt = boot(pool, saver, store, gpu, model)
        assert await run(rt, store, "mind-understanding-1", "away:2026-12-23T18:00Z", now_utc()) == "completed"
        assert model.calls == [] and gpu.leases(holder="durable-runs:mind-understanding-1", kind="hold") == []
        [miss] = await rows(pool, "SELECT * FROM understanding_miss")
        assert (miss["outcome"], miss["detail"]) == ("nothing_changed", "no new readable events")
        await rt.close()
    asyncio.run(with_database(scenario))


def test_a_lost_citation_with_no_new_event_makes_a_version_of_the_parents_model():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        await add_turn(pool, "t1", at=t - 30 * MINUTE)
        second = await add_turn(pool, "t2", at=t - 20 * MINUTE, message="Did you hear the fan?", reply="Yes, it rattles.")
        model = Model({"claims": [{**claim(), "evidence": ["E1", "E2"]}]})
        rt = boot(pool, saver, store, gpu, model)
        assert await run(rt, store, "mind-understanding-1", second, t - 20 * MINUTE) == "completed"
        await rows(pool, "DELETE FROM temporal_self_event WHERE event_id = %s RETURNING event_id", (second,))
        assert await run(rt, store, "mind-understanding-2", "away:2026-12-23T18:00Z", now_utc()) == "completed"
        assert len(model.calls) == 1
        versions = await rows(pool, "SELECT * FROM understanding_version ORDER BY created_at")
        assert [v["model_id"] for v in versions] == ["qwen-9b", "qwen-9b"] and versions[1]["parent_version_id"] == versions[0]["version_id"]
        await rt.close()
    asyncio.run(with_database(scenario))


def test_a_model_that_keeps_failing_is_a_miss_with_the_reason():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t)
        model = Model(*[RuntimeError("the gateway fell over")] * 9)
        rt = boot(pool, saver, store, gpu, model)
        assert await run(rt, store, "mind-understanding-1", first, t) == "completed"
        assert len(model.calls) == rt.settings.retry_max_attempts
        [miss] = await rows(pool, "SELECT * FROM understanding_miss")
        assert miss["outcome"] == "model_error" and "the gateway fell over" in miss["detail"]
        assert (await counts(pool))["understanding_version"] == 0
        await rt.close()
    asyncio.run(with_database(scenario))


def test_a_let_go_concern_is_read_back_in_its_own_words():
    """Prime's concerns live only in Redis, so the claim itself must keep what its concern was."""
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        held = {"concern_id": "k1", "text": "The fan noise at night", "opened_at": t.isoformat(), "last_evidence_at": t.isoformat()}
        rt = boot(pool, saver, store, gpu, Model({"claims": [{**claim(), "concern": "C1"}]}), {**PRIME_STATE, "concerns": [held]})
        assert await run(rt, store, "mind-understanding-1", first, t - 30 * MINUTE) == "completed"
        rt.runner._bus = bus()
        assert await run(rt, store, "mind-understanding-2", "away:2026-12-23T18:00Z", now_utc()) == "completed"
        got = await rows(pool, "SELECT concern_id, released_concern_id, concern_text FROM understanding_claim ORDER BY created_at")
        assert [tuple(r.values()) for r in got] == [("k1", None, held["text"]), (None, "k1", held["text"])]
        await rt.close()
    asyncio.run(with_database(scenario))


def test_prime_with_no_saved_state_stores_nothing():
    """Read as "no concerns", it would cut every claim loose from the concern it is about."""
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t)
        rt = boot(pool, saver, store, gpu, Model())
        rt.runner._bus = bus(None)
        assert await run(rt, store, "mind-understanding-1", first, t) != "completed"
        got = await counts(pool)
        assert got["understanding_version"] == got["understanding_miss"] == 0
        await rt.close()
    asyncio.run(with_database(scenario))


@pytest.mark.parametrize("when", ["before_the_write", "after_the_write"])
def test_killed_between_the_model_and_the_write_it_stores_exactly_one_version(monkeypatch, when):
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t)
        model, there, real = Model({"claims": [claim()]}), asyncio.Event(), store_mod.persist

        async def dies(*args):
            if when == "after_the_write":
                await real(*args)
            there.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(store_mod, "persist", dies)
        dead = boot(pool, saver, store, gpu, model)
        await dead.submit(request("mind-understanding-1", first, t))

        async def drive():
            await drive_until_terminal(dead, store, "mind-understanding-1")

        driver = asyncio.create_task(drive())
        await asyncio.wait_for(there.wait(), 20)
        await _kill(dead, driver)

        monkeypatch.setattr(store_mod, "persist", real)
        if when == "after_the_write":  # the evidence reads differently by now: the stored version still stands
            await rows(pool, "UPDATE chat_history_log SET prompt = '', response = '' RETURNING id")
        alive = boot(pool, saver, store, gpu, model)
        assert (await drive_until_terminal(alive, store, "mind-understanding-1"))["terminal"] == "completed"
        assert len(model.calls) == 1, "the checkpointed reply is used again, the model is not asked twice"
        got = await counts(pool)
        assert (got["understanding_version"], got["understanding_claim"], got["understanding_miss"]) == (1, 1, 0)
        resumed, done = await _state_rows(alive, "mind-understanding-1")
        assert (resumed.status, resumed.resumed_from_node) == ("resumed", "verify_and_persist")
        assert done.status == "completed" and done.detail["outcome"] == "version"
        await alive.close()
    asyncio.run(with_database(scenario))


def test_a_run_whose_parent_is_no_longer_the_newest_stores_nothing_over_it():
    from app.understanding_store import ParentMoved, persist
    from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1, UnderstandingVersionV1

    async def scenario(pool, saver, store):
        await make_tables(pool)
        t = now_utc()

        def version(run_id, parent):
            cite = UnderstandingCitationV1(event_id="e", source_kind="chat_turn", occurred_at=t, label="words")
            return UnderstandingVersionV1(
                version_id=store_mod.version_id_for(run_id), parent_version_id=parent, created_at=t, trigger_kind="chat_turn",
                trigger_ref="e", model_id="m", route="metacog_background", elapsed_ms=1.0,
                claims=[UnderstandingClaimV1(claim_id=f"c-{run_id}", claim_text="A claim that is long enough.", citations=[cite])])

        assert (await persist(pool, "r1", version("r1", None)))["outcome"] == "version"
        with pytest.raises(ParentMoved):
            await persist(pool, "r2", version("r2", None))
        assert (await counts(pool))["understanding_version"] == 1
    asyncio.run(with_database(scenario))


@pytest.mark.parametrize("kind,ref,settled", [("chat_turn", "chat_turn:t1", False), ("away_winner", "away:2026-12-23T18:00Z", True)])
def test_an_away_window_ends_a_minute_back_also_just_after_a_boundary(kind, ref, settled):
    async def scenario(pool, saver, store):
        await make_tables(pool)
        now = now_utc()
        at = now - 10 * MINUTE / 60  # the trigger's own time, ten seconds ago
        run_brief = UnderstandingRunBriefV1.model_validate(brief(ref, at, trigger_kind=kind))
        got = await store_mod.gather_run(pool, bus().redis.get, run_brief, "r", now=now)
        assert datetime.fromisoformat(got["as_of"]) == (now - store_mod.WINDOW_SETTLE if settled else at)
    asyncio.run(with_database(scenario))


def test_a_wait_of_the_shadow_is_no_gpu_wait_of_orions():
    async def scenario(pool, saver, store):
        async with pool.connection() as conn:
            await conn.execute("CREATE TABLE gpu_pool_events (event_id text, generated_at timestamptz, event text, holder text, priority text, "
                               "work_class text, waited_ms float8, turn_correlation_id text, lease_id text, detail jsonb)")
            # The ids the poller makes, retries included, and the holder its hold asks the pool with (app/pool_hold.py).
            shadows = [(f"shadow{i}", durable_run_holder(run_id)) for i, run_id in enumerate(run_ids("chat_turn:t1"))]
            assert len(shadows) == 3
            for name, holder in (("mine", durable_run_holder("reading-1")), *shadows):
                await conn.execute("INSERT INTO gpu_pool_events VALUES (%s, now(), 'granted', %s, 'background', 'agent', 9000, NULL, %s, '{}')",
                                   (name, holder, name))
        [query] = [q for q in QUERIES if q.kind == "gpu_wait"]
        got = await rows(pool, query.sql, {"lo": now_utc() - MINUTE, "hi": now_utc() + MINUTE})
        assert [r["event_id"] for r in got] == ["mine"]
    asyncio.run(with_database(scenario))
