"""One invented day, from the keeper to the record of the turn: the limp is asked about, and five hours later it is answered.

Everything is the real code except the models and the bus. ORION_TEST_PG_URI must be a throwaway server.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from orion.hub import chat_threads
from orion.hub.durable_chat_reply import attempt_run, run_with_text
from orion.memory.threads.checks import Turn
from orion.memory.threads.fold import fold
from orion.memory.threads.keeper import Reply, keep_turn
from orion.memory.threads.store import insert_sql, load_moves, load_threads, params, save_moves
from orion.schemas.harness_finalize import HarnessRunV1

PG = os.getenv("ORION_TEST_PG_URI", "")
REPO = Path(__file__).resolve().parents[3]
DESK = {"surface": "hub_desktop", "input_modality": "typed"}
CORR = "00000000-0000-4000-8000-000000000311"
TABLES = """
CREATE TABLE chat_history_log (id text, correlation_id varchar, source varchar, session_id varchar, turn_origin varchar, client_meta jsonb, prompt text,
                               response text, created_at timestamp);
CREATE TABLE chat_turn_path (chat_correlation_id text PRIMARY KEY, path text, session_id text, message text, claimed_at timestamptz);
CREATE TABLE harness_turn_trace (correlation_id text PRIMARY KEY, run_artifact jsonb);
"""


async def _hub_turn(user_message: str, *, payload: dict, enabled: bool = True):
    """execute_unified_turn as it is, up to the governor. Returns the request that was sent and the prompt in the cockpit copy."""
    import scripts.harness_governor_client as governor
    import scripts.pre_turn_appraisal_client as appraisal
    import scripts.thought_client as thought_client

    from orion.harness.tests.fixtures import make_thought
    from orion.hub.turn_orchestrator import execute_unified_turn
    from orion.schemas.thought import HubAssociationBundleV1

    hops: list[dict] = []
    seen: dict = {}

    async def sink(frames):
        hops.extend(frames)

    async def react(*_a, **_k):
        return thought_client.ThoughtReactResult(thought=make_thought())

    async def run(_self, req, *_a, **_k):
        seen["req"] = req
        return HarnessRunV1(correlation_id=CORR, final_text="ok", finalize_ran=True, step_count=1, compliance_verdict="completed", grounding_status="grounded")

    settings = SimpleNamespace(ENABLE_PRE_TURN_APPRAISAL=False, ENABLE_UNIFIED_TURN_CHAT_GRAMMAR=False, HUB_PRIME_BLOCK_ENABLED=False,
                               CHAT_THREADS_BLOCK_ENABLED=enabled)
    with (patch("orion.hub.turn_orchestrator.build_hub_association_bundle",
                return_value=HubAssociationBundleV1(correlation_id=CORR, broadcast=None, broadcast_stale=True, read_source="felt_state_reader")),
          patch.object(appraisal.PreTurnAppraisalClient, "appraise", AsyncMock(return_value=None)),
          patch.object(thought_client.ThoughtClient, "react", react),
          patch.object(governor.HarnessGovernorClient, "run", run),
          patch("orion.hub.turn_orchestrator._publish_unified_turn_chat_grammar", AsyncMock()),
          patch("orion.hub.turn_orchestrator._publish_unified_turn_chat_history", AsyncMock()),
          patch("orion.hub.turn_orchestrator._build_situation_prompt_fragment", AsyncMock(return_value={"compact_text": "Situation: stub", "status": "ok"}))):
        await execute_unified_turn(bus=MagicMock(), correlation_id=CORR, session_id="s", user_message=user_message, settings=settings, cockpit_sink=sink,
                                   payload=payload, utterance_origin="juniper")
    boot = [h["hop"] for h in hops if h.get("kind") == "cockpit_hop" and h["hop"].get("stage") == "motor_boot"]
    return seen["req"], boot[0]["raw"]["prompt"]


async def _motor(req) -> tuple[dict | None, str]:
    from orion.harness.runner import HarnessRunner

    sent: dict = {}

    async def fcc(**kwargs):
        sent.update(kwargs)
        yield {"type": "final", "llm_response": "Good.", "metadata": {"exit_code": 0}}

    with (patch("orion.harness.runner.publish_harness_run_step", AsyncMock()), patch("orion.harness.runner.read_last_tool_fetch", AsyncMock(return_value=None))):
        motor = await HarnessRunner(AsyncMock(), fcc_runner=fcc).run(req)
    return motor.threads_receipt, sent["prompt"]


@pytest.mark.asyncio
async def test_switched_off_nothing_is_read_and_the_prompt_has_no_block():
    def no_pool():
        raise AssertionError("it was read")

    chat_threads.use_pool(no_pool)
    try:
        req, boot = await _hub_turn("hello", payload={"surface_context": DESK}, enabled=False)
        assert (req.chat_threads_block, req.chat_threads_health, req.chat_threads_hub) == (None, None, "off") and "THREADS WITH JUNIPER" not in boot
        # On, but not from a page of hers: the same.
        req, boot = await _hub_turn("hello", payload={})
        assert req.chat_threads_block is None and req.chat_threads_hub == "not_hers" and "THREADS WITH JUNIPER" not in boot
    finally:
        chat_threads.use_pool(lambda: None)


@pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
@pytest.mark.asyncio
async def test_the_limp_is_open_five_hours_later_and_the_answer_pays_it():
    asyncpg = pytest.importorskip("asyncpg")
    from scripts.curiosity_investigation import _chat_turn_payload

    name = f"threads_{uuid.uuid4().hex[:10]}"
    admin = await asyncpg.connect(PG)
    await admin.execute(f'CREATE DATABASE "{name}"')
    pool = await asyncpg.create_pool(PG.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=2)
    now = datetime.now(timezone.utc)
    morning = Turn("t-morning", "The dog has been limping since last night.", "Oh no. Which leg?", now - timedelta(hours=5))
    evening = Turn(CORR, "ok so back left", "Good that you looked. Is he resting?", now)

    async def keep(turn, recent, answer):
        """What the keeper's service does with one saved turn. The model's answer is written here."""
        async with pool.acquire() as conn:
            await conn.execute("INSERT INTO chat_history_log VALUES ($1::text, $1::text, 'hub_orion', 's', NULL, '{}'::jsonb, $2, $3, $4)", turn.turn_id, turn.juniper,
                               turn.orion, turn.said_at.replace(tzinfo=None))
            moves = await load_moves(conn)
            states = fold(moves, turn.said_at, await load_threads(conn))
            kept = keep_turn(turn, recent, states, [], lambda prompt, options: Reply(json.dumps({"moves": answer}), "local-model", 1),
                             seen_through_seq=max((m.seq for m in moves), default=0))
            async with conn.transaction():
                await save_moves(conn, kept.threads, kept.moves)
                await conn.execute(insert_sql(type(kept.keep)), *params(kept.keep).values())
        assert kept.keep.outcome == "kept" and not kept.keep.dropped
        return kept

    try:
        async with pool.acquire() as conn:
            await conn.execute(TABLES)
            for part in ("v1", "v2"):
                await conn.execute((REPO / f"services/orion-sql-db/manual_migration_chat_threads_{part}.sql").read_text())
        opened = await keep(morning, [], [
            {"half": "juniper", "quote": "The dog has been limping since last night", "thread": "new1", "title": "The dog's limp", "kind": "opens"},
            {"half": "orion", "quote": "Which leg?", "thread": "new1", "kind": "asks", "owed_by": "juniper"}])
        limp = str(opened.threads[0].thread_id)

        chat_threads.use_pool(lambda: pool)
        durable = _chat_turn_payload(source="hub_orion", mode="orion", fcc_model_label=None, user_id=None, surface_context=DESK, attachments=None,
                                     history_source=None, turn_origin=None)
        for payload in ({"surface_context": DESK}, durable):       # the page's own socket, and the durable run
            req, boot = await _hub_turn(evening.juniper, payload=payload)
            assert req.chat_thread_ids == [limp] and '"Which leg?"' in req.chat_threads_block
            receipt, prompt = await _motor(req)
            assert receipt["chat_thread_ids"] == [limp] and receipt["chat_threads_health"] == "ok" and receipt["chat_threads_hub"] == "sent"
            assert prompt.count(req.chat_threads_block) == 1 and boot.count(req.chat_threads_block) == 1      # the page she can open shows the same

        # The reply was saved and the answer to the run was lost: the next attempt hands back that reply, with the record of the turn that made it.
        record = HarnessRunV1(correlation_id="attempt-1", final_text=evening.orion, finalize_ran=True, step_count=1, compliance_verdict="completed",
                              grounding_status="grounded", **receipt)
        async with pool.acquire() as conn:
            await conn.execute("INSERT INTO harness_turn_trace VALUES ('attempt-1', $1::jsonb)", json.dumps(record.model_dump(mode="json")))
        again = run_with_text(await attempt_run(pool, "attempt-1"), turn_id="attempt-1", text=evening.orion)
        assert again.chat_threads_sha256 == receipt["chat_threads_sha256"] and again.chat_thread_ids == [limp]

        await keep(evening, [morning], [
            {"half": "juniper", "quote": "ok so back left", "thread": "t1", "kind": "answers", "answers": "q1"},
            {"half": "orion", "quote": "Is he resting?", "thread": "t1", "kind": "asks", "owed_by": "juniper"}])
        after = await chat_threads.load_block("c", now + timedelta(minutes=1), timeout_sec=10)
        assert '"Which leg?"' not in after.text and '"Is he resting?"' in after.text and "nothing waiting" in after.text
    finally:
        chat_threads.use_pool(lambda: None)
        await pool.close()
        await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        await admin.close()
