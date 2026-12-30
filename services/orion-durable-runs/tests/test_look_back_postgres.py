"""look_back.daily through the REAL AdmissionRuntime: real Postgres checkpoints and run registry, the real GPU pool runtime in
process, real files. Only the two calls to a model are faked. Proves the wiring the graph tests cannot: the runtime picks this
graph, both calls carry the pool's hold, status() and the act ledger see the run, and it is an act of family durable.look_back.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does)."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from test_admission_runtime_postgres import DSN, runtime, with_database  # noqa: E402
from test_harness_smoke_postgres import drive_until_terminal  # noqa: E402

from app.reminiscence_poll import ZONE  # noqa: E402
from orion.look_back import core  # noqa: E402
from orion.look_back.draw import day_for  # noqa: E402
from orion.look_back.tests.fake import Life, act  # noqa: E402
from orion.schemas.durable_run import CuriosityTurnResultV1, DurableRunRequestV1  # noqa: E402
from orion.schemas.look_back_run import look_back_run_id  # noqa: E402
from pool_fixture import InProcessPool  # noqa: E402

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")


def test_a_day_is_answered_under_one_hold_and_is_one_act(tmp_path):
    async def scenario(pool, saver, store):
        now = datetime.now(timezone.utc)
        day = now.astimezone(ZONE).date()
        await day_for(Life([act(1, now=now), act(2, "message", now=now)]).fetch, tmp_path, day=day, now=now, cover_until=now, save=True)
        gpu = await InProcessPool().boot()
        rt = runtime(pool, saver, store, gpu=gpu, LOOK_BACK_LEDGER_DIR=str(tmp_path))
        leases, turns = [], []

        async def ask(verb, metadata, llm_route, *, gpu_lease, timeout_sec, user_text, options):
            leases.append(gpu_lease.lease_id)
            return {"text": "WORTH: PARTLY. It helped.", "model": "m"}

        async def run_turn(req):
            turns.append(req)
            leases.append(req.gpu_lease.lease_id)
            n = int(req.source_tag.rsplit("_", 1)[1])
            rec, _ = core.write_answer(tmp_path, day, n, worth="NO", why="x", changed="x", rests="nothing", differently="x")
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, ok=True, text=f"look-back {n} saved {rec.answer_id}")

        rt.runner._call_verb_reply, rt.runner._run_turn = ask, run_turn
        run_id = look_back_run_id(day)
        req = DurableRunRequestV1.model_validate({
            "run_id": run_id, "workflow": "look_back.daily", "correlation_id": "trace-lb",
            "brief": {"look_back": "look_back.daily", "day": day.isoformat(), "items": 2, "timeout_sec": 120},
            "admission": {"resource": "llm.route.agent", "preferred_lane": "agent", "priority": "background"}})
        assert (await rt.submit(req))["workflow_kind"] == "look_back.daily"
        row = await drive_until_terminal(rt, store, run_id)
        assert row["terminal"] == "completed" and len(turns) == 2
        assert set(leases) <= {h["lease_id"] for h in gpu.leases(holder="durable-runs:" + run_id, kind="hold")} and len(set(leases)) == 1
        view = (await rt.status(run_id))["look_back"]
        assert view["outcome"] == "complete" and view["next_step"] is None and set(view["answer_ids"]) == {"1", "2"}
        done = next(e for e in await store.history(run_id) if e["event"] == "run.completed")
        assert done["detail"]["line"] == "look_back" and done["detail"]["turns"] == 2 and "It helped" not in str(done["detail"])
        acts = [m for k, m in rt.runner.events if k == "grammar.event.v1" and m.act.object_ref == f"durable_run:{run_id}"]
        assert [a.act.actor for a in acts] == ["durable.look_back"] * 2
        await rt.close()
    asyncio.run(with_database(scenario))
