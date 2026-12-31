"""The way round, 6b, in the standing picture's run: a linked event from before the window gets a seat, a blind half's kinds do not, and the
showing is stored only for a run whose model was asked. Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, with_database
from test_understanding_findings_postgres import boot
from test_understanding_run_postgres import run
from understanding_world import MINUTE, ROOT, Model, add_event, add_turn, claim, make_tables, now_utc, rows

from app import way_round_store
from app.settings import Settings

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
SQL = ROOT / "services/orion-sql-db"
DAY = timedelta(days=1)


async def world(pool):
    await make_tables(pool)
    async with pool.connection() as conn:
        await conn.execute("CREATE TABLE orion_project (project_id text); ALTER TABLE curiosity_run_outcomes ADD COLUMN completed_at timestamptz;"
                           " CREATE TABLE curiosity_finding_bet (run_id text, prior_ids text[], placed_at timestamptz);"
                           " CREATE TABLE experience_shown (shown_id text PRIMARY KEY, reader_organ text NOT NULL, reader_run_ref text, event_ids text[] NOT NULL,"
                           " since timestamptz NOT NULL, shown_at timestamptz NOT NULL, advances_cursor boolean NOT NULL DEFAULT true, closed_at timestamptz)", prepare=False)
        for name in ("orion_want_v1", "orion_want_life_v1", "orion_need_reach_v1", "orion_pursuit_v1", "way_round_seats_v1", "mind_answer_v1"):
            await conn.execute((SQL / f"manual_migration_{name}.sql").read_text(), prepare=False)


async def two_runs(pool, saver, store, *, quiet_third=False, **settings):
    """The first run makes a claim. Then a result about it comes in, and the second run looks."""
    await world(pool)
    gpu, t0 = await InProcessPool().boot(), now_utc()
    model = Model({"claims": [claim()]}, {"claims": [claim()]}, {"claims": [claim()]})
    rt = boot(pool, saver, store, gpu, model, **settings)
    first = await add_turn(pool, "t1", at=t0 - 30 * MINUTE)
    assert await run(rt, store, "mind-understanding-1", first, t0 - 30 * MINUTE) == "completed"
    [c] = await rows(pool, "SELECT claim_id FROM understanding_claim")
    ref = f"understanding_claim:{c['claim_id']}"
    # Both are older than the second run's window. The feeling is one half of a comparison, so no link may bring it in.
    await add_event(pool, "chat_turn:old", "chat_turn", at=t0 - DAY, related_refs=[ref], payload_json={"speaker": "juniper"})
    async with pool.connection() as conn:
        await conn.execute("INSERT INTO chat_history_log VALUES ('old', 'The kettle clicks at noon.', 'Noted.')")
    await add_event(pool, "feeling_transition:x", "feeling_transition", "feeling onset", at=t0 - DAY, related_refs=[ref],
                    payload_json={"kind": "onset", "valence": -0.55, "activation": 0.21, "causes": []})
    second = await add_turn(pool, "t2", at=now_utc(), message="Did you hear the fan?", reply="Yes, it rattles.")
    assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
    prompt = model.calls[-1].prompt
    if quiet_third:  # nothing happened since, and the old linked row may still sit
        assert await run(rt, store, "mind-understanding-3", second, now_utc()) == "completed"
        assert len(model.calls) == 2, "a row that only a link brought in is no reason to ask the model"
    await rt.close()
    return ref, prompt


def test_off_the_run_reads_and_stores_nothing_of_it(monkeypatch):
    async def never(*_, **__):
        raise AssertionError("read while off")

    monkeypatch.setattr(way_round_store.WayRoundStore, "linked", never)
    assert Settings.model_fields["way_round_seats_enabled"].default is False

    async def scenario(pool, saver, store):
        _, prompt = await two_runs(pool, saver, store)
        assert "kettle" not in prompt and await rows(pool, "SELECT 1 FROM experience_shown WHERE about_seats IS NOT NULL") == []
    asyncio.run(with_database(scenario))


def test_what_happened_to_a_claim_gets_a_seat_and_the_showing_is_stored():
    async def scenario(pool, saver, store):
        ref, prompt = await two_runs(pool, saver, store, WAY_ROUND_SEATS_ENABLED=True, FEELING_UNDERSTANDING_ENABLED=True)
        assert "The kettle clicks at noon." in prompt.split("New events:")[1] and "valence=-0.55" not in prompt
        [shown] = await rows(pool, "SELECT * FROM experience_shown WHERE about_seats IS NOT NULL")
        assert shown["shown_id"] == "understanding:mind-understanding-2" and shown["about_seats"] == {"chat_turn:old": [ref]}
        assert shown["closed_at"] is not None and not shown["advances_cursor"] and "chat_turn:old" in shown["event_ids"]
    asyncio.run(with_database(scenario))


def test_a_linked_row_alone_makes_no_quiet_run_ask():
    async def scenario(pool, saver, store):
        await two_runs(pool, saver, store, quiet_third=True, WAY_ROUND_SEATS_ENABLED=True)
    asyncio.run(with_database(scenario))
