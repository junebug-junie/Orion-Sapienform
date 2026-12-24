"""A lost bet comes back to its belief, in real SQL: place with a link, grade, show, mark once, count held and lost.
Skipped without ORION_TEST_PG_URI (a throwaway database: the run creates and drops its own schema). CI runs it in
.github/workflows/self-question-door-tests.yml."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

import scripts.curiosity_finding_bets as fbets
from orion.curiosity.worldview import LIVE_PRIOR_IDS_CYPHER, select_priors

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

SQL = Path(__file__).resolve().parents[2] / "orion-sql-db"
MIGRATIONS = ["curiosity_spend_v1", "prediction_turn_self_bet_v1", "curiosity_finding_bet_v1",
              "curiosity_finding_bet_v2_prior_links", "curiosity_finding_bet_v2_prior_links"]   # twice: changes nothing
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


class Graph:
    def __init__(self, named, p):
        self.props = {"bet_observable": "SELECT count(*) FROM chat_history_log", "bet_expected": "> 5",
                      "bet_deadline": "3d", "bet_stated_p": p, "bet_why": "why", "bet_prior_ids": named}

    def query(self, cypher):
        return [{"prior_id": "b.one"}, {"prior_id": "b.two"}] if cypher == LIVE_PRIOR_IDS_CYPHER else [self.props]


def beliefs(tested_at):
    return [{"prior_id": i, "claim": i, "confidence": 0.9, "status": "supported", "times_tested": 1, "formed_from": "",
             "last_tested_at": int(tested_at.timestamp() * 1000)} for i in ("b.one", "b.two", "b.three")]


@pytest.mark.asyncio
async def test_a_lost_bet_round_trips() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    schema = "lost_bets_test_" + uuid4().hex[:10]
    admin = await asyncpg.connect(DSN)
    await admin.execute(f'CREATE SCHEMA "{schema}"')
    try:
        pool = await asyncpg.create_pool(DSN, min_size=1, max_size=2, server_settings={"search_path": schema})
        try:
            async with pool.acquire() as conn:
                for m in MIGRATIONS:
                    await conn.execute((SQL / f"manual_migration_{m}.sql").read_text())
            placed = NOW - timedelta(days=4)
            for run, named, p in (("aa1100", "[b.one, b.gone]", 0.85), ("bb2200", "[b.one]", 0.7), ("cc3300", "[b.two]", 0.9),
                                  ("dd4400", None, 0.9)):
                assert (await fbets.place_finding_bet(pool, Graph(named, p), run, "investigate", placed)).placed

            async with pool.acquire() as conn:
                rows = {r["run_id"]: r for r in await conn.fetch("SELECT * FROM curiosity_finding_bet")}
                assert rows["aa1100"]["prior_ids"] == ["b.one"]
                assert rows["aa1100"]["prior_link_reason"] == "not a live belief: b.gone"
                assert rows["dd4400"]["prior_ids"] is None and rows["dd4400"]["prior_link_reason"] is None
                await conn.execute(
                    "INSERT INTO curiosity_run_outcomes (run_id, completed_at, turn_ok, per_prior) "
                    "VALUES ('aa1100', $1, true, $2::jsonb)", placed,
                    json.dumps([{"kind": "tested", "prior_id": "b.one", "before": 0.8, "after": 0.9}]))
                for run, status, seen in (("aa1100", "not_happened", 2.0), ("bb2200", "happened", 9.0),
                                          ("cc3300", "void", None), ("dd4400", "not_happened", 1.0)):
                    await conn.execute(
                        "INSERT INTO prediction_turn_self_bet (bet_id, correlation_id, caller, faculty, claim_kind, "
                        "coverage, placed_at, settled_at, status, observed) VALUES ('curiosity.finding:' || $1, "
                        "'finding:' || $1, 'curiosity', 'curiosity.finding', 'probability', 0.8, $2, $3, $4, $5)",
                        run, placed, NOW - timedelta(days=1), status, seen)

            bets = await fbets.load_belief_bets(pool, NOW)
            assert dict(bets.tally) == {"b.one": "1 held, 1 missed"}      # void and unlinked bets count nowhere
            offered, _, _ = select_priors(beliefs(placed), sample=3, stale_after=0, bets=bets)
            assert offered[0].prior_id == "b.one" and "before that run 0.80, after it 0.90" in offered[0].preview()

            view = SimpleNamespace(live_priors=offered)
            assert await fbets.mark_returned(pool, "ee5500", view, NOW) == ["aa1100"]
            again = await fbets.load_belief_bets(pool, NOW)
            assert [n.shown for n in bets.lost["b.one"] + again.lost["b.one"]] == [False, True]
            await fbets.mark_returned(pool, "ff6600", view, NOW + timedelta(hours=1))     # shown again: the first stays
            async with pool.acquire() as conn:
                got = await conn.fetch("SELECT run_id, returned_run_id, returned_at, returned_prior_ids FROM curiosity_finding_bet "
                                       "WHERE returned_run_id IS NOT NULL")
            assert [tuple(r) for r in got] == [("aa1100", "ee5500", NOW, ["b.one"])]

            tested, _, _ = select_priors(beliefs(NOW), sample=3, stale_after=0, bets=await fbets.load_belief_bets(pool, NOW))
            assert not [p for p in tested if p.lost_bet_note]
        finally:
            await pool.close()
    finally:
        await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await admin.close()
