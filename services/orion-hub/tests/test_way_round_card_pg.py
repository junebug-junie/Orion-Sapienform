"""The reads of the card "What came back" and of ``dig round`` (orion/way_round/trips.py) on a real Postgres, with the real migrations.
Skipped without ORION_TEST_PG_URI (a throwaway database: the test makes and drops its own schemas). Every sentence is invented."""
from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from orion.curiosity.last_words import change_id
from orion.mind_answer import COLUMNS
from orion.way_round import trips as T
from scripts.way_round_routes import read_page

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
SQL_DB = Path(__file__).resolve().parents[3] / "services/orion-sql-db"
VIEW = Path(__file__).resolve().parents[3] / "scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql"
MIGRATIONS = ("temporal_self_event_v1", "experience_now_v1", "experience_shown_closed_v1", "curiosity_finding_bet_v1", "curiosity_finding_bet_v2_prior_links",
              "prediction_turn_self_bet_v1", "prediction_turn_self_bet_reference_v1", "mind_expectation_v1", "understanding_v1", "understanding_v2_expecting",
              "orion_pursuit_v1", "worldview_last_words_v1", "mind_change_v1", "mind_answer_v1", "way_round_seats_v1")
NOW = datetime.now(timezone.utc)
TEA = "prior:self:tea:cools"


def ago(hours):
    return NOW - timedelta(hours=hours)


async def put(pool, table, **row):
    """One row. NOT NULL columns that the test does not care about get a plain value of their type."""
    for c in await pool.fetch("SELECT column_name AS n, udt_name AS t FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = $1 "
                              "AND is_nullable = 'NO' AND column_default IS NULL", table):
        plain = {"text": "x", "varchar": "x", "int4": 20, "int8": 20, "float8": 0.6, "float4": 0.6, "bool": True, "timestamptz": ago(48), "_text": [], "jsonb": "{}"}
        row.setdefault(c["n"], plain[c["t"]])
    await pool.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join(f'${i}' for i in range(1, len(row) + 1))})", *row.values())


def with_pool(play):
    async def go():
        asyncpg = pytest.importorskip("asyncpg")
        schema, scope = "way_round_card_" + uuid4().hex[:10], "way_round_scope_" + uuid4().hex[:10]
        admin = await asyncpg.connect(DSN)
        await admin.execute(f'CREATE SCHEMA "{schema}"; CREATE SCHEMA "{scope}"')
        try:
            pool = await asyncpg.create_pool(DSN, min_size=1, max_size=3, server_settings={"search_path": schema})
            try:
                await pool.execute("CREATE TABLE orion_want_touch_mark (mark_id text); CREATE TABLE world_pulse_read_seed (seed_id text PRIMARY KEY)")
                await pool.execute((SQL_DB / "manual_migration_reading_resonance.sql").read_text())
                for name in MIGRATIONS:
                    await pool.execute((SQL_DB / f"manual_migration_{name}.sql").read_text().replace("CONCURRENTLY", ""))  # one batch is one transaction
                await play(pool, scope)
            finally:
                await pool.close()
        finally:
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE; DROP SCHEMA "{scope}" CASCADE')
            await admin.close()

    asyncio.run(go())


async def world(pool):
    async def answered(source, about, word, *, n=1, hours=5.0, run="run1", **more):
        row = {"answer_id": uuid4().hex, "source_ref": source, "about_ref": about, "run_id": run, "shown_count": n, "answer": word, "reason": "",
               "pursue": False, "pursuit_id": None, "pursue_refused": None, "answered_at": ago(hours), **more}
        assert set(row) == set(COLUMNS)
        await put(pool, "mind_answer", **row)

    async def bet(run, hours, status="not_happened", p=0.8):
        await put(pool, "curiosity_finding_bet", run_id=run, line="investigate", status="placed", placed_at=ago(90), observable="SELECT 1", expected_op=">", expected_a=5.0,
                  deadline=ago(hours), stated_p=p, why="Tea cools in a thin cup.", prior_ids=["self:tea:cools"])
        await put(pool, "prediction_turn_self_bet", bet_id=f"curiosity.finding:{run}", correlation_id=f"finding:{run}", faculty="curiosity.finding", claim_kind="probability",
                  caller="curiosity", stated_p=p, coverage=0.8, observed=3.0, status=status, settled_at=ago(hours))

    # the whole way round: a lost bet, a seat, an answer, a pursuit, new words and a reason that came later
    await bet("lost", 20)
    await bet("half", 20, p=0.5)
    await bet("won", 20, status="happened")
    await answered("curiosity_finding_bet:lost", TEA, "change", reason="I was wrong about the cup.", pursue=True, pursuit_id="pursuit_aaaaaaaaaaaa")
    await put(pool, "orion_pursuit", pursuit_id="pursuit_aaaaaaaaaaaa", words="Weigh the cup.", about="question", why="x", state="open", state_at=ago(5), opened_at=ago(5))
    old = {"node_key": TEA, "words_sha": "a", "status": "open", "seen_at": ago(6)}
    changed = change_id(TEA, {**old, "gone_at": None}, {**old, "words_sha": "b"})
    await put(pool, "mind_change", change_id=changed, node_key=TEA, kind="words", old_words="Tea cools fast.", new_words="Tea cools slowly.", made_by="run",
              run_id="run1", between_from=ago(6), between_to=ago(5))
    await put(pool, "mind_change", change_id="other", node_key=TEA, kind="words", old_words="x", new_words="Not from this run.", made_by="run",
              run_id="run9", between_from=ago(6), between_to=ago(5))
    await put(pool, "mind_change", change_id="later", node_key=TEA, kind="reason_added", reason="The cup was thick.", made_by="orion_dig",
              between_from=ago(4), between_to=ago(4), event_ids=[f"mind_change:{changed}"])
    await put(pool, "worldview_last_words", node_key=TEA, label="Prior", node_id="self:tea:cools", words="Tea cools slowly.", seen_at=ago(1))
    seat = json.dumps({"finding_bet:curiosity.finding:lost": [TEA]})
    await put(pool, "experience_shown", shown_id="s1", reader_organ="prime", reader_run_ref="thought-secret", event_ids=["e"], shown_at=ago(18), closed_at=ago(18), about_seats=seat)
    await put(pool, "experience_shown", shown_id="s2", reader_organ="dream", reader_run_ref="never-closed", event_ids=["e"], shown_at=ago(17), about_seats=seat)
    await put(pool, "experience_shown", shown_id="s3", reader_organ="curiosity", reader_run_ref="drawn", event_ids=["e"], shown_at=ago(16), closed_at=ago(16), about_seats=seat)
    # a wrong guess that nobody asked about, one of the other half, and one with too few cases
    for ref, with_picture, usual_n in (("g1", True, 20), ("g2", False, 20), ("g3", True, 3)):
        await put(pool, "mind_expectation", expectation_id=ref, run_id=ref, root_claim_ids=["c1"] if with_picture else [], claim_ids=["c1"] if with_picture else [], item_text="a made-up thing", word="more", why="The kettle was on.",
                  with_picture=with_picture, usual_n=usual_n, usual=0.5, stated=0.7, deadline=ago(30), opened_at=ago(60), placed_at=ago(60))
        await put(pool, "mind_expectation_result", expectation_id=ref, result="did_not_happen", weight=-0.5, surprise_nats=1.0, settled_at=ago(30), seen_ref="x")
    # an article, asked about twice
    for ref, accepted in (("a1", True), ("a2", False)):
        await pool.execute("INSERT INTO world_pulse_read_seed VALUES ($1)", f"seed-{ref}")
        await pool.execute("INSERT INTO reading_resonance (seed_id, run_id, request_json, created_at, submitted_at, result_json, completed_at) VALUES ($1, $2, '{}', $3, $3, $4, $3)",
                           f"seed-{ref}", f"resonance-{ref}", ago(40), json.dumps({"resonance_id": ref, "check": {"accepted": accepted, "decision": "worth_a_note", "reasons": []},
                                                                                  "judgment": {"bears_on_prior": "strains", "strained_prior_id": "cup", "decision": "worth_a_note"}}))
    await answered("reading_resonance:a1", "prior:cup", "not_answered", hours=9, run="run2")
    await answered("reading_resonance:a1", "prior:cup", "not_answered", n=2, hours=8, run="run3")
    # was it worth doing, answered: only the asking may show
    await answered("act:secret-act", "act:secret-act", "not_answered", hours=7, run="thought1")
    await answered("act:secret-act", "act:secret-act", "let_go", n=2, hours=6, run="thought2", reason="A held back reason.")


def test_the_real_tables_give_each_trip_and_hold_back_what_is_held_back():
    async def play(pool, scope):
        await world(pool)
        body = await read_page(pool, now=NOW)
        assert body["unread"] == []
        by = {t["id"].partition("|")[0]: {p["title"]: p["lines"] for p in t["parts"]} for t in body["trips"]}
        assert set(by) == {"curiosity_finding_bet:lost", "mind_expectation:g1", "reading_resonance:a1", "asked"}
        assert len(body["trips"]) == 4                       # the act's own answers are not read: they would be trips of their own
        whole = by["curiosity_finding_bet:lost"]
        assert 'The belief it is about: "Tea cools fast."' in whole["What happened"] and whole["The answer"] == ["Change.", 'Why: "I was wrong about the cup."']
        assert len(whole["Where it went"]) == 2 and whole["Where it went"][0].startswith("Prime gave it a seat")      # the showing that never closed is none
        assert whole["Going after it"] == ['A pursuit was opened, and it is going on: "Weigh the cup."']
        assert whole["What changed"] == ['Changed a belief. Before: "Tea cools fast." Now: "Tea cools slowly." Why: The cup was thick.']
        assert body["status"] == "Newest first."
        assert by["mind_expectation:g1"]["Where it stopped"] == ["It stopped where it began: it was not asked about."]
        assert by["reading_resonance:a1"]["The answer"] == ["No answer, shown twice."]
        text = json.dumps(body)
        for word in ("secret", "held back reason", "let_go", "Let go", "never-closed", "thought", "Curiosity gave", "Not from this run"):
            assert word not in text, word
        asked = next(t for t in body["trips"] if t["id"].startswith("asked|"))
        assert ago(7).isoformat()[:19] in asked["id"]            # the first asking, and no sign of a second
    with_pool(play)


def test_the_view_that_orion_reads_gives_the_same_articles():
    async def play(pool, scope):
        await world(pool)
        view = re.search(r"CREATE OR REPLACE VIEW orion_scope\.reading_comparison AS.*?;\n", VIEW.read_text(), re.S).group(0)
        await pool.execute(view.replace("orion_scope.", f'"{scope}".').replace("public.reading_resonance", "reading_resonance"))
        mine = T.parsed(await pool.fetch(T.first_reads(for_orion=True)["articles"].replace("orion_scope.", f'"{scope}".')))
        hub = T.parsed(await pool.fetch(T.first_reads()["articles"]))
        assert mine == hub and [r["resonance_id"] for r in hub] == ["a1"]
    with_pool(play)


def test_before_any_migration_of_the_way_round_the_page_says_what_it_could_not_read():
    async def play(pool, scope):
        await world(pool)
        await pool.execute("DROP TABLE mind_answer, mind_change, worldview_last_words; ALTER TABLE experience_shown DROP COLUMN about_seats")
        body = await read_page(pool, now=NOW)
        assert body["unread"] == ["answers", "asked_acts", "beliefs", "seats"] and "Nothing has gone" not in body["status"] and len(body["trips"]) == 3
    with_pool(play)
