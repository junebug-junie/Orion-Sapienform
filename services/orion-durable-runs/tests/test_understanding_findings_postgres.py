"""UNDERSTANDING_FINDINGS_ENABLED (issue #5744): on, the picture may rest on what an explorer found, in words. Off, nothing changes."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_understanding_run_postgres import run
from understanding_world import MINUTE, ROOT, Model, add_event, add_turn, brief, bus, claim, make_tables, now_utc, rows

from app import understanding_store as store_mod
from app.settings import Settings
from orion.schemas.understanding import UnderstandingRunBriefV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
A, B, C = (f"memory_episode:{i}1111111-1111-1111-1111-111111111111" for i in range(1, 4))
SENTENCE = 'the memory "The fan rattles" and the memory "The house was quiet" are joined through the memory "Juniper oiled the fan", by 1 separate stored link'


def switch(monkeypatch, on):
    monkeypatch.setattr(store_mod, "findings_on", on)


def boot(pool, saver, store, gpu, model, **settings):
    rt = runtime(pool, saver, store, gpu=gpu, **settings)
    rt.runner._bus, rt.runner._call_verb_reply = bus(), model
    return rt


async def world(pool, *, findings=True):
    await make_tables(pool)
    await add_explored(pool, findings=findings)


async def add_explored(pool, *, findings=True):
    async with pool.connection() as conn:
        await conn.execute("ALTER TABLE episode_memory ADD COLUMN status text NOT NULL DEFAULT 'active'")
        for ref, words in ((A, "The fan rattles"), (B, "Juniper oiled the fan"), (C, "The house was quiet")):
            await conn.execute("INSERT INTO episode_memory (memory_id, statement) VALUES (%s, %s)", (ref.split(":")[1], words))
        if findings:
            await conn.execute("CREATE TABLE exploration_finding (finding_id text PRIMARY KEY, kind text, things text[], evidence_refs text[], "
                               "measure float8, measure_json jsonb NOT NULL DEFAULT '{}')")


async def find(pool, name, things, *, at, kind="connection"):
    await rows(pool, "INSERT INTO exploration_finding VALUES (%s, %s, %s, %s, 1) RETURNING finding_id", (name, kind, things, things))
    # The chronicle's label is ids, as orion-explorer writes it.
    await add_event(pool, f"exploration_finding:{name}", "exploration_finding", f"{things[0]} and {things[-1]} are joined through {things[1]}", at=at)


async def gathered(pool, trigger, at):
    got = await store_mod.gather_run(pool, bus().redis.get, UnderstandingRunBriefV1.model_validate(brief(trigger, at)), "r", now=now_utc())
    return got["shown"]


def test_on_a_claim_cites_a_finding_and_off_again_it_leaves_the_picture(monkeypatch):
    async def scenario(pool, saver, store):
        await world(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        await find(pool, "f1", [A, B, C], at=t - 40 * MINUTE)
        turn = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        switch(monkeypatch, False)
        model = Model()
        rt = boot(pool, saver, store, gpu, model, UNDERSTANDING_FINDINGS_ENABLED=True)
        assert store_mod.findings_on, "the service's setting reaches every reader"
        shown = await gathered(pool, turn, t - 30 * MINUTE)
        handle = {event: h for h, event in shown["events"].items()}
        model.answers = [{"claims": [claim("The fan and the quiet house belong together.", handle["exploration_finding:f1"]), claim(claim()["text"], handle[turn])]}]
        assert await run(rt, store, "mind-understanding-1", turn, t - 30 * MINUTE) == "completed"
        [asked] = model.calls
        assert f"exploration finding: {SENTENCE}" in asked.prompt and "memory_episode:" not in asked.prompt
        [cited] = [c for r in await rows(pool, "SELECT citations_json FROM understanding_claim") for c in r["citations_json"]
                   if c["source_kind"] == "exploration_finding"]
        assert cited["event_id"] == "exploration_finding:f1" and "The fan rattles" in cited["label"]

        await rt.close()
        rt = boot(pool, saver, store, gpu, model)
        assert not store_mod.findings_on
        second = await add_turn(pool, "t2", at=now_utc(), message="Did you hear the fan?", reply="Yes, it rattles.")
        model.answers = [{"claims": [claim("Juniper asked again about the fan tonight.", "E1")]}]
        assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
        async with pool.connection() as conn:
            _, picture = await store_mod.read_picture(conn)
        assert picture and "exploration_finding" not in str(picture)
        await rt.close()
    asyncio.run(with_database(scenario))


def test_off_nothing_is_read_and_the_prompt_is_the_one_without_the_finding(monkeypatch):
    async def scenario(pool, saver, store):
        await world(pool)
        t = now_utc()
        turn = await add_turn(pool, "t1", at=t - 30 * MINUTE)

        async def never(*_a, **_k):
            raise AssertionError("the switch is off")
        switch(monkeypatch, False)
        before = await gathered(pool, turn, t - 30 * MINUTE)
        await find(pool, "f1", [A, B, C], at=t - 40 * MINUTE)
        monkeypatch.setattr(store_mod, "read_findings", never)
        after = await gathered(pool, turn, t - 30 * MINUTE)
        assert after["prompt"] == before["prompt"] and "fan noise" in after["prompt"]
    asyncio.run(with_database(scenario))


def test_a_finding_without_words_supports_nothing_and_the_log_says_why_without_its_words(monkeypatch, caplog):
    async def scenario(pool, saver, store):
        await world(pool)
        t = now_utc()
        await rows(pool, "UPDATE episode_memory SET status = 'superseded' WHERE memory_id = %s RETURNING memory_id", (A.split(":")[1],))
        await find(pool, "old", [A, B, C], at=t)
        await find(pool, "gone", [B, C, "memory_episode:" + str(uuid4())], at=t)
        await find(pool, "good", [B, C, "want:none"], at=t, kind="contradiction")
        switch(monkeypatch, True)
        async with pool.connection() as conn:
            events, bodies = await store_mod.read_events(conn, [f"exploration_finding:{n}" for n in ("old", "gone", "good")])
        why = {k.split(":")[1]: v["why"] for k, v in bodies.items()}
        assert why["old"] == f"replaced: {A}" and why["gone"].endswith("not_found") and why["good"].startswith("no_words: want:none: unread")
        assert not any(b["words"] for b in bodies.values()) and len(events) == 3
        [line] = [r.getMessage() for r in caplog.records if "without_words" in r.getMessage()]
        assert "'replaced': 1" in line and "'no_words': 2" in line and "fan" not in line
    with caplog.at_level("INFO"):
        asyncio.run(with_database(scenario))


def test_the_readmes_query_counts_the_verdicts_on_claims_that_cite_a_named_finding_apart():
    import re
    text = (ROOT / "services/orion-durable-runs/README.md").read_text()
    [query] = [q for q in re.findall(r"```sql\n(.*?)\n```", text, re.S) if "understanding_version_grade" in q and "exploration_finding" in q]

    async def scenario(pool, saver, store):
        await world(pool)
        t = now_utc()
        await find(pool, "plain", [A, B, C], at=t)
        await find(pool, "named", [A, "prior:self:sleeps-badly", C], at=t)

        async def version(name, claims, graded, thrown_out=False):
            await rows(pool, "INSERT INTO understanding_version (version_id, created_at, trigger_kind, trigger_ref, model_id, route, elapsed_ms) "
                             "VALUES (%s, %s, 'chat_turn', 't', 'm', 'r', 1) RETURNING version_id", (name, t))
            for claim_id, events in claims.items():
                cited = json.dumps([{"event_id": e, "source_kind": e.split(":")[0]} for e in events])
                await rows(pool, "INSERT INTO understanding_claim (claim_id, version_id, claim_text, citations_json, created_at) "
                                 "VALUES (%s, %s, 'words', %s::jsonb, %s) RETURNING claim_id", (claim_id, name, cited, t))
            if graded:
                await rows(pool, "INSERT INTO understanding_version_grade (grade_event_id, version_id, grade_status, producer_model_id, grade_summary, "
                                 "recorded_at) VALUES (%s, %s, 'graded', 'm', %s::jsonb, %s) RETURNING version_id",
                           (name, name, json.dumps({"claims": {c: {"verdict": v} for c, v in graded.items()}}), t))
            if thrown_out:      # a second row, and the graded one stays (UnderstandingGrader._throw_out)
                await rows(pool, "INSERT INTO understanding_version_grade (grade_event_id, version_id, grade_status, producer_model_id, grade_summary, "
                                 "recorded_at, thrown_out) VALUES (%s, %s, 'thrown_out', 'm', '{}'::jsonb, %s, true) RETURNING version_id",
                           (name + "-out", name, t))
        await version("v1", {"c1": ["exploration_finding:named", "exploration_finding:plain"], "c2": ["exploration_finding:plain", "chat_turn:t"], "c3": ["chat_turn:t"]},
                      {"c1": "not_supported", "c2": "supported", "c3": "supported"})
        await version("v2", {"c4": ["exploration_finding:named"]}, None)
        await version("v3", {"c5": ["exploration_finding:plain"]}, {"c5": "supported"}, thrown_out=True)
        got = await rows(pool, query)
        assert [(r["named"], r["only_findings"], r["verdict"], r["n"]) for r in got] == [
            (False, False, "supported", 1), (False, True, "thrown_out", 1), (True, True, "not_checked", 1), (True, True, "not_supported", 1)]
    asyncio.run(with_database(scenario))


def test_no_table_of_findings_costs_only_the_findings_and_a_lost_database_fails_the_run(monkeypatch):
    async def scenario(pool, saver, store):
        await world(pool, findings=False)
        t = now_utc()
        turn = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        await add_event(pool, "exploration_finding:f1", "exploration_finding", "ids only", at=t - 40 * MINUTE)
        switch(monkeypatch, True)
        got = await gathered(pool, turn, t - 30 * MINUTE)
        assert "fan noise" in got["prompt"] and "exploration finding" not in got["prompt"]

        async def lost(read, *_a, **_k):
            try:
                await read("SELECT pg_sleep(1)", {})
            except psycopg.Error:
                pass        # as read_words does
            return {}
        async with pool.connection() as conn:
            await conn.execute("CREATE TABLE exploration_finding AS SELECT 'f1' AS finding_id, 'gap' AS kind, '{}'::text[] AS things, "
                               "'{}'::text[] AS evidence_refs, 1.0 AS measure, '{}'::jsonb AS measure_json")
        monkeypatch.setattr(store_mod, "read_finding_words", lost)
        async with pool.connection() as conn:
            await conn.execute("SET statement_timeout = 50")
            with pytest.raises(psycopg.OperationalError):
                await store_mod.read_events(conn, ["exploration_finding:f1"])
            await conn.execute("RESET statement_timeout")
    asyncio.run(with_database(scenario))


def test_the_service_may_read_every_table_the_words_come_from():
    from orion.exploration import words
    role = (ROOT / "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql").read_text()
    import re
    asked = {t for name in dir(words) if name.endswith("_SQL") and isinstance(sql := getattr(words, name), str)
             for t in re.findall(r"FROM ([a-z_]+)", sql)} | {"exploration_finding"}
    assert len(asked) > 7
    for table in asked:
        assert re.search(rf"^GRANT SELECT.* ON public\.{table} TO orion_durable_runs;", role, re.M), table


def test_the_switch_is_off_unless_it_is_set():
    assert Settings.model_fields["understanding_findings_enabled"].default is False
    assert "\nUNDERSTANDING_FINDINGS_ENABLED=false\n" in (ROOT / "services/orion-durable-runs/.env_example").read_text()
