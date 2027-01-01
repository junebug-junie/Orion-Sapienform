"""A small stored world for the mind.understanding tests: the real five tables from the migration, the tables its reads
touch, one saved Prime state, and a model that answers from a list."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[3]
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_understanding_v1.sql"
LATER_MIGRATIONS = [ROOT / "services/orion-sql-db" / name for name in (
    "manual_migration_understanding_v2_expecting.sql", "manual_migration_mind_expectation_v1.sql")]
POOL_MIGRATION = ROOT / "services/orion-sql-db/manual_migration_gpu_pool_v1.sql"
READ_TABLES = """
CREATE TABLE temporal_self_event (event_id text PRIMARY KEY, source_kind text NOT NULL, occurred_at timestamptz NOT NULL,
  ingested_at timestamptz NOT NULL, label text, verdict text, related_refs text[] NOT NULL DEFAULT '{}',
  payload_json jsonb NOT NULL DEFAULT '{}'::jsonb, salience double precision, surprise_nats double precision,
  source_table text, source_ref text, correlation_id text, subject_ref text);
CREATE TABLE temporal_self_arc (arc_id text PRIMARY KEY, kind text, subject_ref text NOT NULL, began_at timestamptz, ended_at timestamptz,
  arc_json jsonb NOT NULL DEFAULT '{}'::jsonb);
CREATE TABLE chat_history_log (id text PRIMARY KEY, prompt text, response text, client_meta jsonb);
CREATE TABLE episode_memory (memory_id uuid PRIMARY KEY, statement text, invalid_at timestamptz);
CREATE TABLE curiosity_run_outcomes (run_id text PRIMARY KEY, per_prior jsonb);
CREATE TABLE world_pulse_read_seed (seed_id text PRIMARY KEY, request_id text, trace_id text);
CREATE TABLE journal_entries (source_ref text, body text, created_at timestamptz);
CREATE TABLE attention_win_offer (win_id text PRIMARY KEY, won_at timestamptz NOT NULL);
"""
PRIME_STATE = {"concerns": [], "last_thought_id": "prime_thought:p1"}


async def make_tables(pool) -> None:
    async with pool.connection() as conn:
        await conn.execute(READ_TABLES, prepare=False)
        await conn.execute(MIGRATION.read_text(), prepare=False)
        await conn.execute(POOL_MIGRATION.read_text(), prepare=False)
        for later in LATER_MIGRATIONS:
            await conn.execute(later.read_text(), prepare=False)


async def add_event(pool, event_id, kind="prime_thought", label=None, *, at, arrived=None, **columns) -> None:
    row = {"event_id": event_id, "source_kind": kind, "occurred_at": at, "ingested_at": arrived or at, "label": label,
           "source_ref": event_id.split(":", 1)[-1], **columns}
    row = {k: Jsonb(v) if isinstance(v, dict) else v for k, v in row.items()}
    async with pool.connection() as conn:
        await conn.execute(f"INSERT INTO temporal_self_event ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})",
                           tuple(row.values()))


async def add_turn(pool, name, *, at, message="Can you look at the fan noise tonight?", reply="I will listen for it.",
                   arrived=None, speaker="juniper") -> str:
    async with pool.connection() as conn:
        await conn.execute("INSERT INTO chat_history_log VALUES (%s, %s, %s)", (name, message, reply))
    await add_event(pool, f"chat_turn:{name}", "chat_turn", at=at, arrived=arrived, payload_json={"speaker": speaker})
    return f"chat_turn:{name}"


async def rows(pool, sql, params=()):
    async with pool.connection() as conn:
        return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


async def counts(pool) -> dict:
    return {t: (await rows(pool, f"SELECT count(*) AS n FROM {t}"))[0]["n"]
            for t in ("understanding_version", "understanding_claim", "understanding_miss", "temporal_self_event")}


class Redis:
    def __init__(self, **values):
        self.values = values

    async def get(self, key):
        return self.values.get(key)


def bus(state=PRIME_STATE):
    return SimpleNamespace(redis=Redis(**{"orion:prime:state": json.dumps(state) if state is not None else None}))


class Model:
    """runner._call_verb_reply. Each answer: a dict (sent as JSON), a string, or an exception to raise."""

    def __init__(self, *answers, name="qwen-9b"):
        self.answers, self.name, self.calls = list(answers), name, []

    async def __call__(self, verb, metadata, llm_route, **kwargs):
        self.calls.append(SimpleNamespace(verb=verb, prompt=metadata.get("understanding_prompt") or metadata.get("expecting_prompt"), route=llm_route, **kwargs))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return {"text": answer if isinstance(answer, str) else json.dumps(answer), "model": self.name}


def claim(text="Juniper asked me to listen for the fan, and I have not done it yet.", *evidence, **more):
    return {"text": text, "evidence": list(evidence) or ["E1"], **more}


def brief(trigger_ref, trigger_at, **changes) -> dict:
    return {"understanding": "mind.understanding", "trigger_kind": "chat_turn", "trigger_ref": trigger_ref,
            "trigger_at": trigger_at.isoformat(), "timeout_sec": 60, **changes}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


MINUTE = timedelta(minutes=1)
