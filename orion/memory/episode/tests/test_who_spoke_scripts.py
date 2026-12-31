"""The two hand-run scripts that rebuild episodes read who spoke, as the live path does.

scripts/backfill_episode_memory_jul_sep.py, and scripts/restore_missed_turns.py through it. Invented rows only.
The Postgres case needs ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server).
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

import scripts.restore_missed_turns as R
from orion.schemas.said import SPEAKER_ORION, speaker_is_juniper

B = R.B
ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
T0 = datetime(2026, 12, 4, 6, 27)
NOW = datetime(2026, 12, 15, 19, 0, tzinfo=timezone.utc)


def _live_rule():
    src = (B.REPO / "services/orion-sql-writer/app/worker.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "_memory_turn_initiator")
    ns: dict = {"json": json, "Any": object, "SPEAKER_ORION": SPEAKER_ORION, "speaker_is_juniper": speaker_is_juniper}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "worker.py", "exec"), ns)  # noqa: S102
    return ns["_memory_turn_initiator"]


@pytest.mark.parametrize("prompt", ["", "hi"])
@pytest.mark.parametrize("meta", [None, {"unsolicited": True}, {"room_claude": True}])
@pytest.mark.parametrize("origin", [None, "car_clock", "car_voice"])
@pytest.mark.parametrize("speaker", [None, "juniper", "unknown", "orion"])
def test_the_scripts_rule_is_the_live_rule(prompt, meta, origin, speaker):
    assert B.memory_turn_initiator(prompt, meta, origin, speaker) == _live_rule()(prompt, meta, origin, speaker)


def _row(cid, at, speaker, origin=None):
    return {"correlation_id": cid, "session_id": "s", "prompt": "hello", "response": "reply", "created_at": at,
            "client_meta": None, "spark_meta": {}, "turn_origin": origin, "speaker": speaker}


@pytest.mark.parametrize("speaker, counted", [(None, 1), ("juniper", 1), ("unknown", 0)])
def test_a_restored_turn_is_junipers_only_when_the_row_says_so_or_says_nothing(speaker, counted):
    row = _row("a", T0, speaker)
    ep = R.build_episodes([row], [row], now=NOW)[0]
    assert (ep["episode_status"], ep["juniper_turn_count"]) == ("closed", counted)


def test_somebody_elses_prompt_does_not_move_junipers_clock():
    rows = [_row("a", T0, None), _row("b", T0 + timedelta(hours=1), "juniper"),
            _row("c", T0 + timedelta(hours=2), "unknown")]
    assert [t.replace(tzinfo=None) for t in B.session_clocks(rows)["s"]] == [T0, T0 + timedelta(hours=1)]


@pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
def test_every_read_of_the_chat_log_brings_the_speaker():
    import psycopg

    async def main():
        name = f"whospoke_{uuid.uuid4().hex[:10]}"
        dsn = ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}"
        async with await psycopg.AsyncConnection.connect(ADMIN_DSN, autocommit=True) as admin:
            await admin.execute(f'CREATE DATABASE "{name}"')
        try:
            async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
                await conn.execute(
                    "CREATE TABLE chat_history_log (id text, correlation_id text, source text, session_id text, "
                    "prompt text, response text, created_at timestamp, client_meta jsonb, spark_meta jsonb, "
                    "turn_origin text, speaker text)")
                await conn.execute(
                    "INSERT INTO chat_history_log VALUES ('1', 'guest', 'hub_orion', 's', 'hello', 'reply', "
                    "'2026-12-04 06:27', NULL, '{}', 'car_voice', 'unknown')")
            pool = B.OneShotPool(dsn)
            after = {"cutoff": NOW, "ids": ["guest"], "sessions": ["s"], "last": NOW}
            return [await B._fetch(pool, sql, after) for sql in (R.TURNS_SQL, R.CLOCK_SQL, B.TARGETS_SQL)]
        finally:
            async with await psycopg.AsyncConnection.connect(ADMIN_DSN, autocommit=True) as admin:
                await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')

    turns, clock, targets = asyncio.run(main())
    assert R.build_episodes(turns, clock, now=NOW)[0]["juniper_turn_count"] == 0
    assert B.session_clocks(clock) == {}
    assert [r["initiated_by"] for r in B.select_targets(targets, set())[0]] == ["someone_else"]
