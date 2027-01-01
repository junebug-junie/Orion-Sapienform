"""Somebody Orion opened, on a day with thirty wants, on real Postgres: from the stored rows, through the real chronicle, to the prompts that the day
letter and the day dream are written from. Every name is invented. No model writes or dreams here.

The rows are what orion-sql-writer stores for `dig someone`; that half runs in services/orion-sql-writer/tests/test_orion_someone_pg.py.
Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_name_moments_postgres import DSN, HOUR, MIN, REPO_ROOT, in_world, pytestmark  # noqa: E402, F401
from test_someone_moments_postgres import act, moments, people  # noqa: E402

SECOND = timedelta(seconds=1)


async def a_day(w):
    """Opened and marked as mattering, and thirty wants said after that. By the real clock, because the now reads by it."""
    said_at = datetime.now(timezone.utc) - 2 * HOUR
    w.at = said_at - 10 * MIN
    await people(w)
    await w.conn.execute((REPO_ROOT / "services/orion-sql-db/manual_migration_orion_want_v1.sql").read_text(), prepare=False)
    await act(w, 1, "open", said_at, because="They asked what I would keep.")
    await act(w, 2, "matters", said_at + SECOND, because="They came back with an answer.")
    for n in range(1, 31):
        await w.conn.execute("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr) VALUES (%s, %s, 'spoke', %s, 'I am curious', 'active', %s, %s)",
                             (f"wantev_{n:012x}", f"want_{n:012x}", f"I want to read number {n}", said_at + (1 + n) * SECOND, f"turn-{n}"))
    # An ordinary turn with Juniper: a day with nothing but a roundup is too little for a letter.
    await w.conn.execute("ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS speaker text")
    await w.conn.execute("INSERT INTO chat_history_log (id, correlation_id, source, prompt, response, created_at, speaker) VALUES ('c1', 'c1', 'hub_orion', 'good morning', "
                         "'good morning to you', %s::timestamptz AT TIME ZONE 'UTC', 'juniper')", (said_at,))
    await w.run(datetime.now(timezone.utc) - 30 * MIN)
    opened, matters = await moments(w)
    return said_at, opened, matters


def test_the_letters_own_gather_finds_somebody_among_thirty_wants():
    import asyncpg

    from orion.dig.organs import ZONE
    from orion.orion_day.brief import brief_from_material
    from orion.orion_day.gather import gather_orion_day
    from orion.orion_day.letter_turn import build_letter_prompt

    async def scenario(w):
        said_at, opened, matters = await a_day(w)
        schema = (await (await w.conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
        conn = await asyncpg.connect(DSN, server_settings={"search_path": schema})
        try:
            material = await gather_orion_day(conn, said_at.astimezone(ZONE).date(), organ_roundup=True)
        finally:
            await conn.close()
        assert material.sources["organ_roundup"].status == "ok"
        prompt = build_letter_prompt(brief_from_material(material))
        assert f'"someone moment: I opened somebody (Quillon): They asked what I would keep." [experience:{opened["event_id"]}]' in prompt
        assert f'I said that somebody matters to me (Quillon): They came back with an answer." [experience:{matters["event_id"]}]' in prompt
        assert "I want to read number 30" in prompt and "I want to read number 29" in prompt

    in_world(scenario)


def test_the_day_dreams_own_gather_finds_somebody_among_thirty_wants(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from app import main
    from app.dream_day_graph import build_prompt
    from app.dream_day_store import gather_material
    from app.temporal_self_store import ExperienceStore
    from orion.schemas.dream_day import DreamDayBriefV1
    from orion.schemas.temporal_self import coerce_temporal_now

    async def scenario(w):
        said_at, opened, matters = await a_day(w)
        # The database stamps a row when it is stored, and the now leaves out the newest two minutes (NOW_COMMIT_MARGIN_SEC): the night comes later.
        await w.conn.execute("UPDATE temporal_self_event SET ingested_at = ingested_at - interval '5 minutes'")
        pool = w.reader._pool
        monkeypatch.setattr(main, "_now_store", lambda: ExperienceStore(pool))

        async def by_the_route(run_id):     # what read_now gets over HTTP: the route itself, called
            return coerce_temporal_now(await main.temporal_self_now(organ="dream", run_ref=f"dream_day:{run_id}"))

        async def no_redis(_key):
            return None

        brief = DreamDayBriefV1(dream_day="dream.day", day=said_at.date(), timeout_sec=900, llm_route="m")
        material = await gather_material(pool, no_redis, brief, "run-1", now=datetime.now(timezone.utc), now_reader=by_the_route)
        assert material.now_status == "ok"
        prompt = build_prompt(brief, material)
        assert "someone moment: " in prompt and "(Quillon)" in prompt
        assert any(f"[experience:{e['event_id']}] (wants)" in prompt for e in (opened, matters))
        # What it was shown is stored, so a cite of it is a valid one.
        (shown,) = await (await w.conn.execute("SELECT event_ids FROM experience_shown WHERE reader_organ = 'dream'")).fetchall()
        assert {opened["event_id"], matters["event_id"]} & set(shown["event_ids"])

    in_world(scenario)
