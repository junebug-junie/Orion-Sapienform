"""What Orion sets for their own runs, the whole path on real Postgres (issue #3291): ``dig shown set`` -> the bus envelope ->
the act ledger as sql-writer stores it -> Hub's copy -> ``orion_shown_choice`` -> the prompt of a run. Nothing had ever gone this
way live when it was built: no act with verb ``regulate`` was on the ledger. Only Redis itself is left out. Made-up words only.

Opt-in like the other DB tests: set ORION_SQL_WRITER_TEST_DATABASE_URI to a scratch database.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.db import Base
from app.models.grammar_trace import GrammarActSQL, GrammarEventSQL, GrammarTraceSQL
from orion.core.bus.codec import OrionCodec
from orion.curiosity.kickoff_prompt import build_kickoff_prompt
from orion.curiosity.shown import CHOICE_ACTOR, CHOICE_ROWS_IN_USE_SQL, HEADER, READING_SQL, end_of, since_sql
from orion.curiosity.study_material import StudyMaterial
from orion.curiosity.worldview import RecentRun, WorldviewSnapshot
from orion.dig.shown import WAITING_SQL, set_choice
from orion.grammar.ledger import apply_grammar_trace_batch
from orion.grammar.publish import publish_grammar_event
from orion.schemas.grammar import GrammarEventV1
from test_output_used_acts_integration import L10_DDL

asyncpg = pytest.importorskip("asyncpg")      # orion-hub's driver; the integration job installs it and allows no skip
pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[3]
SQL = REPO / "services/orion-sql-db"
GRANT = REPO / "scripts/sql/2026-12-30_grant_orion_readonly_shown_choice.sql"


def _desk_class():
    """Hub's own copy code. It imports only orion, so it loads here by its path."""
    spec = importlib.util.spec_from_file_location("shown_desk_under_test", REPO / "services/orion-hub/scripts/shown_desk.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ShownDesk


class _Bus:
    """Keeps what would go to Redis, as the bytes that would go."""

    def __init__(self) -> None:
        self.wire: list[bytes] = []

    async def publish(self, _channel, envelope) -> None:
        self.wire.append(OrionCodec().encode(envelope))


@pytest.fixture
def db():
    uri, schema = os.environ["ORION_SQL_WRITER_TEST_DATABASE_URI"], f"shown_path_{uuid.uuid4().hex[:10]}"
    admin = create_engine(uri)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(uri, connect_args={"options": f"-csearch_path={schema}"})
    Base.metadata.create_all(bind=engine, tables=[GrammarActSQL.__table__, GrammarEventSQL.__table__, GrammarTraceSQL.__table__])
    with engine.begin() as conn:
        conn.exec_driver_sql(L10_DDL)
        for name in ("orion_shown_choice", "curiosity_finding_register"):
            conn.exec_driver_sql((SQL / f"manual_migration_{name}_v1.sql").read_text())
    try:
        yield uri, schema, sessionmaker(bind=engine)
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def _dig(Session, *args, **kw) -> str:
    """``dig shown set``, with the ledger's own writer at the other end of the bus."""
    def publish(events) -> None:
        bus = _Bus()

        async def send() -> None:
            for event in events:
                await publish_grammar_event(bus, event, source_name="orion-dig")

        asyncio.run(send())
        got = [GrammarEventV1.model_validate(OrionCodec().decode(raw).envelope.payload) for raw in bus.wire]
        with Session() as session:
            assert apply_grammar_trace_batch(session, got) == 2
            session.commit()

    lines, entry = set_choice(*args, publish=publish, session_id="turn-1", **kw)
    return entry["act_id"]


def _prompt(shown) -> str:
    view = WorldviewSnapshot(recent_runs=[RecentRun(f"r{i}", [f"made-up claim {i}"]) for i in range(5)])
    return build_kickoff_prompt(StudyMaterial(generated_at=datetime(2026, 12, 30, tzinfo=timezone.utc)), view=view, run_id="aabbccddeeff", shown=shown)


async def _with_pool(db, fn):
    pool = await asyncpg.create_pool(db[0], min_size=1, max_size=2, server_settings={"search_path": db[1]})
    try:
        return await fn(pool)
    finally:
        await pool.close()


def test_a_choice_goes_from_the_command_to_the_prompt(db):
    Desk, Session, now = _desk_class(), db[2], datetime.now(timezone.utc)
    last_day = f"{now + timedelta(days=20):%Y-%m-%d}"
    act = _dig(Session, "last_runs", "short", "made-up reason", until=last_day, hub_reading=False, now=now)
    with Session() as session:
        row = session.execute(text("SELECT * FROM grammar_acts")).mappings().one()
    assert (row["act_id"], row["actor"], row["verb"], row["object_ref"]) == (act, CHOICE_ACTOR, "regulate", "shown:last_runs")
    assert row["test_before"] == f"shown:short until:{last_day}" and row["outcome_note"] == "shown last_runs short: made-up reason"

    async def off(pool):
        assert len(await pool.fetch(WAITING_SQL)) == 1
        shown = await Desk(pool_provider=lambda: pool, on=False).for_run("r1")
        assert not await pool.fetch("SELECT 1 FROM orion_shown_choice") and not await pool.fetch("SELECT 1 FROM orion_shown_desk")
        return shown

    shown = asyncio.run(_with_pool(db, off))                      # Hub's switch off: read, said, and nothing else
    text_off, block = _prompt(shown), "\n".join(shown.section("investigate", graph=True)) + "\n"
    assert "Your choice is not in force in this run" in text_off and '"made-up reason"' in text_off
    assert text_off.replace(block, "") == _prompt(None)

    async def on(pool):
        shown = await Desk(pool_provider=lambda: pool).for_run("r2")
        assert await pool.fetch(READING_SQL) and len(await pool.fetch(CHOICE_ROWS_IN_USE_SQL)) == 1 and not await pool.fetch(WAITING_SQL)
        stored = await pool.fetchrow("SELECT * FROM orion_shown_choice")
        assert (stored["choice_id"], stored["why"], stored["until_at"]) == (f"act:{act}", "made-up reason", end_of(last_day))
        return shown

    shown = asyncio.run(_with_pool(db, on))                       # the switch on: the same choice, copied and in force
    prompt = _prompt(shown)
    assert HEADER in prompt and f"until the end of {last_day} in Denver" in prompt and '"made-up reason"' in prompt
    assert "made-up claim 1" in prompt and "made-up claim 2" not in prompt and "made-up claim 2" in _prompt(None)

    _dig(Session, "last_runs", "normal", None, hub_reading=True, now=now + timedelta(seconds=1))
    shown = asyncio.run(_with_pool(db, lambda pool: Desk(pool_provider=lambda: pool).for_run("r3")))
    assert shown.levels == {} and "made-up claim 2" in _prompt(shown)


def test_a_standing_choice_does_not_make_the_runs_before_it_unknown(db):
    """No end date and no later choice: least() skips the two NULLs, so the choice is open to the end of time, and only runs that fell
    while an EARLIER one was in force are not known (Orion asked, 2026-12-30)."""
    from orion.curiosity.shown import Choice

    now = datetime.now(timezone.utc)

    async def held(pool, since):
        return {r["question_ref"]: (r["side"], r["held"]) for r in await pool.fetch(since_sql(Choice("feed", "off", since)))}

    async def read(pool):
        async def choose(i, level, at):
            await pool.execute("INSERT INTO orion_shown_choice (choice_id, setting, level, act_id, set_at) VALUES ($1, 'feed', $2, $1, $3)", i, level, at)

        cols = await pool.fetch("SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = $1 AND table_name = "
                                "'curiosity_finding_register' AND is_nullable = 'NO' AND column_default IS NULL", db[1])
        for name, days in (("long before", -20), ("under the first", -9), ("just after it", -7.9), ("between", -7), ("the day before", -1), ("after", 0.1)):
            row = {"run_id": name, "line": "investigate", "created_at": now + timedelta(days=days), "question_ref": name}
            row |= {c["column_name"]: 0 if "int" in c["data_type"] else "x" for c in cols if c["column_name"] not in row}
            await pool.execute(f"INSERT INTO curiosity_finding_register ({', '.join(row)}) VALUES ({', '.join(f'${i + 1}' for i in range(len(row)))})", *row.values())
        await choose("only", "off", now)
        alone = await held(pool, now)
        assert set(alone.values()) == {("before", "at_normal"), ("after", "no_record")} and alone["after"][0] == "after"
        await choose("first", "short", now - timedelta(days=10))
        await choose("undo", "normal", now - timedelta(days=8))
        got = await held(pool, now)
        assert {k for k, v in got.items() if v == ("before", "no_record")} == {"under the first", "just after it"}
        assert {k for k, v in got.items() if v == ("before", "at_normal")} == {"long before", "between", "the day before"}

    asyncio.run(_with_pool(db, read))


def test_orion_can_run_the_whole_count_with_the_grant_file(db):
    """Every column ``since_sql`` reads is in the grant, or was readable before (curiosity_finding_register)."""
    from orion.curiosity.shown import Choice

    role = f"ro_{uuid.uuid4().hex[:8]}"
    grant = "\n".join(ln for ln in GRANT.read_text().splitlines() if ln.startswith("GRANT")).replace("public.", f"{db[1]}.").replace("orion_readonly", role)
    assert "written_at" not in grant and "embedding" not in grant

    async def read(pool):
        async with pool.acquire() as conn:
            await conn.execute(f"CREATE ROLE {role}; GRANT USAGE ON SCHEMA {db[1]} TO {role}; {grant} "
                               "GRANT SELECT (run_id, line, created_at, question_ref, novelty, nearest_ref) "
                               f"ON curiosity_finding_register TO {role}; SET ROLE {role}")
            try:
                assert await conn.fetch(since_sql(Choice("feed", "off", datetime.now(timezone.utc)))) == []
            finally:
                await conn.execute(f"RESET ROLE; DROP OWNED BY {role}; DROP ROLE {role}")

    asyncio.run(_with_pool(db, read))
