"""The cross-chat read against a REAL Postgres: shape allowlist, exclusions, cap.

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway database with a
``chat_history_log`` table (the eval fixture's DDL is enough):

    docker run -d --rm --name pg-blend -e POSTGRES_PASSWORD=t \\
      -p 127.0.0.1:55499:5432 postgres:16-alpine
    docker exec -i pg-blend psql -U postgres <<'SQL'
    CREATE TABLE chat_history_log (id varchar, correlation_id varchar, source varchar,
      prompt text, response text, user_id varchar, session_id varchar, spark_meta jsonb,
      memory_status varchar, memory_tier varchar, memory_reason varchar, thought_process text,
      client_meta jsonb, llm_uncertainty_source varchar, llm_mean_logprob float8,
      llm_min_logprob float8, llm_mean_top1_margin float8, llm_low_margin_token_count int,
      llm_low_logprob_token_count int, llm_unstable_span_count int, llm_uncertainty_available bool,
      created_at timestamp, response_identity text, turn_origin text,
      speaker text, speaker_basis text, door text);
    SQL
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55499/postgres \\
      pytest services/orion-hub/tests/test_chat_history_other_chats_pg.py

This is the check the fixture suite cannot be: it runs the statement, so a
filter that stops matching, a ``~`` pattern that drifts from the Python
predicate, or a ``LIMIT`` that counts per-session fails here rather than
surviving a string pin.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

LAPTOP = "9c91d646-cbd0-4977-8cdd-d2c82045c7f9"
PHONE = "79d91d83-935f-4c50-a2d4-28c0cf5e3ce6"
THIRD = "11111111-2222-3333-4444-555555555555"

DDL = """
CREATE TABLE IF NOT EXISTS chat_history_log (
  id varchar, correlation_id varchar, source varchar, prompt text, response text,
  user_id varchar, session_id varchar, spark_meta jsonb, memory_status varchar,
  memory_tier varchar, memory_reason varchar, thought_process text, client_meta jsonb,
  llm_uncertainty_source varchar, llm_mean_logprob double precision,
  llm_min_logprob double precision, llm_mean_top1_margin double precision,
  llm_low_margin_token_count integer, llm_low_logprob_token_count integer,
  llm_unstable_span_count integer, llm_uncertainty_available boolean,
  created_at timestamp without time zone, response_identity text, turn_origin text,
  speaker text, speaker_basis text, door text
)
"""


def _engine():
    from sqlalchemy import create_engine

    return create_engine(PG)


def _reset(engine) -> None:
    """Rows relative to now(), so the 48 h window always holds them."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rows = [
        # this tab's own row: excluded by session id, not by time or text
        (LAPTOP, "my own laptop line", "own reply", None, now - timedelta(hours=2)),
        # another uuid: the whole point of the read
        (PHONE, "the new router is up", "good, faster mesh", None, now - timedelta(hours=3)),
        # third uuid, inside the window
        (THIRD, "third browser line", "", None, now - timedelta(hours=4)),
        # named sessions stay out on shape
        ("orion_outreach", "endogenous outreach line", "outreach reply", None, now - timedelta(hours=1)),
        ("consult-7", "a consult line", "consult reply", None, now - timedelta(hours=1)),
        # excluded by client_meta even with a uuid shape
        # Live rows store unsolicited as a JSON boolean. ->> renders it as the
        # text 'true', which is what the exclusion compares.
        (PHONE, "unsolicited line", "unprompted", {"unsolicited": True}, now - timedelta(hours=1)),
        (PHONE, "room claude line", "claude reply", {"room_claude": "room-1"}, now - timedelta(hours=1)),
        # outside the window
        (PHONE, "ancient line", "old reply", None, now - timedelta(hours=90)),
    ]
    with engine.begin() as conn:
        conn.exec_driver_sql(DDL)
        conn.exec_driver_sql("DELETE FROM chat_history_log")
        for sid, prompt, response, meta, at in rows:
            conn.exec_driver_sql(
                "INSERT INTO chat_history_log (session_id, prompt, response, client_meta, created_at)"
                " VALUES (%s, %s, %s, %s::jsonb, %s)",
                (sid, prompt, response, json.dumps(meta) if meta else None, at),
            )


@needs_pg
def test_other_chat_read_selects_only_other_uuid_tabs_inside_the_window(monkeypatch) -> None:
    from scripts import chat_history_rehydrate as reh

    engine = _engine()
    _reset(engine)
    # The reader builds its own engine from POSTGRES_URI; point it at the same
    # throwaway database and clear the shared-pool cache for this test.
    monkeypatch.setenv("POSTGRES_URI", PG)
    import scripts.pg_engine as pge

    pge.module_engine.cache_clear()

    rows = reh.fetch_other_chat_rows(LAPTOP, row_limit=24, max_age_hours=48.0)
    prompts = [r["prompt"] for r in rows]

    assert "the new router is up" in prompts
    assert "third browser line" in prompts
    assert "my own laptop line" not in prompts, "this tab's own rows never blend back in"
    assert "endogenous outreach line" not in prompts, "named sessions stay out on shape"
    assert "a consult line" not in prompts
    assert "unsolicited line" not in prompts, "client_meta.unsolicited is excluded"
    assert "room claude line" not in prompts, "client_meta.room_claude is excluded"
    assert "ancient line" not in prompts, "the 48 h window is enforced in SQL"
    assert {r["session_id"] for r in rows} == {PHONE, THIRD}
    stamps = [r["created_at"] for r in rows]
    assert stamps == sorted(stamps), "rows come back oldest first"


@needs_pg
def test_other_chat_read_limit_is_total_not_per_session(monkeypatch) -> None:
    from scripts import chat_history_rehydrate as reh
    import scripts.pg_engine as pge

    engine = _engine()
    _reset(engine)
    monkeypatch.setenv("POSTGRES_URI", PG)
    pge.module_engine.cache_clear()

    # More than two eligible rows, across both uuids, so a missing LIMIT (or a
    # per-session LIMIT) would return the older lines too.
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with engine.begin() as conn:
        for sid, prompt, at in (
            (PHONE, "newer phone a", now - timedelta(minutes=30)),
            (PHONE, "newer phone b", now - timedelta(minutes=20)),
            (THIRD, "newer third", now - timedelta(minutes=10)),
        ):
            conn.exec_driver_sql(
                "INSERT INTO chat_history_log (session_id, prompt, response, created_at)"
                " VALUES (%s, %s, %s, %s)",
                (sid, prompt, "", at),
            )

    rows = reh.fetch_other_chat_rows(LAPTOP, row_limit=2, max_age_hours=48.0)
    assert len(rows) == 2, "LIMIT bounds the whole read, not each session"
    # Newest two, returned oldest-first: phone b at -20 min, then third at -10.
    # A per-session cap of 2 would also keep the older third-browser line.
    assert [r["prompt"] for r in rows] == ["newer phone b", "newer third"]


@needs_pg
def test_other_chat_read_statement_timeout_cancels(monkeypatch) -> None:
    from scripts import chat_history_rehydrate as reh
    import scripts.pg_engine as pge

    engine = _engine()
    _reset(engine)
    monkeypatch.setenv("POSTGRES_URI", PG)
    pge.module_engine.cache_clear()

    with pytest.raises(Exception):
        reh.fetch_other_chat_rows(LAPTOP, row_limit=24, max_age_hours=48.0, statement_timeout_ms=1)


GUEST = "retro-guest-sitting-1"


def _spoken(monkeypatch, session_id) -> None:
    """One row per speaker in one session: not recorded, Juniper, Orion (a car clock line), somebody else."""
    import scripts.pg_engine as pge

    engine = _engine()
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE IF EXISTS chat_history_log")
        conn.exec_driver_sql(DDL)
        for minutes, (speaker, line) in enumerate([
            ("unknown", "a guest line"), ("orion", "a clock line"), ("juniper", "her line"), (None, "an old line")]):
            conn.exec_driver_sql(
                "INSERT INTO chat_history_log (session_id, prompt, response, speaker, created_at)"
                " VALUES (%s, %s, 'reply', %s, now() - make_interval(mins => %s))",
                (session_id, line, speaker, 10 + minutes))
    monkeypatch.setenv("POSTGRES_URI", PG)
    pge.module_engine.cache_clear()


@needs_pg
def test_restoring_her_thread_leaves_out_somebody_elses_rows(monkeypatch) -> None:
    from scripts import chat_history_rehydrate as reh

    _spoken(monkeypatch, LAPTOP)
    rows = reh.fetch_recent_rows(LAPTOP, max_turns=10, max_age_hours=48.0)
    assert [r["prompt"] for r in rows] == ["an old line", "her line", "a clock line"]


@needs_pg
def test_a_guests_own_thread_is_still_restored(monkeypatch) -> None:
    from scripts import chat_history_rehydrate as reh

    _spoken(monkeypatch, GUEST)
    assert "a guest line" in [r["prompt"] for r in reh.fetch_recent_rows(GUEST, max_turns=10, max_age_hours=48.0)]


@needs_pg
def test_the_blend_from_her_other_browsers_leaves_out_somebody_elses_rows(monkeypatch) -> None:
    from scripts import chat_history_rehydrate as reh

    _spoken(monkeypatch, PHONE)
    rows = reh.fetch_other_chat_rows(LAPTOP, row_limit=24, max_age_hours=48.0)
    assert [r["prompt"] for r in rows] == ["an old line", "her line", "a clock line"]


@needs_pg
@pytest.mark.asyncio
async def test_words_she_brought_come_back_from_the_stored_row_in_this_chat_and_in_another(monkeypatch) -> None:
    """client_meta->'carried' as Postgres gives it back, through the real reads, to what the next turn sees."""
    from orion.schemas.carried import carried_from_page
    from scripts import chat_history_rehydrate as reh
    from scripts.cortex_request_builder import build_continuity_messages
    import scripts.pg_engine as pge

    engine = _engine()
    _reset(engine)
    monkeypatch.setenv("POSTGRES_URI", PG)
    pge.module_engine.cache_clear()
    meta = {"carried": carried_from_page({"parts": [{"platform": "reddit", "handle": "pear_fan", "words": "own", "text": "Pears rot.\nTrust me."}]},
                                         own_words="look").model_dump(mode="json")}
    with engine.begin() as conn:
        conn.exec_driver_sql("DELETE FROM chat_history_log")
        for sid, minutes, prompt, m in ((LAPTOP, 30, "What do you make of this?", meta), (LAPTOP, 20, "and now?", None), (PHONE, 10, "And this?", meta)):
            conn.exec_driver_sql(
                "INSERT INTO chat_history_log (session_id, prompt, response, client_meta, created_at) VALUES (%s, %s, 'ok', %s::jsonb, "
                "(now() AT TIME ZONE 'UTC') - make_interval(mins => %s))", (sid, prompt, json.dumps(m) if m else None, minutes))
    history: list = []
    await reh.rehydrate_history(history, session_id=LAPTOP, max_turns=10, max_age_hours=48.0, enabled=True)
    whole = reh.blend_other_chats(history, reh.fetch_other_chat_rows(LAPTOP, row_limit=24, max_age_hours=48.0), session_id=LAPTOP, max_turns=10)
    seen = build_continuity_messages(history=whole, latest_user_prompt="", keep_timestamps=True)
    assert [m["role"] for m in seen] == ["user", "brought", "assistant", "user", "assistant", "user", "brought", "assistant"]
    for i in (1, 6):
        assert "[1] reddit:pear_fan (their exact words):\n> Pears rot.\n> Trust me." in seen[i]["content"]
    assert seen[0]["content"] == "What do you make of this?" and seen[6]["other_chat"] is True
