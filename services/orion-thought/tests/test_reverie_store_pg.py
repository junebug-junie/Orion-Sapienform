"""The new reads of a reverie, in real Postgres, as a role with only orion_thought's own grants.

A table the service may not read is invisible to every other test: the first version of the dice could never have
dealt on the live system, because three of its five tables were not granted (review, 2026-12-25).

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only.
"""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from app import reverie_dice, store

URL = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
REPO = Path(__file__).resolve().parents[3]
SQL = REPO / "services/orion-sql-db"
MIGRATIONS = ("manual_migration_reverie_question.sql", "manual_migration_reverie_question_threads.sql",
              "manual_migration_episode_memory_v1.sql", "manual_migration_episode_memory_temporal_v1.sql",
              "manual_migration_retro_play_sessions_v1.sql", "manual_migration_retro_watch_v1.sql", "manual_migration_retro_watch_v2.sql",
              "manual_migration_retro_lines_v1.sql", "manual_migration_reverie_visual_chain.sql")
# These two have no migration file (orion-sql-writer makes them from its models): the columns the reads use.
PLAIN = ("CREATE TABLE chat_history_log (correlation_id varchar, prompt text, created_at timestamp, turn_origin text, client_meta jsonb, "
         "source varchar, speaker text, speaker_basis text, door text)",
         "CREATE TABLE journal_entries (entry_id varchar, created_at timestamptz, mode varchar, body text, source_kind varchar)")
ROLE_SQL = (REPO / "scripts/sql/2026-12-11_create_role_orion_thought.sql").read_text()


@pytest.fixture
def db(monkeypatch):
    name = f"reverie_{uuid.uuid4().hex[:10]}"
    admin = create_engine(URL.replace("postgresql://", "postgresql+psycopg2://"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
        if not c.execute(text("SELECT 1 FROM pg_roles WHERE rolname = 'orion_thought'")).first():
            c.execute(text("CREATE ROLE orion_thought"))
    base = URL.rsplit("/", 1)[0].replace("postgresql://", "postgresql+psycopg2://") + f"/{name}"
    owner = create_engine(base, isolation_level="AUTOCOMMIT")
    with owner.connect() as c:
        for f in MIGRATIONS:
            c.exec_driver_sql((SQL / f).read_text().replace("%", "%%"))
        for ddl in PLAIN:
            c.exec_driver_sql(ddl)
        c.exec_driver_sql("GRANT USAGE ON SCHEMA public TO orion_thought")
        for grant, table in re.findall(r"^(GRANT [A-Z, ]+ ON public\.(\w+) TO orion_thought;)$", ROLE_SQL, re.M):
            if c.execute(text("SELECT to_regclass(:t)"), {"t": f"public.{table}"}).scalar():
                c.exec_driver_sql(grant)
    service = create_engine(base, connect_args={"options": "-c role=orion_thought"})
    monkeypatch.setattr(store, "_get_engine", lambda: service)
    yield owner
    for e in (service, owner):
        e.dispose()
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


def _question(db, qid, kind, *, days=0.0, refs=(), question="Q?", refused=None, none=None, routed=None, offer=None):
    at = datetime.now(timezone.utc) - timedelta(days=days)
    with db.connect() as c:
        c.execute(text(
            "INSERT INTO reverie_question (question_id, thread_id, thread_key, seed_kind, seed_refs, seed_material, "
            "correlation_id, question, refused_reason, none_reason, routed_to, routed_at, offer_status, created_at) VALUES "
            "(:q, :q, :q, :k, :r, 'm', :q, :t, :f, :n, :o, :a, :s, :a)"),
            dict(q=qid, k=kind, r=list(refs), t=question, f=refused, n=none, o=routed or "none", a=at, s=offer))


def test_every_kind_of_moment_can_be_read_with_the_services_own_grants(db):
    with db.connect() as c:
        c.execute(text("INSERT INTO chat_history_log VALUES ('c1', 'I walked the long way home in the rain today', now(), NULL)"))
        c.execute(text("INSERT INTO chat_history_log VALUES ('c2', 'A guest typed this at the game page today', now(), NULL, '{}', 'retro_guest', 'unknown', 'none', 'game')"))
        c.execute(text("INSERT INTO chat_history_log VALUES ('c3', 'Somebody wrote this in another room today', now(), NULL, '{}', 'hub_orion', 'unknown', 'none', 'hub')"))
        c.execute(text("INSERT INTO chat_history_log VALUES ('c4', 'I am a stranger in a room far away from here', now(), NULL, '{}', 'callsyne', 'callsyne:u1', 'login', 'other')"))
        c.execute(text("INSERT INTO journal_entries VALUES ('j1', now(), 'daily', :b, 'orion_day'), ('j2', now(), 'daily', :b, 'scheduler')"),
                  {"b": "# My day\n\nIt closed with 124 arcs: 29 attention, 2 conversation, 13 curiosity, 2 sleep [day:2026-12-09]. " + "x" * 60
                        + "\n\nA slow morning, and then the light came all the way across the floor [act:act_1]. " + "It stayed with me. " * 4})
        c.execute(text("INSERT INTO reverie_visual_chain (chain_id, created_at, theme_key, terminal_reason, chain_json, prior_description) VALUES ('p1', now(), 't', 'done', '{}', :b)"),
                  {"b": "A wide field at dusk with one lamp lit in the far window of a house"})
        for table in ("episode_memory", "episode_memory_referent", "retro_line"):
            assert c.execute(text("SELECT has_table_privilege('orion_thought', :t, 'SELECT')"), {"t": table}).scalar()
    moments, used = store.load_dice_moments()
    assert set(moments) == set(reverie_dice.KIND_WORDS) and used == set()
    # Only the daily letter, no other daily entry; and one of its paragraphs, not the tally it opens with.
    letters = reverie_dice.usable_moments(moments["letter"], used=set(), now=datetime.now(timezone.utc))
    assert [m["ref"] for m in letters] == ["journal_entries:j1"]
    assert letters[0]["words"].startswith("A slow morning") and "act_1" not in letters[0]["words"]
    assert [m["ref"] for m in moments["chat"]] == ["chat_turn:c1"], "the card says that Juniper typed it"
    assert len(moments["picture"]) == 1


def test_one_unreadable_table_costs_one_kind(db):
    with db.connect() as c:
        c.exec_driver_sql("REVOKE SELECT ON retro_line FROM orion_thought")
    moments, _ = store.load_dice_moments()
    assert set(moments) == set(reverie_dice.KIND_WORDS) - {"game"}


def test_the_dice_history_and_the_moments_they_used(db):
    assert store.load_dice_state() == {"first_at": None, "last_at": None, "last_sent_at": None, "waiting": 0}
    _question(db, "d1", "dice", days=40, refs=["retro_line:old"])
    _question(db, "d2", "dice", days=2, refs=["retro_line:new"], routed="focus:f1", offer="sent")
    _question(db, "d3", "dice", days=1, refs=["chat_turn:c"], offer="waiting")
    _question(db, "m1", "far_memory", refs=["episode_memory:a"])
    state = store.load_dice_state()
    assert state["first_at"] < state["last_sent_at"] < state["last_at"] and state["waiting"] == 1
    assert store.load_dice_moments()[1] == {"retro_line:new", "chat_turn:c"}


def test_which_newest_memories_rest(db):
    _question(db, "m1", "far_memory", days=5, refs=["episode_memory:old", "episode_memory:x"])
    _question(db, "m2", "far_memory", days=1, refs=["episode_memory:new", "episode_memory:y"])
    assert store.load_far_memory_anchors(3) == {"episode_memory:new"}


def test_the_start_up_sweep_adopts_only_slot_full_rows(db):
    from orion.curiosity.focus import PENDING_KEPT

    def _insert(qid, note):
        with db.connect() as c:
            c.execute(text(
                "INSERT INTO reverie_question (question_id, thread_id, thread_key, seed_kind, seed_refs, "
                "seed_material, correlation_id, question, routed_to, route_note, offer_status, created_at) "
                "VALUES (:q, :q, :q, 'lost_bet', '{}', 'm', :q, 'Q?', 'none', :n, NULL, now())"),
                {"q": qid, "n": note})

    _insert("cap1", "focus cap reached (3 of 3 in 24 h)")
    _insert("unread1", "focus count unreadable, not routed")
    _insert("slot1", f"focus refused: {PENDING_KEPT} (pending: 'x')")
    swept = store.sweep_waiting_reverie_questions()
    assert swept["adopted"] == 1
    with db.connect() as c:
        rows = {r[0]: r[1] for r in c.execute(text(
            "SELECT question_id, offer_status FROM reverie_question WHERE question_id IN ('cap1','unread1','slot1')"))}
    assert rows["cap1"] is None and rows["unread1"] is None and rows["slot1"] == "waiting"
