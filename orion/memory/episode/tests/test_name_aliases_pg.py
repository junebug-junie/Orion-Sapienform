"""ALIAS_PAIRS_SQL against a disposable Postgres (issue #4705). Synthetic rows only.

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server); CI does, and fails on a
skip. Proves, with the real episode_memory migration and the real pair SQL:

- a rename Juniper states herself in chat mints a pair, with the chat turn id;
- a "(formerly X)" with no message of hers behind it mints nothing, and neither does a cited message
  of hers that lacks the former name;
- the operator rename pass still mints;
- retiring the successor row revokes the pair;
- orion_readonly (the governor's role) can run the SQL once the grant file in scripts/sql is applied.
"""
from __future__ import annotations

import hashlib
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.memory.episode.name_aliases import (
    ALIAS_PAIRS_SQL, OPERATOR_ALIAS_PAIRS_SQL, NameAlias, _load_sync, aliases_from_rows, minted_pairs,
)

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
REPO = Path(__file__).resolve().parents[4]
MIGRATION = REPO / "services" / "orion-sql-db" / "manual_migration_episode_memory_v1.sql"
TEMPORAL = REPO / "services" / "orion-sql-db" / "manual_migration_episode_memory_temporal_v1.sql"
GRANT = REPO / "scripts" / "sql" / "2026-12-09_grant_orion_readonly_episode_memory_evidence.sql"
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
# Only the columns the pair SQL reads. person.merged_into comes from manual_migration_person_merge_v1.sql.
SIDE_TABLES = """
CREATE TABLE person (person_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'other',
                     status TEXT NOT NULL DEFAULT 'active', merged_into TEXT);
CREATE TABLE chat_history_log (id VARCHAR PRIMARY KEY, correlation_id VARCHAR, source VARCHAR, prompt TEXT,
                               response TEXT, client_meta JSONB, created_at TIMESTAMP, speaker text, speaker_basis text, door text);
"""


@pytest.fixture()
def conn():
    import psycopg
    from psycopg.rows import dict_row

    name = f"name_aliases_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(ADMIN_DSN, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    dsn = ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}"
    try:
        with psycopg.connect(dsn, autocommit=True, row_factory=dict_row) as c:
            c.execute(MIGRATION.read_text())
            c.execute(TEMPORAL.read_text())
            c.execute(SIDE_TABLES)
            yield c
    finally:
        with psycopg.connect(ADMIN_DSN, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def _row(c, statement, *, status="active", supersedes=None, prompt_version="memory_episode_distill.v6",
         voice="juniper_said", invalid_reason=None):
    mid = str(uuid.uuid4())
    c.execute(
        "INSERT INTO episode_memory (memory_id, purpose, voice, channel, statement, stakes, confirmation_state, "
        "strength, last_reinforced_at, status, supersedes_memory_id, prompt_version, invalid_reason, created_at, "
        "updated_at) VALUES (%s, 'happened', %s, 'chat', %s, 'low', 'auto', 0.5, %s, %s, %s, %s, %s, %s, %s)",
        (mid, voice, statement, T0, status, supersedes, prompt_version, invalid_reason, T0, T0))
    return mid


def _rename(c, *, old, new, prompt_version="memory_episode_distill.v6", voice="juniper_said"):
    """An old row retired by an update, and its active successor."""
    old_id = _row(c, old, status="superseded", invalid_reason="update")
    return _row(c, new, supersedes=old_id, prompt_version=prompt_version, voice=voice)


def _cite(c, memory_id, prompt, quote, *, verified=True, source="hub_orion", client_meta=None, said=(None, None, None)):
    import json

    turn = f"turn-{uuid.uuid4().hex[:8]}"
    c.execute("INSERT INTO chat_history_log (id, correlation_id, source, prompt, client_meta, created_at, "
              "speaker, speaker_basis, door) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
              (turn, turn, source, prompt, json.dumps(client_meta) if client_meta else None, T0.replace(tzinfo=None), *said))
    c.execute("INSERT INTO episode_memory_evidence (memory_id, source_kind, source_id, quote, quote_sha256, verified) "
              "VALUES (%s, 'chat_prompt', %s, %s, %s, %s)",
              (memory_id, turn, quote, hashlib.sha256(quote.encode()).hexdigest(), verified))
    return turn


def _pairs(c):
    return [dict(r) for r in c.execute(ALIAS_PAIRS_SQL).fetchall()]


def test_a_rename_juniper_states_in_chat_mints_with_its_turn_and_retiring_the_successor_revokes_it(conn):
    new_id = _rename(conn, old="Juniper said Pip chewed a shoe.",
                     new="Juniper said Biscuit (formerly Pip) chewed a shoe.")
    turn = _cite(conn, new_id, "Pip chewed a shoe. We renamed Pip, he is Biscuit now.", "Pip chewed a shoe.")
    rows = _pairs(conn)
    assert aliases_from_rows(rows) == [NameAlias("Biscuit", "Pip")]
    assert minted_pairs(rows) == [{"current": "Biscuit", "former": "Pip", "minted_by": "juniper_chat",
                                   "successor_id": new_id, "turn_id": turn, "refused": None}]
    conn.execute("UPDATE episode_memory SET status = 'retired' WHERE memory_id = %s", (new_id,))
    assert _pairs(conn) == []


@pytest.mark.parametrize("said,mints", [
    ((None, None, None), True), (("juniper", "assumed", "hub"), True),
    (("unknown", "none", "game"), False), (("juniper", "assumed", "car"), False), (("orion", "none", "car"), False),
])
def test_only_junipers_own_words_can_rename(conn, said, mints):
    new_id = _rename(conn, old="Juniper said Pip chewed a shoe.", new="Juniper said Biscuit (formerly Pip) chewed a shoe.")
    _cite(conn, new_id, "Pip chewed a shoe. We renamed Pip, he is Biscuit now.", "Pip chewed a shoe.", said=said)
    assert aliases_from_rows(_pairs(conn)) == ([NameAlias("Biscuit", "Pip")] if mints else [])


def test_an_orion_only_formerly_and_a_message_lacking_the_former_name_mint_nothing(conn):
    # Orion's own "(formerly X)": no message of hers is cited, so the SQL never returns it.
    _rename(conn, old="I think Ada likes the window.", new="I think Bea (formerly Ada) likes the window.",
            voice="orion_thought")
    # Cited message of hers that says the new name but not the old one.
    new_id = _rename(conn, old="Juniper said Cy naps a lot.", new="Juniper said Dee (formerly Cy) naps a lot.")
    _cite(conn, new_id, "Dee naps a lot.", "Dee naps a lot.")
    # An unverified quote is not her words either.
    lone = _rename(conn, old="Juniper said Eve sings.", new="Juniper said Fay (formerly Eve) sings.")
    _cite(conn, lone, "Eve is Fay now. Fay sings.", "Fay sings.", verified=False)
    # A prompt Juniper did not type (Collapse Mirror automation, no source) is not her stating a rename.
    auto = _rename(conn, old="Juniper said Gus hums.", new="Juniper said Hal (formerly Gus) hums.")
    _cite(conn, auto, "Gus is Hal now. Hal hums.", "Hal hums.", source=None)
    _cite(conn, auto, "Gus is Hal now. Hal hums.", "Hal hums.", source="collapse_mirror_reply")
    _cite(conn, auto, "Gus is Hal now. Hal hums.", "Hal hums.", client_meta={"room_claude": {"prompt": "x"}})
    # Orion's own thought that cites her message is still Orion's words, not her rename.
    thought = _rename(conn, old="I wonder if Ivy likes rain.", new="I wonder if Jo (formerly Ivy) likes rain.",
                      voice="orion_thought")
    _cite(conn, thought, "Ivy is Jo now. Jo likes rain.", "Jo likes rain.")
    rows = _pairs(conn)
    assert [r["successor_id"] for r in rows] == [new_id]
    assert aliases_from_rows(rows) == []
    assert minted_pairs(rows)[0]["refused"] == "no_juniper_turn_names_both"


def test_the_operator_pass_still_mints_and_orion_readonly_reads_it_after_the_grant(conn):
    op = _rename(conn, old="Juniper said Pip slept.", new="Juniper said Biscuit (formerly Pip) slept.",
                 prompt_version="rename_alias.v1")
    # An operator row that also cites her message is still an operator row, not checked against her text.
    _cite(conn, op, "Pip slept.", "Pip slept.")
    rows = _pairs(conn)
    assert [r["minted_by"] for r in rows] == ["operator"]
    assert aliases_from_rows(rows) == [NameAlias("Biscuit", "Pip")]
    conn.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
    conn.execute("GRANT SELECT ON episode_memory, person, chat_history_log TO orion_readonly")
    conn.execute(GRANT.read_text())
    conn.execute("SET ROLE orion_readonly")
    try:
        assert aliases_from_rows(_pairs(conn)) == [NameAlias("Biscuit", "Pip")]
    finally:
        conn.execute("RESET ROLE")


def test_an_animals_own_card_does_not_switch_off_the_rule_about_its_former_name(conn):
    # 2026-12-17: animals are rows in person too. Undo on the earlier name makes that row active and unmerged.
    _rename(conn, old="Juniper said Pip slept.", new="Juniper said Biscuit (formerly Pip) slept.",
            prompt_version="rename_alias.v1")
    conn.execute("INSERT INTO person (person_id, display_name, role) VALUES ('d', 'Pip', 'animal')")
    assert aliases_from_rows(_pairs(conn)) == [NameAlias("Biscuit", "Pip")]
    conn.execute("INSERT INTO person (person_id, display_name, role) VALUES ('m', 'Pip Jones', 'other')")
    assert aliases_from_rows(_pairs(conn)) == []


def test_without_the_grant_the_governor_keeps_the_operator_pairs(conn, caplog):
    # Deploy-order guard (review of the issue #4705 patch): a governor deployed before the grant must not
    # lose the operator pairs it reads today. _load_sync falls back to OPERATOR_ALIAS_PAIRS_SQL.
    import psycopg

    _rename(conn, old="Juniper said Pip slept.", new="Juniper said Biscuit (formerly Pip) slept.",
            prompt_version="rename_alias.v1")
    role = f"ro_{uuid.uuid4().hex[:8]}"
    db = conn.info.dbname
    conn.execute(f"CREATE ROLE {role} LOGIN PASSWORD 'pw'")
    try:
        conn.execute(f'GRANT CONNECT ON DATABASE "{db}" TO {role}')
        conn.execute(f"GRANT SELECT ON episode_memory, person, chat_history_log TO {role}")
        conn.execute(f"SET ROLE {role}")
        try:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(ALIAS_PAIRS_SQL)
            assert aliases_from_rows([dict(r) for r in conn.execute(OPERATOR_ALIAS_PAIRS_SQL).fetchall()]) == [
                NameAlias("Biscuit", "Pip")]
        finally:
            conn.execute("RESET ROLE")
        info = conn.info
        dsn = f"postgresql://{role}:pw@{info.host}:{info.port}/{db}"
        assert _load_sync(dsn) == [NameAlias("Biscuit", "Pip")]
        # Orion r1 q7 on PR #4784: the slip is logged, not silent.
        assert "name_aliases_chat_path_unreadable" in caplog.text
    finally:
        conn.execute(f"REVOKE ALL ON episode_memory, person, chat_history_log FROM {role}")
        conn.execute(f'REVOKE CONNECT ON DATABASE "{db}" FROM {role}')
        conn.execute(f"DROP ROLE {role}")
