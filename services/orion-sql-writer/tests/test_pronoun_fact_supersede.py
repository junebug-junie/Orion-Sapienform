"""A new authored pronoun claim retires the older authored row. No unique index."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, text

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(SERVICE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.person_model.facts import VOICE_AUTHORED, fact_id  # noqa: E402
from orion.schemas.person_model import PersonRefV1  # noqa: E402

from app.person_record import seed_stated_facts  # noqa: E402

NOW = datetime(2026, 12, 18, 16, 48, tzinfo=timezone.utc)
OLD_REF = "config/person_model/people.yaml"
NEW_REF = "chat_response:868ed31f-caf6-4706-a757-8e0fa6a3d120"
SELF = "referent-self"


def _engine():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE person (person_id TEXT PRIMARY KEY, display_name TEXT, role TEXT)"))
        conn.execute(text(
            "CREATE TABLE person_fact ("
            "fact_id TEXT PRIMARY KEY, person_id TEXT, category TEXT, value_text TEXT, "
            "voice TEXT, source_ref TEXT, removed_at TEXT)"))
        conn.execute(text(
            "INSERT INTO person (person_id, display_name, role) VALUES (:i, 'Orion', 'self')"),
            {"i": SELF})
    return engine


def _rows(conn):
    return conn.execute(text(
        "SELECT fact_id, category, voice, source_ref, removed_at IS NULL "
        "FROM person_fact ORDER BY category, voice, fact_id")).fetchall()


def test_a_new_authored_pronoun_fact_retires_the_older_one_only() -> None:
    engine = _engine()
    old_id = fact_id(SELF, "pronouns", VOICE_AUTHORED, OLD_REF)
    clue_id = "clue-1"
    asked_id = "asked-1"
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO person_fact (fact_id, person_id, category, value_text, voice, source_ref) "
            "VALUES (:f, :p, 'pronouns', 'they/them', :v, :s)"),
            {"f": old_id, "p": SELF, "v": VOICE_AUTHORED, "s": OLD_REF})
        conn.execute(text(
            "INSERT INTO person_fact (fact_id, person_id, category, value_text, voice, source_ref) "
            "VALUES (:f, :p, 'how_you_could_tell', 'the coat', 'story', 'story:1')"),
            {"f": clue_id, "p": SELF})
        conn.execute(text(
            "INSERT INTO person_fact (fact_id, person_id, category, value_text, voice, source_ref) "
            "VALUES (:f, :p, 'pronouns', 'they/them', 'ask_answer', 'ask:1')"),
            {"f": asked_id, "p": SELF})
        n = seed_stated_facts(conn, [PersonRefV1(
            node_id=SELF, display_name="Orion", role="self", pronouns="they/them",
            pronouns_evidence=[{"source_kind": "chat_response", "source_ref": NEW_REF,
                                "quote": "they/them"}],
        )], NOW)
    assert n == 1
    with engine.begin() as conn:
        rows = {r[0]: r for r in _rows(conn)}
    new_id = fact_id(SELF, "pronouns", VOICE_AUTHORED, NEW_REF)
    assert rows[new_id][4] is True or rows[new_id][4] == 1
    assert rows[old_id][4] in (False, 0)
    assert rows[clue_id][4] in (True, 1)
    assert rows[asked_id][4] in (True, 1)
    with engine.begin() as conn:
        again = seed_stated_facts(conn, [PersonRefV1(
            node_id=SELF, display_name="Orion", role="self", pronouns="they/them",
            pronouns_evidence=[{"source_kind": "chat_response", "source_ref": NEW_REF,
                                "quote": "they/them"}],
        )], NOW)
        live = conn.execute(text(
            "SELECT count(*) FROM person_fact WHERE person_id = :p AND category = 'pronouns' "
            "AND voice = :v AND removed_at IS NULL"), {"p": SELF, "v": VOICE_AUTHORED}).scalar()
    assert again == 0 and live == 1
