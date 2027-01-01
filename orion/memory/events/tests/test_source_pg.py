"""Reading chats for the stories, on a throwaway Postgres with the real migrations. Invented rows only.

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). CI does, and fails on a skip.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.memory.events.source import CONVERSATIONS_SQL, load_pool, names_from_rows, people_from_rows, pool_from_rows

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
SQL_DIR = Path(__file__).resolve().parents[4] / "services" / "orion-sql-db"
NOW = datetime.now(timezone.utc)
PEOPLE = [
    {"person_id": "juniper", "display_name": "Juniper", "role": "interlocutor", "merged_into": None, "pronouns": "she/her"},
    {"person_id": "orion", "display_name": "Orion", "role": "self", "merged_into": None, "pronouns": "they"},
    {"person_id": "wen", "display_name": "Wendell", "role": "other", "merged_into": None, "pronouns": "he, though he never minds"},
    {"person_id": "wen2", "display_name": "Wend", "role": "other", "merged_into": "wen", "pronouns": None},
    {"person_id": "tam", "display_name": "Tamsin", "role": "other", "merged_into": None, "pronouns": None},
]


def row(details, prompt="Tamsin patched the kayak.", reply="Good."):
    return {"episode_id": "e1", "details": details,
            "turns": [{"turn_id": "t1", "prompt": prompt, "response": reply, "created_at": NOW.isoformat()}]}


def test_people_become_things_with_stated_pronouns_only():
    people = {p.ref: p for p in people_from_rows(PEOPLE)}
    assert set(people) == {"referent:juniper", "referent:orion", "referent:wen", "referent:tam"}
    assert (people["referent:juniper"].role, people["referent:juniper"].pronouns) == ("juniper", "she/her")
    assert people["referent:orion"].pronouns == "they/them"
    assert people["referent:wen"].aliases == ["Wend"]
    assert people["referent:tam"].pronouns is None and people["referent:wen"].pronouns is None    # a sentence is not a set


def test_a_chat_brings_the_people_in_it():
    pool = pool_from_rows([row([{"memory_id": "m1", "statement": "A fact.", "voice": "juniper_said",
                                 "keys": ["person:wend", "place:pemberlow-quay", "event:the-regatta", "topic:boats"]}])], people_from_rows(PEOPLE))
    (chat,) = pool.conversations
    things = {t.ref: t for t in pool.things["e1"]}
    assert set(things) == {"referent:juniper", "referent:orion", "referent:wen", "referent:tam",      # Tamsin is only named in the chat
                           "referent:place:pemberlow-quay", "referent:topic:boats"}
    assert things["referent:place:pemberlow-quay"].name == "pemberlow quay"
    assert chat.details[0].things == ["referent:wen", "referent:place:pemberlow-quay", "referent:event:the-regatta"]
    assert chat.details[0].ref == "memory_episode:m1"


def met(pid, name, **kw):
    return {"person_id": pid, "display_name": name, "role": "other", "merged_into": None, "pronouns": None, "told": True, **kw}


def linked(rows, *, key=None, prompt="Nothing.", reply="Good."):
    """(what a memory with that key is linked to, everybody the chat brings)."""
    details = [{"memory_id": "m1", "statement": "A fact.", "voice": "juniper_said", "keys": [key] if key else []}]
    pool = pool_from_rows([row(details, prompt, reply)], people_from_rows(rows), names_from_rows(rows))
    return pool.conversations[0].details[0].things, {t.ref for t in pool.things["e1"]} - {"referent:juniper", "referent:orion"}


def test_nobody_takes_a_persons_memories_by_choosing_their_name():
    """Review 2 of PR #6116, 3."""
    for rows in ([*PEOPLE, met("a", "Tamsin")], [met("a", "Tamsin"), *PEOPLE], [*PEOPLE, met("a", "Tamsin", merged_into="b"), met("b", "Bee")]):
        assert linked(rows, key="person:tamsin", prompt="Tamsin came.") == (["referent:tam"], {"referent:tam"})
    assert linked([*PEOPLE, met("a", "Juniper")], prompt="Juniper came.")[1] == set()
    two = [*PEOPLE, met("a", "Fenwick"), met("b", "Fenwick")]
    assert linked(two, key="person:fenwick", prompt="Fenwick came.") == (["referent:person:fenwick"], {"referent:person:fenwick"})    # the words, and nobody
    both = [*PEOPLE, {**PEOPLE[-1], "person_id": "tam2"}]
    assert linked(both, prompt="Tamsin came.")[1] == set()
    assert linked([*PEOPLE, met("a", "Fenwick")], key="person:fenwick")[0] == ["referent:a"]


def test_a_told_name_that_is_an_ordinary_word_is_not_found_in_ordinary_text():
    """Review 2 of PR #6116, 4."""
    rows = [*PEOPLE, met("a", "Hazel"), met("b", "Heath Marsh")]
    assert linked(rows, prompt="Her hazel eyes, and the heath by the marsh. The Heath.")[1] == set()
    assert linked(rows, prompt="I heard from Hazel.", reply="And from Heath Marsh.")[1] == {"referent:a", "referent:b"}


def test_the_people_page_must_name_juniper():
    with pytest.raises(RuntimeError):
        load_pool(lambda sql: [], days=9, min_details=1)


@pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
def test_the_real_queries_take_closed_chats_with_active_memories():
    import psycopg

    name = f"events_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(ADMIN_DSN, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
        try:
            with psycopg.connect(ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", autocommit=True) as db:
                for f in ("memory_consolidation", "memory_episode", "episode_memory", "person_record", "person_merge"):
                    db.execute((SQL_DIR / f"manual_migration_{f}_v1.sql").read_text())
                db.execute("CREATE TABLE chat_history_log (id serial, correlation_id text, prompt text, response text, created_at timestamp, "
                           "speaker text, speaker_basis text, door text)")
                for p in PEOPLE:
                    db.execute("INSERT INTO person (person_id, display_name, role, merged_into) VALUES (%s, %s, %s, %s)",
                               (p["person_id"], p["display_name"], p["role"], p["merged_into"]))
                for i, (text, gone) in enumerate([("he/him", True), ("she/her", False)]):
                    db.execute("INSERT INTO person_fact (fact_id, person_id, category, value_text, voice, removed_at) VALUES (%s, 'juniper', 'pronouns', %s, 'hub_edit', %s)",
                               (str(i), text, NOW if gone else None))

                def chat(eid, *, days=1.0, status="closed", kind="closed", room=None, memories=("active", "active"), said=(None, None, None)):
                    at = NOW - timedelta(days=days)
                    turns = [f"{eid}-b", f"{eid}-a"]
                    db.execute("INSERT INTO memory_episode_shadow (episode_id, source_platform, status, episode_status, turns, started_at, last_turn_at) "
                               "VALUES (%s, %s, %s, %s, %s, %s, %s)", (eid, room, status, kind, json.dumps([{"correlation_id": t} for t in turns]), at, at))
                    for n, t in enumerate(reversed(turns)):
                        for _ in range(2):    # the log can hold a turn twice
                            db.execute("INSERT INTO chat_history_log (correlation_id, prompt, response, created_at, speaker, speaker_basis, door) "
                                       "VALUES (%s, %s, %s, %s, %s, %s, %s)", (t, f"prompt {t}", "ok",
                                       (at + timedelta(minutes=n)).replace(tzinfo=None), *(said if n else (None, None, None))))
                    for n, state in enumerate(memories):
                        mid = str(uuid.uuid4())
                        db.execute("INSERT INTO episode_memory (memory_id, episode_id, purpose, voice, channel, statement, stakes, confirmation_state, "
                                   "strength, last_reinforced_at, status, created_at, updated_at) VALUES (%s, %s, 'about_juniper', 'juniper_said', 'chat', "
                                   "%s, 'low', 'auto', 0.5, %s, %s, %s, %s)", (mid, eid, f"{eid} fact {n}", at, state, at + timedelta(seconds=n), at))
                        for role in ("subject", "mentioned"):
                            db.execute("INSERT INTO episode_memory_referent VALUES (%s, 'place:pemberlow-quay', %s)", (mid, role))

                chat("good", days=3)
                chat("newer", days=2, memories=("active", "superseded", "active"))
                chat("still-open", status="open", kind=None)
                chat("only-commands", kind="skipped")
                chat("a-room", room="elsewhere")
                chat("long-ago", days=60)
                chat("thin", memories=("active", "superseded"))
                # One turn of each of these was spoken by somebody: hers, then two that are not known to be hers.
                chat("hers", days=1.5, said=("juniper", "assumed", "hub"))
                chat("a-guest", days=1.4, said=("unknown", "none", "game"))
                chat("at-the-car", days=1.3, said=("juniper", "assumed", "car"))
                chat("a-timer", days=1.2, said=("orion", "none", "car"))

                def fetch(sql):
                    return db.execute(f"SELECT coalesce(json_agg(q), '[]'::json) FROM ({sql.strip()}) q").fetchone()[0]
                pool = load_pool(fetch, days=30, min_details=2)
        finally:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    assert [c.conversation_id for c in pool.conversations] == ["good", "newer", "hers", "a-timer"]
    good, newer, _, timer = pool.conversations
    assert [t.prompt for t in timer.turns] == ["prompt a-timer-a", ""]                 # what woke Orion is nobody's words
    assert [t.turn_id for t in good.turns] == ["good-a", "good-b"]                      # once each, in time order
    assert abs((good.started_at - (NOW - timedelta(days=3))).total_seconds()) < 1       # the log's times are UTC
    assert [x.statement for x in newer.details] == ["newer fact 0", "newer fact 2"]
    assert good.details[0].things == ["referent:place:pemberlow-quay"]
    assert {t.ref: t.pronouns for t in pool.things["good"]}["referent:juniper"] == "she/her"
    assert "{days}" in CONVERSATIONS_SQL
