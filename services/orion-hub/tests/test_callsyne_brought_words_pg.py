"""Words Juniper brought from other people (orion/schemas/carried.py), planted in a real Postgres, against a CallSyne turn whose reply
repeats them. The real chat handler, the real turn, the real check of outgoing replies and its real reads; only the model calls and the bus
are fakes, and the model that looks at the reply says "post" each time, so what holds the words back is code.

``ORION_TEST_PG_URI`` must be a throwaway database: these tests drop the tables they use. All text here is made up."""
from __future__ import annotations

import json
import os

import pytest

from orion.memory import mesh_edge
from orion.schemas.carried import carried_from_page
from test_callsyne_turn import turn

PG = os.getenv("ORION_TEST_PG_URI", "").replace("+psycopg2", "")
pytestmark = [pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)"),
              pytest.mark.usefixtures("pre_turn_appraisal_off")]

BROUGHT = "My cousin keeps a quillfeather lantern under the stairs for the winter storms."
SHORT = "The quillfeather is mine."
TABLES = {
    "self_concept_history": "concept_id text, content text", "episode_memory": "memory_id text, statement text",
    "memory_crystallizations": "crystallization_id text, kind text, summary text",
    "person_fact": "fact_id text, person_id text, category text, value_text text",
    "person": "person_id text, display_name text, role text, status text", "orion_session_turn": "body text",
    "chat_history_log": "prompt text, speaker text, speaker_basis text, door text, source text, client_meta jsonb, correlation_id text, reply_turn_id text",
    "attention_salience_trace": "description text, scope text, target_type text, correlation_id text, created_at timestamptz",
    "orion_scope.juniper_card_words": "ask_id text, kind text, words text"}


@pytest.fixture
def planted(monkeypatch, tmp_path):
    import psycopg2

    import scripts.main  # noqa: F401 -- Hub's start sets its own check for words she took back, so it is replaced after this

    def drop(cur):
        for name in TABLES:
            cur.execute(f"DROP TABLE IF EXISTS {name} CASCADE")

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(mesh_edge, "_marks_here", None)     # nothing was taken back here: no marks table to ask
    conn = psycopg2.connect(PG)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS orion_scope")
        drop(cur)
        for name, columns in TABLES.items():
            cur.execute(f"CREATE TABLE {name} ({columns})")
        cur.execute("INSERT INTO person VALUES ('p', 'Quillon', 'friend', 'active')")
        brought = carried_from_page({"parts": [{"platform": "reddit", "handle": "pear_fan", "words": "own", "text": text} for text in (BROUGHT, SHORT)]},
                                    own_words="Look at this.")
        cur.execute("INSERT INTO chat_history_log (prompt, speaker, speaker_basis, door, source, client_meta, correlation_id) "
                    "VALUES ('Look at this.', 'juniper', 'assumed', 'hub', 'hub_orion', %s, 'c-1')",
                    (json.dumps({"carried": brought.model_dump(mode="json")}),))
    yield lambda: mesh_edge.load_guard(PG, ttl_sec=0)
    with conn.cursor() as cur:
        drop(cur)
    conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reply, goes_out", [
    (BROUGHT, False),
    ("Somebody told me his cousin keeps a quillfeather lantern under the stairs for winter.", False),     # a run of eight words
    ("A lamp is a small promise.", True),
    # What code does not catch, and only the look of a model can: other words for the same thing, and a line under eight words.
    ("I heard of a lantern named after a feather, kept ready for bad weather.", True), (SHORT, True)])
async def test_a_reply_that_repeats_words_juniper_brought_is_not_posted(planted, monkeypatch, reply, goes_out):
    answer, seen = await turn(monkeypatch, final_text=reply, guard=planted)
    assert seen.looked, "the look ran, and said post"
    if goes_out:
        assert answer["outgoing"] == {"verdict": "post", "text": reply, "reason": ""}
    else:
        assert answer["outgoing"] == {"verdict": "hold", "text": "", "reason": "copied:chat_someone"}
        assert "quillfeather" not in json.dumps(answer)
