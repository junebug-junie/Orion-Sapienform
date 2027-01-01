"""Every read that takes a chat row for Juniper's reads the speaker (orion/schemas/said.py), on a real Postgres.

One row at a time: is it counted as hers? A row with no speaker (every row before the columns) and a 'juniper' row are.
An 'unknown' row never is. A clip from the car that is only assumed hers still says she spoke, but its words are not hers.
Each statement runs as written; only the parameter marks of the asyncpg and SQLAlchemy ones are turned into psycopg's.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does). Every row is invented."""
from __future__ import annotations

import asyncio
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1])]
DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

psycopg = pytest.importorskip("psycopg")
from psycopg.rows import dict_row  # noqa: E402

from app import experience_graph, feeling_store, pursuit_store, pursuit_turns, relief_store, temporal_self_store, want_life  # noqa: E402
from app.temporal_self_sources import QUERIES  # noqa: E402
from orion.attention import world_first  # noqa: E402
from orion.grammar import promise_view  # noqa: E402
from orion.living_memory import report as marks_report, sql as marks_sql  # noqa: E402
from orion.living_memory.tests import world  # noqa: E402
from orion.look_back import gather as look_back  # noqa: E402
from orion.orion_day.gather import gather_juniper_chat  # noqa: E402
from orion.orion_day.juniper_chat import JUNIPER_CHAT_SQL  # noqa: E402
from orion.regulation.juniper_turns import JUNIPER_IDLE_MINUTES_SQL  # noqa: E402
from orion.reverie.seed_selection import REHEARSE_LAST_TURN_SQL  # noqa: E402
from orion.temporal_self.sources import ADAPTERS  # noqa: E402
from scripts import report_promise_ledger as ledger  # noqa: E402

NOW = datetime(2027, 3, 20, 17, 0, tzinfo=timezone.utc)
LO, HI = NOW - timedelta(hours=2), NOW + timedelta(hours=2)
TURN = "00000000-0000-4000-8000-0000000000aa"
OTHER = "00000000-0000-4000-8000-0000000000bb"
WORDS = "How should I fire this pot?"
MORE = """
ALTER TABLE chat_history_log ADD COLUMN client_meta jsonb, ADD COLUMN spark_meta jsonb, ADD COLUMN reply_turn_id text;
CREATE TABLE external_room_messages (event_id varchar PRIMARY KEY, correlation_id varchar, delivery_ok boolean, skip_reason varchar);
CREATE TABLE chat_turn_path (chat_correlation_id text, claimed_at timestamptz);
CREATE TABLE cockpit_turn_sighting (correlation_id text, stage text, seq int, created_at timestamp, raw jsonb);
CREATE TABLE harness_turn_trace (correlation_id text, chat_correlation_id text, created_at timestamptz, run_artifact jsonb);
CREATE TABLE attention_salience_trace (trace_id text, loop_id text, scope text, correlation_id text, created_at timestamptz,
  description text, target_type text);
"""
# (speaker, speaker_basis, door)
SAID = {"not recorded": (None, None, None), "juniper": ("juniper", "assumed", "hub"), "unknown": ("unknown", "none", "car"),
        "car, assumed": ("juniper", "assumed", "car")}
SHE_SPOKE = {"not recorded", "juniper", "car, assumed"}
SHE_SAID = {"not recorded", "juniper"}
SOURCE = {q.kind: q.sql for q in QUERIES}


def _marks(sql: str) -> str:
    """asyncpg's $1 and SQLAlchemy's :since as psycopg's %(p1)s and %(since)s."""
    return re.sub(r"(?<!:):([a-z]\w*)", r"%(\1)s", re.sub(r"\$(\d)", r"%(p\1)s", sql.replace("%", "%%")))


@pytest.fixture
def conn():
    schema = "who_spoke_" + uuid4().hex[:10]
    with psycopg.connect(DSN, autocommit=True, row_factory=dict_row) as c:
        c.execute(f'CREATE SCHEMA "{schema}"')
        try:
            c.execute(f'SET search_path = "{schema}"')
            c.execute(world.TABLES + MORE)
            yield c
        finally:
            c.execute(f'DROP SCHEMA "{schema}" CASCADE')


def put(c, kind: str, *, corr: str = TURN, at: datetime = NOW, prompt: str = WORDS) -> None:
    c.execute("INSERT INTO chat_history_log (id, correlation_id, source, session_id, prompt, response, created_at, client_meta,"
              " spark_meta, speaker, speaker_basis, door) VALUES (%s, %s, 'hub_orion', 's', %s, 'Slowly.', %s, '{}',"
              """ '{"turn_change_appraisal": {"valence": 0.2}}', %s, %s, %s)""",
              ("chat-" + corr, corr, prompt, at.replace(tzinfo=None), *SAID[kind]))


def counted(c, hit) -> set[str]:
    out = set()
    for kind in SAID:
        c.execute("TRUNCATE chat_history_log")
        put(c, kind)
        if hit():
            out.add(kind)
    return out


WINDOW = {"lo": LO, "hi": HI, "since": LO, "until": HI, "now": HI, "as_of": HI}
MARKS = {**WINDOW, "skip": [], "limit": 10}
READS = {
    "want: her next chat": (want_life.JUNIPER_CHAT_SQL, {"plan_at": LO, "own_turn": "plan"}, SHE_SPOKE),
    "pursuit: she answered": (pursuit_store.JUNIPER_SAID_SQL, {"ids": [TURN], "asked_in": "ask", "since": LO}, SHE_SPOKE),
    "pursuit: she wrote": (pursuit_turns.JUNIPER_WROTE_SQL, {"since": LO, "own_turn": "own"}, SHE_SPOKE),
    "hunger: her last message": (temporal_self_store.HUNGER_JUNIPER_SQL, WINDOW, SHE_SPOKE),
    "relief: her messages": (relief_store.JUNIPER_SQL, WINDOW, SHE_SPOKE),
    "feeling: turns with her": (feeling_store.TURNS_SQL, WINDOW, SHE_SPOKE),
    "idle clock": (JUNIPER_IDLE_MINUTES_SQL, {}, SHE_SPOKE),
    "attention: her turns": (_marks(world_first.CHAT_TURN_TIMES_SQL), {"since": LO.replace(tzinfo=None)}, SHE_SPOKE),
    "attention: what she said": (_marks(world_first.CHAT_LATEST_TURN_SQL), {"since": LO.replace(tzinfo=None)}, SHE_SAID),
    "look back: what she wrote next": (look_back.NEXT_CHAT_SQL, {"after": LO}, SHE_SAID),
    # The line quotes the message beside her name, so the words have to be hers.
    "look back: it came up with her": (look_back.CHAT_NAMING_SQL, {"after": LO, "key": "pot"}, SHE_SAID),
    "reverie: her last turn": (REHEARSE_LAST_TURN_SQL, {}, SHE_SAID),
    "promise ledger: her starts": (ledger.JUNIPER_STARTS_SQL, {"since": LO}, SHE_SPOKE),
}


@pytest.mark.parametrize("name", READS)
def test_only_a_row_that_may_be_hers_is_read_as_hers(conn, name):
    sql, params, expected = READS[name]

    def hit():
        rows = conn.execute(sql, params).fetchall()
        return any(v is not None for r in rows for v in r.values())

    assert counted(conn, hit) == expected


def test_her_words_and_her_turns_in_the_promise_report(conn):
    conn.execute("INSERT INTO harness_turn_trace VALUES (%s, NULL, %s, '{}')", (TURN, NOW))
    judged = lambda: conn.execute(ledger.JUDGED_SQL, {"since": LO}).fetchall()  # noqa: E731
    assert counted(conn, judged) == SHE_SPOKE
    assert counted(conn, lambda: any(r["juniper_said"] for r in judged())) == SHE_SAID

    def previous_is_hers():
        put(conn, "juniper", corr=OTHER, at=NOW + timedelta(minutes=5))
        conn.execute("UPDATE harness_turn_trace SET correlation_id = %s", (OTHER,))
        [row] = judged()
        return row["prev_is_juniper"]

    assert counted(conn, previous_is_hers) == SHE_SPOKE


def test_a_reply_to_somebody_else_is_no_reading_of_a_chat_with_her(conn):
    conn.execute("INSERT INTO episode_memory (memory_id, statement, occurred_at, created_at, strength, status, confirmation_state)"
                 " VALUES (%s, 'The kiln was hot.', %s, %s, 0.6, 'active', 'unconfirmed')", (world.KILN.split(":")[1], LO, LO))
    conn.execute("INSERT INTO recall_telemetry (corr_id, created_at, lived_status, lived_trace) VALUES (%s, %s, 'ok', %s)",
                 (TURN, NOW, f'{{"injected_ids": ["{world.KILN}"], "candidate_ids": ["{world.KILN}"]}}'))
    turns = lambda: conn.execute(marks_sql.TURNS_SQL, MARKS).fetchall()  # noqa: E731
    # The reader is shown the message as "Juniper: ...", so its words have to be hers.
    assert counted(conn, turns) == SHE_SAID
    assert counted(conn, lambda: conn.execute(marks_report.TURNS_OFFERED_SQL, MARKS).fetchall()) == SHE_SAID

    # The lines before it are labelled "Juniper" too.
    seen = set()
    for kind in SAID:
        conn.execute("TRUNCATE chat_history_log")
        put(conn, "juniper")
        put(conn, kind, corr=OTHER, at=NOW - timedelta(minutes=5), prompt="And the glaze?")
        if turns()[0]["earlier"]:
            seen.add(kind)
    assert seen == SHE_SAID


def test_the_chronicle_names_another_speaker_guest_and_never_her(conn):
    def speaker():
        [row] = conn.execute(SOURCE["chat_turn"], WINDOW).fetchall()
        event = ADAPTERS["chat_turn"](row, "America/Denver")
        assert (event.subject_ref is not None) == (event.payload["speaker"] == "juniper")  # only her turns make her conversation
        return event.payload["speaker"] == "juniper"

    assert counted(conn, speaker) == SHE_SPOKE


def test_a_loop_raised_by_somebody_else_is_no_turn_with_her_and_not_her_words(conn):
    conn.execute("INSERT INTO attention_salience_trace VALUES ('t', 'l', 'chat', %s, %s, 'this pot', 'x')", (TURN, NOW))
    loop = lambda: conn.execute(SOURCE["attention_loop_raised"], WINDOW).fetchone()  # noqa: E731
    assert counted(conn, lambda: loop()["chat_turn"]) == SHE_SPOKE
    assert counted(conn, lambda: loop()["words_in_prompt"]) == SHE_SAID


def test_the_turn_orion_is_in_is_held_whoever_speaks(conn, monkeypatch):
    """Not a claim about her: load_held's first read must keep finding the running turn."""
    seen = []

    async def rows(_conn, sql, **params):
        if "chat_history_log" in sql:
            seen.append(conn.execute(sql, params).fetchall())
            return seen[-1]
        return []

    monkeypatch.setattr(experience_graph, "_rows", rows)
    held = lambda: asyncio.run(experience_graph.load_held(None, NOW + timedelta(minutes=1), []))  # noqa: E731
    assert counted(conn, held) == set(SAID)
    assert len(seen) == len(SAID)


def test_the_previous_turn_is_hers_only_when_she_spoke_it(conn):
    params = {"sid": "s", "corr": OTHER, "ttl": 3600}
    sql = _marks(promise_view.PREVIOUS_TURN_SQL)
    assert counted(conn, lambda: conn.execute(sql, params).fetchone()["is_juniper"]) == SHE_SPOKE


def test_the_day_letter_keeps_a_talk_at_the_car_and_leaves_out_somebody_else_at_the_hub(conn, monkeypatch):
    monkeypatch.setitem(SAID, "unknown, at the hub", ("unknown", "none", "hub"))
    monkeypatch.setitem(SAID, "car clock", ("orion", "none", "car"))
    asker = {}

    class Reader:
        async def fetch(self, sql, start, end, sources):
            assert sql == JUNIPER_CHAT_SQL
            return conn.execute(_marks(sql), {"p1": start, "p2": end, "p3": list(sources)}).fetchall()

    for kind in SAID:
        conn.execute("TRUNCATE chat_history_log")
        put(conn, kind)
        asker[kind] = [(t.asker, t.prompt) for t in asyncio.run(gather_juniper_chat(Reader(), LO, HI))]
    assert asker == {"not recorded": [("Juniper", WORDS)], "juniper": [("Juniper", WORDS)], "unknown": [("Someone at the car", WORDS)],
                     "car, assumed": [("Someone at the car", WORDS)], "car clock": [("Orion", "")], "unknown, at the hub": []}


def test_a_reply_to_a_message_that_brought_other_peoples_words_says_it_may_repeat_them(conn):
    """The day letter and the dream night show Orion's reply beside "Juniper:", without the parts."""
    from orion.memory.dream_day import RESOLVE_SQL

    note = "What this reply repeats from them is theirs, not hers."
    parts = ('{"carried": {"carrier": "juniper", "parts": [{"n": 1, "speaker": "unknown", "speaker_basis": "none", "words": "own", '
             '"text": "Pears rot."}]}}')

    class Reader:
        async def fetch(self, sql, start, end, sources):
            return conn.execute(_marks(sql), {"p1": start, "p2": end, "p3": list(sources)}).fetchall()

    put(conn, "juniper")
    for meta, noted in (("{}", False), (parts, True)):
        conn.execute("UPDATE chat_history_log SET client_meta = %s", (meta,))
        [turn] = asyncio.run(gather_juniper_chat(Reader(), LO, HI))
        [night, _by_correlation] = conn.execute(RESOLVE_SQL["chat_turn"], (["chat-" + TURN], [])).fetchall()
        for text in (turn.response, night["text"], night["detail"]):
            assert (note in text) is noted and text.endswith("Slowly.")


def test_a_part_has_its_own_id_and_its_message_is_still_found(conn):
    from orion.refs import canonical_ref

    assert canonical_ref("chat_carried:turn-1#2") == "chat_turn:turn-1" and canonical_ref("chat_prompt:turn-1") == "chat_turn:turn-1"
    conn.execute("CREATE TEMP TABLE episode_memory (memory_id text, created_at timestamptz); "
                 "CREATE TEMP TABLE episode_memory_evidence (memory_id text, source_kind text, source_id text, verified boolean)")
    conn.execute("INSERT INTO episode_memory VALUES ('m', %s)", (NOW,))
    conn.execute("INSERT INTO episode_memory_evidence VALUES ('m', 'chat_carried', 'turn-1#2', true), ('m', 'chat_prompt', 'turn-0', true)")
    [writer] = [w for w in experience_graph.WRITERS if w.name == "chat"]
    rows = conn.execute(writer.sql, {"lo": LO, "hi": HI}).fetchall()
    assert {(r["to_ref"], r["evidence_ref"]) for r in rows} == {
        ("chat_turn:turn-1", "episode_memory_evidence:m:chat_carried:turn-1#2"), ("chat_turn:turn-0", "episode_memory_evidence:m:chat_prompt:turn-0")}
