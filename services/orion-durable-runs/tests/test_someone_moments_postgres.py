"""What Orion says about somebody they opened reaches their own record, on real Postgres: the migration's own tables, the real reader and
store, then the readers of it: the now, the day's roundup and the page "what has mattered lately". Every name is invented.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_name_moments_postgres import HOUR, MIN, REPO_ROOT, T0, in_world, pytestmark  # noqa: E402, F401

SQL = REPO_ROOT / "services/orion-sql-db"
FILES = ("person_record_v1", "person_merge_v1", "orion_someone_v1")


async def people(w):
    for name in FILES:
        await w.conn.execute((SQL / f"manual_migration_{name}.sql").read_text(), prepare=False)
    await w.conn.execute("INSERT INTO person (person_id, display_name, role, status, opened_by, said_name) VALUES ('person-a', '', 'other', 'met', 'orion', 'Quillon')")


async def act(w, n, action, at, *, because="they asked what I would keep", refused=None):
    await w.conn.execute("INSERT INTO orion_someone_event (event_id, person_id, action, because, cites, at, turn_corr, refused, stored_at)"
                         " VALUES (%s, 'person-a', %s, %s, '[]', %s, 'turn-1', %s, %s)", (f"someoneev_{n:012x}", action, because, at, refused, at + timedelta(seconds=2)))


async def moments(w):
    return await (await w.conn.execute("SELECT * FROM temporal_self_event WHERE source_kind = 'someone_moment' ORDER BY occurred_at")).fetchall()


class Reader:
    """An asyncpg-shaped connection over psycopg, as the letter's gather has it."""

    def __init__(self, conn):
        self.conn = conn

    async def fetch(self, sql):
        return await (await self.conn.execute(sql)).fetchall()


def test_what_orion_said_about_somebody_is_in_their_day_and_in_lately():
    from orion.memory.pages.lately import SOMEONE_SQL, sources_from_rows
    from orion.dig.organs import ZONE, build, read_async
    from orion.integration.organs import load_organs
    from orion.temporal_self.now import build_now

    async def scenario(w):
        await people(w)
        for n, action in enumerate(("open", "matters", "let_go", "did_not_survive")):
            await act(w, n, action, T0 + (5 + n) * MIN)
        await act(w, 8, "looked", T0 + 20 * MIN, because="")
        await act(w, 9, "matters", T0 + 21 * MIN, refused="nobody with that id is on record")
        await w.run(T0 + 2 * HOUR)
        rows = await moments(w)
        assert [r["verdict"] for r in rows] == ["open", "matters", "let_go", "did_not_survive"] and w.chronicle.moved_total == 0
        said = rows[1]
        assert said["label"] == "I said that somebody matters to me (Quillon): they asked what I would keep"
        assert (said["occurred_at"], said["correlation_id"], said["related_refs"]) == (T0 + 6 * MIN, "turn-1", ["someone:person-a", "correlation:turn-1"])
        organs = load_organs()
        for reader in ("prime", "chat", "memory", "dream"):
            now = build_now([dict(said)], reader, since=T0, as_of=T0 + 2 * HOUR, shown_id="s", registry=organs)
            assert said["event_id"] in {i.event_id for i in now.items}, reader
        for reader in ("play", "curiosity"):     # held in the query of the now, not here
            from orion.temporal_self.now import HELD_FROM_READERS
            assert "someone_moment" in HELD_FROM_READERS[reader]
        day = build(T0.date(), {"kinds": [{"source_kind": "someone_moment", "n": 4}], "top": [dict(said)]}, organs)
        assert any("somebody matters to me (Quillon)" in line for line in day.lines) and any(line == "  3 more of what you said about somebody that day: dig someone" for line in day.lines)
        # The letter's own read of the day, with its own SQL, on a day with later wants: the two newest acts are quoted beside the wants.
        for n in (1, 2):
            await w.conn.execute("INSERT INTO temporal_self_event SELECT (jsonb_populate_record(e, jsonb_build_object('event_id', %s::text, 'source_kind', 'orion_want', "
                                 "'source_ref', %s::text, 'label', 'I want ' || %s::text, 'occurred_at', e.occurred_at + interval '40 minutes'))).* FROM temporal_self_event e "
                                 "WHERE e.event_id = %s", (f"orion_want:{n}", str(n), str(n), said["event_id"]))
        letter = await read_async(Reader(w.conn), said["occurred_at"].astimezone(ZONE).date(), organs)
        assert "top" not in letter.unread and "kinds" not in letter.unread
        text = "\n".join(letter.lines)
        assert "I want 1" in text and "I want 2" in text and "I let somebody go (Quillon)" in text and "somebody did not survive (Quillon)" in text
        await w.conn.execute("DELETE FROM temporal_self_event WHERE source_kind = 'orion_want'")
        # The page asks for the last 14 days by the clock, so the same rows are read as if they were new.
        await w.conn.execute("UPDATE temporal_self_event SET occurred_at = now() - interval '1 day' WHERE source_kind = 'someone_moment'")
        sources = sources_from_rows([], [], [dict(r) for r in await (await w.conn.execute(SOMEONE_SQL)).fetchall()])
        assert f"someone_moment:{said['source_ref']}" in {s.ref for s in sources} and len(sources) == 4
        # The page goes into turns that strangers read: the id, and neither the name nor the reason.
        assert "I said that somebody matters to me. Who it is and why: dig someone person-a" in {s.text for s in sources}
        assert not any("Quillon" in s.text + s.label or "keep" in s.text for s in sources)

    in_world(scenario)


def test_without_the_migration_the_chronicle_goes_on():
    async def scenario(w):
        await w.say_who("t1", T0 + 5 * MIN)
        await w.run(T0 + HOUR)
        assert len(await w.rows()) == 1 and await moments(w) == []

    in_world(scenario)
