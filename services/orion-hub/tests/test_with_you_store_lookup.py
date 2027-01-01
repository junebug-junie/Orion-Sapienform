"""Hub with-you source lookup: a project copies from_want_id; a live chat turn is a real source."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from orion.hub import live_turns

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from with_you_store import PostgresStore  # noqa: E402

WANT = "want_9b6f1ddff16a"


class FakeConn:
    def __init__(self, *, project=None, chat=None, want=None, other=None):
        self.project = project
        self.chat = chat
        self.want = want
        self.other = other

    async def fetchrow(self, sql, *args):
        if "FROM orion_project" in sql:
            return self.project
        if "FROM chat_history_log" in sql:
            return self.chat
        if "FROM orion_want_event" in sql:
            return self.want
        if any(name in sql for name in (
            "episode_memory_referent", "temporal_self_event", "grammar_acts", "episode_memory",
        )):
            return self.other
        return None


def test_project_lookup_copies_from_want_id():
    store = PostgresStore(pool=None)
    conn = FakeConn(project={"project_id": "guess", "from_want_id": WANT})
    found, copied = asyncio.run(store._lookup_source(conn, "project", "project:guess"))
    assert found is True
    assert copied == WANT


def test_live_chat_turn_is_a_source_before_history_is_written():
    store = PostgresStore(pool=None)
    conn = FakeConn(chat=None)
    with live_turns.opened("turn-live", browser_turn_outside_docker=False):
        found, copied = asyncio.run(store._lookup_source(conn, "chat", "chat:turn-live"))
    assert found is True
    assert copied is None


def test_unknown_chat_is_not_a_source():
    store = PostgresStore(pool=None)
    conn = FakeConn(chat=None)
    found, copied = asyncio.run(store._lookup_source(conn, "chat", "chat:never-ran"))
    assert found is False
    assert copied is None


def test_an_unknown_other_record_is_not_a_source():
    store = PostgresStore(pool=None)
    conn = FakeConn(other=None)
    found, copied = asyncio.run(store._lookup_source(conn, "other", "other:no-such-record"))
    assert found is False
    assert copied is None


def test_a_named_other_record_on_file_is_a_source():
    store = PostgresStore(pool=None)
    conn = FakeConn(other={"ok": 1})
    found, copied = asyncio.run(store._lookup_source(conn, "other", "other:place:harbor"))
    assert found is True
    assert copied is None
