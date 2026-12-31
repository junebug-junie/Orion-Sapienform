"""GET /api/external-rooms/messages: what the CallSyne bridge rebuilds its ledger from. Incomplete must be an error."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts import external_room_routes as routes

ROW = {"platform": "callsyne", "room_id": "world", "thread_id": None, "transport_message_id": "9", "direction": "outbound",
       "sender_id": "orion", "sender_name": "Orion", "sender_kind": "orion", "text": "hi", "transport_ts": None,
       "created_at": datetime(2026, 12, 31, tzinfo=timezone.utc), "reply_to_message_id": "8", "delivery_ok": True,
       "answers": '["7", "8"]'}


class Pool:
    def __init__(self, rows=(), boom=None):
        self.rows, self.boom, self.asked = list(rows), boom, None

    async def fetch(self, sql, *args):
        self.asked = args
        if self.boom:
            raise self.boom
        return self.rows


def get(pool, query="platform=callsyne&hours=48"):
    app = FastAPI()
    app.include_router(routes.router)
    app.state.memory_pg_pool = pool
    return TestClient(app).get(f"/api/external-rooms/messages?{query}")


def test_rows_come_back_with_the_messages_each_reply_answers():
    pool = Pool([ROW, {**ROW, "answers": None}])
    got = get(pool)
    assert got.status_code == 200 and pool.asked == ("callsyne", 48.0, routes.MAX_ROWS + 1)
    first, second = got.json()["messages"]
    assert first["answers"] == ["7", "8"] and second["answers"] == [] and first["created_at"].startswith("2026-12-31")


@pytest.mark.parametrize("pool", [None, Pool(boom=RuntimeError("permission denied")), Pool([ROW] * 3)])
def test_what_could_not_be_read_whole_is_an_error_and_never_an_empty_list(pool, monkeypatch):
    monkeypatch.setattr(routes, "MAX_ROWS", 2)
    assert get(pool).status_code == 503


@pytest.mark.parametrize("query", ["", "platform=callsyne&hours=0", "platform=callsyne&hours=9000"])
def test_a_bad_question_is_refused(query):
    assert get(Pool(), query).status_code == 422


def test_the_table_the_query_reads_has_those_columns():
    """The bridge's rows and this query name the same columns as the table orion-sql-writer makes."""
    from pathlib import Path

    ddl = (Path(__file__).resolve().parents[3] / "services/orion-sql-writer/app/main.py").read_text(encoding="utf-8")
    table = ddl.split("CREATE TABLE IF NOT EXISTS external_room_messages (")[1].split(");")[0]
    columns = {line.split()[0] for line in table.strip().splitlines()}
    asked = routes.MESSAGES_SQL.split("SELECT ")[1].split(", metadata ->")[0].split(", ")
    assert set(asked) | {"metadata", "event_id"} <= columns
    assert SimpleNamespace(**ROW).platform == "callsyne"
