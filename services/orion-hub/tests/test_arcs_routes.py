"""GET /api/arcs: loopback/tailnet only, newest or one Denver day from orion_dev_arc_roundup."""
from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from orion.dev_arcs.group import denver_today
from scripts import arcs_routes


def _app(pool):
    app = FastAPI()
    app.state.memory_pg_pool = pool
    app.include_router(arcs_routes.router)
    return app


def _req(pool, host="127.0.0.1"):
    return SimpleNamespace(
        client=SimpleNamespace(host=host),
        app=SimpleNamespace(state=SimpleNamespace(memory_pg_pool=pool)),
    )


def _body(result):
    if isinstance(result, JSONResponse):
        return result.status_code, json.loads(result.body)
    return 200, result


class _Conn:
    def __init__(self, row=None, missing=False):
        self.row = row
        self.missing = missing
        self.calls = []

    async def fetchrow(self, sql, *args):
        self.calls.append((sql, args))
        if self.missing:
            from asyncpg.exceptions import UndefinedTableError

            raise UndefinedTableError('relation "orion_dev_arc_roundup" does not exist')
        return self.row


class _Pool:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        return self

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *a):
        return False


TODAY_ROW = {
    "day_id": "2026-12-25",
    "written_at": None,
    "payload": {"day": "2026-12-25", "main_arcs": []},
    "sources": {"github": {"status": "ok"}},
}


def test_lan_is_403():
    client = TestClient(_app(pool=None))
    # TestClient uses "testclient" as host; force a LAN client via the route helper.
    assert arcs_routes.client_allowed("192.168.1.9") is False
    assert arcs_routes.client_allowed("127.0.0.1") is True
    assert arcs_routes.client_allowed("100.92.216.81") is True
    # Real TestClient host is not an IP, so the live check refuses it.
    denied = client.get("/api/arcs")
    assert denied.status_code == 403
    assert denied.json() == {"error": "work in play is shown to loopback and tailnet clients only"}


def test_lan_route_is_403_and_tailscale_is_allowed():
    pool = _Pool(_Conn(row=TODAY_ROW))
    status, body = _body(asyncio.run(arcs_routes.get_arcs(_req(pool, host="192.168.1.9"))))
    assert status == 403
    assert body == {"error": "work in play is shown to loopback and tailnet clients only"}
    status, body = _body(asyncio.run(arcs_routes.get_arcs(_req(pool, host="100.92.216.81"))))
    assert status == 200
    assert body["ok"] is True
    assert body["day"] == "2026-12-25"


def test_missing_table_is_a_note_not_empty_ok():
    class Boom:
        def acquire(self):
            return self

        async def __aenter__(self):
            raise Exception("undefined table")

        async def __aexit__(self, *a):
            return False

    status, body = _body(asyncio.run(arcs_routes.get_arcs(_req(Boom()))))
    assert status == 200
    assert body["ok"] is True
    assert body["payload"] is None
    assert body["notes"] == ["orion_dev_arc_roundup_unavailable"]

    status, body = _body(asyncio.run(arcs_routes.get_arcs(_req(_Pool(_Conn(missing=True))))))
    assert status == 200
    assert body["ok"] is True
    assert body["payload"] is None
    assert body["notes"] == ["orion_dev_arc_roundup_unavailable"]


def test_loopback_reads_newest_row():
    class Conn:
        async def fetchrow(self, sql, *args):
            return {"day_id": "2026-12-25", "written_at": None,
                    "payload": {"day": "2026-12-25", "main_arcs": []},
                    "sources": {"github": {"status": "ok"}}}

    class Pool:
        def acquire(self):
            return self

        async def __aenter__(self):
            return Conn()

        async def __aexit__(self, *a):
            return False

    req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"),
                          app=SimpleNamespace(state=SimpleNamespace(memory_pg_pool=Pool())))
    body = asyncio.run(arcs_routes.get_arcs(req))
    assert body["ok"] is True
    assert body["day"] == "2026-12-25"
    assert body["payload"] == {"day": "2026-12-25", "main_arcs": []}
    assert body["sources"] == {"github": {"status": "ok"}}
    assert body["notes"] == []
    assert set(body) >= {"ok", "day", "written_at", "stale", "payload", "sources", "notes"}


def test_no_row_is_no_page_yet():
    status, body = _body(asyncio.run(arcs_routes.get_arcs(_req(_Pool(_Conn(row=None))))))
    assert status == 200
    assert body["ok"] is True
    assert body["payload"] is None
    assert body["notes"] == ["no_page_yet"]


def test_stale_when_day_id_is_not_denver_today():
    from datetime import timedelta

    today = denver_today()
    older = (date.fromisoformat(today) - timedelta(days=1)).isoformat()
    yesterday = {
        "day_id": older,
        "written_at": datetime(2026, 12, 24, 13, 0, tzinfo=timezone.utc),
        "payload": {"day": older, "main_arcs": []},
        "sources": {"github": {"status": "ok"}},
    }
    body = asyncio.run(arcs_routes.get_arcs(_req(_Pool(_Conn(row=yesterday)))))
    assert body["day"] == older
    assert body["stale"] is True
    assert body["written_at"] == "2026-12-24T13:00:00+00:00"

    today = dict(TODAY_ROW)
    today["day_id"] = date.fromisoformat(denver_today())
    today["payload"] = {"day": denver_today(), "main_arcs": []}
    body = asyncio.run(arcs_routes.get_arcs(_req(_Pool(_Conn(row=today)))))
    assert body["day"] == denver_today()
    assert body["stale"] is False


def test_a_past_day_asked_for_by_date_is_a_past_day_not_stale():
    row = {"day_id": date(2026, 12, 19), "written_at": None,
           "payload": {"day": "2026-12-19", "main_arcs": []}, "sources": {}}
    body = asyncio.run(arcs_routes.get_arcs_day(_req(_Pool(_Conn(row=row))), "2026-12-19"))
    assert body["stale"] is False
    assert body["past_day"] is True
    newest = asyncio.run(arcs_routes.get_arcs(_req(_Pool(_Conn(row=row)))))
    assert newest["stale"] is True
    assert newest["past_day"] is False


def test_day_route_rejects_non_iso_day_and_reads_that_day():
    conn = _Conn(row=TODAY_ROW)
    pool = _Pool(conn)
    status, body = _body(asyncio.run(arcs_routes.get_arcs_day(_req(pool), "25-12-2026")))
    assert status == 400
    status, body = _body(asyncio.run(arcs_routes.get_arcs_day(_req(pool), "2026-12-25")))
    assert status == 200
    assert body["ok"] is True
    assert body["day"] == "2026-12-25"
    assert conn.calls[-1][1][0] in ("2026-12-25", date(2026, 12, 25))


def test_get_arcs_returns_write_enabled_from_settings(monkeypatch):
    monkeypatch.setattr(arcs_routes.settings, "HUB_ARCS_ROUNDUP_ENABLED", True)
    status, body = _body(asyncio.run(arcs_routes.get_arcs(_req(_Pool(_Conn(row=TODAY_ROW))))))
    assert status == 200
    assert body["write_enabled"] is True

    monkeypatch.setattr(arcs_routes.settings, "HUB_ARCS_ROUNDUP_ENABLED", False)
    status, body = _body(asyncio.run(arcs_routes.get_arcs(_req(_Pool(_Conn(row=TODAY_ROW))))))
    assert status == 200
    assert body["write_enabled"] is False

    status, body = _body(asyncio.run(arcs_routes.get_arcs(_req(_Pool(_Conn(row=None))))))
    assert status == 200
    assert body["write_enabled"] is False
    assert body["notes"] == ["no_page_yet"]


def test_routes_are_mounted_on_the_hub_app():
    from pathlib import Path

    main = (Path(__file__).resolve().parents[1] / "scripts" / "main.py").read_text()
    assert "from scripts.arcs_routes import router as arcs_router" in main
    assert "app.include_router(arcs_router)" in main
    paths = {getattr(r, "path", None) for r in arcs_routes.router.routes}
    assert "/api/arcs" in paths
    assert "/api/arcs/{day}" in paths
