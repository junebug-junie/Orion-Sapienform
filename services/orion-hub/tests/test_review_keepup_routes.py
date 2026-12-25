"""Hub switch for automatic Claude keep-up: GET defaults on, POST turns it off and back on."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

HUB_ROOT = Path(__file__).resolve().parents[1]
for p in (str(HUB_ROOT.parents[1]), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import review_keepup_routes as routes  # noqa: E402

PAGE = {"X-Requested-With": "orion-hub", "Content-Type": "application/json"}


class FakePool:
    def __init__(self):
        self.enabled = None  # no row: on

    async def fetchrow(self, sql, *args):
        assert "orion_review_keepup_switch" in sql
        if self.enabled is None:
            return None
        return {"enabled": self.enabled}

    async def execute(self, sql, enabled):
        assert "orion_review_keepup_switch" in sql
        self.enabled = bool(enabled)
        return "INSERT 1"


def _client(pool=None, ip="192.168.1.20"):
    app = FastAPI()
    if pool is not None:
        app.state.memory_pg_pool = pool
    app.include_router(routes.router)

    async def from_ip(scope, receive, send):
        await app({**scope, "client": (ip, 5000)} if scope["type"] == "http" else scope, receive, send)

    return TestClient(from_ip)


def test_no_row_means_keepup_is_on():
    client = _client(FakePool())
    assert client.get("/api/review-keepup").json() == {"enabled": True}


def test_post_turns_keepup_off_and_back_on():
    pool = FakePool()
    client = _client(pool)
    off = client.post("/api/review-keepup", json={"enabled": False}, headers=PAGE)
    assert off.status_code == 200
    assert off.json() == {"enabled": False}
    assert client.get("/api/review-keepup").json() == {"enabled": False}
    on = client.post("/api/review-keepup", json={"enabled": True}, headers=PAGE)
    assert on.json() == {"enabled": True}
    assert pool.enabled is True


def test_post_without_the_hub_page_header_is_refused():
    client = _client(FakePool())
    resp = client.post("/api/review-keepup", json={"enabled": False})
    assert resp.status_code == 403
    assert client.get("/api/review-keepup").json() == {"enabled": True}


def test_post_from_a_docker_caller_is_refused():
    client = _client(FakePool(), ip="172.18.0.4")
    resp = client.post("/api/review-keepup", json={"enabled": False}, headers=PAGE)
    assert resp.status_code == 403
    assert client.get("/api/review-keepup").json() == {"enabled": True}


def test_get_without_postgres_is_503():
    assert _client().get("/api/review-keepup").status_code == 503


def test_hub_main_mounts_the_keepup_switch():
    main = (HUB_ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
    assert "app.include_router(review_keepup_router)" in main
