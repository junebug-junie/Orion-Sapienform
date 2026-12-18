"""Chores board routes and the page that sorts them. No turn is started."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import chore_routes as cr  # noqa: E402

JS = HUB_ROOT / "static" / "js" / "chores.js"
HTML = HUB_ROOT / "templates" / "index.html"
MAIN = HUB_ROOT / "scripts" / "main.py"


class FakeRedis:
    def __init__(self, values=None):
        self.values = dict(values or {})
        self.sets = []

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value):
        self.values[key] = value
        self.sets.append((key, value))
        return True


def _issues():
    return ([
        {"number": 10, "title": "Newer", "url": "https://github.com/junebug-junie/Orion-Sapienform/issues/10",
         "labels": [{"name": "bug"}], "updatedAt": "2026-12-18T00:00:00Z"},
        {"number": 4, "title": "Older", "url": "https://github.com/junebug-junie/Orion-Sapienform/issues/4",
         "labels": [], "updatedAt": "2026-12-01T00:00:00Z"},
    ], None)


def _client(redis, lister=_issues):
    app = FastAPI()
    app.state.chore_redis = redis
    app.state.chore_lister = lister
    app.include_router(cr.router)
    return TestClient(app), redis


def test_routes_are_mounted_and_the_card_sits_above_people():
    main = MAIN.read_text()
    assert "from scripts.chore_routes import router as chore_router" in main
    assert "app.include_router(chore_router)" in main
    html = HTML.read_text()
    assert html.index('id="visionAsksCard"') < html.index('id="choresCard"') < html.index('id="peopleCard"')
    assert 'id="choresModal"' in html
    assert '<script src="/static/js/chores.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in html
    assert "Prime chooses whether to take one" not in html
    assert "are not running yet" in html
    # The page never claims to be Orion. The only actor it sends is Juniper.
    js = JS.read_text()
    assert 'actor: "juniper"' in js
    assert "actor: \"orion\"" not in js and "actor:'orion'" not in js


def test_get_uses_orion_order_first_and_says_prime_has_not_chosen():
    redis = FakeRedis({
        cr.JUNIPER_KEY: json.dumps([4, 10]),
        cr.ORION_KEY: json.dumps([4]),
    })
    client, _redis = _client(redis)
    res = client.get("/api/chores")
    assert res.status_code == 200
    body = res.json()
    assert body["prime_order"] == [4, 10]
    assert body["my_order"] == [4, 10]
    assert body["orion_overrode"] == [4]
    assert body["outside_window"] is None
    redis.values[cr.ORION_KEY] = json.dumps([4, 999])
    aged = client.get("/api/chores").json()
    assert aged["prime_order"] == [4, 10]
    assert aged["outside_ranks"]["orion"] == [999]
    assert "#999" in aged["outside_window"]
    assert body["prime_chose"] is None
    assert body["taken_today"] is False
    assert body["dev_budget_sec"] == 7200
    assert "not running yet" in body["not_running"]


def test_juniper_put_does_not_wipe_orion_and_a_bad_actor_is_refused():
    client, redis = _client(FakeRedis({cr.ORION_KEY: json.dumps([10])}))
    res = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [10, 4]})
    assert res.status_code == 200
    assert json.loads(redis.values[cr.JUNIPER_KEY]) == [10, 4]
    assert json.loads(redis.values[cr.ORION_KEY]) == [10]
    kept = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [4, 10]})
    assert kept.status_code == 200
    assert json.loads(redis.values[cr.JUNIPER_KEY]) == [4, 10]
    redis.values[cr.JUNIPER_KEY] = json.dumps([4, 888])
    aged = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [10, 4]})
    assert aged.status_code == 200
    assert json.loads(redis.values[cr.JUNIPER_KEY]) == [10, 4, 888]
    assert set(key for key, _value in redis.sets) == {cr.JUNIPER_KEY}
    body = res.json()
    assert body == {"saved": True, "juniper_order": [10, 4], "orion_order": [10]}
    board = client.get("/api/chores").json()
    assert board["prime_order"] == [10, 4]
    assert board["cards"][0]["orion_overrode"] is True
    refused = client.put("/api/chores/order", json={"actor": "prime", "issue_numbers": [10]})
    assert refused.status_code == 422
    extra = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [4], "force": True})
    assert extra.status_code == 422


def test_the_page_route_refuses_to_write_orions_order():
    client, redis = _client(FakeRedis({
        cr.JUNIPER_KEY: json.dumps([10]),
        cr.ORION_KEY: json.dumps([]),
    }))
    res = client.put("/api/chores/order", json={"actor": "orion", "issue_numbers": [4]})
    assert res.status_code == 422
    assert json.loads(redis.values[cr.ORION_KEY]) == []
    assert redis.sets == []


def test_a_down_bus_still_shows_issues_and_refuses_a_save():
    client, _redis = _client(None)
    got = client.get("/api/chores")
    assert got.status_code == 200
    body = got.json()
    assert [card["number"] for card in body["cards"]] == [10, 4]
    assert "bus is down" in body["order_error"]
    saved = client.put("/api/chores/order", json={"actor": "juniper", "issue_numbers": [4]})
    assert saved.status_code == 503


@pytest.mark.asyncio
async def test_github_failure_is_a_sentence_and_pull_requests_are_not_chores(monkeypatch):
    monkeypatch.delenv("ORION_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)

    async def unused(*_a, **_k):
        raise AssertionError("fetch should not run without a token")

    monkeypatch.setattr(cr, "fetch_issue_page", unused)
    issues, err = await cr.list_open_issues("junebug-junie/Orion-Sapienform")
    assert issues == []
    assert err == "GitHub is not signed in, so the issues could not be read."

    async def page(_repo, _token, _page=1):
        return 200, [
            {"number": 3, "title": "A", "html_url": "https://github.com/a/b/issues/3",
             "labels": [], "updated_at": "2026-12-18T00:00:00Z"},
            {"number": 9, "title": "A pull request", "html_url": "https://github.com/a/b/pull/9",
             "pull_request": {"url": "https://api.github.com/repos/a/b/pulls/9"},
             "labels": [], "updated_at": "2026-12-18T01:00:00Z"},
        ]

    monkeypatch.setenv("ORION_GITHUB_TOKEN", "t")
    monkeypatch.setattr(cr, "fetch_issue_page", page)
    issues, err = await cr.list_open_issues("junebug-junie/Orion-Sapienform")
    assert err is None
    assert [item["number"] for item in issues] == [3]
    assert issues[0]["url"] == "https://github.com/a/b/issues/3"

    async def down(_repo, _token, _page=1):
        raise TimeoutError("slow")

    monkeypatch.setattr(cr, "fetch_issue_page", down)
    issues, err = await cr.list_open_issues("junebug-junie/Orion-Sapienform")
    assert issues == []
    assert err == "GitHub could not be reached, so the issues could not be read."
    assert "slow" not in err

    async def later_page(_repo, _token, page=1):
        if page == 1:
            rows = [{
                "number": 3, "title": "A", "html_url": "https://github.com/a/b/issues/3",
                "labels": [], "updated_at": "2026-12-18T00:00:00Z",
            }]
            rows.extend(
                {"number": 1000 + n, "title": "A pull request", "html_url": "https://github.com/a/b/pull/9",
                 "pull_request": {"url": "https://api.github.com/repos/a/b/pulls/9"},
                 "labels": [], "updated_at": "2026-12-18T01:00:00Z"}
                for n in range(cr.ISSUE_WINDOW - 1)
            )
            return 200, rows
        raise TimeoutError("slow")

    monkeypatch.setattr(cr, "fetch_issue_page", later_page)
    issues, err = await cr.list_open_issues("junebug-junie/Orion-Sapienform")
    assert [item["number"] for item in issues] == [3]
    assert err == cr.PARTIAL_LIST
    assert "slow" not in err


def _node(expr: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = f"const api = require({json.dumps(str(JS))}); process.stdout.write(JSON.stringify({expr}));"
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_page_helpers_reorder_and_do_not_invent_a_choice():
    got = _node("""[
      api.reorder([10, 4, 2], 0, 2),
      api.reorder([10, 4], 1, 0),
      api.dragAllowed(1, "prime"),
      api.dragAllowed(1, "mine"),
      api.dragAllowed(0, "prime"),
      api.issueHref("https://github.com/a/b/issues/1"),
      api.issueHref("javascript:alert(1)"),
      api.statusLine({cards: [{number: 4}], orion_overrode: [4], first_in_line: 4,
        not_running: "The two-hour turn is not running yet.", issues_error: null}),
      api.statusLine({issues_error: "GitHub did not return the issues.", cards: []}),
      api.savePlan({inflight: true, pending: null}, [4, 10]),
      api.saveSettled({inflight: true, pending: [4, 10]}),
      api.applyMineOrder({my_order: [10, 4], prime_order: [4, 10], orion_overrode: [4]}, [10, 4])
    ]""")
    assert got[0] == [4, 2, 10]
    assert got[1] == [4, 10]
    assert got[2] is False
    assert got[3] is True
    assert got[4] is True
    assert got[5] == "https://github.com/a/b/issues/1"
    assert got[6] == ""
    assert "not running yet" in got[7]
    assert "First in line" not in got[7]
    assert "has not chosen" not in got[7]
    assert got[8] == "GitHub did not return the issues."
    assert got[9]["send"] is None
    assert got[9]["pending"] == [4, 10]
    assert got[10]["send"] == [4, 10]
    assert got[11]["prime_order"] == [4, 10]
    assert got[11]["my_order"] == [10, 4]
