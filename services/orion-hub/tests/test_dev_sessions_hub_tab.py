"""Hub Sessions tab: static wiring, the server-side read of the map server's
/sessions.json, and Orion's rule (issue #4193) that Hub never proxies the map server's
terminal, pairing or resume routes."""

from __future__ import annotations

import ast
import asyncio
import json
from types import SimpleNamespace
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

HUB = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB.parents[1]
for candidate in (str(REPO_ROOT), str(HUB)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)
for key, value in {
    "CHANNEL_VOICE_TRANSCRIPT": "orion:voice:transcript",
    "CHANNEL_VOICE_LLM": "orion:voice:llm",
    "CHANNEL_VOICE_TTS": "orion:voice:tts",
    "CHANNEL_COLLAPSE_INTAKE": "orion:collapse:intake",
    "CHANNEL_COLLAPSE_TRIAGE": "orion:collapse:triage",
}.items():
    os.environ.setdefault(key, value)

INDEX = (HUB / "templates/index.html").read_text(encoding="utf-8")
APP_JS = (HUB / "static/js/app.js").read_text(encoding="utf-8")
TAB_JS_PATH = HUB / "static/js/dev-sessions.js"
TAB_JS = TAB_JS_PATH.read_text(encoding="utf-8")
ROUTES_PY = HUB / "scripts/dev_universe_routes.py"
# Map-server paths that need its pairing cookie on its own origin. Hub must never serve
# or forward any of them.
FORBIDDEN = ("/term", "/pair", "/resume", "/sessions/token")
# Route decorators (@router.get("/x")) and add_*_route calls; a dict's .get("x") is not a route.
_ROUTE_RE = re.compile(r"""(?:@[\w.]+\.(?:get|post|put|patch|delete|api_route|websocket|route)|\.add_api_route|\.add_websocket_route|\.add_route|\.mount)\(\s*[rf]?["']([^"']*)["']""")
_PREFIX_RE = re.compile(r"""APIRouter\([^)]*prefix\s*=\s*["']([^"']*)["']""")


def test_index_has_button_section_table_and_script() -> None:
    assert 'id="devSessionsTabButton"' in INDEX
    assert 'data-hash-target="#dev-sessions"' in INDEX
    assert '<section id="dev-sessions" data-panel="dev-sessions"' in INDEX
    for element_id in ("devSessionsRows", "devSessionsQuery", "devSessionsSource", "devSessionsLive",
                       "devSessionsStatus", "devSessionsMapFrame", "devSessionsMapNote", "devSessionsMapLink"):
        assert f'id="{element_id}"' in INDEX, element_id
    assert 'src="/static/js/dev-sessions.js?v={{HUB_UI_ASSET_VERSION}}"' in INDEX
    assert "Last typed" in INDEX
    assert 'value="on-screen"' in INDEX
    assert "last_typed_at" in TAB_JS
    assert "typed_ledger" in TAB_JS
    assert "on_screen_saved" in TAB_JS
    assert "unread" in TAB_JS
    assert "no on-screen set is saved" in TAB_JS


def test_app_js_routes_hash_click_and_visibility() -> None:
    for needle in ('getElementById("devSessionsTabButton")', 'getElementById("dev-sessions")',
                   'setActiveTab("dev-sessions")', 'h === "#dev-sessions"',
                   "styleTabButton(devSessionsTabButton, isDevSessions)",
                   'devSessionsPanelEl.classList.toggle("hidden", !isDevSessions)', "hub:dev-sessions-visible"):
        assert needle in APP_JS, needle


def test_every_id_the_tab_js_reads_exists_in_the_page() -> None:
    read = set(re.findall(r'el\("([A-Za-z-]+)"\)', TAB_JS))
    assert {"devSessionsRows", "devSessionsStatus", "dev-sessions"} <= read
    for element_id in read:
        assert f'id="{element_id}"' in INDEX, element_id


def _hub_route_paths() -> list[tuple[str, str]]:
    out = []
    for py in sorted((HUB / "scripts").rglob("*.py")) + sorted((HUB / "app").rglob("*.py")):
        text = py.read_text(encoding="utf-8", errors="replace")
        prefixes = _PREFIX_RE.findall(text) or [""]
        for path in _ROUTE_RE.findall(text):
            for prefix in prefixes:
                out.append((py.name, prefix + path))
    return out


def test_hub_has_no_route_reaching_the_terminal_pairing_or_resume() -> None:
    routes = _hub_route_paths()
    assert ("dev_universe_routes.py", "/api/dev-universe/sessions") in routes  # the scan sees real routes
    for name, path in routes:
        if "dev-universe" in path or name == "dev_universe_routes.py":
            assert path == "/api/dev-universe/sessions", (name, path)
        segments = "/" + path.strip("/")
        for bad in FORBIDDEN:
            assert not re.search(re.escape(bad) + r"(/|$|\?)", segments), (name, path)


def _code_strings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


def test_the_only_map_server_path_hub_requests_is_sessions_json() -> None:
    strings = _code_strings(ROUTES_PY)
    assert "/sessions.json" in strings
    for s in strings:
        for bad in FORBIDDEN:
            assert bad not in s, s
    # The tab's JavaScript links to the map server only through /sessions (focused row) and /.
    code = re.sub(r"//[^\n]*", "", TAB_JS)
    for bad in FORBIDDEN:
        assert bad + "?" not in code and '"' + bad + '"' not in code and bad + "/" not in code, bad
    assert 'mapUrl + "/sessions?focus="' in code


def _call_route(monkeypatch, handler, **params):
    from scripts import dev_universe_routes as mod

    seen = {}

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler(seen))
        return real(*args, **kwargs)

    real = httpx.AsyncClient
    monkeypatch.setattr(mod.httpx, "AsyncClient", factory)
    monkeypatch.setattr(mod.settings, "HUB_DEV_UNIVERSE_URL", "http://map.test:8790/", raising=False)
    defaults = {"q": "", "source": "", "live": "", "headless": "", "limit": 100}
    client = params.pop("client", "127.0.0.1")
    request = SimpleNamespace(client=SimpleNamespace(host=client))
    resp = asyncio.run(mod.dev_universe_sessions(request, **{**defaults, **params}))
    return resp, json.loads(resp.body), seen


def test_proxy_reads_sessions_json_and_marks_hub_unpaired(monkeypatch) -> None:
    def handler(seen):
        def h(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["cookie"] = request.headers.get("cookie")
            return httpx.Response(200, json={"schema": "orion.dev_universe.sessions.v1", "paired": True, "sessions": []})
        return h

    resp, body, seen = _call_route(monkeypatch, handler, q="sky", source="cursor")
    assert resp.status_code == 200
    assert seen["url"].startswith("http://map.test:8790/sessions.json?")
    assert "q=sky" in seen["url"] and "source=cursor" in seen["url"]
    assert seen["cookie"] is None  # Hub never carries a pairing cookie upstream
    assert body["paired"] is False and body["map_url"] == "http://map.test:8790"


def test_hub_accepts_the_was_on_screen_filter(monkeypatch) -> None:
    import inspect
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from scripts import dev_universe_routes as mod

    pattern = inspect.signature(mod.dev_universe_sessions).parameters["live"].default
    assert "on-screen" in str(getattr(pattern, "metadata", pattern))

    def handler(seen):
        def h(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            return httpx.Response(200, json={"schema": "orion.dev_universe.sessions.v1", "paired": True, "sessions": []})
        return h

    seen = {}
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler(seen))
        return real(*args, **kwargs)

    monkeypatch.setattr(mod.httpx, "AsyncClient", factory)
    monkeypatch.setattr(mod.settings, "HUB_DEV_UNIVERSE_URL", "http://map.test:8790/", raising=False)
    monkeypatch.setattr(mod, "client_allowed", lambda host: True)
    app = FastAPI()
    app.include_router(mod.router)
    resp = TestClient(app).get("/api/dev-universe/sessions?live=on-screen")
    assert resp.status_code == 200
    assert "live=on-screen" in seen["url"]


def test_proxy_reports_an_unreachable_map_server(monkeypatch) -> None:
    def handler(seen):
        def h(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)
        return h

    resp, body, _ = _call_route(monkeypatch, handler)
    assert resp.status_code == 502 and "unreachable" in body["error"]


def test_tab_js_cases_pass_under_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not on PATH -- dev-sessions.test.js was NOT executed")
    result = subprocess.run([node, "--test", "--test-reporter=tap", str(HUB / "static/js/dev-sessions.test.js")],
                            capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "# fail 0" in result.stdout and "# pass 6" in result.stdout, result.stdout


def test_proxy_answers_only_loopback_and_tailnet_clients(monkeypatch) -> None:
    def handler(seen):
        def h(request: httpx.Request) -> httpx.Response:
            seen["called"] = True
            return httpx.Response(200, json={"sessions": []})
        return h

    resp, body, seen = _call_route(monkeypatch, handler, client="192.168.1.20")
    assert resp.status_code == 403 and "called" not in seen
    for ok in ("100.92.216.81", "127.0.0.1", "::ffff:127.0.0.1"):
        assert _call_route(monkeypatch, handler, client=ok)[0].status_code == 200


def test_proxy_reports_a_non_json_upstream_answer(monkeypatch) -> None:
    def handler(seen):
        def h(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, text="host not allowed")
        return h

    resp, body, _ = _call_route(monkeypatch, handler)
    assert resp.status_code == 502 and "403" in body["error"] and "host not allowed" in body["error"]


def test_proxy_passes_the_headless_filter_upstream(monkeypatch) -> None:
    def handler(seen):
        def h(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            return httpx.Response(200, json={"sessions": []})
        return h

    _, _, seen = _call_route(monkeypatch, handler, headless="show")
    assert "headless=show" in seen["url"]



# The control plane (orion/dev_universe/control/server.py, 127.0.0.1:8791) spawns sessions,
# types into them and resolves tangents. Hub never reaches it: no Hub route under /control,
# no Hub code that names its port, and no POST from the Sessions tab's server route. The map
# server proxies only three control-plane GETs (/control/tangents, /control/digest,
# /control/events); Hub may read those later through the map server, never write.
CONTROL_PLANE_WRITES = ("/handoffs", "/prime/start", "/resolve", "/message", "/handoff")


def _hub_sources() -> list[Path]:
    out = sorted((HUB / "scripts").rglob("*.py")) + sorted((HUB / "app").rglob("*.py"))
    out += [p for p in sorted((HUB / "static/js").rglob("*.js")) if not p.name.endswith(".test.js")]
    out += sorted((HUB / "templates").rglob("*.html"))
    return [p for p in out if "node_modules" not in p.parts]


def test_hub_has_no_route_reaching_the_control_plane_or_resume() -> None:
    routes = _hub_route_paths()
    assert routes  # the scan sees real routes
    for name, path in routes:
        segments = "/" + path.strip("/")
        # The map server's /control/* reads, mounted at Hub's root or under a dev-universe path.
        # (Other Hub routes such as /api/gpu-pool/control are Hub's own and unrelated.)
        assert not re.match(r"/control(/|$)", segments), (name, path)
        if "dev-universe" in path or name == "dev_universe_routes.py":
            assert not re.search(r"/control(/|$)", segments), (name, path)
        assert not re.search(r"/resume(/|$|\?)", segments), (name, path)
        for bad in CONTROL_PLANE_WRITES:
            if "dev-universe" in path or name == "dev_universe_routes.py":
                assert bad not in segments, (name, path)


def test_no_hub_code_names_the_control_plane() -> None:
    for src in _hub_sources():
        text = src.read_text(encoding="utf-8", errors="replace")
        assert ":8791" not in text, src
        assert "dev_universe.control" not in text, src
        assert "X-DU-Token" not in text, src


def test_the_sessions_route_never_posts_to_the_map_server() -> None:
    tree = ast.parse(ROUTES_PY.read_text(encoding="utf-8"))
    methods = {n.func.attr for n in ast.walk(tree)
               if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr in ("post", "put", "patch", "delete", "request", "stream", "send")}
    assert methods == set(), methods
    for s in _code_strings(ROUTES_PY):
        assert "/control/" not in s and "/resume" not in s, s
