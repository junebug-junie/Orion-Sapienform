"""serve.py sessions routes: /sessions.json, /sessions, the resume token, POST /resume
refusals and launch, the freshness watcher, and the poke hook. Plus resume.launch."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer

from orion.dev_universe import resume as resume_mod
from orion.dev_universe import serve
from orion.dev_universe.tests.test_serve import KEY, ORIGIN, PORT

SID = "11111111-2222-3333-4444-555555555555"
GONE = "66666666-7777-8888-9999-000000000000"
REPO = Path(__file__).resolve().parents[3]


def _snapshot(tmp_path):
    return {
        "built_at": "2026-12-08T03:00:00+00:00", "window_days": 14, "sources": {"github": {"status": "ok"}},
        "sessions": [
            {"id": SID, "source": "claude", "display_title": "Sky map", "title_source": "rename",
             "last_at": "2026-12-08T02:00:00Z", "workstream": "main", "cwd": str(tmp_path), "prs": [], "issues_filed": []},
            {"id": GONE, "source": "claude", "title": "old", "last_at": "2026-12-01T00:00:00Z", "workstream": "gone",
             "cwd": str(tmp_path / "removed-worktree"), "prs": [], "issues_filed": []},
        ],
        "bodies": [],
    }


def _app(tmp_path, *, live_sessions=(), launches=None, events=None, watch=None, builder=None,
         save_on_screen=lambda: None):
    snap = _snapshot(tmp_path)

    def default_builder(*, state_dir, window_days):
        (state_dir / "snapshot.json").write_text(json.dumps(snap))

    def launcher(source, sid, folder):
        launches.append((source, sid, folder))
        return {"tmux": "cc-main-1a2b", "scope": True}

    live = {"status": "ok", "error": None, "sessions": list(live_sessions)}
    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder or default_builder)
    lives = serve.LiveCache(source=lambda: live)
    return serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1", "localhost"},
                          allowed_origins={ORIGIN}, attach_log=(events.append if events is not None else None),
                          resumed=lambda: {}, launcher=launcher if launches is not None else None, watch=watch,
                          save_on_screen=save_on_screen)


def _run(app, fn):
    async def go():
        client = TestClient(TestServer(app, host="127.0.0.1", port=PORT))
        await client.start_server()
        try:
            return await fn(client)
        finally:
            await client.close()
    return asyncio.run(go())


def test_sessions_json_filters_to_the_saved_on_screen_set(tmp_path):
    (tmp_path / "on-screen.json").write_text(json.dumps({
        "saved_at": "2026-12-08T03:00:00+00:00",
        "sessions": [{"tmux": "cc-sky-1a2b", "attached": 0}],
        "frozen": True,
    }))

    async def fn(c):
        body = await (await c.get("/sessions.json?live=on-screen")).json()
        assert [s["id"] for s in body["sessions"]] == [SID]
        assert body["on_screen"] == ["cc-sky-1a2b"]
        assert body["on_screen_saved"] is True
        assert "last_typed_at" in body["sessions"][0]
    _run(_app(tmp_path, live_sessions=[{
        "session_id": SID, "kind": "interactive", "status": "idle",
        "open": {"tmux": "cc-sky-1a2b", "attached": 0},
    }]), fn)


def test_sessions_json_says_when_no_on_screen_set_is_saved(tmp_path):
    async def fn(c):
        body = await (await c.get("/sessions.json?live=on-screen")).json()
        assert body["sessions"] == []
        assert body["on_screen"] == []
        assert body["on_screen_saved"] is False
    _run(_app(tmp_path), fn)


def test_sessions_json_and_page(tmp_path):
    async def fn(c):
        r = await c.get("/sessions.json")
        body = await r.json()
        assert r.status == 200 and body["schema"] == "orion.dev_universe.sessions.v1"
        assert body["paired"] is False and body["counts"]["total"] == 2
        assert [s["id"] for s in body["sessions"]] == [SID, GONE]
        assert (await (await c.get("/sessions.json?q=old")).json())["counts"]["shown"] == 1
        page = await c.get("/sessions")
        assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
        assert "sessions.js" in await page.text()
        js = await (await c.get("/static/sessions.js")).text()
        assert "unread" in js and "No on-screen set is saved" in js
        assert (await c.get("/static/sessions-core.js")).status == 200
        assert (await c.get("/sessions/token")).status == 403  # not paired
        live = await (await c.get("/live.json")).json()
        assert live["snapshot_built_at"] is not None
    _run(_app(tmp_path), fn)


def test_resume_refusals(tmp_path):
    launches = []

    async def fn(c):
        body = {"session_id": SID, "token": serve.term_token(KEY, serve.RESUME_TOKEN_NAME)}
        r = await c.post("/resume", json=body, headers={"Origin": ORIGIN})
        assert r.status == 403 and "not paired" in (await r.json())["error"]
        c.session.cookie_jar.update_cookies({serve.COOKIE: KEY})
        assert (await c.post("/resume", json=body, headers={"Origin": "http://evil.example"})).status == 403
        assert (await c.post("/resume", json=body, headers={"Origin": f"http://127.0.0.1:{PORT + 1}"})).status == 403
        assert (await c.post("/resume", json=body)).status == 403  # no Origin at all
        bad_token = {**body, "token": serve.term_token(KEY, "cc-main-1a2b")}  # a terminal token is not a resume token
        assert (await c.post("/resume", json=bad_token, headers={"Origin": ORIGIN})).status == 403
        expired = {**body, "token": serve.term_token(KEY, serve.RESUME_TOKEN_NAME, now=time.time() - 3600)}
        assert (await c.post("/resume", json=expired, headers={"Origin": ORIGIN})).status == 403
        assert (await c.post("/resume", data="x", headers={"Origin": ORIGIN})).status == 400
        r = await c.post("/resume", json={**body, "session_id": "../../etc"}, headers={"Origin": ORIGIN})
        assert r.status == 400
        r = await c.post("/resume", json={**body, "session_id": "99999999-2222-3333-4444-555555555555"}, headers={"Origin": ORIGIN})
        assert r.status == 404
        r = await c.post("/resume", json={**body, "session_id": GONE}, headers={"Origin": ORIGIN})
        out = await r.json()
        assert r.status == 409 and "no longer exists" in out["error"] and "removed-worktree" in out["shell"]
        assert (await c.get("/resume")).status == 405  # never a GET: a link or an image cannot start a session
        assert (await c.post("/resume", json=body, headers={"Origin": ORIGIN, "Host": "evil.example"})).status == 403
    _run(_app(tmp_path, launches=launches), fn)
    assert launches == []


def test_resume_refuses_a_session_that_is_already_live(tmp_path):
    launches = []
    live = [{"session_id": SID, "kind": "interactive", "status": "idle", "open": {"tmux": "cc-main-9f40", "attached": 0}}]

    async def fn(c):
        c.session.cookie_jar.update_cookies({serve.COOKIE: KEY})
        token = (await (await c.get("/sessions/token")).json())["token"]
        r = await c.post("/resume", json={"session_id": SID, "token": token}, headers={"Origin": ORIGIN})
        out = await r.json()
        assert r.status == 409 and "Already running" in out["error"] and out["live"]["tmux"] == "cc-main-9f40"
    _run(_app(tmp_path, live_sessions=live, launches=launches), fn)
    assert launches == []


def test_resume_launches_in_the_snapshot_folder_and_logs_it(tmp_path):
    launches, events = [], []

    async def fn(c):
        c.session.cookie_jar.update_cookies({serve.COOKIE: KEY})
        token = (await (await c.get("/sessions/token")).json())["token"]
        # A folder in the request body is ignored: the folder comes from the snapshot.
        r = await c.post("/resume", json={"session_id": SID, "token": token, "folder": "/etc"},
                         headers={"Origin": ORIGIN, "User-Agent": "test-browser"})
        assert r.status == 200
        assert await r.json() == {"tmux": "cc-main-1a2b", "term": "/term?s=cc-main-1a2b"}
    _run(_app(tmp_path, launches=launches, events=events), fn)
    assert launches == [("claude", SID, str(tmp_path))]
    assert events[-1]["event"] == "resume_launch" and events[-1]["tmux"] == "cc-main-1a2b"
    assert events[-1]["session_id"] == SID and events[-1]["user_agent"] == "test-browser"


def test_freshness_watch_rebuilds_after_a_poke(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "WATCH_SECONDS", 0.05)
    monkeypatch.setattr(serve, "WATCH_MIN_REBUILD_SECONDS", 0.0)
    builds = []

    def builder(*, state_dir, window_days):
        builds.append(1)
        (state_dir / "snapshot.json").write_text(json.dumps({**_snapshot(tmp_path), "n": len(builds)}))

    poke = tmp_path / "poke"
    watch = serve.FreshnessWatch(poke, lambda: [])

    async def fn(c):
        await c.get("/snapshot.json")
        await asyncio.sleep(0.2)
        before = len(builds)
        poke.touch()
        os.utime(poke, (time.time() + 5, time.time() + 5))
        for _ in range(40):
            await asyncio.sleep(0.05)
            if len(builds) > before:
                break
        assert len(builds) == before + 1
    _run(_app(tmp_path, watch=watch, builder=builder), fn)


def test_freshness_watch_saves_the_on_screen_set(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "WATCH_SECONDS", 0.05)
    monkeypatch.setattr(serve, "ON_SCREEN_SAVE_SECONDS", 0.0)
    saves = []
    watch = serve.FreshnessWatch(tmp_path / "poke", lambda: [])

    async def fn(c):
        await c.get("/snapshot.json")
        for _ in range(40):
            await asyncio.sleep(0.05)
            if saves:
                break
        assert saves
    _run(_app(tmp_path, watch=watch, save_on_screen=lambda: saves.append(1)), fn)


def test_poke_hook_touches_the_state_file(tmp_path):
    state = tmp_path / "du"
    r = subprocess.run([sys.executable, str(REPO / "scripts/hooks/dev_universe_poke.py")], input='{"hook_event_name":"SessionStart"}',
                       text=True, capture_output=True, env={**os.environ, "ORION_DEV_UNIVERSE_STATE": str(state)}, timeout=10)
    assert r.returncode == 0 and r.stdout == "" and (state / "poke").exists()
    settings = json.loads((REPO / ".claude/settings.json").read_text())
    for event in ("SessionStart", "SessionEnd"):
        cmds = [h["command"] for block in settings["hooks"][event] for h in block["hooks"]]
        assert any("dev_universe_poke.py" in c for c in cmds), event
    # Registered without a matcher, so startup, resume, clear and compact all poke.
    assert any("dev_universe_poke.py" in h["command"] and "matcher" not in block
               for block in settings["hooks"]["SessionStart"] for h in block["hooks"])


def test_launch_builds_argv_in_its_own_scope_and_falls_back(tmp_path, monkeypatch):
    calls = []

    def run(argv):
        calls.append(argv)
        if argv[0] == "systemd-run":
            return SimpleNamespace(returncode=1, stdout="", stderr="Failed to connect to bus")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    conf = tmp_path / "claude-tmux.conf"
    conf.write_text("set -g prefix None\n")
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    out = resume_mod.launch("cursor", SID, str(tmp_path), run=run, conf=conf, exists=lambda n: len(calls) > 1, use_scope=True)
    assert out["scope"] is False and out["tmux"].startswith("cc-")
    scoped, direct = calls
    assert scoped[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert direct[:3] == ["tmux", "-L", out["tmux"]] and ["-f", str(conf)] == direct[3:5]
    # A login bash runs the argv as a list, so the pane gets Juniper's PATH and no shell parsing.
    assert direct[-8:] == ["--", "bash", "-lic", 'exec "$@"', "_", "cursor-agent", "--resume", SID]
    assert direct[direct.index("-c") + 1] == str(tmp_path)


def test_launch_never_falls_back_outside_a_scope_under_the_unit(tmp_path, monkeypatch):
    import pytest

    calls = []

    def run(argv):
        calls.append(argv)
        return SimpleNamespace(returncode=1, stdout="", stderr="Failed to connect to bus")

    monkeypatch.setenv("INVOCATION_ID", "abc")
    with pytest.raises(RuntimeError):
        resume_mod.launch("claude", SID, str(tmp_path), run=run, exists=lambda n: False, use_scope=None)
    assert len(calls) == 1 and calls[0][0] == "systemd-run"


def test_launch_does_not_retry_when_the_first_try_started_the_session(tmp_path, monkeypatch):
    calls = []

    def run(argv):
        calls.append(argv)
        return SimpleNamespace(returncode=1, stdout="", stderr="Failed to connect to bus")

    monkeypatch.delenv("INVOCATION_ID", raising=False)
    out = resume_mod.launch("claude", SID, str(tmp_path), run=run, exists=lambda n: True, use_scope=True)
    assert len(calls) == 1 and out["scope"] is True


def test_child_env_drops_the_map_servers_own_keys():
    env = resume_mod.child_env({"PATH": "/usr/bin", "HOME": "/home/x", "PYTHONPATH": "/mnt/scripts/Orion-Sapienform",
                                "INVOCATION_ID": "1", "JOURNAL_STREAM": "8:1", "TMUX": "/tmp/t"})
    assert env == {"PATH": "/usr/bin", "HOME": "/home/x"}


def test_launch_refuses_bad_input_and_a_session_that_exits_at_once(tmp_path):
    import pytest

    ok = lambda argv: SimpleNamespace(returncode=0, stdout="", stderr="")  # noqa: E731
    with pytest.raises(ValueError):
        resume_mod.launch("claude", "not-an-id", str(tmp_path), run=ok, exists=lambda n: False, use_scope=False)
    with pytest.raises(ValueError):
        resume_mod.launch("claude", SID, str(tmp_path / "nope"), run=ok, exists=lambda n: False, use_scope=False)
    with pytest.raises(ValueError):
        resume_mod.launch("bash", SID, str(tmp_path), run=ok, exists=lambda n: False, use_scope=False)
    with pytest.raises(RuntimeError):
        resume_mod.launch("claude", SID, str(tmp_path), run=ok, exists=lambda n: False, use_scope=False)


def test_cc_name_matches_the_shell_wrapper():
    assert resume_mod.cc_name("/mnt/scripts/Orion-Sapienform", rand=lambda: 0x1a2b) == "cc-main-1a2b"
    assert resume_mod.cc_name("/mnt/scripts/Orion-Sapienform-sky.map/", rand=lambda: 1) == "cc-sky-map-0001"


def test_poke_hook_never_waits_on_an_open_stdin_and_survives_a_foreign_home(tmp_path):
    # Like a containerized turn: HOME is not athena's (and not writable), nothing listens, and the
    # caller keeps stdin open. The hook must still exit 0 at once.
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(ro)}
    p = subprocess.Popen([sys.executable, str(REPO / "scripts/hooks/dev_universe_poke.py")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    t0 = time.time()
    try:
        p.stdin.write(b'{"hook_event_name":"SessionStart"}')
        p.stdin.flush()  # never closed
        rc = p.wait(timeout=3)
        took = time.time() - t0
    finally:
        if p.poll() is None:
            p.kill()
        p.stdin.close()
        ro.chmod(0o755)
    assert rc == 0 and took < 2.0, took
    assert not (ro / ".orion").exists()


def test_resume_never_passes_a_prompt():
    # Resume restarts an existing session; every prompt in it is typed by Juniper. A patch that adds a
    # prompt (or -p/--print) must fail here and needs a new decision in config/integration/cortex_routing.yaml.
    import inspect
    from orion.dev_universe import sessions_table as st

    for source, binary in (("claude", "claude"), ("cursor", "cursor-agent")):
        assert st.resume_argv(source, SID) == [binary, "--resume", SID]
        argv = resume_mod.launch_argv("cc-x-0001", "/tmp", source, SID, conf=None, scope=True)
        assert argv[argv.index("_") + 1:] == [binary, "--resume", SID]
        assert not {"-p", "--print", "--prompt", "--append-system-prompt"} & set(argv)
    for fn in (resume_mod.launch, resume_mod.launch_argv, st.resume_argv):
        assert not [p for p in inspect.signature(fn).parameters if "prompt" in p.lower()], fn


def test_sessions_json_stays_fast_while_a_forced_rebuild_runs(tmp_path, monkeypatch):
    """The live handlers call SnapshotCache through run_in_executor. A rebuild that
    holds the default pool must not make /sessions.json wait for that rebuild."""
    monkeypatch.setattr(serve, "MIN_REFRESH_SECONDS", 0.0)
    started = {"rebuild": False}
    release = {"go": False}
    calls = []
    snap = _snapshot(tmp_path)

    def builder(*, state_dir, window_days):
        calls.append(1)
        if len(calls) > 1:
            started["rebuild"] = True
            deadline = time.time() + 5
            while not release["go"] and time.time() < deadline:
                time.sleep(0.01)
        (state_dir / "snapshot.json").write_text(json.dumps({**snap, "built_at": f"n{len(calls)}"}))

    async def fn(c):
        first = await (await c.get("/sessions.json")).json()
        assert first["snapshot_built_at"] == "n1"
        rebuild = asyncio.create_task(c.get("/snapshot.json?refresh=1"))
        for _ in range(50):
            if started["rebuild"]:
                break
            await asyncio.sleep(0.02)
        assert started["rebuild"]
        t0 = time.time()
        reads = await asyncio.gather(*[c.get("/sessions.json") for _ in range(4)])
        elapsed = time.time() - t0
        bodies = [await r.json() for r in reads]
        release["go"] = True
        rebuilt = await rebuild
        assert rebuilt.status == 200
        assert elapsed < 1.0, elapsed
        assert all(r.status == 200 for r in reads)
        assert all(b["snapshot_built_at"] == "n1" for b in bodies)
        later = await (await c.get("/sessions.json")).json()
        assert later["snapshot_built_at"] == "n2"

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})
    app = serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1", "localhost"},
                         allowed_origins={ORIGIN}, resumed=lambda: {})
    _run(app, fn)


def test_resume_asks_tmux_again_even_when_the_table_scan_is_cached(tmp_path):
    calls = []
    launches = []

    def resumed():
        calls.append(1)
        return {}

    snap = _snapshot(tmp_path)

    def builder(*, state_dir, window_days):
        (state_dir / "snapshot.json").write_text(json.dumps(snap))

    def launcher(source, sid, folder):
        launches.append((source, sid, folder))
        return {"tmux": "cc-main-1a2b", "scope": True}

    async def fn(c):
        assert (await c.get("/sessions.json")).status == 200
        assert len(calls) == 1
        c.session.cookie_jar.update_cookies({serve.COOKIE: KEY})
        token = (await (await c.get("/sessions/token")).json())["token"]
        r = await c.post("/resume", json={"session_id": SID, "token": token}, headers={"Origin": ORIGIN})
        assert r.status == 200
        assert len(calls) == 2
        assert (await c.get("/sessions.json")).status == 200
        assert len(calls) == 3

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})
    app = serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1", "localhost"},
                         allowed_origins={ORIGIN}, resumed=resumed, launcher=launcher)
    _run(app, fn)
    assert launches == [("claude", SID, str(tmp_path))]


def test_sessions_json_reuses_one_resume_scan_inside_the_live_ttl(tmp_path):
    calls = []

    def resumed():
        calls.append(1)
        time.sleep(0.05)
        return {}

    async def fn(c):
        first = await asyncio.gather(*[c.get("/sessions.json") for _ in range(3)])
        assert all(r.status == 200 for r in first)
        assert len(calls) == 1
        time.sleep(serve.LIVE_TTL_SECONDS + 0.05)
        again = await c.get("/sessions.json")
        assert again.status == 200
        assert len(calls) == 2

    snap = _snapshot(tmp_path)

    def builder(*, state_dir, window_days):
        (state_dir / "snapshot.json").write_text(json.dumps(snap))

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})
    app = serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1", "localhost"},
                         allowed_origins={ORIGIN}, resumed=resumed)
    _run(app, fn)


def test_read_linger_parses_loginctl():
    yes = lambda *a, **k: SimpleNamespace(stdout="yes\n")  # noqa: E731
    no = lambda *a, **k: SimpleNamespace(stdout="no\n")  # noqa: E731

    def boom(*a, **k):
        raise OSError("no loginctl")

    assert serve.read_linger(yes, "u") is True and serve.read_linger(no, "u") is False
    assert serve.read_linger(boom, "u") is None
