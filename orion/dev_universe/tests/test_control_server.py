"""Flags, digest, the control plane routes, the edit-log hook, session binding and the CLI."""

from __future__ import annotations

import asyncio
import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer

from orion.dev_universe.control import cli as cli_mod
from orion.dev_universe.control import flags as F
from orion.dev_universe.control import server as S
from orion.dev_universe.control.log import EventLog, iso

REPO = Path(__file__).resolve().parents[3]
A = "aaaaaaaa-0000-0000-0000-000000000001"
B = "bbbbbbbb-0000-0000-0000-000000000002"
MAIN = "/mnt/scripts/Orion-Sapienform"
WT = "/mnt/scripts/Orion-Sapienform-foo"
T0 = 1_800_000_000.0


def _edit(sid, path, t, rel="orion/x.py", wt=MAIN):
    return {"kind": "edit", "session_id": sid, "path": path, "repo_path": rel, "worktree": wt, "at": iso(t), "id": f"e{t}"}


# ----- flags ------------------------------------------------------------------------------

def test_same_file_within_60s_not_at_61s():
    at60 = F.same_file_flags([_edit(A, f"{MAIN}/orion/x.py", T0), _edit(B, f"{MAIN}/orion/x.py", T0 + 60)])
    assert len(at60) == 1 and at60[0]["mode"] == "clobber" and at60[0]["sessions"] == sorted([A, B])
    assert F.same_file_flags([_edit(A, f"{MAIN}/orion/x.py", T0), _edit(B, f"{MAIN}/orion/x.py", T0 + 61)]) == []


def test_same_file_merge_mode_liveness_and_same_session():
    merge = F.same_file_flags([_edit(A, f"{MAIN}/orion/x.py", T0), _edit(B, f"{WT}/orion/x.py", T0 + 5, wt=WT)])
    assert merge[0]["mode"] == "merge"
    assert F.same_file_flags([_edit(A, f"{MAIN}/orion/x.py", T0), _edit(B, f"{MAIN}/orion/x.py", T0 + 5)],
                             live_ids={A}) == []
    assert F.same_file_flags([_edit(A, f"{MAIN}/orion/x.py", T0), _edit(A, f"{MAIN}/orion/x.py", T0 + 5)]) == []


def test_flags_are_raised_once_per_cause():
    events = [_edit(A, f"{MAIN}/orion/x.py", T0), _edit(B, f"{MAIN}/orion/x.py", T0 + 1),
              {"kind": "blocked", "id": "b1", "session_id": A, "reason": "CI red"},
              {"kind": "tangent_parked", "id": "p1", "tangent_id": "t-abcdef", "session_id": A, "title": "x"}]
    raised: set[str] = set()
    first = F.new_flags(events, live_ids=None, raised=raised)
    assert sorted(f["flag"] for f in first) == ["blocked", "same_file", "tangent_parked"]
    assert F.new_flags(events + [_edit(A, f"{MAIN}/orion/x.py", T0 + 2)], live_ids=None, raised=raised) == []


def test_seeded_two_sessions_same_file_shared_pr_digest_names_both(tmp_path):
    log = EventLog(tmp_path)
    log.append("edit", actor="hook", authority_class="observe", session_id=A, path=f"{MAIN}/orion/x.py",
               repo_path="orion/x.py", worktree=MAIN, at=T0)
    log.append("edit", actor="hook", authority_class="observe", session_id=B, path=f"{MAIN}/orion/x.py",
               repo_path="orion/x.py", worktree=MAIN, at=T0 + 20)
    live = {"status": "ok", "sessions": [{"session_id": A, "status": "busy", "open": {"tmux": "cc-main-0001"}},
                                         {"session_id": B, "status": "idle", "open": {"tmux": "cc-main-0002"}}]}
    snap = {"sessions": [{"id": A, "prs": [4807]}, {"id": B, "prs": [4807, 4810]}]}
    c = S.Control(tmp_path, live=lambda: live, snapshot=lambda: snap, tmux_exists=lambda n: False,
                  clock=lambda: T0 + 30)
    c.started = T0
    flags = c.flag_tick()
    assert [f["flag"] for f in flags] == ["same_file"] and c.flag_tick() == []
    d = c.digest(0)
    assert d["flags_open"][0]["sessions"] == sorted([A, B]) and d["flags_open"][0]["flag"] == "same_file"
    assert d["shared_prs"] == [{"pr": 4807, "sessions": sorted([A, B])}]
    assert d["sessions_by_state"] == {"busy": [A], "idle": [B]}
    text = F.render_digest(d)
    assert A[:8] in text and B[:8] in text and "flag same_file clobber" in text
    assert c.digest(0) == d  # deterministic


# ----- HTTP routes -----------------------------------------------------------------------

TOKEN = "t" * 40
PRIME = "p" * 40


class Fakes:
    def __init__(self, tmp_path):
        self.launches, self.typed, self.tmux = [], [], set()
        self.live = {"status": "ok", "sessions": [{"session_id": A, "status": "idle", "open": {"tmux": "cc-main-0001"}}]}

    def launch(self, args, folder, env, name=None):
        tmux = name or f"cc-test-{len(self.launches):04x}"
        self.launches.append({"args": args, "folder": folder, "env": env, "tmux": tmux})
        self.tmux.add(tmux)
        return {"tmux": tmux, "scope": True}

    def type_text(self, tmux, text):
        self.typed.append((tmux, text))


def _control(tmp_path, fakes, clock=lambda: T0):
    return S.Control(tmp_path, launch=fakes.launch, type_text=fakes.type_text, live=lambda: fakes.live,
                     snapshot=lambda: {"sessions": [{"id": A, "prs": [1]}]}, tmux_exists=lambda n: n in fakes.tmux,
                     clock=clock, main_checkout=str(tmp_path))


def _run(control, fn):
    app = S.make_app(control, token=lambda: TOKEN, prime_token=lambda: PRIME, flag_seconds=None)

    async def go():
        client = TestClient(TestServer(app, host="127.0.0.1", port=0))
        await client.start_server()
        try:
            return await fn(client)
        finally:
            await client.close()
    return asyncio.run(go())


def _cmd(actor="juniper", cls="execute", cid="cmd-00000001", **body):
    return {"command_id": cid, "actor": actor, "authority_class": cls, **body}


def test_posts_need_token_and_command_fields(tmp_path):
    fakes = Fakes(tmp_path)

    async def fn(c):
        r = await c.post("/events", json=_cmd(kind="blocked", reason="x"))
        assert r.status == 401
        h = {"X-DU-Token": TOKEN}
        assert (await c.post("/events", json={"kind": "blocked"}, headers=h)).status == 400
        assert (await c.post("/events", json=_cmd(actor="nobody", kind="blocked", reason="x"), headers=h)).status == 400
        assert (await c.post("/events", json=_cmd(cls="god", kind="blocked", reason="x"), headers=h)).status == 400
        assert (await c.post("/events", json=_cmd(cls="observe", kind="blocked", reason="x"), headers=h)).status == 403
        r = await c.post("/events", json=_cmd(actor=f"session:{A}", cls="propose", kind="blocked", reason="CI red"),
                         headers=h)
        assert r.status == 200 and (await r.json())["session_id"] == A
    _run(_control(tmp_path, fakes), fn)


def test_repeated_command_id_delivers_once(tmp_path):
    fakes = Fakes(tmp_path)

    async def fn(c):
        h = {"X-DU-Token": TOKEN}
        body = _cmd(cls="coordinate", cid="cmd-msg-0001", text="look at PR 4807\nplease")
        r1 = await c.post(f"/sessions/{A}/message", json=body, headers=h)
        r2 = await c.post(f"/sessions/{A}/message", json=body, headers=h)
        assert r1.status == r2.status == 200 and (await r2.json())["repeat"] is True
        assert fakes.typed == [("cc-main-0001", "[from juniper, command cmd-msg-0001] look at PR 4807\nplease")]
        r3 = await c.post(f"/sessions/{B}/message", json=_cmd(cls="coordinate", cid="cmd-msg-0002", text="hi"), headers=h)
        assert r3.status == 409  # not in tmux: cannot receive
    _run(_control(tmp_path, fakes), fn)
    assert sum(1 for e in EventLog(tmp_path).all() if e["kind"] == "message_delivered") == 1


def test_type_into_sends_one_literal_line_then_enter():
    calls = []
    S.type_into("cc-main-0001", "a\nb", run=lambda argv: calls.append(argv) or SimpleNamespace(returncode=0))
    assert calls == [["tmux", "-L", "cc-main-0001", "send-keys", "-t", "cc-main-0001", "-l", "a b"],
                     ["tmux", "-L", "cc-main-0001", "send-keys", "-t", "cc-main-0001", "Enter"]]


def test_prime_token_is_refused_for_execute(tmp_path):
    fakes = Fakes(tmp_path)

    async def fn(c):
        h = {"X-DU-Token": PRIME}
        r = await c.post("/sessions", json=_cmd(actor="prime", cls="execute", prompt="go", folder=str(tmp_path)), headers=h)
        assert r.status == 403 and "Prime token" in (await r.json())["error"]
        r = await c.post("/sessions", json=_cmd(actor="prime", cls="coordinate", cid="cmd-00000002", prompt="go",
                                                folder=str(tmp_path)), headers=h)
        assert r.status == 403  # spawning needs execute
        r = await c.post(f"/sessions/{A}/message", json=_cmd(actor="juniper", cls="coordinate", cid="cmd-00000003",
                                                             text="x"), headers=h)
        assert r.status == 403  # the Prime token acts only as prime
        r = await c.post(f"/sessions/{A}/handoff", json=_cmd(actor="prime", cls="coordinate", cid="cmd-00000004"),
                         headers=h)
        assert r.status == 200 and "handoff new" in fakes.typed[-1][1]
        assert fakes.launches == []
    _run(_control(tmp_path, fakes), fn)


def _page(tmp_path, suggested, from_session=A, worktree=None):
    p = tmp_path / "handoff" / "lin-1" / "1.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\nlineage: lin-1\nfrom_session: {from_session}\nto_session: pending\nwritten_at: x\n"
                 f"worktree: {worktree or tmp_path}\nprs: [4807]\n---\n## Doing\nx\n"
                 f"## Done (with evidence: commit, test, PR)\nx\n## Open\nx\n## Suggested but not done\n{suggested}\n"
                 f"## Read first\nx\n")
    return p


def test_handoff_submit_spawns_successor_and_parks_tangents(tmp_path):
    fakes = Fakes(tmp_path)
    page = _page(tmp_path, "- new: Retry on 502\n  - sub: say warming up")

    async def fn(c):
        h = {"X-DU-Token": TOKEN}
        r = await c.post("/handoffs", json=_cmd(actor=f"session:{B}", cls="coordinate", page_path=str(page)), headers=h)
        assert r.status == 403  # another session cannot submit A's handoff
        r = await c.post("/handoffs", json=_cmd(actor=f"session:{A}", cls="coordinate", cid="cmd-hand-0002",
                                                page_path=str(page)), headers=h)
        body = await r.json()
        assert r.status == 200 and len(body["parked"]) == 2
        launch = fakes.launches[0]
        assert launch["env"]["ORION_DEV_UNIVERSE_SPAWN"] == body["spawn_id"] and launch["folder"] == str(tmp_path)
        assert f"- {body['parked'][0]}: Retry on 502" in launch["args"][-1]
        tl = (await (await c.get("/tangents")).json())["tangents"]
        assert {t["id"] for t in tl} == set(body["parked"])
        sub = next(t for t in tl if t["parent"])
        assert sub["parent"] == body["parked"][0] and sub["parked_by"] == [A]
        # second it from another page; then resolve: killed needs execute, empty reason refused
        tid = body["parked"][0]
        page2 = _page(tmp_path, f"- {tid}: agree", from_session=B)
        r = await c.post("/handoffs", json=_cmd(actor=f"session:{B}", cls="coordinate", cid="cmd-hand-0003",
                                                page_path=str(page2)), headers=h)
        assert (await r.json())["seconded"] == [tid]
        r = await c.post(f"/tangents/{tid}/resolve", json=_cmd(cls="coordinate", cid="cmd-res-0001", how="killed",
                                                                ref="dup"), headers=h)
        assert r.status == 403
        r = await c.post(f"/tangents/{tid}/resolve", json=_cmd(cid="cmd-res-0002", how="killed", ref=" "), headers=h)
        assert r.status == 400
        r = await c.post(f"/tangents/{tid}/resolve", json=_cmd(cid="cmd-res-0003", how="killed", ref="dup"), headers=h)
        assert r.status == 200
        open_ = (await (await c.get("/tangents?status=open")).json())["tangents"]
        assert [t["parent"] for t in open_] == [None]  # the sub stays, its parent cleared
        sessions = await (await c.get("/sessions")).json()
        assert sessions["sessions"][0]["session_id"] == A
    _run(_control(tmp_path, fakes), fn)
    kinds = [e["kind"] for e in EventLog(tmp_path).all()]
    assert kinds.count("handoff") == 2 and "spawned" in kinds


def test_handoff_missing_section_spawns_nothing(tmp_path):
    fakes = Fakes(tmp_path)
    page = _page(tmp_path, "- new: x")
    page.write_text(page.read_text().replace("## Open\nx\n", ""))
    outside = tmp_path / "elsewhere.md"
    outside.write_text("x")

    async def fn(c):
        h = {"X-DU-Token": TOKEN}
        r = await c.post("/handoffs", json=_cmd(actor=f"session:{A}", cls="coordinate", page_path=str(page)), headers=h)
        assert r.status == 400 and "## Open" in (await r.json())["error"]
        r = await c.post("/handoffs", json=_cmd(actor=f"session:{A}", cls="coordinate", cid="cmd-00000009",
                                                page_path=str(outside)), headers=h)
        assert r.status == 400
    _run(_control(tmp_path, fakes), fn)
    assert fakes.launches == []
    assert not [e for e in EventLog(tmp_path).all() if e["kind"] in ("handoff", "tangent_parked")]


def test_prime_start_refuses_a_second_seat_and_pings_at_most_once_a_minute(tmp_path):
    fakes = Fakes(tmp_path)
    now = [T0]
    control = _control(tmp_path, fakes, clock=lambda: now[0])

    async def fn(c):
        h = {"X-DU-Token": TOKEN}
        r = await c.post("/prime/start", json=_cmd(cid="cmd-prime-001"), headers=h)
        assert r.status == 200 and r is not None
        r = await c.post("/prime/start", json=_cmd(cid="cmd-prime-002"), headers=h)
        assert r.status == 409
    _run(control, fn)
    launch = fakes.launches[0]
    assert launch["tmux"].startswith("cc-prime-") and launch["env"]["ORION_DEV_UNIVERSE_SEAT"] == "prime"
    assert "--append-system-prompt" in launch["args"]
    assert stat.S_IMODE(os.stat(tmp_path / "prime.json").st_mode) == 0o600
    control.started = T0
    for i in range(2):
        control.log.append("blocked", actor=f"session:{A}", authority_class="propose", session_id=A, reason=f"r{i}", at=T0)
    control.flag_tick()
    assert fakes.typed == [(launch["tmux"], "[flag blocked] run: scripts/universe digest")]
    control.log.append("scope_change", actor=f"session:{A}", authority_class="propose", session_id=A, scope="s", at=T0)
    now[0] = T0 + 30
    control.flag_tick()
    assert len(fakes.typed) == 1  # within 60 s: waits
    now[0] = T0 + 61
    control.flag_tick()
    assert fakes.typed[-1] == (launch["tmux"], "[flag scope_change] run: scripts/universe digest")


def test_digest_route_does_not_move_the_cursor_and_events_route(tmp_path):
    fakes = Fakes(tmp_path)

    async def fn(c):
        h = {"X-DU-Token": TOKEN}
        await c.post("/events", json=_cmd(cls="propose", kind="scope_change", scope="now docs"), headers=h)
        d1 = await (await c.get("/digest")).json()
        d2 = await (await c.get("/digest")).json()
        assert d1 == d2 and d1["scope_changes"][0]["scope"] == "now docs"
        r = await c.post("/events", json=_cmd(actor="prime", cls="observe", cid="cmd-read-001", kind="prime_read",
                                              cursor=d1["cursor"]), headers={"X-DU-Token": PRIME})
        assert r.status == 200
        d3 = await (await c.get("/digest")).json()
        assert d3["since"] == d1["cursor"] and d3["scope_changes"] == []
        ev = await (await c.get("/events?since=0")).json()
        assert [e["kind"] for e in ev["events"]] == ["scope_change", "prime_read"]  # command records hidden
        assert (await c.get("/events?since=abc")).status == 400
    _run(_control(tmp_path, fakes), fn)


def test_log_file_is_private_and_command_lookup(tmp_path):
    log = EventLog(tmp_path / "s")
    log.append("command", actor="juniper", authority_class="observe", command_id="cmd-x-0001", result={"a": 1}, status=200)
    assert stat.S_IMODE(os.stat(log.path).st_mode) == 0o600
    assert log.find_command("cmd-x-0001")["result"] == {"a": 1} and log.find_command("cmd-y") is None
    events, cur = log.read_since(0)
    with log.path.open("ab") as fh:
        fh.write(b'{"torn": ')
    assert log.read_since(cur) == ([], cur)


def test_spawn_argv_is_a_list_with_env():
    argv = S.spawn_argv("cc-x-0001", "/tmp", ["page text; rm -rf /"], {"ORION_DEV_UNIVERSE_SPAWN": "sp-1"},
                        conf=None, scope=True)
    assert argv[:3] == ["systemd-run", "--user", "--scope"]
    assert argv[-4:] == ["env", "ORION_DEV_UNIVERSE_SPAWN=sp-1", "claude", "page text; rm -rf /"]


def test_tokens_are_private(tmp_path):
    tok = S.load_or_create_token(tmp_path / "d" / "control.token")
    assert len(tok) >= 32 and S.load_or_create_token(tmp_path / "d" / "control.token") == tok
    assert stat.S_IMODE(os.stat(tmp_path / "d" / "control.token").st_mode) == 0o600


# ----- hooks and CLI -----------------------------------------------------------------------

def _hook(name, payload, env):
    return subprocess.run([sys.executable, str(REPO / "scripts" / "hooks" / name)], input=json.dumps(payload),
                          text=True, capture_output=True, timeout=20, env={"PATH": "/usr/bin:/bin", **env})


def test_edit_log_hook_appends_an_edit(tmp_path):
    p = _hook("dev_universe_edit_log.py", {"session_id": A, "tool_name": "Edit", "cwd": WT,
                                           "tool_input": {"file_path": "orion/x.py"}},
              {"ORION_DEV_UNIVERSE_STATE": str(tmp_path)})
    assert p.returncode == 0 and p.stdout == ""
    ev = EventLog(tmp_path).all()
    assert len(ev) == 1 and ev[0]["kind"] == "edit" and ev[0]["path"] == f"{WT}/orion/x.py"
    assert ev[0]["repo_path"] == "orion/x.py" and ev[0]["worktree"] == WT and ev[0]["session_id"] == A
    _hook("dev_universe_edit_log.py", {"session_id": A, "tool_name": "Bash", "tool_input": {"command": "ls"}},
          {"ORION_DEV_UNIVERSE_STATE": str(tmp_path)})
    assert len(EventLog(tmp_path).all()) == 1


def test_poke_hook_binds_a_spawned_session_once(tmp_path):
    env = {"ORION_DEV_UNIVERSE_STATE": str(tmp_path), "ORION_DEV_UNIVERSE_SPAWN": "sp-0123456789ab"}
    start = {"hook_event_name": "SessionStart", "source": "startup", "session_id": B}
    for payload in (start, start, {**start, "source": "resume"}, {**start, "hook_event_name": "SessionEnd"}):
        assert _hook("dev_universe_poke.py", payload, env).returncode == 0
    bound = [e for e in EventLog(tmp_path).all() if e["kind"] == "session_bound"]
    assert [(e["spawn_id"], e["session_id"]) for e in bound] == [("sp-0123456789ab", B)]
    assert (tmp_path / "poke").exists()
    _hook("dev_universe_poke.py", start, {"ORION_DEV_UNIVERSE_STATE": str(tmp_path / "x")})
    assert not (tmp_path / "x" / "log.jsonl").exists()  # no spawn id: nothing bound


class FakeClient:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path.startswith("/digest"):
            return F.digest(since=0, cursor=42, new_events=[], tangents={}, sessions=[])
        return {"tangent_id": "t-abcdef", "how": "killed", "ref": "x", "tmux": "cc-x", "spawn_id": "sp-1"}


def test_cli_actor_command_ids_and_refusals(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORION_DEV_UNIVERSE_STATE", str(tmp_path))
    fc = FakeClient()
    assert cli_mod.run(["blocked", "CI red"], env={}, client=fc) == 1  # no session id
    assert cli_mod.run(["blocked", "CI red"], env={"CLAUDE_CODE_SESSION_ID": A}, client=fc) == 0
    assert cli_mod.run(["tangent", "resolve", "t-abcdef", "--killed", " "], env={"CLAUDE_CODE_SESSION_ID": A},
                       client=fc) == 1
    assert cli_mod.run(["tangent", "resolve", "t-abcdef", "--killed", "dup"], env={"CLAUDE_CODE_SESSION_ID": A},
                       client=fc) == 0
    assert cli_mod.run(["digest"], env={"ORION_DEV_UNIVERSE_SEAT": "prime"}, client=fc) == 0
    assert cli_mod.run(["digest"], env={"CLAUDE_CODE_SESSION_ID": A}, client=fc) == 0
    posts = [c for c in fc.calls if c[0] == "POST"]
    assert posts[0][2]["actor"] == f"session:{A}" and posts[0][2]["kind"] == "blocked"
    assert posts[1][1] == "/tangents/t-abcdef/resolve" and posts[1][2]["authority_class"] == "execute"
    assert posts[2][2] == {**posts[2][2], "kind": "prime_read", "cursor": 42, "actor": "prime"}
    assert len(posts) == 3  # a worker reading the digest does not move Prime's cursor
    assert len({p[2]["command_id"] for p in posts}) == 3


def test_cli_handoff_new_writes_a_private_prefilled_page(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORION_DEV_UNIVERSE_STATE", str(tmp_path))
    log = EventLog(tmp_path)
    log.append("handoff", actor="juniper", authority_class="coordinate", lineage="lin-9", spawn_id="sp-1",
               from_session=B)
    log.append("session_bound", actor="hook", authority_class="observe", session_id=A, spawn_id="sp-1")
    log.append("tangent_parked", actor="juniper", authority_class="coordinate", tangent_id="t-abcdef", title="old",
               lineage="lin-9", session_id=B)
    assert cli_mod.run(["handoff", "new"], env={"CLAUDE_CODE_SESSION_ID": A}) == 0
    path = Path(capsys.readouterr().out.strip())
    assert path == tmp_path / "handoff" / "lin-9" / "1.md"
    text = path.read_text()
    assert "t-abcdef: old" in text and f"from_session: {A}" in text
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
