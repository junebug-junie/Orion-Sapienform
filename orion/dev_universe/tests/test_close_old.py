"""close-old: which terminals are called safe, and that closing takes only the list she saw."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from io import StringIO

import pytest

from orion.dev_universe import close_old
from orion.dev_universe.control import cli
from orion.dev_universe.tests.test_touched import DAY, NOW, _agent, _history, _world

SID = "aaaaaaaa-0000-0000-0000-00000000000{}"
A, B, C = (SID.format(i) for i in (1, 2, 3))


def _transcript(tmp_path, sid, days, *extra):
    d = tmp_path / "projects" / "p"
    d.mkdir(parents=True, exist_ok=True)
    at = datetime.fromtimestamp(NOW - days * DAY, timezone.utc).isoformat().replace("+00:00", "Z")
    lines = [json.dumps({"timestamp": at, "cwd": "/r"}, separators=(",", ":")), *extra]
    (d / f"{sid}.jsonl").write_text("\n".join(lines) + "\n")


def _setup(tmp_path, *agents, prompts=(), **over):
    """One terminal per (sid, status), each last active 9 days ago unless a test writes another transcript."""
    panes = {f"cc-t-{i:04x}": i for i in range(1, len(agents) + 1)}
    run, socks = _world(tmp_path, [_agent(s, i, st) for i, (s, st) in enumerate(agents, 1)], panes)
    for s, _ in agents:
        _transcript(tmp_path, s, 9)
    kw = dict(run=run, socket_dir=socks, history=_history(tmp_path / "h", ("gone", 0, "x"), *prompts),
              sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), projects=tmp_path / "projects",
              prs_of=lambda: {77}, trees_of=lambda: ["/w/tree-a"], unsaved_of=lambda t: None)
    return {**kw, **over}


def _why(tmp_path, kw, **more):
    got = close_old.survey(tmp_path, 5, now=NOW, **{**kw, **more})
    return {r["tmux"]: r["why"] for r in got["kept"]}, [r["tmux"] for r in got["safe"]]


def test_an_idle_terminal_with_nothing_going_on_is_safe(tmp_path):
    assert _why(tmp_path, _setup(tmp_path, (A, "idle"), (B, "idle"), prompts=[(B, 8, "yes")])) == (
        {}, ["cc-t-0002", "cc-t-0001"])


@pytest.mark.parametrize("status,why", [("busy", "working now"), ("waiting", "waiting for an answer"),
                                        ("shell", "still running"), ("something new", "something new")])
def test_only_idle_or_ended_can_be_safe(tmp_path, status, why):
    kept, safe = _why(tmp_path, _setup(tmp_path, (A, status)))
    assert not safe and why in kept["cc-t-0001"]


def test_work_without_her_keeps_it_open(tmp_path):
    kw = _setup(tmp_path, (A, "idle"))
    _transcript(tmp_path, A, 1)
    assert "active" in _why(tmp_path, kw)[0]["cc-t-0001"]


def test_an_open_pr_keeps_it_and_a_merged_one_does_not(tmp_path):
    kw = _setup(tmp_path, (A, "idle"), (B, "idle"))
    _transcript(tmp_path, A, 9, '{"x":"https://github.com/o/r/pull/77"}')
    _transcript(tmp_path, B, 9, '{"x":"https://github.com/o/r/pull/7"}')
    kept, safe = _why(tmp_path, kw)
    assert "PR #77" in kept["cc-t-0001"] and safe == ["cc-t-0002"]


@pytest.mark.parametrize("line", [
    {"cwd": "/w/tree-a/sub"},
    {"message": {"content": [{"type": "tool_use", "name": "Edit", "input": {"file_path": "/w/tree-a/x.py"}}]}}])
def test_unsaved_work_where_it_worked_keeps_it(tmp_path, line):
    kw = _setup(tmp_path, (A, "idle"), (B, "idle"), unsaved_of=lambda t: "2 uncommitted files in tree-a")
    _transcript(tmp_path, A, 9, json.dumps(line, separators=(",", ":")))
    _transcript(tmp_path, B, 9, '{"cwd":"/w/tree-ab"}')  # a longer name is another folder
    kept, safe = _why(tmp_path, kw)
    assert kept == {"cc-t-0001": "2 uncommitted files in tree-a"} and safe == ["cc-t-0002"]


def test_what_cannot_be_read_keeps_it_open(tmp_path):
    def broken(tree):
        raise RuntimeError("not a repo")
    kw = _setup(tmp_path, (A, "idle"), (B, "idle"), (C, "idle"), unsaved_of=broken)
    _transcript(tmp_path, A, 9, '{"cwd":"/w/tree-a"}')
    (tmp_path / "projects" / "p" / f"{B}.jsonl").unlink()
    (tmp_path / "projects" / "p" / f"{C}.jsonl").write_text('{"no":"date"}\n')
    kept, safe = _why(tmp_path, kw)
    assert not safe and "git could not read" in kept["cc-t-0001"]
    assert "not found" in kept["cc-t-0002"] and "no dates" in kept["cc-t-0003"]


def test_its_own_terminal_and_the_prime_seat_are_kept(tmp_path):
    kw = _setup(tmp_path, (A, "idle"), (B, "idle"))
    (tmp_path / "prime.json").write_text('{"tmux": "cc-t-0002"}')
    kept, safe = _why(tmp_path, kw, me=A)
    assert not safe and "this command" in kept["cc-t-0001"] and "Prime" in kept["cc-t-0002"]


def test_a_missing_list_stops_the_whole_judgment(tmp_path):
    def no_gh():
        raise RuntimeError("gh is not logged in")
    with pytest.raises(RuntimeError, match="gh is not"):
        close_old.plan(tmp_path, 5, now=NOW, **_setup(tmp_path, (A, "idle"), prs_of=no_gh))
    (tmp_path / "2").mkdir()
    kw = _setup(tmp_path / "2", (A, "idle"))
    kw["run"] = _world(tmp_path / "2" / "socks", RuntimeError("no claude"), {"cc-t-0001": 1})[0]
    with pytest.raises(RuntimeError, match="no claude"):
        close_old.plan(tmp_path / "2", 5, now=NOW, **kw)
    assert not (tmp_path / close_old.PLAN).exists()


def _closable(kw):
    """The fake world, where kill-server really removes the socket."""
    inner, killed = kw["run"], []

    def run(cmd):
        if cmd[0] == "tmux" and cmd[3] == "kill-server":
            killed.append(cmd[2])
            (kw["socket_dir"] / cmd[2]).unlink()
            return ""
        if cmd[0] == "tmux" and not (kw["socket_dir"] / cmd[2]).exists():
            raise RuntimeError("no server running")
        return inner(cmd)

    return {**kw, "run": run}, killed


def _code(text):
    return text.rsplit("--yes ", 1)[1].strip()


def test_the_list_closes_nothing_and_yes_closes_that_list(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle"), (B, "busy")))
    (tmp_path / "ended").mkdir()
    (tmp_path / "ended" / "cc-t-0001.live").write_text(f"session={A}\ncwd=/r/x\nkeeps=was\n")
    text = close_old.plan(tmp_path, 5, now=NOW, **kw)
    assert killed == [] and "Nothing has been closed" in text
    out, ok = close_old.close(tmp_path, _code(text), now=NOW, **kw)
    assert ok and killed == ["cc-t-0001"] and "Closed 1 of 1" in out
    row = (tmp_path / "ended" / "cc-t-0001.txt").read_text().splitlines()
    assert "status=closed" in row and f"session={A}" in row and "cwd=/r/x" in row  # claude-reopen finds it


def test_what_changed_since_the_list_stays_open(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle"), (B, "idle")))
    text = close_old.plan(tmp_path, 5, now=NOW, **kw)
    kw["history"] = _history(tmp_path / "h", ("gone", 0, "x"), (A, 0, "wait, I need this one"))
    out, ok = close_old.close(tmp_path, _code(text), now=NOW, **kw)
    assert not ok and killed == ["cc-t-0002"] and "cc-t-0001  typed in since" in out


def test_a_terminal_that_was_not_on_the_list_is_never_closed(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle"), (B, "idle")))
    text = close_old.plan(tmp_path, 5, now=NOW, **kw)
    plan = json.loads((tmp_path / close_old.PLAN).read_text())
    plan["terminals"] = [t for t in plan["terminals"] if t["session_id"] == A]
    (tmp_path / close_old.PLAN).write_text(json.dumps(plan))
    close_old.close(tmp_path, _code(text), now=NOW, **kw)
    assert killed == ["cc-t-0001"]


def test_another_session_under_the_same_name_is_not_closed(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle")))
    text = close_old.plan(tmp_path, 5, now=NOW, **kw)
    plan = json.loads((tmp_path / close_old.PLAN).read_text())
    plan["terminals"][0]["session_id"] = B
    (tmp_path / close_old.PLAN).write_text(json.dumps(plan))
    out, ok = close_old.close(tmp_path, _code(text), now=NOW, **kw)
    assert not ok and killed == [] and "another session" in out


def test_a_wrong_or_old_code_closes_nothing(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle")))
    with pytest.raises(RuntimeError, match="no list"):
        close_old.close(tmp_path, "abc123", now=NOW, **kw)
    old = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    assert _code(close_old.plan(tmp_path, 5, now=NOW + 1, **kw)) != old
    with pytest.raises(RuntimeError, match="not the newest"):
        close_old.close(tmp_path, old, now=NOW, **kw)
    assert killed == []


def test_unsaved_reads_a_real_worktree(tmp_path):
    def git(*a, at=tmp_path / "w"):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(at), *a], check=True, capture_output=True)
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "o")], check=True)
    subprocess.run(["git", "clone", "-q", str(tmp_path / "o"), str(tmp_path / "w")], check=True, capture_output=True)
    git("commit", "-q", "--allow-empty", "-m", "a")
    assert "1 commits not pushed" in close_old.unsaved(str(tmp_path / "w"))
    git("push", "-q", "origin", "HEAD")
    assert close_old.unsaved(str(tmp_path / "w")) is None
    (tmp_path / "w" / "new").touch()
    assert "1 uncommitted" in close_old.unsaved(str(tmp_path / "w"))
    with pytest.raises(RuntimeError):
        close_old.unsaved(str(tmp_path / "nowhere"))


@pytest.mark.skipif(not shutil.which("tmux"), reason="needs tmux")
def test_a_real_tmux_server_is_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("TMUX_TMPDIR", str(tmp_path))
    monkeypatch.delenv("TMUX", raising=False)
    name = "cc-closeold-0001"
    subprocess.run(["tmux", "-L", name, "new-session", "-d", "-s", name, "sleep", "600"], check=True)
    try:
        pid = int(subprocess.run(["tmux", "-L", name, "list-panes", "-F", "#{pane_pid}"], capture_output=True, text=True,
                                 check=True).stdout)
        kw = _setup(tmp_path, (A, "idle"))
        real = close_old.live_mod._run
        kw.update(run=lambda cmd: json.dumps([_agent(A, pid)]) if cmd[0] == "claude" else real(cmd),
                  socket_dir=tmp_path / f"tmux-{os.getuid()}")
        out, ok = close_old.close(tmp_path, _code(close_old.plan(tmp_path, 5, now=NOW, **kw)), now=NOW, **kw)
        assert ok and name in out
        assert subprocess.run(["tmux", "-L", name, "has-session"], capture_output=True).returncode != 0
    finally:
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)


def test_the_command_says_plainly_that_nothing_was_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DEV_UNIVERSE_STATE", str(tmp_path))
    monkeypatch.setattr(cli, "state_dir", lambda: tmp_path)
    err = StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    assert cli.run(["close-old", "--yes", "abc123"], env={}, out=StringIO()) != 0
    assert "Nothing was closed" in err.getvalue()
