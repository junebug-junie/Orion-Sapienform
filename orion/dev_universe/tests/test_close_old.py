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
              prs_of=lambda: {77}, trees_of=lambda: ["/r", "/w/tree-a"], unsaved_of=lambda t: None, repo_of=lambda f: None)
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
    {"message": {"content": [{"type": "tool_use", "name": "Edit", "input": {"file_path": "/w/tree-a/x.py"}}]}},
    {"message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "cd /w/tree-a; make"}}]}}])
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
        return "0\n" if cmd[-1] == "#{session_attached}" else inner(cmd)

    return {**kw, "run": run}, killed


def _code(text):
    return text.rsplit("--yes ", 1)[1].split()[0]


@pytest.fixture(autouse=True)
def no_hub(monkeypatch):
    """A brief asks Hub about Orion's reviews. No test may do that."""
    def down(path, timeout):
        raise OSError("no Hub in tests")
    monkeypatch.setattr(close_old.brief_mod, "default_hub_get", down)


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
    plan["terminals"] = [t for t in plan["terminals"] if t["ids"] == [A]]
    (tmp_path / close_old.PLAN).write_text(json.dumps(plan))
    close_old.close(tmp_path, _code(text), now=NOW, **kw)
    assert killed == ["cc-t-0001"]


def test_another_session_under_the_same_name_is_not_closed(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle")))
    text = close_old.plan(tmp_path, 5, now=NOW, **kw)
    plan = json.loads((tmp_path / close_old.PLAN).read_text())
    plan["terminals"][0]["ids"] = [B]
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


def test_a_prompt_while_the_others_are_closing_saves_the_terminal(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle"), (B, "idle")))
    text, inner = close_old.plan(tmp_path, 5, now=NOW, **kw), kw["run"]

    def run(cmd):
        if cmd[3:4] == ["kill-server"]:  # she types in the other one at this moment
            other = B if cmd[2] == "cc-t-0001" else A
            with open(tmp_path / "projects" / "p" / f"{other}.jsonl", "a") as fh:
                fh.write('{"new":"prompt"}\n')
        return inner(cmd)

    out, ok = close_old.close(tmp_path, _code(text), now=NOW, **{**kw, "run": run})
    assert not ok and len(killed) == 1 and "something happened in it just now" in out


@pytest.mark.parametrize("when", ["listing", "closing"])
def test_a_terminal_a_window_shows_is_never_closed(tmp_path, when):
    kw, killed = _closable(_setup(tmp_path, (A, "idle")))
    inner, seen = kw["run"], {"attached": when == "listing"}

    def run(cmd):
        out = inner(cmd)
        if seen["attached"] and "list-panes" in cmd:
            return "1\n" if cmd[-1] == "#{session_attached}" else out.replace("\t0", "\t1")
        seen["attached"] = seen["attached"] or (seen.get("closing", False) and cmd[0] == "claude")
        return out

    kw["run"] = run
    if when == "listing":
        assert _why(tmp_path, kw) == ({"cc-t-0001": "a window is showing it"}, [])
        return
    code = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    seen["closing"] = True  # she opens it after the list was read again and before it is closed
    out, ok = close_old.close(tmp_path, code, now=NOW, **kw)
    assert not ok and killed == [] and "a window is showing it" in out


def test_the_session_running_now_is_judged_and_not_only_the_one_she_typed_in(tmp_path):
    kw = _setup(tmp_path, (B, "idle"), prompts=[(A, 9, "yes")])
    (tmp_path / "ended").mkdir()
    (tmp_path / "ended" / "cc-t-0001.live").write_text(f"session={B}\nwas={A}\ncwd=/r\n")
    _transcript(tmp_path, A, 9)
    _transcript(tmp_path, B, 0.1)
    assert "active" in _why(tmp_path, kw)[0]["cc-t-0001"]
    _transcript(tmp_path, B, 8)
    kw, _ = _closable(kw)
    close_old.close(tmp_path, _code(close_old.plan(tmp_path, 5, now=NOW, **kw)), now=NOW, **kw)
    assert f"session={B}" in (tmp_path / "ended" / "cc-t-0001.txt").read_text().splitlines()  # the newer one is resumed
    (tmp_path / "projects" / "p" / f"{B}.jsonl").unlink()


def test_no_answer_from_tmux_is_not_closed(tmp_path):
    kw, _ = _closable(_setup(tmp_path, (A, "idle")))
    text, inner = close_old.plan(tmp_path, 5, now=NOW, **kw), kw["run"]

    def run(cmd):
        if cmd[3:4] in (["kill-server"], ["has-session"]):
            raise subprocess.TimeoutExpired(cmd, 1)
        return inner(cmd)

    out, ok = close_old.close(tmp_path, _code(text), now=NOW, **{**kw, "run": run})
    assert not ok and "Closed 0 of 1" in out and "did not confirm" in out
    assert not (tmp_path / "ended" / "cc-t-0001.txt").exists()  # that file says Claude has ended


def test_a_server_that_is_still_stopping_is_asked_again(monkeypatch):
    """Real tmux, 11 of 300 closes under load, 2026-12-31."""
    said = iter(["server exited unexpectedly", "no server running on /x"])

    def run(cmd):
        raise RuntimeError(next(said))

    monkeypatch.setattr(close_old.time, "sleep", lambda s: None)
    assert close_old._gone("cc-x", run)


def test_a_subagents_work_counts(tmp_path):
    kw = _setup(tmp_path, (A, "idle"), (B, "idle"), unsaved_of=lambda t: "1 commits not pushed in tree-a")
    for sid, line in ((A, '{"cwd":"/w/tree-a"}'), (B, json.dumps({"timestamp": datetime.fromtimestamp(
            NOW - DAY, timezone.utc).isoformat()}, separators=(",", ":")))):
        d = tmp_path / "projects" / "p" / sid / "subagents"
        d.mkdir(parents=True)
        (d / "agent-1.jsonl").write_text(line + "\n")
    kept, safe = _why(tmp_path, kw)
    assert not safe and "not pushed" in kept["cc-t-0001"] and "active" in kept["cc-t-0002"]


def test_a_terminal_that_had_ended_long_ago_stays_in_claude_reopen(tmp_path):
    kw, _ = _closable(_setup(tmp_path, ("x", "idle")))
    inner = kw["run"]
    kw["run"] = lambda cmd: "[]" if cmd[0] == "claude" else inner(cmd)
    _transcript(tmp_path, A, 9)
    row = tmp_path / "ended" / "cc-t-0001.txt"
    row.parent.mkdir()
    row.write_text(f"status=0\nsession={A}\ncwd=/r\n")
    os.utime(row, (1, 1))
    out, ok = close_old.close(tmp_path, _code(close_old.plan(tmp_path, 5, now=NOW, **kw)), now=NOW, **kw)
    assert ok and row.stat().st_mtime > 1e9 and "status=0" in row.read_text(), out


def test_one_busy_pane_keeps_the_whole_server(tmp_path):
    kw = _setup(tmp_path, (A, "idle"), (B, "busy"))
    inner = kw["run"]
    (kw["socket_dir"] / "cc-t-0002").unlink()
    kw["run"] = lambda cmd: "1\t0\n2\t0\n" if "list-panes" in cmd else inner(cmd)
    assert close_old.survey(tmp_path, 5, now=NOW, **kw)["safe"] == []


def test_a_damaged_prime_file_stops_the_judgment(tmp_path):
    (tmp_path / "prime.json").write_text('{"tmux": "cc-')
    with pytest.raises(RuntimeError, match="Prime seat"):
        close_old.survey(tmp_path, 5, now=NOW, **_setup(tmp_path, (A, "idle")))


def test_unsaved_work_in_another_repo_keeps_it(tmp_path):
    kw = _setup(tmp_path, (A, "idle"), repo_of=lambda f: "/other/repo" if f.startswith("/other") else None,
                unsaved_of=lambda t: f"3 uncommitted files in {t}")
    _transcript(tmp_path, A, 9, '{"cwd":"/other/repo/sub"}')
    assert _why(tmp_path, kw)[0] == {"cc-t-0001": "3 uncommitted files in /other/repo"}


def test_repo_of_a_folder(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path / "g")], check=True)
    (tmp_path / "g" / "sub").mkdir()
    (tmp_path / "plain").mkdir()
    assert close_old.repo_of(str(tmp_path / "g" / "sub")) == str((tmp_path / "g").resolve())
    assert close_old.repo_of(str(tmp_path / "plain")) is None and close_old.repo_of(str(tmp_path / "gone")) is None


@pytest.mark.parametrize("answer,why", [("[]", "named no open"), ("", "could not be read"), ("null", "could not be read"),
                                        (json.dumps([{"number": i} for i in range(close_old.PR_LIMIT)]), "cut off")])
def test_an_answer_from_github_that_names_no_pr_is_not_believed(answer, why):
    with pytest.raises(RuntimeError, match=why):
        close_old.open_prs(lambda cmd: answer)
    assert close_old.open_prs(lambda cmd: '[{"number": 7}]') == {7}


def test_an_empty_pr_list_stops_the_run_before_anything_closes(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle")))
    code = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    with pytest.raises(RuntimeError, match="named no open"):
        close_old.close(tmp_path, code, now=NOW, **{**kw, "prs_of": lambda: close_old.open_prs(lambda cmd: "[]")})
    assert killed == []


def test_a_run_leaves_one_line_per_terminal(tmp_path):
    kw, _ = _closable(_setup(tmp_path, (A, "idle"), (B, "idle"), (C, "busy")))
    code = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    assert not (tmp_path / close_old.LOG).exists()  # listing is not a run
    _transcript(tmp_path, B, 0.1)
    close_old.close(tmp_path, code, now=NOW, me="agent-1", **kw)
    start, *rest = map(json.loads, (tmp_path / close_old.LOG).read_text().splitlines())
    assert start["what"] == "start" and start["asked"] == 2
    rows = {r["tmux"]: r for r in rest}
    assert {n: (r["what"], r["why"]) for n, r in rows.items()} == {
        "cc-t-0001": ("closed", None), "cc-t-0002": ("kept", "it was active in this time without you"),
        "cc-t-0003": ("kept", "working now")}
    assert rows["cc-t-0001"]["session_id"] == A and rows["cc-t-0001"]["was"] == "idle"
    assert all(r["code"] == code and r["by"] == "agent-1" and r["at"] for r in rows.values())


def test_without_a_log_nothing_is_closed(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle")))
    code = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    (tmp_path / close_old.LOG).mkdir()
    with pytest.raises(OSError):
        close_old.close(tmp_path, code, now=NOW, **kw)
    assert killed == []


@pytest.mark.parametrize("at", ["log", "row"])
def test_a_failed_write_ends_the_run_and_the_count_stays_true(tmp_path, monkeypatch, at):
    """Orion's question on PR #6114: the command used to say that nothing was closed."""
    kw, killed = _closable(_setup(tmp_path, (A, "idle"), (B, "idle"), (C, "idle")))
    code = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    real_log = close_old._log

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    if at == "log":
        monkeypatch.setattr(close_old, "_log", lambda s, rows: full() if killed else real_log(s, rows))
    else:
        monkeypatch.setattr(close_old, "_save_ended", full)
    monkeypatch.setattr(cli, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(cli.close_mod, "close", lambda s, c, _close=close_old.close, **k: _close(s, c, now=NOW, **{**kw, **k}))
    out, err = StringIO(), StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    assert cli.run(["close-old", "--yes", code], env={}, out=out) == 1
    assert len(killed) == 1  # it stops there
    text = out.getvalue()
    assert "Stopped early" in text and "No space left" in text and "Closed 1 of 3." in text and f"  {killed[0]}\n" in text
    assert text.count("not tried") == 2 and "Nothing was closed" not in text + err.getvalue()
    assert ("claude --resume " in text and "For 3 days" not in text) is (at == "row")  # its only way back is printed


def test_only_closes_the_named_ones_and_the_code_still_works_for_the_rest(tmp_path):
    kw, killed = _closable(_setup(tmp_path, (A, "idle"), (B, "idle"), (C, "idle")))
    code = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    with pytest.raises(RuntimeError, match="not on that list: cc-other"):
        close_old.close(tmp_path, code, now=NOW, only=["cc-t-0001", "cc-other"], **kw)
    assert killed == []
    out, ok = close_old.close(tmp_path, code, now=NOW, only=["cc-t-0002"], **kw)
    assert ok and killed == ["cc-t-0002"] and "Closed 1 of 1." in out and "1 of the 3" in out
    out, ok = close_old.close(tmp_path, code, now=NOW, **kw)
    assert ok and sorted(killed) == ["cc-t-0001", "cc-t-0002", "cc-t-0003"] and "Closed 2 of 3." in out


def test_only_without_yes_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "state_dir", lambda: tmp_path)
    err = StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    assert cli.run(["close-old", "--only", "cc-a"], env={}, out=StringIO()) != 0 and "goes with --yes" in err.getvalue()


def test_a_close_leaves_the_brief_and_keeps_one_that_was_there(tmp_path):
    kw, _ = _closable(_setup(tmp_path, (A, "idle"), (B, "idle")))
    (tmp_path / "ended").mkdir()
    (tmp_path / "ended" / "cc-t-0002.brief.txt").write_text("from its own exit\n")
    (tmp_path / "snapshot.json").write_text(json.dumps({"built_at": "2027-01-01T00:00:00Z", "bodies": [], "sessions": [
        {"id": A, "title": "Sky map", "last_prompt": "ship the tests", "cwd": "/r"}]}))
    close_old.close(tmp_path, _code(close_old.plan(tmp_path, 5, now=NOW, **kw)), now=NOW, **kw)
    text = (tmp_path / "ended" / "cc-t-0001.brief.txt").read_text()
    assert "first prompt: Sky map" in text and "last prompt: ship the tests" in text
    assert (tmp_path / "ended" / "cc-t-0002.brief.txt").read_text() == "from its own exit\n"
    assert all(json.loads(ln)["brief"] for ln in (tmp_path / close_old.LOG).read_text().splitlines()[1:])


@pytest.mark.parametrize("old,was", [(f"session={B}\nwas={A}\ncwd=/other\n", [f"was={B}"]), ("cwd=/other\n", [])])
@pytest.mark.parametrize("brief_fails", [False, True])
def test_the_row_the_record_and_the_brief_name_one_session(tmp_path, monkeypatch, old, was, brief_fails):
    """Orion's question on PR #6114: a row from an earlier exit could name an older session."""
    kw, _ = _closable(_setup(tmp_path, (A, "idle")))
    _transcript(tmp_path, B, 12)
    (tmp_path / "projects" / "-r-my-tree").mkdir()  # the session's own folder, wherever the terminal is now
    main = tmp_path / "projects" / "p" / f"{A}.jsonl"
    main.write_text(main.read_text() + '{"cwd":"/r/my_tree"}\n{"cwd":"/r/my_tree/sub"}\n')
    main.rename(tmp_path / "projects" / "-r-my-tree" / f"{A}.jsonl")
    (tmp_path / "ended").mkdir()
    row = tmp_path / "ended" / "cc-t-0001.txt"
    row.write_text("ended_at=x\nstatus=0\n" + old)
    brief = tmp_path / "ended" / "cc-t-0001.brief.txt"
    brief.write_text("about the older session\n")
    (tmp_path / "snapshot.json").write_text(json.dumps({"built_at": "2027-01-01T00:00:00Z", "bodies": [], "sessions": [
        {"id": A, "title": "The newer one", "cwd": "/r"}, {"id": B, "title": "The older one", "cwd": "/r"}]}))
    if brief_fails:
        monkeypatch.setattr(close_old.brief_mod, "write_brief_file", lambda **k: 1 / 0)
    out, ok = close_old.close(tmp_path, _code(close_old.plan(tmp_path, 5, now=NOW, **kw)), now=NOW, **kw)
    lines = row.read_text().splitlines()
    assert ok and [ln for ln in lines if ln.startswith("session=")] == [f"session={A}"], out
    assert [ln for ln in lines if ln.startswith("was=")] == was and "status=0" in lines
    assert [ln for ln in lines if ln.startswith("cwd=")] == ["cwd=/r/my_tree"]
    last = json.loads((tmp_path / close_old.LOG).read_text().splitlines()[-1])
    assert (last["session_id"], last["cwd"], last["brief"]) == (A, "/r/my_tree", not brief_fails)
    if brief_fails:  # none is better than one about the older session
        assert not brief.exists() and "no brief could be written for: cc-t-0001" in out
        return
    assert "The newer one" in brief.read_text() and "older" not in brief.read_text()


def test_a_brief_that_cannot_be_written_does_not_stop_the_run(tmp_path, monkeypatch):
    kw, killed = _closable(_setup(tmp_path, (A, "idle"), (B, "idle")))
    code = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    monkeypatch.setattr(close_old.brief_mod, "write_brief_file", lambda **k: 1 / 0)
    out, ok = close_old.close(tmp_path, code, now=NOW, **kw)
    assert ok and len(killed) == 2
    assert [json.loads(ln)["brief"] for ln in (tmp_path / close_old.LOG).read_text().splitlines()[1:]] == [False, False]
    assert "no brief could be written for: cc-t-000" in out


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
@pytest.mark.parametrize("only", [None, ["cc-t-0001"]])
def test_a_full_disk_is_noticed_before_the_first_close(tmp_path, only):
    kw, killed = _closable(_setup(tmp_path, (A, "idle"), (B, "idle")))
    code = _code(close_old.plan(tmp_path, 5, now=NOW, **kw))
    (tmp_path / close_old.LOG).symlink_to("/dev/full")
    with pytest.raises(OSError):
        close_old.close(tmp_path, code, now=NOW, only=only, **kw)
    assert killed == []
