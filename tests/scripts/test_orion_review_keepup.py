"""scripts/orion_review_keepup.py: which Orion turns get a keep-up run, and what the run is told.

Unit level: the Hub calls, gh and claude are never reached. Lock files, the sessions dir and the
transcripts dir are real files under tmp_path.
"""
from __future__ import annotations

import fcntl
import io
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import orion_review_keepup as ku  # noqa: E402

NOW = datetime(2026, 12, 2, 6, 0, tzinfo=timezone.utc)
OWNER = "11111111-2222-3333-4444-555555555555"


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    for name in ("STATE_DIR", "WAITER_LOCK_DIR", "SESSIONS_DIR", "PROJECTS_DIR"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setattr(ku, name, path)
    return tmp_path


def thread(**kw):
    base = {"thread_id": "abc123def456", "pr_number": 4200, "status": "waiting", "branch": "feat/x",
            "session_id": OWNER, "title": "feat: x"}
    return {**base, **kw}


def turn(seq, speaker, *, minutes_ago=30, **meta):
    return {"turn_id": f"t{seq}", "seq": seq, "speaker": speaker, "body": "1. Why?",
            "created_at": (NOW - timedelta(minutes=minutes_ago)).isoformat(), "meta": meta}


# --- waiting_turn -------------------------------------------------------------------------------------


def test_orion_questions_with_no_reply_wait():
    turns = [turn(1, "session"), turn(2, "hub"), turn(3, "orion")]
    assert ku.waiting_turn(thread(), turns)["turn_id"] == "t3"


def test_a_session_reply_after_orion_clears_it():
    turns = [turn(1, "session"), turn(3, "orion"), turn(4, "session")]
    assert ku.waiting_turn(thread(), turns) is None


@pytest.mark.parametrize("meta", [{"no_questions": True}, {"closing_note": True}])
def test_no_questions_or_closing_note_never_waits(meta):
    assert ku.waiting_turn(thread(), [turn(1, "session"), turn(2, "orion", **meta)]) is None


def test_a_requeued_turn_is_not_orions_answer():
    turns = [turn(1, "session"), turn(2, "orion"), turn(3, "session"), turn(4, "orion", requeued=True)]
    assert ku.waiting_turn(thread(), turns) is None


def test_closed_thread_or_no_pr_never_waits():
    turns = [turn(1, "session"), turn(2, "orion")]
    assert ku.waiting_turn(thread(status="closed"), turns) is None
    assert ku.waiting_turn(thread(pr_number=None), turns) is None


# --- decide ----------------------------------------------------------------------------------------


def _hold(path: Path):
    fh = path.open("w")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fh


def _session(state: str, *, pid: int | None = None):
    data = {"pid": pid or os.getpid(), "sessionId": OWNER, "status": state}
    (ku.SESSIONS_DIR / "1.json").write_text(json.dumps(data))


def _transcript(age_s: float):
    proj = ku.PROJECTS_DIR / "-mnt-x"
    proj.mkdir(exist_ok=True)
    path = proj / f"{OWNER}.jsonl"
    path.write_text("{}\n")
    stamp = NOW.timestamp() - age_s
    os.utime(path, (stamp, stamp))


def test_starts_when_nothing_else_answers():
    assert ku.decide(thread(), turn(3, "orion"), now=NOW, attempts={}) == ""


def test_fresh_answer_is_left_to_the_session_waiter_first():
    assert ku.decide(thread(), turn(3, "orion", minutes_ago=2), now=NOW, attempts={}) == "in_grace"


def test_live_waiter_lock_skips():
    fh = _hold(ku.WAITER_LOCK_DIR / "abc123def456.lock")
    try:
        assert ku.decide(thread(), turn(3, "orion"), now=NOW, attempts={}) == "live_waiter"
    finally:
        fh.close()


def test_run_in_flight_skips_and_a_released_lock_does_not():
    lock = ku.run_lock(4200)
    fh = _hold(lock)
    assert ku.decide(thread(), turn(3, "orion"), now=NOW, attempts={}) == "run_in_flight"
    fh.close()
    assert lock.exists()
    assert ku.decide(thread(), turn(3, "orion"), now=NOW, attempts={}) == ""


def test_busy_owner_writing_its_transcript_is_left_alone():
    _session("busy")
    _transcript(age_s=60)
    assert ku.decide(thread(), turn(3, "orion"), now=NOW, attempts={}) == "owner_working"


def test_busy_owner_with_a_still_transcript_is_stuck_so_the_run_goes():
    _session("busy")
    _transcript(age_s=ku.BUSY_STALE_S + 60)
    assert ku.decide(thread(), turn(3, "orion"), now=NOW, attempts={}) == ""


def test_idle_owner_does_not_block():
    _session("idle")
    _transcript(age_s=10)
    assert ku.decide(thread(), turn(3, "orion"), now=NOW, attempts={}) == ""


def test_dead_owner_pid_does_not_count_as_busy():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    _session("busy", pid=proc.pid)
    _transcript(age_s=10)
    assert ku.decide(thread(), turn(3, "orion"), now=NOW, attempts={}) == ""


def test_attempts_are_capped_and_spaced():
    t = turn(3, "orion")
    now = NOW.timestamp()
    recent = {"t3": [now - 60]}
    assert ku.decide(thread(), t, now=NOW, attempts=recent) == "attempts_spent"
    spaced = {"t3": [now - ku.RETRY_AFTER_S - 1]}
    assert ku.decide(thread(), t, now=NOW, attempts=spaced) == ""
    spent = {"t3": [now - 99999] * ku.MAX_ATTEMPTS}
    assert ku.decide(thread(), t, now=NOW, attempts=spent) == "attempts_spent"


def test_record_attempt_round_trips():
    ku.record_attempt("t9")
    ku.record_attempt("t9")
    assert len(ku.load_attempts()["t9"]) == 2


# --- the run -----------------------------------------------------------------------------------------


def test_command_forks_the_owner_transcript_when_it_exists():
    _transcript(age_s=10)
    cmd = ku.command(OWNER, resume=True)
    assert cmd[:2] == [ku.CLAUDE_BIN, "-p"]
    assert cmd[cmd.index("--resume") + 1] == OWNER and "--fork-session" in cmd
    assert cmd[cmd.index("--permission-mode") + 1] == "auto"
    denied = cmd[cmd.index("--disallowedTools") + 1:cmd.index("--resume")]
    assert "Bash(gh pr merge:*)" in denied and "Bash(git push --force:*)" in denied
    assert any("safe_docker_build" in d for d in denied)


def test_command_starts_fresh_without_a_transcript_or_when_asked():
    assert "--resume" not in ku.command(OWNER, resume=True)
    _transcript(age_s=10)
    assert "--resume" not in ku.command(OWNER, resume=False)


def test_a_session_id_that_is_not_an_id_is_never_globbed():
    assert ku.transcript_exists("../../etc/passwd") is False
    assert ku.transcript_exists("") is False


def test_prompt_carries_orions_words_the_reply_command_and_the_merge_rule():
    text = ku.build_prompt(thread(), turn(3, "orion"))
    assert "1. Why?" in text
    assert "reply --thread abc123def456 --pr 4200" in text
    assert "Never merge the PR" in text and "Never deploy" in text
    assert "Never force-push" in text
    assert "KEEPUP_DONE pr=4200" in text
    assert "Keep-up run (unattended, standing in for" in text
    assert "leave the PR in draft" in text


def _gh(monkeypatch, stdout, code=0):
    calls = []

    def fake_run(args, **kw):
        calls.append(args)
        return subprocess.CompletedProcess(args, code, stdout=stdout, stderr="")

    monkeypatch.setattr(ku.subprocess, "run", fake_run)
    return calls


def test_closed_pr_is_remembered(monkeypatch):
    calls = _gh(monkeypatch, json.dumps({"state": "MERGED", "labels": []}))
    assert ku.pr_gate(4200) == "pr_not_open"
    assert ku.pr_gate(4200) == "pr_not_open"
    assert len(calls) == 1


def test_gh_failure_is_not_read_as_closed(monkeypatch):
    _gh(monkeypatch, "", code=1)
    assert ku.pr_gate(4200) == "gh_failed"
    assert 4200 not in ku._closed_prs()


def test_a_needs_juniper_pr_is_on_hold(monkeypatch):
    _gh(monkeypatch, json.dumps({"state": "OPEN", "labels": [{"name": "needs-juniper"}]}))
    assert ku.pr_gate(4200) == "pr_on_hold"
    _gh(monkeypatch, json.dumps({"state": "OPEN", "labels": [{"name": "bug"}]}))
    assert ku.pr_gate(4200) == ""


def test_orion_authored_pr_is_skipped(monkeypatch):
    _gh(monkeypatch, json.dumps({"state": "OPEN", "labels": [], "author": {"login": "orion-sapienform"}}))
    assert ku.pr_gate(6023) == "orion_authored"
    _gh(monkeypatch, json.dumps({"state": "OPEN", "labels": [], "author": {"login": "Orion-Sapienform"}}))
    assert ku.pr_gate(6024) == "orion_authored"
    _gh(monkeypatch, json.dumps({"state": "OPEN", "labels": [], "author": {"login": "junebug-junie"}}))
    assert ku.pr_gate(6025) == ""


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("ORION_REVIEW_KEEPUP", "0")
    assert ku.main([]) == 0
    assert not (ku.STATE_DIR / "keepup.log").exists()


def test_hub_switch_off_starts_nothing(monkeypatch):
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": False})
    started = []
    monkeypatch.setattr(ku, "sweep", lambda **kw: started.append(1) or [])
    assert ku.main([]) == 0
    assert started == []
    assert any("hub_switch_off" in ln for ln in (ku.STATE_DIR / "keepup.log").read_text().splitlines())


def test_hub_switch_on_runs_the_sweep(monkeypatch):
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": True})
    ran = []
    monkeypatch.setattr(ku, "sweep", lambda **kw: ran.append(1) or [])
    assert ku.main([]) == 0
    assert ran == [1]


def test_sweep_does_not_launch_after_the_hub_switch_turns_off(monkeypatch):
    threads = {"th0": thread(thread_id="th0abcdef", pr_number=4200)}
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": True, "threads": list(threads.values())})
    monkeypatch.setattr(ku.lib, "thread_view",
                        lambda tid: (threads["th0"], [turn(1, "session"), turn(2, "orion")]))
    monkeypatch.setattr(ku, "_now", lambda: NOW)
    monkeypatch.setattr(ku, "pr_gate", lambda n: "")
    monkeypatch.setattr(ku, "ensure_worktree", lambda th, create=True: "(new worktree)")
    monkeypatch.setattr(ku, "hub_switch_allows", lambda: False)
    started = []
    monkeypatch.setattr(ku, "launch", lambda th, t, wt: started.append(th["pr_number"]) or 1)
    report = ku.sweep()
    assert started == []
    assert report[0]["skip"] == "hub_switch_not_on"


def _answer_404(monkeypatch, body: bytes):
    def missing(*a, **k):
        raise ku.urllib.error.HTTPError("http://hub/api/review-keepup", 404, "no", hdrs=None, fp=io.BytesIO(body))
    monkeypatch.setattr(ku.lib, "request", missing)


def test_hub_without_the_switch_route_still_means_on(monkeypatch):
    _answer_404(monkeypatch, b'{"detail":"Not Found"}')   # what the live Hub answered on 2026-12-26
    assert ku.hub_switch_allows() is True
    assert "hub_switch_route_absent means=on state=file_missing hub_last_answered=unknown" in (
        ku.STATE_DIR / "keepup.log").read_text()


NOT_FOUND = b'{"detail":"Not Found"}'


def test_a_hub_rolled_back_to_before_the_switch_keeps_her_off(monkeypatch, capsys):
    monkeypatch.setattr(ku, "_now", lambda: NOW)
    seen = NOW.isoformat(timespec="seconds")
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": False})
    assert ku.hub_switch_allows() is False
    _answer_404(monkeypatch, NOT_FOUND)
    assert ku.hub_switch_allows() is False
    assert f"hub_switch_route_absent means=off state=file_off hub_last_answered={seen}" in capsys.readouterr().out
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": True})   # Hub is back, she turned it on
    assert ku.hub_switch_allows() is True
    _answer_404(monkeypatch, NOT_FOUND)
    assert ku.hub_switch_allows() is True
    assert f"means=on state=file_on hub_last_answered={seen}" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["", "{", "[]", '{"enabled": null}'])
def test_a_broken_last_answer_reads_as_off_and_says_the_file_is_broken(monkeypatch, capsys, text):
    ku._last_answer_path().write_text(text, encoding="utf-8")
    _answer_404(monkeypatch, NOT_FOUND)
    assert ku.hub_switch_allows() is False
    assert "means=off state=file_broken hub_last_answered=unknown" in capsys.readouterr().out
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": False})   # the next answer repairs it
    assert ku.hub_switch_allows() is False
    assert ku._last_answer()[0] == "file_off"


def test_the_last_answer_time_moves_with_every_answer(monkeypatch):
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": False})
    for at in (NOW, NOW + timedelta(days=3)):
        monkeypatch.setattr(ku, "_now", lambda at=at: at)
        ku.hub_switch_allows()
        assert ku._last_answer() == ("file_off", at.isoformat(timespec="seconds"))


def test_two_ticks_that_write_the_last_answer_at_once_do_not_collide(monkeypatch, capsys):
    real, pid = Path.replace, os.getpid()

    def other_tick_first(self, target):
        monkeypatch.setattr(Path, "replace", real)
        monkeypatch.setattr(ku.os, "getpid", lambda: pid + 1)
        ku._remember_answer(True)
        return real(self, target)
    monkeypatch.setattr(Path, "replace", other_tick_first)
    ku._remember_answer(False)
    assert "hub_switch_not_remembered" not in capsys.readouterr().out
    assert ku._last_answer()[0] == "file_off"


def test_an_unreadable_hub_does_not_change_the_last_answer(monkeypatch):
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": True})
    assert ku.hub_switch_allows() is True
    _answer_404(monkeypatch, b"<html>")
    assert ku.hub_switch_allows() is False
    _answer_404(monkeypatch, NOT_FOUND)
    assert ku.hub_switch_allows() is True


def test_the_reason_a_tick_was_stopped_is_on_stdout_too(monkeypatch, capsys):
    # cron keeps stdout in logs/orion-review-keepup.log, in the folder Hub mounts; keepup.log is in a home folder.
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": False})
    assert ku.main([]) == 0
    assert "hub_switch_off" in capsys.readouterr().out
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {})
    assert ku.main([]) == 0
    assert "hub_switch_unreadable err=bad_body" in capsys.readouterr().out


@pytest.mark.parametrize("body", [b"<html>404 page not found</html>", b"", b'{"detail":"no such app"}', b"[]"])
def test_a_404_that_is_not_hubs_own_starts_nothing(monkeypatch, body):
    _answer_404(monkeypatch, body)
    assert ku.hub_switch_allows() is False
    assert "hub_switch_unreadable err=HTTPError:404" in (ku.STATE_DIR / "keepup.log").read_text()


@pytest.mark.parametrize("answer", [{}, [], {"enabled": None}, {"enabled": "false"}])
def test_a_hub_answer_without_a_yes_or_no_starts_nothing(monkeypatch, answer):
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: answer)
    assert ku.hub_switch_allows() is False
    assert "hub_switch_unreadable err=bad_body" in (ku.STATE_DIR / "keepup.log").read_text()


def test_hub_switch_unreadable_starts_nothing(monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("hub")
    monkeypatch.setattr(ku.lib, "request", boom)
    started = []
    monkeypatch.setattr(ku, "sweep", lambda **kw: started.append(1) or [])
    assert ku.main([]) == 0
    assert started == []


def test_sweep_starts_one_run_per_waiting_thread_and_respects_slots(monkeypatch):
    threads = {f"th{i}": thread(thread_id=f"th{i}abcdef", pr_number=4200 + i) for i in range(5)}
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": True, "threads": list(threads.values())})
    monkeypatch.setattr(ku.lib, "thread_view",
                        lambda tid: (threads[tid[:3]], [turn(1, "session"), turn(2, "orion")]))
    monkeypatch.setattr(ku, "_now", lambda: NOW)
    monkeypatch.setattr(ku, "pr_gate", lambda n: "")
    monkeypatch.setattr(ku, "ensure_worktree", lambda th, create=True: "(new worktree)")
    started = []
    monkeypatch.setattr(ku, "launch", lambda th, t, wt: started.append(th["pr_number"]) or 1)
    monkeypatch.setattr(ku, "MAX_PARALLEL", 3)
    report = ku.sweep()
    assert started == [4200, 4201, 4202]
    assert [r["skip"] for r in report[3:]] == ["no_free_slot", "no_free_slot"]


def test_waiter_hook_never_arms_inside_a_keepup_run():
    hook = ROOT / "scripts" / "hooks" / "wait_for_orion_answer.py"
    payload = {"tool_input": {"command": "python3 scripts/orion_session_thread.py reply --thread abc --body x"},
               "tool_response": {"stdout": "Hub receipt: held as session thread abc123def456."}}
    env = {**os.environ, "ORION_REVIEW_KEEPUP_RUN": "1", "ORION_HUB_URL": "http://127.0.0.1:9"}
    start = time.monotonic()
    proc = subprocess.run([sys.executable, str(hook)], input=json.dumps(payload), env=env,
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert time.monotonic() - start < 10


def test_the_sweeps_own_lock_is_not_a_run():
    guard = _hold(ku.STATE_DIR / "sweep.lock")
    run = _hold(ku.STATE_DIR / "th1abcdef.lock")
    try:
        assert ku.running_runs() == 1
    finally:
        guard.close()
        run.close()
    assert ku.running_runs() == 0


NOTE_BODY = "NO QUESTIONS\nYour round-2 answers all check out at branch head 4d0fdaf51."


def test_no_questions_with_a_note_still_waits_for_a_reply():
    # Hub did not flag it, the draft gate counts it as asked, and a note may hold a request.
    turns = [turn(1, "session"), {**turn(2, "orion"), "body": NOTE_BODY}]
    assert ku.waiting_turn(thread(), turns)["turn_id"] == "t2"


def _fake_claude(tmp_path, script: str) -> str:
    path = tmp_path / "claude"
    path.write_text("#!/bin/sh\n" + script)
    path.chmod(0o755)
    return str(path)


def test_run_job_falls_back_to_fresh_when_resume_fails(tmp_path, monkeypatch, capfd):
    _transcript(age_s=10)
    calls = tmp_path / "calls"
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(
        tmp_path, f'echo "$@" >> {calls}\ncat > /dev/null\ncase "$*" in *--resume*) exit 1;; esac\nexit 0\n'))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": OWNER, "pr": 4200, "thread": "abc123def456"}))
    assert ku.run_job(job) == 0
    lines = calls.read_text().splitlines()
    assert len(lines) == 2 and "--resume" in lines[0] and "--resume" not in lines[1]


def test_run_job_sends_the_prompt_on_stdin(tmp_path, monkeypatch):
    got = tmp_path / "stdin"
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, f"cat > {got}\n"))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "x" * 300000, "owner": "", "pr": 4200, "thread": "abc123def456"}))
    assert ku.run_job(job) == 0
    assert len(got.read_text()) == 300000


def test_launch_holds_a_per_pr_lock_not_handed_to_children(monkeypatch, tmp_path):
    seen = {}

    class P:
        pid = 42

    def fake_popen(argv, **kw):
        seen["argv"] = argv
        return P()

    monkeypatch.setattr(ku.subprocess, "Popen", fake_popen)
    ku.launch(thread(), turn(3, "orion"), str(tmp_path))
    argv = seen["argv"]
    assert argv[:3] == ["flock", "-n", "-o"] and argv[3] == str(ku.run_lock(4200))
    assert "--run-job" in argv
    job = json.loads(Path(argv[-1]).read_text())
    assert "1. Why?" in job["prompt"] and job["owner"] == OWNER


def _sweep_env(monkeypatch, threads):
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": True, "threads": list(threads.values())})
    monkeypatch.setattr(ku.lib, "thread_view", lambda tid: (threads[tid], [turn(1, "session"), turn(2, "orion")]))
    monkeypatch.setattr(ku, "_now", lambda: NOW)
    monkeypatch.setattr(ku, "pr_gate", lambda n: "")
    started = []
    monkeypatch.setattr(ku, "launch", lambda th, t, wt: started.append(th["thread_id"]) or 1)
    return started


def test_two_threads_on_one_pr_start_one_run(monkeypatch):
    threads = {t: thread(thread_id=t) for t in ("aaaa1111", "bbbb2222")}
    started = _sweep_env(monkeypatch, threads)
    monkeypatch.setattr(ku, "ensure_worktree", lambda th, create=True: "(new worktree)")
    report = ku.sweep()
    assert started == ["aaaa1111"] and report[1]["skip"] == "pr_already_taken"


def test_a_dirty_worktree_is_skipped(monkeypatch, tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f").write_text("a")
    subprocess.run(["git", "-C", str(tmp_path), "add", "f"], check=True)
    started = _sweep_env(monkeypatch, {"aaaa1111": thread(thread_id="aaaa1111")})
    monkeypatch.setattr(ku, "ensure_worktree", lambda th, create=True: str(tmp_path))
    report = ku.sweep()
    assert started == [] and report[0]["skip"] == "worktree_dirty"


def test_one_threads_error_does_not_stop_the_sweep(monkeypatch):
    threads = {t: thread(thread_id=t, pr_number=n) for t, n in (("aaaa1111", 1), ("bbbb2222", 2))}
    started = _sweep_env(monkeypatch, threads)

    def wt(th, create=True):
        if th["thread_id"] == "aaaa1111":
            raise subprocess.TimeoutExpired("git", 60)
        return "(new worktree)"

    monkeypatch.setattr(ku, "ensure_worktree", wt)
    report = ku.sweep()
    assert report[0]["skip"] == "error:TimeoutExpired" and started == ["bbbb2222"]


def test_a_bad_branch_name_gets_no_worktree():
    assert ku.ensure_worktree(thread(branch="--upload-pack=x")) == ""
    assert ku.ensure_worktree(thread(branch="bad..name")) == ""


def test_the_last_failed_try_comments_on_the_pr(tmp_path, monkeypatch):
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, "cat > /dev/null\necho 'sign-in expired'\nexit 1\n"))
    said = []
    monkeypatch.setattr(ku, "say_gave_up", lambda job, code, tail: said.append((job["attempt"], code, tail)))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": "", "pr": 4200, "thread": "abc", "attempt": 1}))
    ku.run_job(job)
    assert said == []
    job.write_text(json.dumps({"prompt": "P", "owner": "", "pr": 4200, "thread": "abc", "attempt": ku.MAX_ATTEMPTS}))
    ku.run_job(job)
    assert said and said[0][1] == 1 and "sign-in expired" in said[0][2]


def test_a_run_that_ends_with_keepup_done_says_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, "cat > /dev/null\necho 'KEEPUP_DONE pr=4200 replied=yes'\n"))
    said = []
    monkeypatch.setattr(ku, "say_gave_up", lambda *a, **k: said.append(1))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": "", "pr": 4200, "thread": "abc", "attempt": ku.MAX_ATTEMPTS}))
    assert ku.run_job(job) == 0 and said == []


def test_runs_turn_code_mode_on_so_a_code_mode_session_can_be_resumed():
    cmd = ku.command(OWNER, resume=False)
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    assert settings["env"]["CLAUDE_CODE_EXPERIMENTAL_CODE_MODE"] == "1"
    assert all(":*" not in d[:-2] for d in ku.DENIED_TOOLS)   # :* only as a trailing prefix (shape; the
    # matching itself: test_denied_commands_stay_denied_after_the_rtk_rewrite and the live smoke in the PR report)


def _rule_matches(rule: str, command: str) -> bool:
    """Claude Code's Bash rule shapes, as far as this list uses them: `X:*` is a prefix, `*` a wildcard."""
    import fnmatch
    inner = rule[len("Bash("):-1]
    if inner.endswith(":*"):
        return command == inner[:-2] or command.startswith(inner[:-2] + " ")
    return fnmatch.fnmatchcase(command, inner)


@pytest.mark.parametrize("command", [
    # The forms athena's user-level RTK hook rewrites these to (rtk-fcc-gate.sh, checked live 2026-12-02);
    # Claude Code checks deny rules against the rewritten command, so each must still be denied.
    "rtk gh pr merge 4200", "rtk gh api repos/o/r/pulls/1/merge -X PUT", "rtk git push --force",
    "rtk git push -f origin x", "rtk git push --force-with-lease", "rtk docker ps", "sudo rtk ls",
    "rtk proxy gh pr merge 4200",
    # and the plain forms, for a host without RTK
    "gh pr merge 4200", "gh api repos/o/r/pulls/1/merge", "git push --force", "docker ps",
    "scripts/safe_docker_build.sh orion-hub up", "git reset --hard", "crontab -l",
])
def test_denied_commands_stay_denied_after_the_rtk_rewrite(command):
    assert any(_rule_matches(r, command) for r in ku.DENIED_TOOLS), command


def test_an_ordinary_push_and_pr_ready_are_not_denied():
    for command in ("rtk git push origin HEAD", "git push", "rtk gh pr ready 4200", "rtk gh pr checks 4200"):
        assert not any(_rule_matches(r, command) for r in ku.DENIED_TOOLS), command


def test_the_reply_says_whether_the_run_had_the_authors_memory(tmp_path, monkeypatch):
    _transcript(age_s=10)
    got = tmp_path / "stdin"
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(
        tmp_path, f'cat >> {got}\necho >> {got}\ncase "$*" in *--resume*) exit 1;; esac\nexit 0\n'))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": ku.build_prompt(thread(), turn(3, "orion")), "owner": OWNER,
                               "pr": 4200, "thread": "abc123def456", "attempt": 1}))
    assert ku.run_job(job) == 0
    text = got.read_text()
    assert ku.ORIGIN_SLOT not in text
    assert ku.ORIGIN_TEXT[True] in text and ku.ORIGIN_TEXT[False] in text   # the fork, then the fresh retry


def test_a_second_attempt_starts_fresh_instead_of_forking_again(tmp_path, monkeypatch):
    _transcript(age_s=10)
    calls = tmp_path / "calls"
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, f'echo "$@" >> {calls}\ncat > /dev/null\nexit 1\n'))
    monkeypatch.setattr(ku, "say_gave_up", lambda job, code, tail: None)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": OWNER, "pr": 4200, "thread": "abc", "attempt": 2}))
    ku.run_job(job)
    lines = calls.read_text().splitlines()
    assert len(lines) == 1 and "--resume" not in lines[0]


# --- Claude's plan limit (live 2026-12-02 13:20-15:20Z) ----------------------------------------------

LIMIT_OUT = "You've hit your 5-hour limit · resets 3:20pm (UTC)\n"


def test_limit_reset_time_is_read_from_the_output():
    now = datetime(2026, 12, 2, 13, 55, tzinfo=timezone.utc)
    assert ku.limit_reset_at(LIMIT_OUT, now=now) == datetime(2026, 12, 2, 15, 20, tzinfo=timezone.utc)
    late = datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc)
    assert ku.limit_reset_at(LIMIT_OUT, now=late).day == 3
    assert ku.limit_reset_at("You've hit your weekly limit", now=now) == now + timedelta(hours=1)
    assert ku.limit_reset_at("KEEPUP_DONE pr=1", now=now) is None


def test_a_limited_run_refunds_its_attempt_pauses_and_says_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, f"cat > /dev/null\necho \"{LIMIT_OUT.strip()}\"\nexit 1\n"))
    said = []
    monkeypatch.setattr(ku, "say_gave_up", lambda *a, **k: said.append(1))
    ku.record_attempt("t7")
    ku.record_attempt("t7")
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": "", "pr": 4200, "thread": "abc", "attempt": ku.MAX_ATTEMPTS,
                               "turn": "t7"}))
    ku.run_job(job)
    assert said == []
    assert len(ku.load_attempts()["t7"]) == 1
    assert ku.paused_until(now=ku._now()) is not None


def _paused_hub(monkeypatch, prs=(4200, 4201)):
    """Hub lists one waiting thread per PR; launch must never run while paused; gh comments are recorded and
    every other subprocess (the fake claude) runs for real."""
    threads = {f"th{pr}": thread(thread_id=f"th{pr}", pr_number=pr) for pr in prs}
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"enabled": True, "threads": list(threads.values())})
    monkeypatch.setattr(ku.lib, "thread_view", lambda tid: (threads[tid], [turn(1, "session"), turn(2, "orion")]))
    monkeypatch.setattr(ku, "pr_gate", lambda n: "")
    monkeypatch.setattr(ku, "owner_working", lambda sid, now: False)
    monkeypatch.setattr(ku, "launch", lambda *a: (_ for _ in ()).throw(AssertionError("launched while paused")))
    posted = []
    real_run = subprocess.run

    def run(args, **kw):
        if args[:3] == ["gh", "pr", "comment"]:
            posted.append((int(args[3]), kw.get("input")))
            return subprocess.CompletedProcess(args, 0, "", "")
        return real_run(args, **kw)

    monkeypatch.setattr(ku.subprocess, "run", run)
    return posted


def test_a_paused_sweep_starts_nothing_and_tells_each_waiting_pr(monkeypatch):
    posted = _paused_hub(monkeypatch)
    ku.pause(ku._now() + timedelta(minutes=30))
    report = ku.sweep()
    assert {r["skip"] for r in report} == {"usage_limit"}
    assert sorted(pr for pr, _ in posted) == [4200, 4201]
    assert "thread th4200" in dict(posted)[4200] and "UTC" in dict(posted)[4200]
    ku.sweep()
    assert len(posted) == 2


def test_a_guessed_reset_says_the_pause_once_per_pr_per_episode_through_run_job(tmp_path, monkeypatch):
    """The live order (Orion r1 on PR #4327, question 3): run_job hits a limit with no reset time (pause now +
    1 h), sweeps run, an hour later the next run hits it again. One comment per PR for the whole episode; a
    run that ends without the limit ends it; a limit lasting a day is said again."""
    posted = _paused_hub(monkeypatch)
    clock = [datetime.now(timezone.utc)]
    monkeypatch.setattr(ku, "_now", lambda: clock[0])
    limited = _fake_claude(tmp_path, "cat > /dev/null\necho \"You've hit your weekly limit\"\nexit 1\n")
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": "", "pr": 4200, "thread": "th4200", "attempt": 1,
                               "turn": "t2"}))

    def limited_run():
        ku.record_attempt("t2")
        monkeypatch.setattr(ku, "CLAUDE_BIN", limited)
        ku.run_job(job)

    limited_run()
    assert ku.paused_until(now=clock[0]) == clock[0] + timedelta(hours=1)
    ku.sweep()
    ku.sweep()
    clock[0] += timedelta(minutes=61)        # the guessed pause ran out; the next run hits the limit again
    limited_run()
    ku.sweep()
    assert sorted(pr for pr, _ in posted) == [4200, 4201]
    assert any("refunded=yes" in ln for ln in _keepup_lines())

    for marker in ku._notice_dir().glob("pr-*"):    # a day later, still limited: said once more
        old = time.time() - ku.PAUSE_NOTICE_EVERY_S - 60
        os.utime(marker, (old, old))
    ku.sweep()
    assert len(posted) == 4

    clean = tmp_path / "clean"
    clean.mkdir()
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(clean, "cat > /dev/null\necho 'KEEPUP_DONE pr=4200'\n"))
    clock[0] += timedelta(minutes=61)        # the pause ran out and the limit has lifted
    ku.run_job(job)                            # a run without the limit ends the episode
    limited_run()
    ku.sweep()
    assert len(posted) == 6


def test_the_list_call_is_tried_twice(monkeypatch):
    calls = []

    def flaky(*a, **k):
        calls.append(k.get("timeout"))
        if len(calls) == 1:
            raise TimeoutError("timed out")
        return {"enabled": True, "threads": []}

    monkeypatch.setattr(ku.lib, "request", flaky)
    monkeypatch.setattr(ku.time, "sleep", lambda s: None)
    assert ku.sweep() == []
    assert calls == [ku.LIST_TIMEOUT_S, ku.LIST_TIMEOUT_S]


# --- origin and pause, recorded by the runner (Orion, PR #4237 round 2) -----------------------------


def _keepup_lines():
    return (ku.STATE_DIR / "keepup.log").read_text().splitlines()


def test_run_ended_records_origin_fork_when_the_fork_answers(tmp_path, monkeypatch):
    _transcript(age_s=10)
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, "cat > /dev/null\necho 'KEEPUP_DONE pr=4200'\n"))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": OWNER, "pr": 4200, "thread": "abc", "attempt": 1}))
    ku.run_job(job)
    assert [ln for ln in _keepup_lines() if "run_ended" in ln][-1].endswith("origin=fork")


def test_run_ended_records_origin_fresh_after_a_failed_fork(tmp_path, monkeypatch):
    _transcript(age_s=10)
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(
        tmp_path, "cat > /dev/null\ncase \"$*\" in *--resume*) exit 1;; esac\necho 'KEEPUP_DONE pr=4200'\n"))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": OWNER, "pr": 4200, "thread": "abc", "attempt": 1}))
    ku.run_job(job)
    assert [ln for ln in _keepup_lines() if "run_ended" in ln][-1].endswith("origin=fresh")


def test_gave_up_comment_names_the_origin(tmp_path, monkeypatch):
    bodies = []
    monkeypatch.setattr(ku.subprocess, "run", lambda args, **kw: bodies.append(kw.get("input")) or
                        subprocess.CompletedProcess(args, 0, "", ""))
    ku.say_gave_up({"pr": 4200, "thread": "abc", "origin": "fork"}, code=1, tail="x")
    assert "forked from the author transcript" in bodies[0]


def test_a_run_that_ends_cleanly_during_the_pause_does_not_reopen_the_notices(tmp_path, monkeypatch):
    posted = _paused_hub(monkeypatch)
    ku.pause(ku._now() + timedelta(minutes=30))
    ku.sweep()
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, "cat > /dev/null\necho 'KEEPUP_DONE pr=4201'\n"))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": "", "pr": 4201, "thread": "th4201", "attempt": 1}))
    ku.run_job(job)                            # began before the limit, ends cleanly while paused
    ku.sweep()
    assert len(posted) == 2


def test_an_unreadable_pause_marker_is_logged(monkeypatch):
    real_stat = Path.stat
    monkeypatch.setattr(Path, "stat", lambda self, **k: (_ for _ in ()).throw(PermissionError("x"))
                        if self.name == "pr-4200" else real_stat(self, **k))
    assert ku._notice_due(4200, now=time.time()) is False
    assert any("paused_comment_failed pr=4200" in ln for ln in _keepup_lines())


def test_a_failed_pause_comment_is_logged_and_tried_again(monkeypatch):
    calls = []

    def gh(args, **kw):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1 if len(calls) == 1 else 0, "", "HTTP 401: Bad credentials")

    monkeypatch.setattr(ku.subprocess, "run", gh)
    until = datetime(2026, 12, 2, 15, 20, tzinfo=timezone.utc)
    assert ku.say_paused(thread(), until=until) is False
    assert any("paused_comment_failed" in ln and "Bad credentials" in ln for ln in _keepup_lines())
    assert ku.say_paused(thread(), until=until) is True
    assert ku.say_paused(thread(), until=until) is False
    assert len(calls) == 2


def test_a_pause_marker_that_cannot_be_written_is_logged(monkeypatch):
    monkeypatch.setattr(ku.os, "open", lambda *a, **k: (_ for _ in ()).throw(PermissionError("ro")))
    assert ku.say_paused(thread(), until=ku._now()) is False
    assert any("paused_comment_failed" in ln and "marker:PermissionError" in ln for ln in _keepup_lines())


def test_run_ended_records_fork_failed_when_the_fork_output_says_so(tmp_path, monkeypatch):
    """A resume failure that exits 0 (or outlives RESUME_FAIL_S) is still recorded as cold (Orion r1, q1)."""
    _transcript(age_s=10)
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(
        tmp_path, "cat > /dev/null\necho 'Failed to resume session: gone'\n"))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": OWNER, "pr": 4200, "thread": "abc", "attempt": 1}))
    ku.run_job(job)
    line = [ln for ln in _keepup_lines() if "run_ended" in ln][-1]
    assert "tried=fork " in line and line.endswith("origin=fork_failed")


def test_gave_up_comment_failure_is_logged(monkeypatch):
    monkeypatch.setattr(ku.subprocess, "run", lambda args, **kw: subprocess.CompletedProcess(args, 1, "", "boom"))
    ku.say_gave_up({"pr": 4200, "thread": "abc"}, code=1, tail="x")
    assert any("gave_up_comment_failed" in ln and "boom" in ln for ln in _keepup_lines())


def test_psql_is_denied_and_the_read_door_is_named():
    assert "Bash(psql:*)" in ku.DENIED_TOOLS and "Bash(rtk psql:*)" in ku.DENIED_TOOLS
    assert "scripts/orion_sql_read.py" in ku.build_prompt(thread(), turn(3, "orion"))


@pytest.mark.parametrize("reply", [
    "I fixed the case where claude prints Failed to resume session: and exits.",
    "Live evidence:\nFailed to resume session: This session was started in Code Mode\n",
])
def test_a_fork_whose_reply_quotes_the_resume_failure_is_still_a_fork(tmp_path, monkeypatch, reply):
    """Orion r2 on PR #4327, q2: the reply is part of the output; a fork that worked and answered about the
    resume failure must not be stamped fork_failed."""
    _transcript(age_s=10)
    (tmp_path / "reply.txt").write_text(reply + "\nKEEPUP_DONE pr=4200 replied=yes ready=no\n")
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, f"cat > /dev/null\ncat {tmp_path / 'reply.txt'}\n"))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": OWNER, "pr": 4200, "thread": "abc", "attempt": 1}))
    ku.run_job(job)
    line = [ln for ln in _keepup_lines() if "run_ended" in ln][-1]
    assert "tried=fork " in line and line.endswith("origin=fork")


def test_a_guessed_reset_is_said_as_a_guess_and_a_stated_one_as_stated(monkeypatch):
    """Orion r2 on PR #4327, q5: a weekly limit names no reset time; the note must not state the guess as fact."""
    bodies = []
    monkeypatch.setattr(ku.subprocess, "run", lambda args, **kw: bodies.append(kw.get("input")) or
                        subprocess.CompletedProcess(args, 0, "", ""))
    until = datetime(2026, 12, 2, 15, 20, tzinfo=timezone.utc)
    ku.pause(until, guessed=True)
    assert ku.paused_until(now=until - timedelta(minutes=1)) == until and ku.pause_guessed()
    assert ku.say_paused(thread(pr_number=4200), until=until, guessed=True)
    assert "did not say when the limit resets" in bodies[0] and "every hour" in bodies[0]
    assert "again every 24 h" in bodies[0]
    ku.pause(until)
    assert not ku.pause_guessed()
    assert ku.say_paused(thread(pr_number=4201), until=until)
    assert "Claude says the limit resets at 2026-12-02 15:20 UTC" in bodies[1]


def test_a_paused_sweep_skips_the_hub_read_for_prs_already_told(monkeypatch):
    posted = _paused_hub(monkeypatch)
    views = []
    real_view = ku.lib.thread_view
    monkeypatch.setattr(ku.lib, "thread_view", lambda tid: views.append(tid) or real_view(tid))
    ku.pause(ku._now() + timedelta(minutes=30))
    ku.sweep()
    ku.sweep()
    assert len(posted) == 2 and len(views) == 2


def test_a_bad_env_number_falls_back_and_is_recorded(monkeypatch):
    monkeypatch.setattr(ku, "_BAD_ENV", [])
    monkeypatch.setenv("ORION_REVIEW_KEEPUP_X", "ten")
    assert ku._env_num("ORION_REVIEW_KEEPUP_X", 30) == 30.0
    assert "ORION_REVIEW_KEEPUP_X" in ku._BAD_ENV
    monkeypatch.setenv("ORION_REVIEW_KEEPUP_X", "3")
    assert ku._env_num("ORION_REVIEW_KEEPUP_X", 30, int) == 3


@pytest.mark.parametrize("script", [
    "echo 'Failed to resume session: gone'\necho 'I looked at it; no marker'\n",                 # quote, no marker
    "echo 'Working...'\necho 'Failed to resume session: quoted' \nexit 1\n",                     # quote, then fails
])
def test_a_fork_that_ran_and_quoted_the_failure_without_the_marker_is_still_a_fork(tmp_path, monkeypatch, script):
    """Orion r3 on PR #4327, q1: the reply is on stdout; a resume failure leaves stdout with nothing else."""
    _transcript(age_s=10)
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(tmp_path, "cat > /dev/null\n" + script))
    monkeypatch.setattr(ku, "RESUME_FAIL_S", 0)   # no fresh rerun: the line below is the fork try's own
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": OWNER, "pr": 4200, "thread": "abc", "attempt": 1}))
    ku.run_job(job)
    line = [ln for ln in _keepup_lines() if "run_ended" in ln][-1]
    assert "tried=fork " in line and line.endswith("origin=fork")


def test_resume_failed_reads_the_cli_line_on_stderr_with_empty_stdout():
    assert ku.resume_failed("", "Warning: x\nFailed to resume session: Code Mode\n")
    assert ku.resume_failed("No conversation found with session ID abc\n", "")
    assert not ku.resume_failed("my reply\n", "Failed to resume session: x\n")
    assert not ku.resume_failed("", "Warning: x\n")


def test_a_new_stated_reset_time_is_said_again(monkeypatch):
    """Orion r3 on PR #4327, q3: a stated reset that passed and was hit again must not leave the old time."""
    bodies = []
    monkeypatch.setattr(ku.subprocess, "run", lambda args, **kw: bodies.append(kw.get("input")) or
                        subprocess.CompletedProcess(args, 0, "", ""))
    first = datetime(2026, 12, 2, 15, 20, tzinfo=timezone.utc)
    later = first + timedelta(hours=5)
    assert ku.say_paused(thread(pr_number=4200), until=first)
    assert not ku.say_paused(thread(pr_number=4200), until=first)
    assert ku.say_paused(thread(pr_number=4200), until=later)
    assert "20:20 UTC" in bodies[-1]
    assert ku.say_paused(thread(pr_number=4200), until=later, guessed=True)        # now a guess: said once
    assert not ku.say_paused(thread(pr_number=4200), until=later + timedelta(hours=1), guessed=True)
    assert len(bodies) == 3


def test_a_fork_cut_at_the_timeout_is_a_fork_and_its_output_is_text(tmp_path, monkeypatch, capsys):
    """Review of Orion r3 fixes: a try that ran to the timeout got past the resume; its partial output is text."""
    _transcript(age_s=10)
    monkeypatch.setattr(ku, "CLAUDE_BIN", _fake_claude(
        tmp_path, "cat > /dev/null\necho 'Failed to resume session: quoted'\nsleep 5\n"))
    monkeypatch.setattr(ku, "RUN_TIMEOUT_S", 1)
    monkeypatch.setattr(ku, "RESUME_FAIL_S", 0)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"prompt": "P", "owner": OWNER, "pr": 4200, "thread": "abc", "attempt": 1}))
    ku.run_job(job)
    line = [ln for ln in _keepup_lines() if "run_ended" in ln][-1]
    assert "exit=124" in line and line.endswith("origin=fork")
    assert "b'" not in capsys.readouterr().out


def test_orions_read_grant_on_the_switch_names_columns_the_migration_makes():
    grant = (ROOT / "scripts/sql/2026-12-26_grant_orion_readonly_review_keepup_switch.sql").read_text()
    table = (ROOT / "services/orion-sql-db/manual_migration_orion_review_keepup_switch_v1.sql").read_text()
    body = "\n".join(ln for ln in grant.splitlines() if not ln.lstrip().startswith("--"))
    grants = re.findall(r"GRANT SELECT \(([^)]*)\)\s+ON public\.(\w+) TO orion_readonly;", body)
    assert grants == [("enabled, updated_at", "orion_review_keepup_switch")]
    assert body.count("GRANT") == 1 and not re.search(r"\b(INSERT|UPDATE|DELETE|ALL)\b", body)
    for column in ("enabled", "updated_at"):
        assert re.search(rf"^\s+{column} ", table, re.MULTILINE)
