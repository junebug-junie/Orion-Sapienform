"""scripts/orion_review_keepup.py: which Orion turns get a keep-up run, and what the run is told.

Unit level: the Hub calls, gh and claude are never reached. Lock files, the sessions dir and the
transcripts dir are real files under tmp_path.
"""
from __future__ import annotations

import fcntl
import json
import os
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
    lock = ku.STATE_DIR / "abc123def456.lock"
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
    cmd = ku.command(thread(), "PROMPT")
    assert cmd[:2] == [ku.CLAUDE_BIN, "-p"]
    assert cmd[cmd.index("--resume") + 1] == OWNER and "--fork-session" in cmd
    assert cmd[cmd.index("--permission-mode") + 1] == "auto"
    assert cmd[-1] == "PROMPT"


def test_command_starts_fresh_without_a_transcript():
    cmd = ku.command(thread(), "PROMPT")
    assert "--resume" not in cmd and "--fork-session" not in cmd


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


def test_closed_pr_is_remembered(monkeypatch):
    calls = []

    def fake_run(args, **kw):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="MERGED\n", stderr="")

    monkeypatch.setattr(ku.subprocess, "run", fake_run)
    assert ku.pr_is_open(4200) is False
    assert ku.pr_is_open(4200) is False
    assert len(calls) == 1


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("ORION_REVIEW_KEEPUP", "0")
    assert ku.main([]) == 0
    assert not (ku.STATE_DIR / "keepup.log").exists()


def test_sweep_starts_one_run_per_waiting_thread_and_respects_slots(monkeypatch):
    threads = {f"th{i}": thread(thread_id=f"th{i}abcdef", pr_number=4200 + i) for i in range(5)}
    monkeypatch.setattr(ku.lib, "request", lambda *a, **k: {"threads": list(threads.values())})
    monkeypatch.setattr(ku.lib, "thread_view",
                        lambda tid: (threads[tid[:3]], [turn(1, "session"), turn(2, "orion")]))
    monkeypatch.setattr(ku, "_now", lambda: NOW)
    monkeypatch.setattr(ku, "pr_is_open", lambda n: True)
    monkeypatch.setattr(ku, "ensure_worktree", lambda th, create=True: "/tmp/wt")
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


# --- "NO QUESTIONS" with a note after it (PR #4108, 2026-12-02) ------------------------------------

NOTE_BODY = "NO QUESTIONS\nYour round-2 answers all check out at branch head 4d0fdaf51; the grant covers the four tables."


def test_core_reads_no_questions_with_a_note_as_no_questions():
    from orion.session_threads import core

    assert core.is_no_questions("NO QUESTIONS")
    assert core.is_no_questions(NOTE_BODY)
    assert not core.is_no_questions("NO QUESTIONS\n1. But why does the guard skip v1?")
    assert not core.is_no_questions("1. Why?\nNO QUESTIONS")
    assert not core.is_no_questions("")


def test_session_side_skips_a_stored_no_questions_turn_hub_did_not_flag():
    row = {"turn_id": "t1", "body": NOTE_BODY, "meta": {"model": "x"}}
    assert ku.lib.has_questions(row) is False
    assert ku.waiting_turn(thread(), [turn(1, "session"), {**turn(2, "orion"), "body": NOTE_BODY}]) is None
    assert ku.lib.has_questions({"turn_id": "t2", "body": "1. Why?", "meta": {}}) is True


def test_the_sweeps_own_lock_is_not_a_run():
    guard = _hold(ku.STATE_DIR / "sweep.lock")
    run = _hold(ku.STATE_DIR / "th1abcdef.lock")
    try:
        assert ku.running_runs() == 1
    finally:
        guard.close()
        run.close()
    assert ku.running_runs() == 0
