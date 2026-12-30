"""orion/fcc/turn_end_review_hook.py: the spec's unit checks (2026-12-09 turn-end review design)."""
from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import pytest

from orion.fcc import turn_end_review_hook as h
from orion.fcc.turn_end_review_kev import KevVerdict

NOW = 1_800_000_000.0


def _transcript(tmp_path: Path, entries: list[dict], name="t.jsonl") -> str:
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    return str(p)


def _user(text):
    return {"type": "user", "message": {"role": "user", "content": text}}


def _tool_result():
    return {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}}


def _assistant(*blocks):
    return {"type": "assistant", "message": {"role": "assistant", "content": list(blocks)}}


def _text(t):
    return {"type": "text", "text": t}


def _tool(name, **inp):
    return {"type": "tool_use", "name": name, "input": inp}


def _record(tmp_path, corr="c-1", kind="chat", budget=600.0, written=NOW - 10, dirty=None, **kw):
    rec = h.TurnRecordV1(correlation_id=corr, turn_kind=kind, juniper_text="please fix the typo",
                         budget_sec=budget, deadline_epoch=written + budget if budget else None,
                         cwd=None, dirty_at_start=dirty, written_at=written, **kw)
    h.write_turn_record(rec, root=tmp_path)
    return rec


def _env(mode="agent", corr="c-1", **extra):
    return {h.MODE_ENV: mode, h.CORRELATION_ENV: corr, h.KEV_URL_ENV: "", **extra}


def _no_dirty(cwd):
    return None


def _decide(tmp_path, hook_input, *, env, ask=None, now=NOW, dirty=_no_dirty):
    return h.decide(hook_input, env=env, root=tmp_path, now=now, ask=ask, dirty=dirty)


def _input(tmp_path, entries, **kw):
    return {"session_id": "s-1", "transcript_path": _transcript(tmp_path, entries), **kw}


FINISHED = [_user("fix it"), _assistant(_tool("Edit", file_path="/r/README.md")), _tool_result(),
            _assistant(_text("Fixed the typo in README.md."))]
PROMISED = [_user("fix it"), _assistant(_text("All facts verified. Now I'll create the ticket."))]


def _kev(choice=None, error=None):
    return lambda review: KevVerdict(choice, 120.0, error, {"done": 0.5} if choice else {})


def test_arm_b_always_blocks_once_and_records_it(tmp_path):
    _record(tmp_path)
    out, line = _decide(tmp_path, _input(tmp_path, FINISHED), env=_env("agent"))
    assert out["decision"] == "block" and "review agent" in out["reason"]
    assert line["arm"] == "B" and line["action"] == "block" and line["reason_kind"] == "agent_review"
    assert line["files_changed_this_turn"] == 1
    stored = h.TurnRecordV1.model_validate_json((tmp_path / "turn_end_review" / "c-1.json").read_text())
    assert stored.block and stored.block["at_entries"] == 4


def test_second_stop_always_passes_with_measured_outcome(tmp_path):
    _record(tmp_path)
    entries = list(FINISHED)
    _decide(tmp_path, _input(tmp_path, entries), env=_env("agent"))
    after = entries + [_assistant(_tool("Task", prompt="review")), _tool_result(), _assistant(_text("Reviewed."))]
    out, line = _decide(tmp_path, _input(tmp_path, after, stop_hook_active=True), env=_env("agent"), now=NOW + 30)
    assert out is None and line["stop_index"] == 2 and line["reason_kind"] == "second_stop"
    assert line["tools_after_block"] == 1 and line["task_called"] is True and line["added_sec"] == 30.0
    # A resumed process starts with stop_hook_active false; the record still makes it the second stop.
    out2, line2 = _decide(tmp_path, _input(tmp_path, after), env=_env("agent"), now=NOW + 40)
    assert out2 is None and line2["stop_index"] == 2


@pytest.mark.parametrize("kind", ["session_roundup:x", "world_pulse_read", "curiosity_investigation",
                                  "orion_day_letter", "dream_day", "endogenous_outreach", None])
def test_other_kinds_pass(tmp_path, kind):
    _record(tmp_path, kind=kind)
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"))
    assert out is None and line["skipped"] == "kind"


@pytest.mark.parametrize("written", [None, NOW - 600 - h.STALE_GRACE_SEC - 1])
def test_missing_or_stale_record_is_never_reviewed(tmp_path, written):
    if written is not None:
        _record(tmp_path, written=written)
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"))
    assert out is None and line["skipped"] == "no_turn_record"


def test_another_turns_record_is_not_this_turns(tmp_path):
    _record(tmp_path, corr="c-other")
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent", corr="c-1"))
    assert out is None and line["skipped"] == "no_turn_record"


def test_warm_slot_finds_the_turn_in_its_env_file(tmp_path):
    from orion.harness.fcc_warm_pool import write_turn_env_file

    _record(tmp_path, corr="c-warm")
    env_file = tmp_path / "slot0.turn_env.sh"
    write_turn_env_file(env_file, {"ORION_TURN_BUDGET_SEC": "600", h.CORRELATION_ENV: "c-warm"})
    env = {h.MODE_ENV: "agent", "CLAUDE_ENV_FILE": str(env_file)}   # warm process env has no turn id
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=env)
    assert line["correlation_id"] == "c-warm" and out["decision"] == "block"
    write_turn_env_file(env_file, {h.CORRELATION_ENV: None})        # between turns: unset
    assert h.turn_correlation_id(env) is None


def test_budget_nearly_spent_skips(tmp_path):
    _record(tmp_path, budget=600.0, written=NOW - 500)               # 100 s of 600 left = 0.17
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"))
    assert out is None and line["skipped"] == "budget" and line["budget_left_frac"] == pytest.approx(0.167, abs=1e-3)


def test_arm_split_is_by_turn_not_session():
    def parity(c):
        return int(hashlib.sha256(c.encode()).hexdigest(), 16) % 2
    ids = [f"corr-{i}" for i in range(20)]
    even = next(c for c in ids if parity(c) == 0)
    odd = next(c for c in ids if parity(c) == 1)
    assert h.arm_for(even, "canary") == "A" and h.arm_for(odd, "canary") == "B"
    assert all(h.arm_for(c, "canary") == h.arm_for(c, "canary") for c in ids)   # stable
    assert h.arm_for(odd, "kev") == "A" and h.arm_for(even, "agent") == "B"


def test_two_turns_in_one_session_can_land_in_different_arms(tmp_path):
    ids = [f"corr-{i}" for i in range(20)]
    a = next(c for c in ids if h.arm_for(c, "canary") == "A")
    b = next(c for c in ids if h.arm_for(c, "canary") == "B")
    arms = []
    for corr in (a, b):
        _record(tmp_path, corr=corr)
        _, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("canary", corr=corr),
                          ask=_kev("done"))
        arms.append(line["arm"])
    assert arms == ["A", "B"]


@pytest.mark.parametrize("verdict", [_kev(None, "timeout"), _kev(None, "off_contract"), _kev(None, "transport")])
def test_kev_down_or_off_contract_lets_arm_a_through_unjudged(tmp_path, verdict):
    _record(tmp_path)
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("kev"), ask=verdict)
    assert out is None and line["judged"] is False and line["reason_kind"] == "kev_error"
    assert line["kev_error"] in {"timeout", "off_contract", "transport"}


def test_arm_a_acts_on_kev(tmp_path):
    _record(tmp_path)
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("kev"), ask=_kev("unfinished"))
    assert out["decision"] == "block" and "you wrote: 'Now I'll create the ticket.'" in out["reason"]
    assert line["judged"] is True and line["reason_kind"] == "kev_unfinished"
    _record(tmp_path, corr="c-2")
    out, line = _decide(tmp_path, _input(tmp_path, FINISHED), env=_env("kev", corr="c-2"), ask=_kev("done"))
    assert out is None and line["reason_kind"] == "kev_done"
    _record(tmp_path, corr="c-3")
    out, line = _decide(tmp_path, _input(tmp_path, FINISHED), env=_env("kev", corr="c-3"), ask=_kev("needs_review"))
    assert out["decision"] == "block" and "review agent" in out["reason"]


def test_kev_sees_juniper_record_text_and_orion_last_message(tmp_path):
    _record(tmp_path)
    seen = {}

    def ask(review):
        seen["r"] = review
        return KevVerdict("done", 1.0)
    _decide(tmp_path, _input(tmp_path, FINISHED), env=_env("kev"), ask=ask)
    assert seen["r"].juniper_message == "please fix the typo"        # from the record, never the transcript
    assert seen["r"].orion_last_message == "Fixed the typo in README.md."
    assert seen["r"].tool_call_after_juniper is True and seen["r"].files_changed_this_turn == 1


def test_dirty_delta_counts_only_new_paths(tmp_path):
    _record(tmp_path, dirty=["a.py", "b.py"])
    _, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"),
                      dirty=lambda cwd: ["a.py", "b.py", "c.py"])
    assert line["files_changed_this_turn"] == 1


def test_review_ceiling_is_the_smaller_of_120_s_and_half_the_budget_left(tmp_path):
    _record(tmp_path, budget=200.0, written=NOW - 40)                  # 160 s left -> 80 s
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"))
    assert line["review_ceiling_sec"] == 80.0 and "under 80 seconds" in out["reason"]


def test_mode_off_and_unknown_never_block(tmp_path):
    _record(tmp_path)
    for mode in ("off", "sideways"):
        out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env(mode))
        assert out is None and line["skipped"] == "mode_off"
    assert h.review_mode({}) == "agent"


def test_main_writes_one_decision_line_and_the_block_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(h, "DEFAULT_STATE_DIR", tmp_path)
    for k, v in _env("agent").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(h, "git_dirty_paths", _no_dirty)
    _record(tmp_path, written=time.time() - 5)
    rc = h.main(json.dumps(_input(tmp_path, PROMISED)))
    assert rc == 0 and json.loads(capsys.readouterr().out)["decision"] == "block"
    rows = [json.loads(x) for x in (tmp_path / h.DECISIONS_FILE).read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["correlation_id"] == "c-1" and rows[0]["action"] == "block"


def test_a_broken_hook_lets_the_stop_through(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(h, "DEFAULT_STATE_DIR", tmp_path)

    def boom(*a, **kw):
        raise RuntimeError("bug")
    monkeypatch.setattr(h, "decide", boom)
    assert h.main("{}") == 0 and capsys.readouterr().out == ""
    row = json.loads((tmp_path / h.DECISIONS_FILE).read_text())
    assert row["skipped"] == "hook_error" and row["action"] == "pass"


def test_collect_joins_lines_and_deletes_the_record(tmp_path):
    _record(tmp_path)
    entries = list(FINISHED)
    _, l1 = _decide(tmp_path, _input(tmp_path, entries), env=_env("agent"))
    h._append_line(l1, tmp_path)
    _, l2 = _decide(tmp_path, _input(tmp_path, entries + [_assistant(_tool("Task"))], stop_hook_active=True),
                    env=_env("agent"), now=NOW + 12)
    h._append_line(l2, tmp_path)
    h._append_line({"correlation_id": "someone-else", "action": "block"}, tmp_path)
    review = h.collect_turn_review("c-1", root=tmp_path)
    assert review["outcome"] == "continued_after_block" and review["stops"] == 2
    assert review["arm"] == "B" and review["task_called"] is True and review["added_sec"] == 12.0
    assert not (tmp_path / "turn_end_review" / "c-1.json").exists()


def test_a_block_cut_by_the_budget_is_a_cost(tmp_path):
    _record(tmp_path)
    _, l1 = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"))
    h._append_line(l1, tmp_path)
    assert h.collect_turn_review("c-1", stop_reason="fcc_timeout", root=tmp_path)["outcome"] == "cut_after_block"
    assert h.collect_turn_review("never-ran", root=tmp_path) is None


def test_a_block_cut_from_outside_is_not_the_arms_cost(tmp_path):
    # Review, PR #5364: a deploy that cuts a blocked turn must not count against the arm.
    _record(tmp_path)
    _, l1 = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"))
    h._append_line(l1, tmp_path)
    review = h.collect_turn_review("c-1", stop_reason="cancel:governor_restart", root=tmp_path)
    assert review["outcome"] == "cut_from_outside"


def test_last_assistant_text_is_the_final_message_only():
    entries = [_user("q"), _assistant(_text("Let me look.")), _assistant(_tool("Bash", command="ls")),
               _tool_result(), _assistant(_text("Found it.")), _assistant(_text("Now I'll fix it."))]
    assert h.last_assistant_text(entries) == "Found it.\nNow I'll fix it."
    assert h.last_assistant_text([_user("q")]) == ""


def test_the_hook_runs_by_file_path_in_its_own_process(tmp_path):
    import os
    import subprocess
    import sys

    _record(tmp_path, written=time.time() - 5)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update({h.MODE_ENV: "agent", h.CORRELATION_ENV: "c-1", h.KEV_URL_ENV: ""})
    payload = json.dumps(_input(tmp_path, PROMISED))
    out = subprocess.run([sys.executable, str(Path(h.__file__)), "--state-dir", str(tmp_path)],
                         input=payload, capture_output=True, text=True, env=env, cwd="/", timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["decision"] == "block"
    assert json.loads((tmp_path / h.DECISIONS_FILE).read_text())["action"] == "block"


def _settings(monkeypatch, mode):
    from orion.harness import fcc_motor as motor

    monkeypatch.setenv(h.MODE_ENV, mode)
    argv = motor.repeat_failure_breaker_argv(correlation_id="c-1")
    return json.loads(argv[argv.index("--settings") + 1])


def test_every_turns_settings_carry_the_stop_hook(monkeypatch):
    s = _settings(monkeypatch, "agent")
    (entry,) = s["hooks"]["Stop"]
    assert entry["hooks"][0]["command"].endswith("turn_end_review_hook.py")
    assert entry["hooks"][0]["timeout"] == h.HOOK_TIMEOUT_SEC
    assert s["hooks"]["PreToolUse"]                       # the existing hooks are still there


def test_mode_off_keeps_the_stop_hook_for_her_late_message(monkeypatch):
    # The hook also reads what Juniper said while the turn ran. With the mode off it reviews nothing (decide: mode_off).
    assert len(_settings(monkeypatch, "off")["hooks"]["Stop"]) == 1


def test_the_cli_final_message_wins_over_the_transcript_walk(tmp_path):
    _record(tmp_path)
    seen = {}

    def ask(review):
        seen["r"] = review
        return KevVerdict("done", 1.0)
    hook_input = _input(tmp_path, FINISHED, last_assistant_message="All done. Now I'll open the PR.")
    _decide(tmp_path, hook_input, env=_env("kev"), ask=ask)
    assert seen["r"].orion_last_message == "All done. Now I'll open the PR."


def test_keep_answer_rules():
    assert h.keep_answer("new", None, completed=True) == "new"
    assert h.keep_answer("KEEP_ANSWER", "old", completed=True) == "old"
    assert h.keep_answer(" `KEEP_ANSWER`. ", "old", completed=True) == "old"
    assert h.keep_answer("", "old", completed=True) == "old"
    assert h.keep_answer("full new answer", "old", completed=True) == "full new answer"
    assert h.keep_answer("half a review", "old", completed=False) == "old"   # cut during the review
    # A rewrite already in hand still loses on a cut. The result frame is what finishes the review.
    assert h.keep_answer("REPLACE_ANSWER\nnew full answer", "old", completed=False) == "old"
    # A blank earlier answer has nothing to keep, so the text after the push is the reply.
    assert h.keep_answer("review summary", "  ", completed=False) == "review summary"


def test_review_feedback_is_recognised_only_for_this_hook():
    ours = {"type": "user", "message": {"content": [{"type": "text", "text": "Stop hook feedback:\n" + h.agent_reason(60)}]}}
    other = {"type": "user", "message": {"content": "Stop hook feedback:\nanother hook"}}
    assert h.is_review_feedback(ours) and not h.is_review_feedback(other)
    assert not h.is_review_feedback({"type": "assistant", "message": {"content": h.agent_reason(60)}})


def test_turns_without_task_are_told_to_check_themselves(tmp_path):
    _record(tmp_path, agent_tool_available=False)
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"))
    assert "Task" not in out["reason"] and "yourself" in out["reason"] and line["agent_tool_available"] is False
    assert out["reason"].startswith(h.REVIEW_MARKER) and h.KEEP_ANSWER_TOKEN in out["reason"]


def test_a_retry_with_the_same_id_does_not_read_the_earlier_attempts_lines(tmp_path):
    h._append_line({"correlation_id": "c-1", "ts": NOW - 100, "action": "block", "stop_index": 1}, tmp_path)
    _record(tmp_path, written=NOW - 10)
    h._append_line({"correlation_id": "c-1", "ts": NOW - 5, "action": "pass", "stop_index": 1,
                    "skipped": "kind"}, tmp_path)
    review = h.collect_turn_review("c-1", root=tmp_path)
    assert review["stops"] == 1 and review["outcome"] == "passed"


def test_old_records_are_pruned_and_the_decision_file_rotates(tmp_path, monkeypatch):
    import os

    old = _record(tmp_path, corr="c-old")
    p = tmp_path / "turn_end_review" / "c-old.json"
    os.utime(p, (NOW - 2 * 86400, NOW - 2 * 86400))
    assert h.prune_old_records(tmp_path, now=NOW) == 1 and not p.exists() and old
    monkeypatch.setattr(h, "DECISIONS_ROTATE_BYTES", 10)
    h._append_line({"correlation_id": "a"}, tmp_path)
    h._append_line({"correlation_id": "b"}, tmp_path)
    assert (tmp_path / "turn_end_review.jsonl.1").exists()
    assert json.loads((tmp_path / h.DECISIONS_FILE).read_text())["correlation_id"] == "b"


def test_answer_floor_keeps_a_long_answer_over_a_short_status_line():
    long = "x" * 600
    assert h.keep_answer("Nothing to review.", long, completed=True) == long
    assert h.keep_answer("Review: 2 items done, 1 fixed.\nAll good.", long, completed=True) == long
    assert h.keep_answer("y" * 400, long, completed=True) == "y" * 400   # a real rewrite stands


def test_agent_mode_never_asks_kev(tmp_path):
    _record(tmp_path)
    called = []
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"),
                        ask=lambda r: called.append(r))
    assert out["decision"] == "block" and not called and line["kev_error"] == "not_asked"


def test_budget_comes_from_the_motor_turn_clock(tmp_path):
    _record(tmp_path)   # record budget is large
    env = {**_env("agent"), "ORION_TURN_BUDGET_SEC": "100", "ORION_TURN_DEADLINE_EPOCH": str(int(NOW + 10))}
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=env)
    assert out is None and line["skipped"] == "budget" and line["budget_source"] == "turn_clock"
    assert line["clock_budget_sec"] == 100.0


def test_a_crashed_hook_line_carries_the_correlation_id(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "c-crash")
    monkeypatch.setattr(h, "decide", lambda *a, **k: 1 / 0)
    h.main("{}", ["--state-dir", str(tmp_path)])
    row = json.loads((tmp_path / h.DECISIONS_FILE).read_text().splitlines()[-1])
    assert row["skipped"] == "hook_error" and row["correlation_id"] == "c-crash"


def test_agent_mode_never_imports_the_kev_module(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "orion.fcc.turn_end_review_kev", None)   # import would raise
    _record(tmp_path)
    out, line = _decide(tmp_path, _input(tmp_path, PROMISED), env=_env("agent"))
    assert out["decision"] == "block" and line["kev_error"] == "not_asked"


def test_replace_token_rules():
    long = "x" * 900
    assert h.keep_answer("REPLACE_ANSWER\nShort fix.", long, completed=True) == "Short fix."
    assert h.keep_answer("**REPLACE_ANSWER**\nShort fix.", long, completed=True) == "Short fix."
    assert h.keep_answer("REPLACE_ANSWER", long, completed=True) == long   # no text after the token
    assert h.REPLACE_ANSWER_TOKEN in h.agent_reason(60) and h.REPLACE_ANSWER_TOKEN in h.unfinished_reason("x.")


def test_a_rotation_between_block_and_collect_keeps_the_block(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "DECISIONS_ROTATE_BYTES", 10)
    h._append_line({"correlation_id": "c-r", "ts": 1.0, "action": "block", "stop_index": 1, "arm": "B"}, tmp_path)
    h._append_line({"correlation_id": "other", "ts": 2.0, "action": "pass"}, tmp_path)   # rotates
    review = h.collect_turn_review("c-r", root=tmp_path)
    assert review["outcome"] != "passed" and review["arm"] == "B"


def test_blocked_without_an_answer_line_reads_missing(tmp_path):
    h._append_line({"correlation_id": "c-m", "ts": 1.0, "action": "block", "stop_index": 1, "arm": "B"}, tmp_path)
    assert h.collect_turn_review("c-m", root=tmp_path)["answer_rule"] == "missing"
