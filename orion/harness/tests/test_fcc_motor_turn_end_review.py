"""fcc_motor keeps Orion's answer when the turn-end review hook pushes back (issue #4769).

The CLI's result holds only the last assistant message (probed on Claude Code 2.1.340: after a Stop-hook
block the result is the post-block text alone). These streams mirror that probe.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from orion.fcc import interject, turn_end_review_hook as h
from orion.fcc.turn_end_review_hook import KEEP_ANSWER_TOKEN, agent_reason


@pytest.fixture(autouse=True)
def _state_in_tmp(tmp_path, monkeypatch):
    # The motor writes its answer line to the decisions file; never the host's /mnt/orion-fcc/state.
    monkeypatch.setattr(h, "DEFAULT_STATE_DIR", tmp_path)
    return tmp_path
from orion.harness import fcc_motor as motor
from orion.harness.tests.test_fcc_motor_mcp import _FakeProc, _fake_fcc_env


def _assistant(text, parent=None):
    model = {"model": "<synthetic>"} if text.startswith("API Error") else {}    # the CLI's own line
    return json.dumps({"type": "assistant", "parent_tool_use_id": parent,
                       "message": {"role": "assistant", **model, "content": [{"type": "text", "text": text}]}})


def _feedback(reason):
    return json.dumps({"type": "user", "isSynthetic": True, "message": {
        "role": "user", "content": [{"type": "text", "text": f"Stop hook feedback:\n{reason}"}]}})


def _result(text):
    return json.dumps({"type": "result", "subtype": "success", "result": text, "session_id": "s"})


async def _frames(monkeypatch, lines, returncode=0):
    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return _FakeProc(lines, returncode=returncode)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    out = []
    async for frame in motor.run_fcc_turn(
        prompt="hello", fcc_model_label="MODEL_HAIKU", correlation_id="corr-ter", workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082", auth_token="tok", claude_bin="claude", timeout_sec=30.0,
    ):
        out.append(frame)
    return out


def _final(frames):
    (final,) = [f for f in frames if f.get("type") in ("final", "error")]
    return final


ANSWER = "Here is the plan for the panel: three lines, warm colours, and it shows what waits on you."
PUSH = agent_reason(120.0)


def test_keep_answer_token_keeps_the_answer_juniper_was_given(monkeypatch):
    lines = [_assistant(ANSWER), _feedback(PUSH), _assistant(KEEP_ANSWER_TOKEN), _result(KEEP_ANSWER_TOKEN)]
    assert _final(asyncio.run(_frames(monkeypatch, lines)))["llm_response"] == ANSWER


def test_a_real_review_replaces_the_answer_with_the_full_new_one(monkeypatch):
    revised = ANSWER + " I also fixed the colour order the review found."
    lines = [_assistant(ANSWER), _feedback(PUSH), _assistant("Reviewing.", parent=None),
             _assistant("Review: item 2 missing.", parent="toolu_1"), _assistant(revised), _result(revised)]
    assert _final(asyncio.run(_frames(monkeypatch, lines)))["llm_response"] == revised


def test_the_review_agents_report_is_never_the_answer(monkeypatch):
    # The subagent speaks last and the CLI emits no final text of Orion's own after it.
    lines = [_assistant(ANSWER), _feedback(PUSH), _assistant("Subagent: all items done.", parent="toolu_1")]
    final = _final(asyncio.run(_frames(monkeypatch, lines, returncode=1)))
    assert final["llm_response"] == ANSWER


def test_another_hooks_feedback_does_not_arm_the_keeper(monkeypatch):
    lines = [_assistant(ANSWER), _feedback("Some other Stop hook said no."), _assistant("Done."), _result("Done.")]
    assert _final(asyncio.run(_frames(monkeypatch, lines)))["llm_response"] == "Done."


def test_no_push_no_change(monkeypatch):
    lines = [_assistant(ANSWER), _result(ANSWER)]
    assert _final(asyncio.run(_frames(monkeypatch, lines)))["llm_response"] == ANSWER


def test_without_a_push_subagent_text_keeps_todays_behaviour(monkeypatch):
    lines = [_assistant("Main says hi."), _assistant("Subagent text.", parent="toolu_9")]
    final = _final(asyncio.run(_frames(monkeypatch, lines, returncode=1)))
    assert final["llm_response"] == "Subagent text."


def test_a_short_correction_marked_replace_wins_over_the_floor(monkeypatch, tmp_path):
    long = ANSWER * 10
    fix = "REPLACE_ANSWER\nCorrection: the panel has two lines, not three."
    lines = [_assistant(long), _feedback(PUSH), _assistant(fix), _result(fix)]
    final = _final(asyncio.run(_frames(monkeypatch, lines)))
    assert final["llm_response"] == "Correction: the panel has two lines, not three."
    row = json.loads((tmp_path / h.DECISIONS_FILE).read_text().splitlines()[-1])
    assert row["line"] == "answer" and row["correlation_id"] == "corr-ter"
    assert row["answer_rule"] == "replace_token" and row["kept_earlier"] is False


def test_the_answer_line_reaches_the_turn_review(monkeypatch, tmp_path):
    lines = [_assistant(ANSWER), _feedback(PUSH), _assistant(KEEP_ANSWER_TOKEN), _result(KEEP_ANSWER_TOKEN)]
    asyncio.run(_frames(monkeypatch, lines))
    h._append_line({"correlation_id": "corr-ter", "ts": 1.0, "action": "block", "stop_index": 1, "arm": "B"}, tmp_path)
    review = h.collect_turn_review("corr-ter", root=tmp_path)
    assert review["stops"] == 1 and review["kept_earlier"] is True and review["answer_rule"] == "keep_token"
    assert review["earlier_chars"] == len(ANSWER)


def test_a_stall_after_the_push_keeps_the_earlier_answer_and_writes_a_cut_line(monkeypatch, tmp_path):
    lines = [_assistant(ANSWER), _feedback(PUSH), _assistant("Reviewing now, starting the agent")]

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return _FakeProc(lines, block_after_stdout=True)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)
    monkeypatch.setenv("HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC", "0.01")

    async def run():
        return [f async for f in motor.run_fcc_turn(
            prompt="hello", fcc_model_label="MODEL_HAIKU", correlation_id="corr-cut", workspace="/tmp",
            fcc_server_url="http://127.0.0.1:8082", auth_token="tok", claude_bin="claude", timeout_sec=30.0)]

    final = _final(asyncio.run(run()))
    assert final["type"] == "error" and final["llm_response"] == ANSWER
    row = json.loads((tmp_path / h.DECISIONS_FILE).read_text().splitlines()[-1])
    assert row["correlation_id"] == "corr-cut" and row["answer_rule"] == "cut" and row["kept_earlier"] is True


def test_a_review_still_writing_past_the_ceiling_keeps_the_earlier_answer(monkeypatch, tmp_path):
    # Lines keep arriving (the live failure). A zero ceiling cuts before the rewrite is read.
    monkeypatch.setattr(h, "REVIEW_CEILING_SEC", 0.0)
    monkeypatch.setattr(h, "REVIEW_CEILING_GRACE_SEC", 0.0)
    revised = "REPLACE_ANSWER\n" + ANSWER + " This rewrite must not land."
    lines = [_assistant(ANSWER), _feedback(PUSH), _assistant(revised), _result(revised)]
    final = _final(asyncio.run(_frames(monkeypatch, lines)))
    assert final["type"] == "error"
    assert final["error_code"] == h.REVIEW_CEILING_ERROR_CODE
    assert final["llm_response"] == ANSWER
    row = json.loads((tmp_path / h.DECISIONS_FILE).read_text().splitlines()[-1])
    assert row["answer_rule"] == "ceiling" and row["kept_earlier"] is True


def test_a_quiet_review_is_cut_at_the_ceiling_not_the_stall_timer(monkeypatch):
    # The stall timer is 420s. A quiet review must not wait for it.
    monkeypatch.setattr(h, "REVIEW_CEILING_SEC", 0.05)
    monkeypatch.setattr(h, "REVIEW_CEILING_GRACE_SEC", 0.0)
    lines = [_assistant(ANSWER), _feedback(PUSH)]

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        return _FakeProc(lines, block_after_stdout=True)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(motor, "_preflight_fcc_server", lambda *a, **k: None)
    monkeypatch.setattr(motor, "load_fcc_env", _fake_fcc_env)
    monkeypatch.setattr(motor, "_maybe_render_mcp_config", lambda **k: None)

    async def run():
        return [f async for f in motor.run_fcc_turn(
            prompt="hello", fcc_model_label="MODEL_HAIKU", correlation_id="corr-ceil", workspace="/tmp",
            fcc_server_url="http://127.0.0.1:8082", auth_token="tok", claude_bin="claude", timeout_sec=2.0)]

    final = _final(asyncio.run(run()))
    assert final["error_code"] == h.REVIEW_CEILING_ERROR_CODE
    assert final["llm_response"] == ANSWER


LATE = interject.late_words([{"id": "m2", "text": "invented late message"}])


def test_an_answer_and_one_to_a_late_message_are_both_said(monkeypatch):
    lines = [_assistant(ANSWER), _feedback(LATE), _assistant("And blue too."), _result("And blue too.")]
    final = _final(asyncio.run(_frames(monkeypatch, lines)))
    assert final["type"] == "final" and final["llm_response"] == ANSWER + "\n\nAnd blue too."


@pytest.mark.parametrize("tail, code", [
    (["API Error: 503 upstream unavailable"], 0), (["API Error: 503 upstream unavailable"], 1), (["Let me look at"], 1), ([], 0)])
def test_a_late_answer_that_failed_leaves_the_first_one_as_it_was(monkeypatch, tail, code):
    lines = [_assistant(ANSWER), _feedback(LATE), *[_assistant(t) for t in tail], *[_result(t) for t in tail if code == 0]]
    final = _final(asyncio.run(_frames(monkeypatch, lines, returncode=code)))
    assert (final["llm_response"], final["error_code"]) == (ANSWER, interject.LATE_CUT_ERROR_CODE)


def test_a_late_answer_cut_by_the_context_ceiling_leaves_the_first_one(monkeypatch):
    lines = [_assistant(ANSWER), _feedback(LATE), _assistant("z" * 3_000_000)]
    final = _final(asyncio.run(_frames(monkeypatch, lines)))
    assert (final["llm_response"], final["error_code"]) == (ANSWER, interject.LATE_CUT_ERROR_CODE)
    from orion.harness.cut_short import is_cut_short_code

    assert not is_cut_short_code(interject.LATE_CUT_ERROR_CODE), "a finished answer gets no cut-short mark"


@pytest.mark.parametrize("said, answered", [("API Error: 503 upstream unavailable", False), ("", False), ("And blue too.", True)])
def test_a_cli_that_hangs_after_its_result_does_not_make_an_error_line_an_answer(monkeypatch, said, answered):
    lines = [_assistant(ANSWER), _feedback(LATE), *([_assistant(said)] if said else []), _result(said)]
    monkeypatch.setenv("HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC", "0.05")
    real = _frames.__globals__["_FakeProc"]
    monkeypatch.setitem(_frames.__globals__, "_FakeProc", lambda out, returncode=0: real(out, block_after_stdout=True))
    final = _final(asyncio.run(_frames(monkeypatch, lines)))
    if answered:
        assert final["llm_response"] == ANSWER + "\n\n" + said and final["error_code"] == "fcc_stream_stalled"
    else:
        assert (final["llm_response"], final["error_code"]) == (ANSWER, interject.LATE_CUT_ERROR_CODE)


@pytest.mark.parametrize("tail", [[], ["<tool_call>\n<function=Bash>\n</function>\n</tool_call>"]])
def test_a_review_does_not_make_the_first_answer_cover_a_late_message(monkeypatch, tail):
    lines = [_assistant(ANSWER), _feedback(LATE), *[_assistant(t) for t in tail], _feedback(PUSH),
             _assistant(KEEP_ANSWER_TOKEN), _result(KEEP_ANSWER_TOKEN)]
    final = _final(asyncio.run(_frames(monkeypatch, lines)))
    assert (final["llm_response"], final["error_code"]) == (ANSWER, interject.LATE_CUT_ERROR_CODE)


def test_a_review_after_both_answers_keeps_both(monkeypatch):
    lines = [_assistant(ANSWER), _feedback(LATE), _assistant("And blue too."), _feedback(PUSH),
             _assistant(KEEP_ANSWER_TOKEN), _result(KEEP_ANSWER_TOKEN)]
    final = _final(asyncio.run(_frames(monkeypatch, lines)))
    assert (final["type"], final["llm_response"]) == ("final", ANSWER + "\n\nAnd blue too.")


@pytest.mark.parametrize("reason, code", [("user_stop", "fcc_nonzero_exit"), ("governor_restart", interject.LATE_CUT_ERROR_CODE)])
def test_her_stop_during_a_late_answer_ends_the_whole_turn(monkeypatch, reason, code):
    monkeypatch.setattr(motor, "_take_cancel_reason", lambda _corr: reason)
    lines = [_assistant(ANSWER), _feedback(LATE), _assistant("Let me look at")]
    final = _final(asyncio.run(_frames(monkeypatch, lines, returncode=-9)))
    assert (final["error_code"], final["metadata"]["cancel_reason"]) == (code, reason)
