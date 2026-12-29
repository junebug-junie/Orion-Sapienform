"""A message Juniper sends during a turn is read once by that turn, or refused. Never both, never neither."""
from __future__ import annotations

import json

import pytest

from orion.fcc import interject as mailbox, turn_end_review_hook as stop_hook

CHAT, TURN = "chat-1", "attempt-1"


def message(n: int, **more):
    return {"id": f"m{n}", "text": f"invented message {n}", "said_at": f"2026-01-01T10:00:0{n}Z", **more}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv(mailbox.CORRELATION_ENV, TURN)
    monkeypatch.delenv("CLAUDE_ENV_FILE", raising=False)
    mailbox.open_mailbox(TURN, CHAT, root=tmp_path)
    return tmp_path


def step(root, capsys, **event):
    mailbox.main(json.dumps({"hook_event_name": "PostToolUse", **event}), ["--state-dir", str(root)])
    out = capsys.readouterr().out
    return json.loads(out)["hookSpecificOutput"]["additionalContext"] if out else ""


def stop(root, capsys, **event):
    stop_hook.main(json.dumps(event), ["--state-dir", str(root)])
    out = capsys.readouterr().out
    return json.loads(out) if out else None


def test_the_next_step_reads_it_once_in_the_order_she_said_it(root, capsys):
    assert mailbox.put(CHAT, message(2), root=root) and mailbox.put(CHAT, message(1, ack="one sec"), root=root)
    words = step(root, capsys)
    assert words.index("invented message 1") < words.index("invented message 2") and "one sec" in words
    assert step(root, capsys) == ""
    assert [m["id"] for m in mailbox.taken_messages(CHAT, root=root)] == ["m1", "m2"]


def test_a_helper_does_not_read_it(root, capsys):
    mailbox.put(CHAT, message(1), root=root)
    assert step(root, capsys, agent_id="helper") == ""
    assert "invented message 1" in step(root, capsys)


def test_the_stop_reads_a_late_one_and_then_closes(root, capsys):
    mailbox.put(CHAT, message(1), root=root)
    held = stop(root, capsys)
    assert held["decision"] == "block" and held["reason"].startswith(mailbox.LATE_MARKER)
    assert mailbox.put(CHAT, message(2), root=root)
    assert "invented message 2" in stop(root, capsys, stop_hook_active=True)["reason"]
    assert stop(root, capsys, stop_hook_active=True) is None
    assert not mailbox.put(CHAT, message(3), root=root)
    assert [m["id"] for m in mailbox.taken_messages(CHAT, root=root)] == ["m1", "m2"]


def test_a_turn_with_no_time_left_does_not_take_a_late_one(root, capsys, monkeypatch):
    monkeypatch.setenv("ORION_TURN_BUDGET_SEC", "600")
    monkeypatch.setenv("ORION_TURN_DEADLINE_EPOCH", "1")
    mailbox.put(CHAT, message(1), root=root)
    assert stop(root, capsys) is None
    assert mailbox.taken_messages(CHAT, root=root) == []


def test_the_review_still_runs_after_a_late_message(root, capsys):
    stop_hook.write_turn_record(stop_hook.build_turn_record(
        correlation_id=TURN, turn_kind="chat", juniper_text="invented", budget_sec=600, cwd=None, shared_checkout=False), root=root)
    mailbox.put(CHAT, message(1), root=root)
    assert stop(root, capsys)["reason"].startswith(mailbox.LATE_MARKER)
    assert stop(root, capsys, stop_hook_active=True)["reason"].startswith(stop_hook.REVIEW_MARKER)
    assert stop(root, capsys, stop_hook_active=True) is None


def test_taken_back_before_it_was_read(root, capsys):
    mailbox.put(CHAT, message(1), root=root)
    assert mailbox.withdraw(CHAT, "m1", root=root) and step(root, capsys) == ""
    mailbox.put(CHAT, message(2), root=root)
    step(root, capsys)
    assert not mailbox.withdraw(CHAT, "m2", root=root)


def test_a_second_attempt_reads_again_what_the_killed_one_read(root, capsys, monkeypatch):
    mailbox.put(CHAT, message(1), root=root)
    step(root, capsys)
    mailbox.close(CHAT, root=root)
    mailbox.open_mailbox("attempt-2", CHAT, root=root)
    monkeypatch.setenv(mailbox.CORRELATION_ENV, "attempt-2")
    assert "invented message 1" in step(root, capsys)


def test_a_warm_slot_finds_its_turn_in_its_env_file(root, capsys, monkeypatch, tmp_path):
    monkeypatch.delenv(mailbox.CORRELATION_ENV)
    env = tmp_path / "slot.env"
    env.write_text(f"export {mailbox.CORRELATION_ENV}='{TURN}'\n")
    monkeypatch.setenv("CLAUDE_ENV_FILE", str(env))
    mailbox.put(CHAT, message(1), root=root)
    assert "invented message 1" in step(root, capsys)


def test_a_turn_without_a_mailbox_and_one_that_is_over(root, capsys, monkeypatch):
    mailbox.forget(TURN, CHAT, root=root)
    assert step(root, capsys) == "" and stop(root, capsys) is None
    assert not mailbox.put(CHAT, message(1), root=root)


def test_her_late_message_keeps_the_answer_that_was_there():
    event = {"type": "user", "message": {"content": f"Stop hook feedback:\n{mailbox.late_words([message(1)])}"}}
    assert mailbox.is_late_feedback(event) and not stop_hook.is_review_feedback(event)
    assert mailbox.join_answers("First answer. ", "And to that: yes.") == "First answer.\n\nAnd to that: yes."
    assert mailbox.join_answers("First answer.", "") == "First answer."
