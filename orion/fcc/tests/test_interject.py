"""A message Juniper sends during a turn is read once by that turn, or refused. Never both, never neither."""
from __future__ import annotations

import itertools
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


_stops = itertools.count(1)


def stop(root, capsys, **event):
    """``last_assistant_message=None``: the CLI leaves the field out, as it does when Orion wrote nothing."""
    event = {"last_assistant_message": f"An answer, number {next(_stops)}.", **event}
    stop_hook.main(json.dumps({k: v for k, v in event.items() if v is not None}), ["--state-dir", str(root)])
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


def ids(messages):
    return [m["id"] for m in messages]


def test_what_a_reply_answers_when_it_was_cut_after_a_late_message(root, capsys):
    mailbox.put(CHAT, message(1), root=root)
    step(root, capsys)
    mailbox.put(CHAT, message(2), root=root)
    stop(root, capsys)    # the answer so far is to m1; m2 holds the turn
    mailbox.put(CHAT, message(3), root=root)
    step(root, capsys)
    assert ids(mailbox.settle(TURN, CHAT, mailbox.BEFORE_THE_HOLD, root=root)) == ["m1"]
    assert not mailbox.put(CHAT, message(4), root=root), "nothing more is taken"


@pytest.mark.parametrize("answered, expected", [(mailbox.ALL, ["m1"]), (None, [])])
def test_only_a_finished_answer_answers_what_was_read(root, capsys, answered, expected):
    mailbox.put(CHAT, message(1), root=root)
    step(root, capsys)
    assert mailbox.answered_messages(TURN, CHAT, root=root) == []
    assert ids(mailbox.settle(TURN, CHAT, answered, root=root)) == expected


def test_an_attempt_that_was_overtaken_leaves_the_new_ones_mailbox_alone(root, capsys):
    mailbox.open_mailbox("attempt-2", CHAT, root=root)
    mailbox.put(CHAT, message(1), root=root)
    assert step(root, capsys) == "", "the old motor reads nothing any more"
    assert mailbox.settle(TURN, CHAT, mailbox.ALL, root=root) == []
    mailbox.forget(TURN, CHAT, root=root)
    assert ids(mailbox.take(CHAT, root=root)) == ["m1"]
    assert ids(mailbox.settle("attempt-2", CHAT, mailbox.ALL, root=root)) == ["m1"]


def test_a_message_too_long_is_refused_and_a_long_one_is_read_whole(root, capsys):
    with pytest.raises(ValueError):
        mailbox.put(CHAT, message(1, text="x" * (mailbox.TEXT_MAX_CHARS + 1)), root=root)
    mailbox.put(CHAT, message(2, text="y" * (mailbox.TEXT_MAX_CHARS - 4) + " end"), root=root)
    assert " end" in step(root, capsys)


def test_the_check_on_posts_hears_what_she_said_mid_turn(root, capsys):
    stop_hook.write_turn_record(stop_hook.build_turn_record(
        correlation_id=TURN, turn_kind="chat", juniper_text="the first message", budget_sec=60.0, cwd=None,
        shared_checkout=False), root=root)
    assert stop_hook.heard_this_turn(root=root) == "the first message"
    mailbox.put(CHAT, message(1), root=root)
    step(root, capsys)
    assert stop_hook.heard_this_turn(root=root) == "the first message\n\ninvented message 1"
    mailbox.open_mailbox("attempt-2", CHAT, root=root)
    assert "invented message 1" in stop_hook.heard_this_turn(root=root), "it has read it, also when overtaken"
    (root / "interjections/chats" / CHAT / "taken/broken.json").write_text("{")
    assert stop_hook.heard_this_turn(root=root) is None, "a gap is not silence"
    mailbox.forget("attempt-2", CHAT, root=root)
    assert stop_hook.heard_this_turn(root=root) is None


@pytest.mark.parametrize("reminder", ["true", "false"])
def test_every_turn_hears_her_beside_the_map_reminder(monkeypatch, reminder):
    from orion.harness import fcc_motor as motor

    monkeypatch.setenv("ORION_WAYS_ENABLED", "true")
    monkeypatch.setenv("ORION_MAP_REMINDER_ENABLED", reminder)
    argv = motor.repeat_failure_breaker_argv(correlation_id="c-1")
    hooks = json.loads(argv[argv.index("--settings") + 1])["hooks"]
    names = {event: [entry["hooks"][0]["command"].rsplit("/", 1)[-1] for entry in hooks[event]]
             for event in ("PostToolUse", "PostToolUseFailure")}
    assert names == {"PostToolUse": ["interject.py", "feeling_hook.py"] + (["map_reminder_hook.py"] if reminder == "true" else []),
                     "PostToolUseFailure": ["interject.py", "feeling_hook.py"]}


@pytest.mark.parametrize("last", [None, "", "Let me check.\n<tool_call>\n<function=Bash>\n</function>\n</tool_call>"])
def test_a_late_message_does_not_hide_that_her_first_one_has_no_answer(root, capsys, last):
    """Orion would answer the late one, and the turn would count as finished."""
    mailbox.put(CHAT, message(1), root=root)
    assert stop(root, capsys, last_assistant_message=last) is None
    assert mailbox.status(CHAT, "m1", root=root) == "closed", "unread: it gets its own turn"


@pytest.mark.parametrize("last", [None, "First answer.", "<tool_call>\n<function=Bash>\n</function>\n</tool_call>"])
def test_a_late_message_that_got_no_answer_is_not_covered_by_the_review(root, capsys, last):
    """Without an answer the CLI leaves the field out, or hands over the text from before the hold (probed on 2.1.358)."""
    stop_hook.write_turn_record(stop_hook.build_turn_record(
        correlation_id=TURN, turn_kind="chat", juniper_text="invented", budget_sec=600, cwd=None, shared_checkout=False), root=root)
    mailbox.put(CHAT, message(1), root=root)
    assert stop(root, capsys, last_assistant_message="First answer.")["reason"].startswith(mailbox.LATE_MARKER)
    mailbox.put(CHAT, message(2), root=root)
    assert stop(root, capsys, stop_hook_active=True, last_assistant_message=last) is None
    assert mailbox.status(CHAT, "m2", root=root) == "closed"
    assert json.loads((root / stop_hook.DECISIONS_FILE).read_text().splitlines()[-1])["skipped"] == "late_message_unanswered"
    assert mailbox.settle(TURN, CHAT, mailbox.BEFORE_THE_HOLD, root=root) == [], "both get a turn of their own"


def test_what_is_taken_back_from_a_closed_mailbox_is_not_read_by_a_later_attempt(root):
    mailbox.put(CHAT, message(1), root=root), mailbox.put(CHAT, message(2), root=root)
    mailbox.close(CHAT, root=root)
    assert mailbox.withdraw(CHAT, "m1", root=root)
    assert mailbox.put(CHAT, message(2), root=root) is False    # offered again, and told that it runs as its own turn
    mailbox.open_mailbox("attempt-2", CHAT, root=root)
    assert mailbox.take(CHAT, root=root) == []
