"""The runner's turn end closes the ways it offered. Run through HarnessRunner, because the
failure was in the runner's own lines: a missing import, swallowed by its fail-open except."""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from orion.harness.runner import HarnessRunner
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.ways.record import append_way_event, set_map_quiet, way_events, way_stats
from orion.ways.spot import _in_cooldown


async def _no_model(*_args, **_kwargs):
    return None


@pytest.fixture
def wiki(tmp_path, monkeypatch):
    root = tmp_path / "wiki"
    root.mkdir()
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    # Its default is the live notes folder, not one under ORION_DIG_HOME.
    monkeypatch.setenv("HARNESS_FCC_WORKING_NOTES_DIR", str(tmp_path / "notes"))
    monkeypatch.setenv("ORION_WAYS_ENABLED", "true")
    monkeypatch.setenv("ORION_MAP_REMINDER_ENABLED", "true")
    # The real default is one folder in /tmp that every turn on the machine shares.
    monkeypatch.setattr("orion.fcc.map_reminder_hook.DEFAULT_STATE_DIR", tmp_path / "shown")
    append_way_event(root, "offered", "a-way", turn_id="turn-1", spot="s")
    return root


async def _run(motor, turn_id: str = "turn-1", **request_fields) -> None:
    request_fields.setdefault("thought_event", make_thought())
    request_fields.setdefault("utterance_origin", "juniper")
    request = HarnessRunRequestV1(
        correlation_id=turn_id, user_message="hello",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
        **request_fields,
    )
    await HarnessRunner(
        AsyncMock(), fcc_runner=motor, fcc_timeout_sec=999, served_model_probe=_no_model
    ).run(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ({"type": "error", "error": "synthetic stop", "error_code": "test"}, ["offered", "could_not_answer"]),
        ({"type": "final", "llm_response": "Prompt is too long"}, ["offered", "could_not_answer"]),
        ({"type": "final", "llm_response": "A finished answer."}, ["offered", "unanswered"]),
    ],
    ids=["cut-off", "context-overflow", "finished"],
)
async def test_turn_end_closes_each_offer_and_says_if_the_turn_could_answer(wiki, caplog, event, expected):
    async def motor(**_kwargs):
        yield event

    with caplog.at_level(logging.INFO):
        await _run(motor)

    assert "ways_finalize_turn_offers_failed" not in caplog.text
    closed = 1
    could_answer = "true" if expected[-1] == "unanswered" else "false"
    assert f"ways_turn_end corr=turn-1 lane=read reminder=on could_answer={could_answer} closed={closed}" in caplog.text
    assert [r["event"] for r in way_events(wiki)] == expected


@pytest.mark.asyncio
async def test_a_crashed_turn_closes_its_offers_and_still_raises(wiki):
    async def motor(**_kwargs):
        raise RuntimeError("synthetic crash")
        yield  # pragma: no cover -- makes this an async generator

    with pytest.raises(RuntimeError, match="synthetic crash"):
        await _run(motor)

    assert [r["event"] for r in way_events(wiki)] == ["offered", "could_not_answer"]


@pytest.mark.asyncio
async def test_a_turn_cut_by_a_governor_restart_closes_its_offers(wiki):
    """A deploy stops the governor with a signal, and its lanes then cancel each running turn."""
    started = asyncio.Event()

    async def motor(**_kwargs):
        started.set()
        await asyncio.sleep(60)
        yield  # pragma: no cover -- makes this an async generator

    turn = asyncio.create_task(_run(motor))
    await asyncio.wait_for(started.wait(), 10)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert [r["event"] for r in way_events(wiki)] == ["offered", "could_not_answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "rested"),
    [("Prompt is too long", False), ("A finished answer.", True)],
    ids=["context-overflow", "finished-in-silence"],
)
async def test_two_overflowed_turns_never_rest_a_way_and_two_silent_ones_do(wiki, reply, rested):
    append_way_event(wiki, "offered", "a-way", turn_id="turn-2", spot="s")

    async def motor(**_kwargs):
        yield {"type": "final", "llm_response": reply}

    await _run(motor, "turn-1")
    await _run(motor, "turn-2")

    assert _in_cooldown(way_events(wiki), "s", datetime.now(timezone.utc)) is rested


async def _cut_off(**_kwargs):
    yield {"type": "error", "error": "synthetic stop", "error_code": "test"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ways", "reminder", "wiki_there", "expected"),
    [
        ("false", "true", True, "lane=off reminder=off"),
        ("true", "true", False, "lane=no_wiki reminder=on"),
        ("true", "false", True, "lane=read reminder=off"),
    ],
    ids=["ways-off", "no-wiki", "reminder-off"],
)
async def test_the_turn_end_line_names_the_lane(wiki, monkeypatch, caplog, ways, reminder, wiki_there, expected):
    monkeypatch.setenv("ORION_WAYS_ENABLED", ways)
    monkeypatch.setenv("ORION_MAP_REMINDER_ENABLED", reminder)
    if not wiki_there:
        monkeypatch.setenv("ORION_DIG_HOME", str(wiki / "nowhere"))

    with caplog.at_level(logging.INFO):
        await _run(_cut_off)

    # The offer is closed only where the lane was read, so `closed` is a count and not a constant.
    closed = 1 if "lane=read" in expected else 0
    assert f"ways_turn_end corr=turn-1 {expected} could_answer=false closed={closed}" in caplog.text
    assert "ways_finalize_turn_offers_failed" not in caplog.text
    assert len(way_events(wiki)) == 1 + closed


@pytest.mark.asyncio
async def test_the_turn_end_line_says_when_orion_quieted_the_map(wiki, caplog):
    set_map_quiet(wiki, True)

    with caplog.at_level(logging.INFO):
        await _run(_cut_off)

    assert "lane=read reminder=quiet could_answer=false closed=1" in caplog.text


@pytest.mark.asyncio
async def test_closed_counts_each_open_offer_of_this_turn_only(wiki, caplog):
    append_way_event(wiki, "offered", "b-way", turn_id="turn-1", spot="s")
    append_way_event(wiki, "offered", "c-way", turn_id="turn-1", spot="s")
    append_way_event(wiki, "skipped", "c-way", turn_id="turn-1", spot="s")
    append_way_event(wiki, "offered", "a-way", turn_id="other", spot="s")

    with caplog.at_level(logging.INFO):
        await _run(_cut_off)

    assert "could_answer=false closed=2" in caplog.text


@pytest.fixture
def chat_start_way(wiki, tmp_path, monkeypatch):
    """A way tied to PR 6014, for a chat whose last turn looked at that pull request."""
    from orion.harness import runner as runner_module

    page = {"slug": "pr-way", "kind": "way", "title": "A way", "links": [], "at": ["pr:6014"], "shapes": [],
            "topic": "thing"}
    monkeypatch.setattr("orion.dig.wiki.load_map_index", lambda *_a, **_k: ({"pr-way": page}, {"pr-way"}))
    monkeypatch.setattr(runner_module, "is_chat_reply_request", lambda _request: True)

    async def last_turn_refs(_bus, *, session_id):
        assert session_id
        return ["pr:6014"]

    monkeypatch.setattr(runner_module, "read_last_turn_refs", last_turn_refs)
    thought = make_thought()
    return {"thought_event": thought.model_copy(update={"session_id": thought.session_id or "sess-1"})}


def _pr_way_events(wiki) -> list[str]:
    return [r["event"] for r in way_events(wiki, "pr-way")]


@pytest.mark.asyncio
async def test_a_chat_start_offer_is_recorded_when_the_motor_starts(wiki, chat_start_way):
    seen: list[list[str]] = []

    async def motor(**_kwargs):
        seen.append(_pr_way_events(wiki))
        yield {"type": "error", "error": "synthetic stop", "error_code": "test"}

    await _run(motor, **chat_start_way)

    assert seen == [["offered"]]
    assert _pr_way_events(wiki) == ["offered", "could_not_answer"]


@pytest.mark.asyncio
async def test_a_chat_start_reminder_does_not_hold_every_other_turn(wiki, chat_start_way, monkeypatch):
    """It reads the marks from the database, which can take up to 15 seconds."""
    from orion.dig.wiki import load_map_index

    threads: list[threading.Thread] = []

    def load(*args, **kwargs):
        threads.append(threading.current_thread())
        return load_map_index(*args, **kwargs)

    monkeypatch.setattr("orion.dig.wiki.load_map_index", load)

    async def motor(**_kwargs):
        yield {"type": "final", "llm_response": "Hello."}

    await _run(motor, **chat_start_way)

    assert _pr_way_events(wiki) == ["offered", "unanswered"]  # the offer came back from the thread
    assert threads and threads[0] is not threading.main_thread()


@pytest.mark.asyncio
async def test_a_turn_that_dies_before_the_motor_offered_nothing(wiki, chat_start_way, monkeypatch):
    def broken_prompt(**_kwargs):
        raise RuntimeError("synthetic prompt fault")

    monkeypatch.setattr("orion.harness.runner.build_harness_prompt", broken_prompt)

    with pytest.raises(RuntimeError, match="synthetic prompt fault"):
        await _run(_cut_off, **chat_start_way)

    assert _pr_way_events(wiki) == []


@pytest.mark.asyncio
async def test_silence_in_a_finished_review_turn_is_no_answer(wiki):
    """Juniper's yes of 2026-12-30, issue #6048: silence while Orion reviews never rests a way."""
    for tid in ("rev-1", "rev-2"):
        append_way_event(wiki, "offered", "r-way", turn_id=tid, spot="pr:1", review=True)

        async def motor(**_kwargs):
            yield {"type": "final", "llm_response": "NO QUESTIONS"}

        await _run(motor, tid)

    assert [r["event"] for r in way_events(wiki, "r-way")] == ["offered", "silent_in_review", "offered", "silent_in_review"]
    stats = way_stats(wiki, "r-way")
    assert (stats["offered"], stats["silent_in_review"], stats["unanswered"]) == (2, 2, 0)
    assert _in_cooldown(way_events(wiki, "r-way"), "pr:1", datetime.now(timezone.utc)) is False


@pytest.mark.parametrize(
    ("workflow", "origin", "label", "reminded"),
    [
        (None, "juniper", "chat", True),
        ("session_roundup:r1", None, "session_roundup", True),
        ("pursuit:pursuit_aaaaaaaaaaaa", "orion", "pursuit", True),
        ("pursuit-marked:pursuit_aaaaaaaaaaaa", "orion", "pursuit-marked", True),
        ("intention_carry:c1", None, "intention_carry", True),
        ("endogenous_outreach", None, "endogenous_outreach", True),
        ("consult_orion_turn:t1", None, "consult_orion_turn", True),
        ("orion_pr_fix:orion-pr-fix-pr1-r1", None, "orion_pr_fix", True),
        ("world_pulse_read", None, "world_pulse_read", False),
        ("curiosity_investigation", "orion", "curiosity_investigation", False),
        (None, None, None, False),
    ],
)
def test_each_kind_of_turn_carries_its_own_label_into_the_shell(monkeypatch, workflow, origin, label, reminded):
    from types import SimpleNamespace

    from orion.harness.fcc_motor import _build_subprocess_env
    from orion.harness.runner import is_chat_reply_request, is_gh_read_only_request, turn_workflow_label
    from orion.ways.spot import is_hook_turn_allowed, is_review_turn

    monkeypatch.setenv("ORION_TURN_WORKFLOW", "left-over")
    request = SimpleNamespace(workflow=workflow, utterance_origin=origin)
    env = _build_subprocess_env(
        fcc_server_url="http://x", auth_token="t", chat_reply=is_chat_reply_request(request),
        turn_workflow=turn_workflow_label(request), gh_read_only=is_gh_read_only_request(request),
    )
    assert env.get("ORION_TURN_WORKFLOW") == label
    assert is_hook_turn_allowed(label) is reminded
    assert is_review_turn(label) is (label == "session_roundup")


@pytest.mark.asyncio
async def test_the_turn_end_line_counts_what_the_hook_looked_at_and_clears_its_files(wiki, tmp_path, monkeypatch, caplog):
    """"Nothing to show" and "never ran" must not look the same (Risk 5 of PR #6040)."""
    from orion.fcc.map_reminder_hook import handle_post_tool_use

    monkeypatch.setattr("orion.dig.wiki.load_map_index", lambda *_a, **_k: ({}, set()))
    env = {"ORION_DIG_HOME": str(tmp_path), "ORION_WAYS_ENABLED": "true", "ORION_MAP_REMINDER_ENABLED": "true",
           "ORION_TURN_CORRELATION_ID": "turn-1", "ORION_TURN_WORKFLOW": "chat"}

    async def motor(**_kwargs):
        look = {"tool_name": "Bash", "tool_input": {"command": "gh pr view 1"}}
        for _ in range(3):
            assert handle_post_tool_use(look, environ=env) is None
        handle_post_tool_use({**look, "parent_tool_use_id": "helper"}, environ=env)
        yield {"type": "final", "llm_response": "A finished answer."}

    with caplog.at_level(logging.INFO):
        await _run(motor)

    assert "closed=1 kind=chat checked=3" in caplog.text
    assert list((tmp_path / "shown").iterdir()) == []


def _call(name: str, tool_input: dict, parent: str | None = None) -> dict:
    return {"type": "step", "step": {"raw": {"type": "assistant", "parent_tool_use_id": parent, "message": {
        "role": "assistant", "content": [{"type": "tool_use", "id": "u", "name": name, "input": tool_input}]}}}}


class _Redis:
    def __init__(self) -> None:
        self.rows: dict[str, str] = {}

    async def get(self, key):
        return self.rows.get(key)

    async def setex(self, key, _ttl, value):
        self.rows[key] = value

    async def delete(self, key):
        self.rows.pop(key, None)


@pytest.mark.asyncio
async def test_a_chat_start_knows_what_the_last_turn_touched_and_never_what_a_message_said(wiki, monkeypatch):
    from orion.harness import runner as runner_module

    seen: list[list[str]] = []
    monkeypatch.setattr("orion.ways.chat_start.build_chat_start_reminder",
                        lambda *, refs, **_k: seen.append(list(refs)))
    monkeypatch.setattr(runner_module, "is_chat_reply_request", lambda _request: True)
    redis = _Redis()
    bus = AsyncMock()
    bus.redis = redis
    monkeypatch.setattr(f"{__name__}.AsyncMock", lambda: bus)
    thought = make_thought()
    fields = {"thought_event": thought.model_copy(update={"session_id": "sess-1"}),
              "recent_turns": [{"role": "user", "content": "Look at PR #9999"}]}

    async def looked(**_kwargs):
        yield _call("Bash", {"command": "gh pr view 6014"})
        yield _call("Bash", {"command": "gh pr view 7777"}, parent="helper")
        yield _call("Read", {"file_path": "/x/notes.md"})
        yield {"type": "final", "llm_response": "I looked."}

    async def only_talked(**_kwargs):
        yield {"type": "final", "llm_response": "PR #8888 says so."}

    await _run(looked, "turn-1", **fields)
    await _run(only_talked, "turn-2", **fields)
    await _run(only_talked, "turn-3", **fields)

    assert seen == [[], ["pr:6014", "file:/x/notes.md"], []]
    assert [k for k in redis.rows if "last_turn_refs" in k] == []


@pytest.mark.asyncio
async def test_a_second_cancel_during_the_refs_write_does_not_cost_the_working_notes(wiki, monkeypatch):
    from orion.harness import runner as runner_module

    settled: list[str] = []
    writing, started = asyncio.Event(), asyncio.Event()

    async def settle(_self, **kwargs):
        settled.append(kwargs["correlation_id"])

    async def slow_write(*_args, **_kwargs):
        writing.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(HarnessRunner, "_settle_working_notes", settle)
    monkeypatch.setattr(runner_module, "publish_last_turn_refs", slow_write)
    monkeypatch.setattr(runner_module, "is_chat_reply_request", lambda _request: True)
    monkeypatch.setattr(runner_module.working_notes, "enabled", lambda: True)

    async def motor(**_kwargs):
        started.set()
        await asyncio.sleep(60)
        yield  # pragma: no cover -- makes this an async generator

    thought = make_thought()
    turn = asyncio.create_task(_run(motor, thought_event=thought.model_copy(update={"session_id": "sess-1"})))
    await asyncio.wait_for(started.wait(), 10)
    turn.cancel()
    await asyncio.wait_for(writing.wait(), 10)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert settled == ["turn-1"]
