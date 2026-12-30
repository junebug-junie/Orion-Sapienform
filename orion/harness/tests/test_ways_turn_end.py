"""The runner's turn end closes the ways it offered. Run through HarnessRunner, because the
failure was in the runner's own lines: a missing import, swallowed by its fail-open except."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from orion.harness.runner import HarnessRunner
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.ways.record import append_way_event, set_map_quiet, way_events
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
    append_way_event(root, "offered", "a-way", turn_id="turn-1", spot="s", can_answer=True)
    return root


async def _run(motor, turn_id: str = "turn-1", **request_fields) -> None:
    request_fields.setdefault("thought_event", make_thought())
    request = HarnessRunRequestV1(
        correlation_id=turn_id, user_message="hello", utterance_origin="juniper",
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
        ({"type": "final", "llm_response": "A finished answer."}, ["offered"]),
    ],
    ids=["cut-off", "context-overflow", "finished"],
)
async def test_turn_end_closes_offers_only_when_the_turn_could_not_answer(wiki, caplog, event, expected):
    async def motor(**_kwargs):
        yield event

    with caplog.at_level(logging.INFO):
        await _run(motor)

    assert "ways_finalize_turn_offers_failed" not in caplog.text
    closed = len(expected) - 1
    could_answer = "false" if closed else "true"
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
    append_way_event(wiki, "offered", "a-way", turn_id="turn-2", spot="s", can_answer=True)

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
    append_way_event(wiki, "offered", "b-way", turn_id="turn-1", spot="s", can_answer=True)
    append_way_event(wiki, "offered", "c-way", turn_id="turn-1", spot="s", can_answer=True)
    append_way_event(wiki, "skipped", "c-way", turn_id="turn-1", spot="s")
    append_way_event(wiki, "offered", "a-way", turn_id="other", spot="s", can_answer=True)

    with caplog.at_level(logging.INFO):
        await _run(_cut_off)

    assert "could_answer=false closed=2" in caplog.text


@pytest.fixture
def chat_start_way(wiki, tmp_path, monkeypatch):
    """A way tied to PR 6014, for a chat whose last message names that pull request."""
    from orion.harness import runner as runner_module

    page = {"slug": "pr-way", "kind": "way", "title": "A way", "links": [], "at": ["pr:6014"], "shapes": [],
            "topic": "thing"}
    monkeypatch.setattr("orion.dig.wiki.load_map_index", lambda *_a, **_k: ({"pr-way": page}, {"pr-way"}))
    monkeypatch.setattr("orion.fcc.map_reminder_hook.DEFAULT_STATE_DIR", tmp_path / "shown")
    monkeypatch.setattr(runner_module, "is_chat_reply_request", lambda _request: True)
    thought = make_thought()
    return {"thought_event": thought.model_copy(update={"session_id": thought.session_id or "sess-1"}),
            "recent_turns": [{"role": "user", "content": "Look at PR #6014"}]}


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
async def test_a_turn_that_dies_before_the_motor_offered_nothing(wiki, chat_start_way, monkeypatch):
    def broken_prompt(**_kwargs):
        raise RuntimeError("synthetic prompt fault")

    monkeypatch.setattr("orion.harness.runner.build_harness_prompt", broken_prompt)

    with pytest.raises(RuntimeError, match="synthetic prompt fault"):
        await _run(_cut_off, **chat_start_way)

    assert _pr_way_events(wiki) == []
