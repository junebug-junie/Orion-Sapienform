"""The runner's turn end closes the ways it offered. Run through HarnessRunner, because the
failure was in the runner's own lines: a missing import, swallowed by its fail-open except."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from orion.harness.runner import HarnessRunner
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.ways.record import append_way_event, way_events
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
    append_way_event(root, "offered", "a-way", turn_id="turn-1", spot="s", can_answer=True)
    return root


async def _run(motor, turn_id: str = "turn-1") -> None:
    request = HarnessRunRequestV1(
        correlation_id=turn_id, thought_event=make_thought(), user_message="hello", utterance_origin="juniper",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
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
    assert f"ways_turn_end corr=turn-1 lane=read could_answer={could_answer} closed={closed}" in caplog.text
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
