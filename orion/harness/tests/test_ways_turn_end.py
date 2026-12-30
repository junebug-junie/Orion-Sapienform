"""The runner's turn end closes the ways it offered. Run through HarnessRunner, because the
failure was in the runner's own lines: a missing import, swallowed by its fail-open except."""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import pytest

from orion.harness.runner import HarnessRunner
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.ways.record import append_way_event, way_events


@pytest.mark.asyncio
async def test_a_cut_off_turn_records_could_not_answer_for_its_offers(tmp_path, monkeypatch, caplog):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv("ORION_WAYS_ENABLED", "true")
    append_way_event(wiki, "offered", "a-way", turn_id="turn-1", spot="s", can_answer=True)

    async def motor(**_kwargs):
        yield {"type": "error", "error": "synthetic stop", "error_code": "test"}

    request = HarnessRunRequestV1(
        correlation_id="turn-1", thought_event=make_thought(), user_message="hello", utterance_origin="juniper",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
    )
    with caplog.at_level(logging.WARNING):
        await HarnessRunner(AsyncMock(), fcc_runner=motor, fcc_timeout_sec=999).run(request)

    assert "ways_finalize_turn_offers_failed" not in caplog.text
    assert [r["event"] for r in way_events(wiki)] == ["offered", "could_not_answer"]
