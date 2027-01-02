"""A full unfenced turn is given untold with-you events. A fenced turn is not, and does not use them up."""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from orion.schemas.listener import ListenerV1
from test_listener_fence_hub import turn

SOMEONE = ListenerV1(kind="someone", people=["person-1b4e28ba-2fa1-5d2b-883f-0016d3cca427"])
MARK = "WITH-YOU-UNTOLD-MARK"


@pytest.mark.asyncio
async def test_junipers_full_turn_is_given_the_untold_block(monkeypatch):
    seen = []

    async def inject(fragment, *, correlation_id=None, **_k):
        seen.append(correlation_id)
        return f"{fragment}\n{MARK}" if fragment else MARK

    told = []

    async def mark(*, correlation_id, saved_now, **_k):
        told.append((correlation_id, saved_now))

    monkeypatch.setattr("orion.with_you.turn.situation_with_with_you", inject)
    monkeypatch.setattr("orion.with_you.turn.mark_told_after_reply", mark)
    out = await turn(monkeypatch)
    assert MARK in (out.run.situation_prompt_fragment or "")
    assert seen
    assert told and told[0][1] is True


@pytest.mark.asyncio
async def test_a_fenced_turn_does_not_see_or_use_up_the_untold_block(monkeypatch):
    inject = AsyncMock(side_effect=lambda fragment, **k: f"{fragment}\n{MARK}" if fragment else MARK)
    mark = AsyncMock()
    monkeypatch.setattr("orion.with_you.turn.situation_with_with_you", inject)
    monkeypatch.setattr("orion.with_you.turn.mark_told_after_reply", mark)
    out = await turn(monkeypatch, listener=SOMEONE)
    assert MARK not in (out.run.situation_prompt_fragment or "")
    inject.assert_not_awaited()
    mark.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_look_back_turn_does_not_see_or_use_up_the_untold_block(monkeypatch):
    inject = AsyncMock(side_effect=lambda fragment, **k: f"{fragment}\n{MARK}" if fragment else MARK)
    mark = AsyncMock()
    monkeypatch.setattr("orion.with_you.turn.situation_with_with_you", inject)
    monkeypatch.setattr("orion.with_you.turn.mark_told_after_reply", mark)
    # Real look-back turns arrive as Orion's own (`utterance_origin="orion"`), so they are unfenced.
    out = await turn(
        monkeypatch,
        utterance_origin="orion",
        payload={"mode": "orion", "source": "look_back_1"},
    )
    assert MARK not in (out.run.situation_prompt_fragment or "")
    inject.assert_not_awaited()
    mark.assert_not_awaited()
