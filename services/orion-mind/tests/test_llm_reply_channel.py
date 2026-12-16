"""Every model call waits on its own reply channel (Orion's review of PR #5292, question 8): the bus takes the first
message on the channel as the answer, so two calls of one turn sharing a channel could read each other's replies."""

from __future__ import annotations

import pytest

from app import llm_client
from app.llm_context import MindLLMRequestContext


class _Bus:
    seen: list[tuple[str, str, str]] = []

    def __init__(self, **kw):
        pass

    async def connect(self):
        pass

    async def close(self):
        pass

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
        self.seen.append((reply_channel, envelope.reply_to, str(envelope.correlation_id)))
        raise TimeoutError


def test_two_calls_of_one_turn_never_share_a_reply_channel(monkeypatch):
    monkeypatch.setattr(_Bus, "seen", [])
    monkeypatch.setattr(llm_client, "OrionBusAsync", _Bus)
    corr = "550e8400-e29b-41d4-a716-446655440000"
    client = llm_client.MindLLMClient(rpc_health=False)
    for phase in ("active_frontier_judge", "stance_handoff"):
        ctx = MindLLMRequestContext(correlation_id=corr, mind_run_id="r", phase_name=phase)
        with pytest.raises(TimeoutError):
            client._bus_chat(system_prompt="s", user_prompt="u", route="metacog_turn", options={}, context=ctx,
                             timeout_sec=1.0)
    (first, first_to, c1), (second, second_to, c2) = _Bus.seen
    assert first != second and first == first_to and second == second_to
    assert c1 == c2 == corr  # the turn is still on the envelope
    assert all(c.startswith(llm_client.settings.MIND_LLM_REPLY_PREFIX + ":") for c in (first, second))
