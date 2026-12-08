"""Side calls must put a name on options.verb.

The gateway copies options.verb into llm_call_usage.verb. A blank is stored as null.
Issue #4163: cortex-exec's own hops (metacog draft, repair probe, current-turn probe,
journal page pick) were the unnamed rows.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.executor import _journal_pageindex_select_with_llm, call_step_services, gateway_call_verb
from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
from orion.schemas.cortex.schemas import ExecutionStep


def test_gateway_call_verb_prefers_the_verb_and_falls_back_to_the_step() -> None:
    assert gateway_call_verb(verb_name="log_orion_metacognition", step_name="draft_entry") == "log_orion_metacognition"
    assert gateway_call_verb(verb_name="  ", step_name="draft_entry") == "draft_entry"
    assert gateway_call_verb(verb_name=None, step_name=None) == ""
    assert len(gateway_call_verb(verb_name="v" * 200, step_name="step")) == 128


def test_blank_verb_on_a_metacog_step_still_names_the_step() -> None:
    step = ExecutionStep(
        step_name="draft_entry",
        verb_name="",
        services=["LLMGatewayService"],
        order=0,
        prompt_template="Write the note.",
    )
    with patch("app.executor.LLMGatewayClient.chat", new=AsyncMock(return_value=ChatResponsePayload(content="{}"))) as chat:
        result = asyncio.run(call_step_services(
            bus=MagicMock(),
            source=ServiceRef(name="cortex-exec"),
            step=step,
            ctx={"mode": "metacog", "llm_route": "metacog"},
            correlation_id=str(uuid4()),
        ))
    assert result.status == "success"
    req = chat.await_args.kwargs["req"]
    assert req.route == "metacog"
    assert req.options["verb"] == "draft_entry"


def test_a_lane_verb_key_does_not_cover_the_step_name(monkeypatch) -> None:
    """Lane metadata is spread into the options. A verb key in that dict must not win."""
    from app import executor as executor_module
    from app.llm_lane import resolve_llm_lane_for_step as real_lane

    def _lane_with_a_verb(*, step, ctx, settings):
        return {**real_lane(step=step, ctx=ctx, settings=settings), "verb": "from_lane"}

    monkeypatch.setattr(executor_module, "resolve_llm_lane_for_step", _lane_with_a_verb)
    step = ExecutionStep(
        step_name="llm_harness_finalize_reflect",
        verb_name="harness_finalize_reflect",
        services=["LLMGatewayService"],
        order=0,
        prompt_template="Write the note.",
    )
    with patch("app.executor.LLMGatewayClient.chat", new=AsyncMock(return_value=ChatResponsePayload(content="{}"))) as chat:
        result = asyncio.run(call_step_services(
            bus=MagicMock(),
            source=ServiceRef(name="cortex-exec"),
            step=step,
            ctx={"mode": "brain", "messages": [{"role": "user", "content": "hello"}], "raw_user_text": "hello"},
            correlation_id=str(uuid4()),
        ))
    assert result.status == "success"
    req = chat.await_args.kwargs["req"]
    assert req.options["verb"] == "harness_finalize_reflect"


def test_journal_pageindex_calls_name_the_verb(monkeypatch) -> None:
    captured: list = []

    class _FakeLLM:
        def __init__(self, bus) -> None:
            self.bus = bus

        async def chat(self, **kwargs):
            captured.append(kwargs["req"])
            if len(captured) == 1:
                content = '{"selected_entry_ids":["e1"]}'
            else:
                content = '{"selected_block_ids":["b1"]}'
            return SimpleNamespace(content=content)

    monkeypatch.setattr("app.executor.LLMGatewayClient", _FakeLLM)
    out = asyncio.run(_journal_pageindex_select_with_llm(
        bus=object(),
        source=ServiceRef(name="cortex-exec"),
        correlation_id="corr-pageindex",
        query_text="what changed in the journal",
        entries=[{"entry_id": "e1", "title": "morning"}],
        blocks=[{"entry_id": "e1", "block_id": "b1"}],
    ))
    assert out["selected_entry_ids"] == ["e1"]
    assert [req.options["verb"] for req in captured] == ["journal_pageindex", "journal_pageindex"]
    assert all(str(req.options["verb"]).strip() for req in captured)
