"""Her saved message carries the time she sent it, not the time Orion's reply ended (issue #5797).

The rows are built only after the reply is final, so before the fix both rows of a slow turn read minutes to
two hours late, and the reachable forecast learned the wrong hours.
"""
from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

for _key, _val in {
    "CHANNEL_VOICE_TRANSCRIPT": "orion:voice:transcript",
    "CHANNEL_VOICE_LLM": "orion:voice:llm",
    "CHANNEL_VOICE_TTS": "orion:voice:tts",
    "CHANNEL_COLLAPSE_INTAKE": "orion:collapse:intake",
    "CHANNEL_COLLAPSE_TRIAGE": "orion:collapse:triage",
}.items():
    os.environ.setdefault(_key, _val)

_CORR = "00000000-0000-4000-8000-000000005797"
_SLOW_SEC = 0.3


async def _saved_rows(**turn_kwargs) -> tuple[dict[str, datetime], datetime, datetime]:
    """Run the real turn with a slow governor. Returns the published rows' times by role, start and end."""
    from orion.hub.turn_orchestrator import execute_unified_turn
    from orion.schemas.harness_finalize import HarnessRunV1
    from orion.schemas.thought import HubAssociationBundleV1, StanceHarnessSliceV1, ThoughtEventV1
    import scripts.chat_history as chat_history
    import scripts.harness_governor_client as governor
    import scripts.thought_client as thought_client

    thought = ThoughtEventV1(
        event_id="t-send-time", correlation_id=_CORR, session_id="s", created_at=datetime.now(timezone.utc),
        imperative="Answer.", tone="calm", strain_refs=["n-1"], evidence_refs=["n-1"], disposition="proceed",
        disposition_reasons=[],
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="direct_response", conversation_frame="mixed", answer_strategy="direct"),
    )

    async def _slow_run(*_a, **_k):
        await asyncio.sleep(_SLOW_SEC)
        return HarnessRunV1(correlation_id=_CORR, final_text="hi", finalize_ran=True, step_count=1,
                            compliance_verdict="completed", grounding_status="grounded")

    situation = {"compact_text": None, "status": "empty", "provider_status": {}, "source_summary": {},
                 "perception_enabled": False, "diagnostics": {}}
    published = AsyncMock()
    orch = "orion.hub.turn_orchestrator."
    with (
        patch(orch + "build_hub_association_bundle", return_value=HubAssociationBundleV1(
            correlation_id=_CORR, broadcast=None, broadcast_stale=True, read_source="felt_state_reader")),
        patch.object(thought_client.ThoughtClient, "react",
                     AsyncMock(return_value=thought_client.ThoughtReactResult(thought=thought))),
        patch.object(governor.HarnessGovernorClient, "run", _slow_run),
        patch(orch + "_publish_unified_turn_chat_grammar", AsyncMock()),
        patch(orch + "_build_situation_prompt_fragment", AsyncMock(return_value=situation)),
        patch.object(chat_history, "publish_chat_history", published),
        patch.object(chat_history, "publish_chat_turn", AsyncMock()),
    ):
        start = datetime.now(timezone.utc)
        await execute_unified_turn(
            bus=MagicMock(), correlation_id=_CORR, session_id="s", user_message="hello",
            settings=SimpleNamespace(ENABLE_PRE_TURN_APPRAISAL=False, ENABLE_UNIFIED_TURN_CHAT_GRAMMAR=False),
            utterance_origin="juniper", **turn_kwargs)
        end = datetime.now(timezone.utc)
    published.assert_awaited_once()
    rows = {e.payload.role: datetime.fromisoformat(e.payload.timestamp) for e in published.await_args.args[1]}
    return rows, start, end


@pytest.mark.asyncio
async def test_a_slow_turn_saves_her_message_at_its_send_time_and_the_reply_at_its_end():
    sent = datetime.now(timezone.utc) - timedelta(minutes=37)
    rows, start, end = await _saved_rows(user_sent_at=sent.isoformat())
    assert rows["user"] == sent
    assert start + timedelta(seconds=_SLOW_SEC) <= rows["assistant"] <= end


@pytest.mark.asyncio
async def test_a_caller_that_passes_no_send_time_gets_the_start_of_the_turn():
    rows, start, _ = await _saved_rows()
    assert start <= rows["user"] < start + timedelta(seconds=_SLOW_SEC)
    assert rows["assistant"] >= start + timedelta(seconds=_SLOW_SEC)
