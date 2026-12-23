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


async def _saved_rows(*, through_socket: bool = False, **turn_kwargs) -> tuple[dict[str, datetime], datetime, datetime]:
    """Run the real turn with a slow governor. Returns the published rows' times by role, start and end.
    ``through_socket``: enter at run_unified_turn, where the browser's turns do."""
    from orion.hub.turn_orchestrator import execute_unified_turn, run_unified_turn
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
        common = dict(bus=MagicMock(), correlation_id=_CORR, session_id="s", user_message="hello",
                      utterance_origin="juniper", **turn_kwargs)
        if through_socket:
            await run_unified_turn(SimpleNamespace(send_json=AsyncMock()), **common)
        else:
            await execute_unified_turn(settings=SimpleNamespace(
                ENABLE_PRE_TURN_APPRAISAL=False, ENABLE_UNIFIED_TURN_CHAT_GRAMMAR=False), **common)
        end = datetime.now(timezone.utc)
    published.assert_awaited_once()
    rows = {e.payload.role: datetime.fromisoformat(e.payload.timestamp) for e in published.await_args.args[1]}
    return rows, start, end


@pytest.mark.usefixtures("pre_turn_appraisal_off")
@pytest.mark.parametrize("through_socket", [False, True])
@pytest.mark.asyncio
async def test_a_slow_turn_saves_her_message_at_its_send_time_and_the_reply_at_its_end(through_socket):
    sent = datetime.now(timezone.utc) - timedelta(minutes=37)
    rows, start, end = await _saved_rows(user_sent_at=sent.isoformat(), through_socket=through_socket)
    assert rows["user"] == sent
    assert start + timedelta(seconds=_SLOW_SEC) <= rows["assistant"] <= end


@pytest.mark.asyncio
async def test_a_caller_that_passes_no_send_time_gets_the_start_of_the_turn():
    rows, start, _ = await _saved_rows()
    assert start <= rows["user"] < start + timedelta(seconds=_SLOW_SEC)
    assert rows["assistant"] >= start + timedelta(seconds=_SLOW_SEC)


class _SlowCortex:
    async def chat(self, req, correlation_id=None):
        from orion.schemas.cortex.contracts import CortexChatResult, CortexClientResult

        await asyncio.sleep(_SLOW_SEC)
        return CortexChatResult(final_text="hi", cortex_result=CortexClientResult(
            ok=True, mode="brain", verb="chat_general", status="success", final_text="hi", memory_used=False,
            recall_debug={}, steps=[], correlation_id=correlation_id or _CORR, metadata={}))


def _user_time(published: AsyncMock) -> datetime:
    (row,) = [e for c in published.await_args_list for e in c.args[1] if e.payload.role == "user"]
    return datetime.fromisoformat(row.payload.timestamp)


@pytest.mark.usefixtures("pre_turn_appraisal_off")
def test_the_older_socket_lane_saves_the_time_the_message_came_off_the_socket(monkeypatch):
    import scripts.main as hub_main
    import scripts.websocket_handler as wh
    import scripts.turn_lanes as turn_lanes
    from test_turn_lanes import _Page, _until

    for name in ("tts_client", "biometrics_cache", "notification_cache", "presence_state", "endogenous_outreach",
                 "room_claude_relay"):
        monkeypatch.setattr(hub_main, name, None, raising=False)
    monkeypatch.setattr(hub_main, "bus", MagicMock(enabled=True, publish=AsyncMock()))
    monkeypatch.setattr(hub_main, "cortex_client", _SlowCortex())
    published = AsyncMock()
    monkeypatch.setattr(wh, "publish_chat_history", published)
    came_in = "2026-12-23T01:02:03+00:00"
    real = turn_lanes.LaneMessage

    def _early(*a, **k):
        return real(*a, **{**k, "received_at": came_in})

    monkeypatch.setattr(turn_lanes, "LaneMessage", _early)

    async def _main():
        page = _Page()
        socket = asyncio.create_task(wh.websocket_endpoint(page))
        page.send({"text_input": "hey", "mode": "brain", "client_turn_id": "t", "session_id": "s", "no_write": False,
                   "disable_tts": True})
        await _until(page.closed, 20)
        page.leave()
        await asyncio.wait_for(socket, 5)

    asyncio.run(_main())
    assert _user_time(published) == datetime.fromisoformat(came_in)


@pytest.mark.usefixtures("pre_turn_appraisal_off")
def test_the_older_http_lane_saves_the_time_the_request_came_in(monkeypatch):
    import scripts.api_routes as api
    import scripts.main as hub_main

    monkeypatch.setattr(hub_main, "bus", MagicMock(enabled=True, publish=AsyncMock()))
    monkeypatch.setattr(hub_main, "cortex_client", _SlowCortex())
    monkeypatch.setattr(api, "ensure_session", AsyncMock(return_value="s"))
    published = AsyncMock()
    monkeypatch.setattr(api, "publish_chat_history", published)
    monkeypatch.setattr(api, "publish_chat_turn", AsyncMock(), raising=False)
    start = datetime.now(timezone.utc)
    request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={})
    asyncio.run(api.api_chat(request, {"mode": "brain", "messages": [{"role": "user", "content": "hey"}]}, "s", None))
    assert start <= _user_time(published) < start + timedelta(seconds=_SLOW_SEC)
