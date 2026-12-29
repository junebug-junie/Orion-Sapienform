from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for key in list(sys.modules):
    if key == "scripts" or key.startswith("scripts."):
        del sys.modules[key]
    if key == "app" or key.startswith("app."):
        del sys.modules[key]
for candidate in (REPO_ROOT, HUB_ROOT):
    try:
        sys.path.remove(str(candidate))
    except ValueError:
        pass
for candidate in (REPO_ROOT, HUB_ROOT):
    sys.path.insert(0, str(candidate))

os.environ.setdefault("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript")
os.environ.setdefault("CHANNEL_VOICE_LLM", "orion:voice:llm")
os.environ.setdefault("CHANNEL_VOICE_TTS", "orion:voice:tts")
os.environ.setdefault("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake")
os.environ.setdefault("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage")

from orion.hub.turn_orchestrator import _harness_error_frame, _success_frames, execute_unified_turn
from orion.schemas.harness_finalize import HarnessRunV1, SubstrateFinalizeAppraisalV1
from orion.schemas.thought import (
    HubAssociationBundleV1,
    StanceHarnessSliceV1,
    ThoughtEventV1,
)

_CORR_ID = "00000000-0000-4000-8000-000000000201"


def _thought(*, disposition: str = "proceed") -> ThoughtEventV1:
    return ThoughtEventV1(
        event_id="t-orch-1",
        correlation_id=_CORR_ID,
        session_id="sess-1",
        created_at=datetime.now(timezone.utc),
        imperative="Answer directly.",
        tone="neutral",
        strain_refs=["n-1"],
        evidence_refs=["n-1"],
        disposition=disposition,
        disposition_reasons=["stale_broadcast_no_evidence"] if disposition != "proceed" else [],
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="direct_response",
            conversation_frame="mixed",
            answer_strategy="direct",
        ),
    )


def _association() -> HubAssociationBundleV1:
    return HubAssociationBundleV1(
        correlation_id=_CORR_ID,
        broadcast=None,
        broadcast_stale=True,
        read_source="felt_state_reader",
    )


def _ensure_hub_import_paths() -> None:
    other_services = tuple(
        p
        for p in REPO_ROOT.glob("services/orion-*")
        if p.is_dir() and p.resolve() != HUB_ROOT.resolve()
    )
    for key in list(sys.modules):
        if key == "scripts" or key.startswith("scripts."):
            del sys.modules[key]
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    for candidate in (REPO_ROOT, HUB_ROOT, *other_services):
        try:
            sys.path.remove(str(candidate))
        except ValueError:
            pass
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(HUB_ROOT))


def _hub_client_patches(*, thought: ThoughtEventV1, harness_run: HarnessRunV1 | AsyncMock):
    _ensure_hub_import_paths()
    import scripts.harness_governor_client as harness_governor_client
    import scripts.thought_client as thought_client

    return (
        patch(
            "orion.hub.turn_orchestrator.build_hub_association_bundle",
            return_value=_association(),
        ),
        patch.object(
            thought_client.ThoughtClient,
            "react",
            AsyncMock(return_value=thought_client.ThoughtReactResult(thought=thought)),
        ),
        patch.object(
            harness_governor_client.HarnessGovernorClient,
            "run",
            harness_run if isinstance(harness_run, AsyncMock) else AsyncMock(return_value=harness_run),
        ),
    )


@pytest.mark.asyncio
async def test_run_pre_turn_appraisal_publishes_repair_pressure_appraisal() -> None:
    """Regression for a live-confirmed gap (2026-07-21): turn_orchestrator's
    _run_pre_turn_appraisal is a second, independent caller of
    PreTurnAppraisalClient alongside pre_turn_appraisal_wiring's
    websocket/HTTP 'brain'-mode path. Only the latter published to
    orion:repair_pressure:appraisal, so every real mode="orion" turn
    (which is what the autonomous journal loop, and very plausibly real
    interactive chat, actually uses) computed a repair_pressure result that
    never reached orion-equilibrium-service's relational metacog gate."""
    _ensure_hub_import_paths()
    from orion.hub.turn_orchestrator import _run_pre_turn_appraisal
    from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1, TurnAppraisalParadigmSliceV1
    import scripts.pre_turn_appraisal_client as pta_client_mod

    bundle = TurnAppraisalBundleV1(
        correlation_id=_CORR_ID,
        paradigms={
            "repair_pressure": TurnAppraisalParadigmSliceV1(
                appraisal_kind="repair_pressure",
                level=0.42,
                confidence=0.65,
            )
        },
    )
    settings = SimpleNamespace(
        ENABLE_PRE_TURN_APPRAISAL=True,
        PRE_TURN_APPRAISAL_PARADIGMS="repair_pressure",
        PRE_TURN_APPRAISAL_TIMEOUT_MS=800,
    )
    publish_mock = AsyncMock()
    with patch.object(
        pta_client_mod.PreTurnAppraisalClient, "appraise", AsyncMock(return_value=bundle)
    ), patch(
        "scripts.pre_turn_appraisal_wiring._publish_repair_pressure_appraisal", publish_mock
    ):
        result, texture = await _run_pre_turn_appraisal(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            continuity_messages=None,
            settings=settings,
        )

    assert result is bundle
    assert texture["status"] == "ok"
    publish_mock.assert_awaited_once()
    _, kwargs = publish_mock.await_args
    assert kwargs["correlation_id"] == _CORR_ID
    assert kwargs["summary"]["level"] == 0.42


@pytest.mark.asyncio
async def test_run_pre_turn_appraisal_skips_publish_when_no_repair_pressure_paradigm() -> None:
    _ensure_hub_import_paths()
    from orion.hub.turn_orchestrator import _run_pre_turn_appraisal
    from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
    import scripts.pre_turn_appraisal_client as pta_client_mod

    bundle = TurnAppraisalBundleV1(correlation_id=_CORR_ID, paradigms={})
    settings = SimpleNamespace(
        ENABLE_PRE_TURN_APPRAISAL=True,
        PRE_TURN_APPRAISAL_PARADIGMS="repair_pressure",
        PRE_TURN_APPRAISAL_TIMEOUT_MS=800,
    )
    publish_mock = AsyncMock()
    with patch.object(
        pta_client_mod.PreTurnAppraisalClient, "appraise", AsyncMock(return_value=bundle)
    ), patch(
        "scripts.pre_turn_appraisal_wiring._publish_repair_pressure_appraisal", publish_mock
    ):
        await _run_pre_turn_appraisal(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            continuity_messages=None,
            settings=settings,
        )

    publish_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_pre_turn_appraisal_shed_probe_is_failed_not_ok() -> None:
    """Regression (2026-10-20..21): the probe was shed by heat on 19/19 turns and the cockpit read
    `ok`. A failed paradigm must make the status `failed`, name the reason, and publish no level."""
    _ensure_hub_import_paths()
    from orion.hub.turn_orchestrator import _run_pre_turn_appraisal
    from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
    import scripts.pre_turn_appraisal_client as pta_client_mod

    bundle = TurnAppraisalBundleV1(
        correlation_id=_CORR_ID,
        failed_paradigms=["repair_pressure"],
        failure_reasons={"repair_pressure": "shed:cabinet_hot"},
    )
    settings = SimpleNamespace(
        ENABLE_PRE_TURN_APPRAISAL=True,
        PRE_TURN_APPRAISAL_PARADIGMS="repair_pressure",
        PRE_TURN_APPRAISAL_TIMEOUT_MS=800,
    )
    publish_mock = AsyncMock()
    with patch.object(
        pta_client_mod.PreTurnAppraisalClient, "appraise", AsyncMock(return_value=bundle)
    ), patch(
        "scripts.pre_turn_appraisal_wiring._publish_repair_pressure_appraisal", publish_mock
    ):
        result, texture = await _run_pre_turn_appraisal(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            continuity_messages=None,
            settings=settings,
        )

    assert result is bundle
    assert texture["status"] == "failed"
    assert texture["failure_reasons"] == {"repair_pressure": "shed:cabinet_hot"}
    assert texture["error"] == "failed_paradigms=repair_pressure:shed:cabinet_hot"
    publish_mock.assert_not_awaited()  # no 0.0 "calm" reading reaches equilibrium's metacog gate


@pytest.mark.asyncio
async def test_turn_orchestrator_defaults_fcc_model_label() -> None:
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    with patches[0], patches[1], patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            payload={},
            emit_observation_fn=lambda **_kwargs: None,
        )

    harness_client_run.assert_awaited_once()
    req = harness_client_run.await_args.args[0]
    assert req.fcc_model_label == "MODEL_SONNET"


@pytest.mark.asyncio
async def test_turn_orchestrator_stance_req_llm_route_agent_when_agent_lane() -> None:
    """2026-09-08 outreach-agent-lane-precedence: the real gap this session
    closed. Before this, StanceReactRequestV1 carried no route field at all
    -- a caller asking for the agent lane via payload["fcc_model_label"]
    (curiosity's own convention, and now outreach's first attempt) steered
    ONLY the later HarnessGovernorClient.run() dispatch; stance_react's own
    gateway call had no way to hear it and stayed hardcoded to "chat"
    (services/orion-cortex-exec/app/executor.py's
    _default_llm_route_for_step). Asserts the SAME resolved fact
    (AGENT_ROUTE_FCC_MODEL_LABEL) now reaches both ThoughtClient.react()'s
    request and HarnessRunRequestV1.fcc_model_label -- one computation, not
    two that could disagree (see orion.hub.turn_orchestrator's
    resolved_fcc_model_label comment)."""
    from orion.llm.routes import AGENT_ROUTE_FCC_MODEL_LABEL

    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    with patches[0], patches[1] as react_mock, patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            payload={"fcc_model_label": AGENT_ROUTE_FCC_MODEL_LABEL},
            emit_observation_fn=lambda **_kwargs: None,
        )

    react_mock.assert_awaited_once()
    stance_req = react_mock.await_args.args[0]
    assert stance_req.llm_route == "agent"

    harness_client_run.assert_awaited_once()
    harness_req = harness_client_run.await_args.args[0]
    assert harness_req.fcc_model_label == AGENT_ROUTE_FCC_MODEL_LABEL


@pytest.mark.asyncio
@pytest.mark.parametrize("payload,stance_route", [
    ({"mode": "agent", "llm_route": "deep.thinker.v1"}, "deep.thinker.v1"),
    ({"mode": "agent", "llm_route": "agent"}, "agent"),
    ({"mode": "agent", "llm_route": "chat"}, None),
    # `judge` is system-only: no Compute choice reaches it, so the turn keeps the default model.
    ({"mode": "agent", "llm_route": "judge"}, None),
    # A caller that names hecate's model runs the whole turn there, whatever the mode.
    ({"mode": "orion", "fcc_model_label": "llamacpp/deep.thinker.v1"}, "deep.thinker.v1"),
    # Mode=Orion names its model, so a deep thinker Compute choice does not move its stance.
    ({"mode": "orion", "llm_route": "deep.thinker.v1", "fcc_model_label": "MODEL_SONNET"}, None),
])
async def test_stance_runs_on_hecate_only_for_deep_thinker_turns(payload, stance_route) -> None:
    """Issue #5154: a deep thinker turn's stance waited for circe's chat card while hecate was idle."""
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID, final_text="hello", finalize_ran=True, step_count=1,
        compliance_verdict="completed", grounding_status="grounded")
    patches = _hub_client_patches(thought=_thought(), harness_run=AsyncMock(return_value=harness_run))
    with patches[0], patches[1] as react_mock, patches[2]:
        await execute_unified_turn(
            bus=MagicMock(), correlation_id=_CORR_ID, session_id="sess-1", user_message="hello",
            payload=payload, emit_observation_fn=lambda **_kwargs: None)
    assert react_mock.await_args.args[0].llm_route == stance_route


@pytest.mark.asyncio
async def test_turn_orchestrator_stance_req_llm_route_none_by_default() -> None:
    """Unchanged-behaviour guard: an ordinary turn (no agent-lane request)
    must leave StanceReactRequestV1.llm_route at its default (None), so
    stance_react keeps resolving to today's hardcoded "chat" default."""
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    with patches[0], patches[1] as react_mock, patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            payload={},
            emit_observation_fn=lambda **_kwargs: None,
        )

    react_mock.assert_awaited_once()
    stance_req = react_mock.await_args.args[0]
    assert stance_req.llm_route is None
    assert stance_req.gpu_lease is None


@pytest.mark.asyncio
async def test_turn_orchestrator_threads_situation_prompt_fragment_into_harness_request() -> None:
    """Regression for the 2026-08-22 report ("Orion asked how my evening was
    going at 12:45pm"): execute_unified_turn must resolve situation context
    and pass its compact fragment into HarnessRunRequestV1 -- previously
    this call didn't exist at all, so the harness prompt carried zero
    time-of-day/day-phase/conversation-phase awareness."""
    _ensure_hub_import_paths()
    import orion.hub.turn_orchestrator as turn_orchestrator_mod

    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    build_situation_mock = AsyncMock(
        return_value=(
            {"kind": "situation.brief.v1"},
            {"compact_text": "Situation:\n- Local context: midday Saturday, America/Denver."},
        )
    )
    settings = SimpleNamespace(
        ORION_SITUATION_ENABLED=True,
        ORION_SITUATION_TTL_SECONDS=300,
        ORION_SITUATION_TIMEZONE="America/Denver",
        ORION_PRESENCE_DEFAULT_REQUESTOR="Juniper",
        ORION_PRESENCE_PERSIST_ALLOWED=False,
    )
    with patches[0], patches[1], patches[2], patch.object(
        turn_orchestrator_mod, "build_situation_for_ctx", build_situation_mock
    ):
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hi",
            payload={},
            settings=settings,
            emit_observation_fn=lambda **_kwargs: None,
        )

    build_situation_mock.assert_awaited_once()
    harness_client_run.assert_awaited_once()
    req = harness_client_run.await_args.args[0]
    assert req.situation_prompt_fragment == "Situation:\n- Local context: midday Saturday, America/Denver."


@pytest.mark.asyncio
async def test_turn_orchestrator_emits_situation_cockpit_hop() -> None:
    """Situation fragment that rides on the harness request must also land as a Soft HUD hop."""
    _ensure_hub_import_paths()
    import orion.hub.turn_orchestrator as turn_orchestrator_mod

    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    collected: list[dict] = []

    async def sink(frames):
        collected.extend(frames)

    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    fragment = "Situation:\n- Your cabinet sensors (read just now): temp=30.1C"
    build_situation_mock = AsyncMock(
        return_value=(
            {
                "source_summary": {"cabinet": "file", "weather": "openmeteo"},
                "diagnostics": {"provider_status": {"cabinet": "ok", "weather": "ok"}},
            },
            {"compact_text": fragment},
        )
    )
    settings = SimpleNamespace(
        ORION_SITUATION_ENABLED=True,
        ORION_SITUATION_TTL_SECONDS=300,
        ORION_SITUATION_TIMEZONE="America/Denver",
        ORION_PRESENCE_DEFAULT_REQUESTOR="Juniper",
        ORION_PRESENCE_PERSIST_ALLOWED=False,
        orion_situation_perception_enabled=False,
    )
    with patches[0], patches[1], patches[2], patch.object(
        turn_orchestrator_mod, "build_situation_for_ctx", build_situation_mock
    ):
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hi",
            payload={},
            settings=settings,
            emit_observation_fn=lambda **_kwargs: None,
            cockpit_sink=sink,
        )

    situation_hops = [
        f["hop"]
        for f in collected
        if f.get("kind") == "cockpit_hop" and f.get("hop", {}).get("stage") == "situation"
    ]
    assert situation_hops, "expected a situation cockpit hop"
    assert situation_hops[0]["raw"]["compact_text"] == fragment
    assert situation_hops[0]["status"] == "ok"
    assert "cabinet" in situation_hops[0]["visor_line"]
    req = harness_client_run.await_args.args[0]
    assert req.situation_prompt_fragment == fragment


@pytest.mark.asyncio
async def test_turn_orchestrator_situation_context_failure_degrades_to_none() -> None:
    """Fail-open: a broken situation builder must never break the turn --
    same contract as every other situation provider."""
    _ensure_hub_import_paths()
    import orion.hub.turn_orchestrator as turn_orchestrator_mod

    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    build_situation_mock = AsyncMock(side_effect=RuntimeError("weather provider exploded"))
    with patches[0], patches[1], patches[2], patch.object(
        turn_orchestrator_mod, "build_situation_for_ctx", build_situation_mock
    ):
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hi",
            payload={},
            emit_observation_fn=lambda **_kwargs: None,
        )

    harness_client_run.assert_awaited_once()
    req = harness_client_run.await_args.args[0]
    assert req.situation_prompt_fragment is None
    assert frames[-1]["type"] == "final"


@pytest.mark.asyncio
async def test_turn_orchestrator_threads_continuity_messages_into_recent_turns() -> None:
    """Regression for the missing-conversation-history gap: continuity_messages
    was already accepted as a param and fed into the pre-turn appraisal RPC,
    but never reached the actual HarnessRunRequestV1 sent to the harness
    governor -- so the compiled `claude -p` prompt never carried prior-turn
    history regardless of what the caller (WebSocket/HTTP) built. This asserts
    it now reaches the request object, not just the appraisal call."""
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    continuity_messages = [
        {"role": "user", "content": "what's the weather like?"},
        {"role": "assistant", "content": "I don't have live weather access."},
    ]
    with patches[0], patches[1], patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="ok what about tomorrow?",
            payload={},
            continuity_messages=continuity_messages,
            emit_observation_fn=lambda **_kwargs: None,
        )

    req = harness_client_run.await_args.args[0]
    assert [m.model_dump() for m in req.recent_turns] == continuity_messages


@pytest.mark.asyncio
async def test_turn_orchestrator_recent_turns_strips_trailing_current_message() -> None:
    """Regression for a live-confirmed review finding (2026-08-20): both real
    callers of continuity_messages -- services/orion-hub/scripts/api_routes.py's
    build_continuity_messages(history=user_messages, ...) and
    websocket_handler.py's `history` list -- include THIS turn's own message
    as the trailing entry (history.append(...) happens before continuity_
    messages is built). Without stripping it, recent_turns' last item
    duplicates user_message and compile_harness_prefix renders the current
    question twice: once under RECENT CONVERSATION, once as 'User message:'.
    This asserts the trailing duplicate is dropped and only the real prior
    turns survive into recent_turns."""
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    current_message = "ok what about tomorrow?"
    # Shape exactly matching build_continuity_messages(history=user_messages, ...):
    # the current turn's own message is the trailing entry.
    continuity_messages = [
        {"role": "user", "content": "what's the weather like?"},
        {"role": "assistant", "content": "I don't have live weather access."},
        {"role": "user", "content": current_message},
    ]
    with patches[0], patches[1], patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message=current_message,
            payload={},
            continuity_messages=continuity_messages,
            emit_observation_fn=lambda **_kwargs: None,
        )

    req = harness_client_run.await_args.args[0]
    assert [m.model_dump() for m in req.recent_turns] == continuity_messages[:-1]
    assert not any(m.content == current_message for m in req.recent_turns)

    from orion.harness.runner import build_harness_prompt
    from orion.schemas.harness_finalize import HarnessRepairOverlayV1

    prompt = build_harness_prompt(
        thought=req.thought_event,
        user_message=req.user_message,
        repair_overlay=HarnessRepairOverlayV1(),
        recent_turns=req.recent_turns,
    )
    assert prompt.count(current_message) == 1, "current message must not be duplicated in the compiled prompt"
    assert "2 prior message(s)" in prompt


@pytest.mark.asyncio
async def test_turn_orchestrator_recent_turns_empty_when_no_continuity_messages() -> None:
    """A fresh session (continuity_messages=None) must produce an empty
    recent_turns, not a fabricated single-message fallback (unlike
    _run_pre_turn_appraisal's turn_window, which does synthesize a fallback
    for the appraisal RPC only -- that fallback must not leak into the
    harness prompt's history section)."""
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    with patches[0], patches[1], patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            payload={},
            continuity_messages=None,
            emit_observation_fn=lambda **_kwargs: None,
        )

    req = harness_client_run.await_args.args[0]
    assert req.recent_turns == []


@pytest.mark.asyncio
async def test_only_a_self_sense_turn_reports_the_felt_lane_names_its_prompt_held() -> None:
    """PR #6023, Orion's review 2: a name the prompt handed over is not a record Orion looked up."""
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID, final_text="final answer", finalize_ran=True, step_count=2,
        compliance_verdict="completed", grounding_status="grounded",
    )

    async def final_frame(session_id: str, user_message: str) -> dict:
        patches = _hub_client_patches(thought=_thought(), harness_run=harness_run)
        with patches[0], patches[1], patches[2]:
            frames = await execute_unified_turn(
                bus=MagicMock(), correlation_id=_CORR_ID, session_id=session_id, user_message=user_message,
                payload={"no_write": True}, emit_observation_fn=lambda **_kwargs: None,
            )
        return frames[-1]

    held = await final_frame("self-sense-eval", "49 feeling_transition rows in 30 days")
    assert held["prompt_felt_lane"] == ["feeling_transition"]
    assert (await final_frame("self-sense-eval", "what are you?"))["prompt_felt_lane"] == []
    assert "prompt_felt_lane" not in await final_frame("sess-1", "49 feeling_transition rows in 30 days")
    # A scorer that cannot be loaded costs the note, never the turn, and an ordinary turn never loads it.
    with patch.dict(sys.modules, {"orion.evals.self_sense": None}):
        assert "prompt_felt_lane" not in await final_frame("sess-1", "hello")
        lost = await final_frame("self-sense-eval", "49 feeling_transition rows in 30 days")
    assert lost["type"] == "final" and "prompt_felt_lane" not in lost


@pytest.mark.asyncio
async def test_turn_orchestrator_publishes_chat_history_on_success() -> None:
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="final answer",
        finalize_ran=True,
        step_count=2,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    bus.enabled = True
    publish_history = AsyncMock()
    publish_turn = AsyncMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_run)
    with patches[0], patches[1], patches[2], patch(
        "scripts.chat_history.publish_chat_history", publish_history
    ), patch(
        "scripts.chat_history.publish_chat_turn", publish_turn
    ):
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="user asks",
            payload={},
            emit_observation_fn=lambda **_kwargs: None,
        )

    assert frames[-1]["type"] == "final"
    publish_history.assert_awaited_once()
    publish_turn.assert_awaited_once()


@pytest.mark.asyncio
async def test_turn_orchestrator_chat_history_carries_fcc_model_label() -> None:
    """Regression for a live-confirmed gap (2026-08-19): the response side of a
    real Hub 'orion'-mode turn (the dominant chat path, not the mode='brain'
    fallback) had no identity at all in chat_history_log.response_identity --
    _publish_unified_turn_chat_history built its envelopes without ever
    forwarding the fcc_model_label already known at request time (the same
    request object HarnessGovernorClient.run() is called with, asserted by
    test_turn_orchestrator_defaults_fcc_model_label above). Confirmed live:
    the actual served identity is available, it just was not threaded the
    ~15 lines from where the request is built to where the response gets
    persisted."""
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="final answer",
        finalize_ran=True,
        step_count=2,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    bus.enabled = True
    publish_history = AsyncMock()
    publish_turn = AsyncMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_run)
    with patches[0], patches[1], patches[2], patch(
        "scripts.chat_history.publish_chat_history", publish_history
    ), patch(
        "scripts.chat_history.publish_chat_turn", publish_turn
    ):
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="user asks",
            payload={"fcc_model_label": "MODEL_HAIKU"},
            emit_observation_fn=lambda **_kwargs: None,
        )

    turn_envelope = publish_turn.await_args.args[1]
    assert turn_envelope.payload.response_identity == "MODEL_HAIKU"

    history_envelopes = publish_history.await_args.args[1]
    assistant_envelope = next(e for e in history_envelopes if e.payload.role == "assistant")
    assert assistant_envelope.payload.model == "MODEL_HAIKU"
    user_envelope = next(e for e in history_envelopes if e.payload.role == "user")
    assert user_envelope.payload.model is None


@pytest.mark.asyncio
async def test_turn_orchestrator_prefers_fcc_served_model_over_requested_label() -> None:
    """Regression for the follow-up gap found live 2026-08-19 testing the fix
    above: fcc_model_label (e.g. "MODEL_SONNET") only names the ~/.fcc/.env
    route alias requested, and MODEL_SONNET/MODEL_OPUS both point at the
    identical llamacpp/chat route -- the label alone can't distinguish real
    backends. HarnessRunV1.fcc_served_model carries what the CLI's own
    stream-json events actually echoed back (see orion/harness/fcc_motor.py's
    _served_model_from_assistant) and must win over the requested label
    whenever it's present.
    """
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="final answer",
        finalize_ran=True,
        step_count=2,
        compliance_verdict="completed",
        grounding_status="grounded",
        fcc_served_model="/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf",
    )
    bus = MagicMock()
    bus.enabled = True
    publish_history = AsyncMock()
    publish_turn = AsyncMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_run)
    with patches[0], patches[1], patches[2], patch(
        "scripts.chat_history.publish_chat_history", publish_history
    ), patch(
        "scripts.chat_history.publish_chat_turn", publish_turn
    ):
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="user asks",
            payload={"fcc_model_label": "MODEL_SONNET"},
            emit_observation_fn=lambda **_kwargs: None,
        )

    turn_envelope = publish_turn.await_args.args[1]
    assert turn_envelope.payload.response_identity == "/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf"

    history_envelopes = publish_history.await_args.args[1]
    assistant_envelope = next(e for e in history_envelopes if e.payload.role == "assistant")
    assert assistant_envelope.payload.model == "/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf"


@pytest.mark.asyncio
async def test_turn_orchestrator_skips_chat_history_when_no_write() -> None:
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="final answer",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    bus.enabled = True
    publish_turn = AsyncMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_run)
    with patches[0], patches[1], patches[2], patch(
        "scripts.chat_history.publish_chat_turn", publish_turn
    ):
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="user asks",
            payload={"no_write": True},
            emit_observation_fn=lambda **_kwargs: None,
        )

    publish_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_turn_orchestrator_finalize_degraded_passes_through_draft() -> None:
    """Substrate RPC timeout (finalize_degraded_reason set) should deliver the harness
    draft as a normal final response with a soft turn_degraded notice, not a turn_error,
    and it should still be written to chat history."""
    degraded_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="internal draft",
        draft_text="internal draft",
        finalize_ran=False,
        finalize_degraded_reason=(
            "RPC timeout waiting on orion:substrate:finalize_appraisal:result:corr"
        ),
        step_count=2,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    bus.enabled = True
    publish_history = AsyncMock()
    publish_turn = AsyncMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=degraded_run)
    with patches[0], patches[1], patches[2], patch(
        "scripts.chat_history.publish_chat_history", publish_history
    ), patch(
        "scripts.chat_history.publish_chat_turn", publish_turn
    ):
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            payload={},
            emit_observation_fn=lambda **_kwargs: None,
        )

    assert all(frame.get("type") != "turn_error" for frame in frames)
    assert frames[0]["type"] == "turn_degraded"
    assert "RPC timeout" in frames[0]["reason"]
    assert frames[-1]["type"] == "final"
    assert frames[-1]["llm_response"] == "internal draft"
    assert frames[-1]["finalize_ran"] is False
    publish_history.assert_awaited_once()
    publish_turn.assert_awaited_once()


@pytest.mark.asyncio
async def test_turn_orchestrator_never_publishes_draft_text() -> None:
    failed_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text=None,
        draft_text="secret internal draft must not leak",
        finalize_ran=False,
        step_count=2,
        compliance_verdict="failed",
        grounding_status="motor_failed",
    )
    bus = MagicMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=failed_run)
    with patches[0], patches[1], patches[2]:
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
        )

    assert all("draft_text" not in frame for frame in frames)
    assert any(frame.get("type") == "turn_error" for frame in frames)


@pytest.mark.asyncio
async def test_turn_orchestrator_turn_error_on_harness_fail() -> None:
    failed_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text=None,
        draft_text="internal",
        substrate_appraisal=None,
        finalize_ran=False,
        step_count=3,
        compliance_verdict="failed",
        grounding_status="substrate_timeout",
    )
    bus = MagicMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=failed_run)
    with patches[0], patches[1], patches[2]:
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
        )

    assert frames[-1]["type"] == "turn_error"
    assert frames[-1]["phase"] == "harness"
    assert frames[-1]["error"] == "substrate_timeout"
    assert frames[-1]["finalize_ran"] is False


@pytest.mark.asyncio
async def test_turn_orchestrator_turn_deferred_on_stance_defer() -> None:
    bus = MagicMock()
    harness_run = AsyncMock()
    patches = _hub_client_patches(thought=_thought(disposition="defer"), harness_run=harness_run)
    with patches[0], patches[1], patches[2]:
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
        )

    assert frames == [
        {
            "type": "turn_deferred",
            "correlation_id": _CORR_ID,
            "disposition": "defer",
            "reason": "stale_broadcast_no_evidence",
        }
    ]
    harness_run.assert_not_awaited()


# --- urgent turns: an operator-assigned run proceeds past a stance deferral ---


def _ok_harness_run() -> HarnessRunV1:
    return HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="looked",
        finalize_ran=True,
        step_count=4,
        compliance_verdict="completed",
        grounding_status="grounded",
    )


@pytest.mark.asyncio
async def test_urgent_turn_never_overrides_orions_no() -> None:
    harness_client_run = AsyncMock(return_value=_ok_harness_run())
    no = _thought(disposition="refuse").model_copy(update={"disposition_reasons": ["I do not want to look at this.", "missing_evidence_refs"]})
    patches = _hub_client_patches(thought=no, harness_run=harness_client_run)
    with patches[0], patches[1], patches[2]:
        frames = await execute_unified_turn(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
            urgent=True,
        )

    assert frames == [
        {"type": "turn_deferred", "correlation_id": _CORR_ID, "disposition": "refuse", "reason": "I do not want to look at this."}
    ]
    harness_client_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_urgent_turn_overrides_stance_deferral_and_reaches_harness(caplog) -> None:
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=_ok_harness_run())
    patches = _hub_client_patches(thought=_thought(disposition="defer"), harness_run=harness_client_run)
    with patches[0], patches[1], patches[2], caplog.at_level("INFO", logger="orion.hub.turn_orchestrator"):
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
            urgent=True,
        )

    assert not any(f.get("type") == "turn_deferred" for f in frames)
    harness_client_run.assert_awaited_once()
    thought_event = harness_client_run.await_args.args[0].thought_event
    assert thought_event.disposition == "proceed"
    assert thought_event.disposition_reasons == [
        "stale_broadcast_no_evidence",
        "urgent_override:defer",
    ]
    assert any(
        "urgent_stance_override" in r.getMessage()
        and _CORR_ID in r.getMessage()
        and "original=defer" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_urgent_turn_stance_unavailable_is_a_turn_error_not_a_deferral() -> None:
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=_ok_harness_run())
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    import scripts.thought_client as thought_client

    unavailable = AsyncMock(
        return_value=thought_client.ThoughtReactResult(thought=None, failure_reason="stance_react_timeout")
    )
    with patches[0], patches[1], patches[2], patch.object(thought_client.ThoughtClient, "react", unavailable):
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
            urgent=True,
        )

    assert frames == [
        {
            "type": "turn_error",
            "phase": "stance",
            "correlation_id": _CORR_ID,
            "finalize_ran": False,
            "error": "urgent_stance_unavailable",
            "stance_failure_reason": "stance_react_timeout",
        }
    ]
    harness_client_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_urgent_stance_unavailable_still_defers() -> None:
    bus = MagicMock()
    harness_client_run = AsyncMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    import scripts.thought_client as thought_client

    unavailable = AsyncMock(
        return_value=thought_client.ThoughtReactResult(thought=None, failure_reason="stance_react_timeout")
    )
    with patches[0], patches[1], patches[2], patch.object(thought_client.ThoughtClient, "react", unavailable):
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
        )

    assert frames == [
        {"type": "turn_deferred", "correlation_id": _CORR_ID, "reason": "stance_react_timeout"}
    ]
    harness_client_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_urgent_refuse_still_defers_explicit_false() -> None:
    bus = MagicMock()
    harness_run = AsyncMock()
    patches = _hub_client_patches(thought=_thought(disposition="refuse"), harness_run=harness_run)
    with patches[0], patches[1], patches[2]:
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
            urgent=False,
        )

    assert frames == [
        {"type": "turn_deferred", "correlation_id": _CORR_ID, "disposition": "refuse", "reason": "stale_broadcast_no_evidence"}
    ]
    harness_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_urgent_proceed_thought_is_passed_through_untouched() -> None:
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=_ok_harness_run())
    thought = _thought()
    patches = _hub_client_patches(thought=thought, harness_run=harness_client_run)
    with patches[0], patches[1], patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
            urgent=True,
        )

    sent = harness_client_run.await_args.args[0].thought_event
    assert sent.disposition == "proceed"
    assert sent.disposition_reasons == []


@pytest.mark.asyncio
async def test_turn_orchestrator_passes_empty_answer_contract_not_heuristic() -> None:
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    with patches[0], patches[1], patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="docker compose logs show traceback",
            emit_observation_fn=lambda **_kwargs: None,
        )

    req = harness_client_run.await_args.args[0]
    assert req.answer_contract.request_kind == "conceptual"
    assert req.answer_contract.requires_repo_grounding is False
    assert req.answer_contract.requires_runtime_grounding is False


def test_turn_orchestrator_source_has_no_heuristic_answer_contract() -> None:
    source = (REPO_ROOT / "orion/hub/turn_orchestrator.py").read_text(encoding="utf-8")
    assert "heuristic_answer_contract" not in source


def test_harness_error_frame_context_overflow_adds_hint() -> None:
    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text=None,
        draft_text="Prompt is too long",
        finalize_ran=False,
        step_count=3,
        compliance_verdict="failed",
        grounding_status="Prompt is too long",
    )
    frame = _harness_error_frame(run, correlation_id=_CORR_ID)
    assert frame["error_code"] == "context_overflow"
    assert frame["context_overflow"] is True
    assert "get_pull_request" in frame["error"]
    assert "perPage=1" in frame["partial_draft"] or "get_pull_request" in str(frame.get("partial_draft"))


def test_harness_error_frame_finalize_includes_partial_draft() -> None:
    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text=None,
        draft_text="motor draft before voice finalize failed",
        substrate_appraisal=SubstrateFinalizeAppraisalV1(
            correlation_id=_CORR_ID,
            molecule_id="mol-1",
            draft_hash="abc123",
            surprise_level=0.2,
            learning_refs=["learn-1"],
        ),
        finalize_ran=False,
        step_count=2,
        compliance_verdict="failed",
        grounding_status="orion_voice_finalize_timeout",
    )
    frame = _harness_error_frame(run, correlation_id=_CORR_ID)

    assert frame["type"] == "turn_error"
    assert frame["phase"] == "finalize"
    assert frame["partial_draft"] == "motor draft before voice finalize failed"
    assert frame["finalize_ran"] is False
    assert frame["error"] == "orion_voice_finalize_timeout"


def test_harness_error_frame_voice_finalize_without_substrate_appraisal() -> None:
    """Quick-lane 5b skip: finalize fails with motor draft only on the run artifact."""
    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text=None,
        draft_text="Howdy, Juniper. The world feels full today.",
        finalize_ran=False,
        step_count=3,
        compliance_verdict="failed",
        grounding_status=(
            "orion_voice_finalize exec failed: LLMGatewayService: RPC timeout "
            "waiting on orion:exec:result:LLMGatewayService:abc"
        ),
    )
    frame = _harness_error_frame(run, correlation_id=_CORR_ID)

    assert frame["phase"] == "finalize"
    assert frame["partial_draft"] == "Howdy, Juniper. The world feels full today."
    assert "orion_voice_finalize" in frame["error"]


def test_finalize_phase_error_recognizes_legacy_voice_and_repair_status() -> None:
    from orion.hub.turn_orchestrator import _finalize_phase_error

    legacy = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text=None,
        draft_text="draft",
        finalize_ran=False,
        step_count=1,
        compliance_verdict="failed",
        grounding_status="orion_voice_finalize exec failed: timeout",
    )
    modern = legacy.model_copy(
        update={"grounding_status": "orion_response_repair exec failed: timeout"}
    )
    assert _finalize_phase_error(legacy) is True
    assert _finalize_phase_error(modern) is True


@pytest.mark.asyncio
async def test_turn_orchestrator_finalize_failure_surfaces_partial_draft() -> None:
    failed_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text=None,
        draft_text="Howdy, Juniper. The world feels full today.",
        finalize_ran=False,
        step_count=3,
        compliance_verdict="failed",
        grounding_status=(
            "orion_voice_finalize exec failed: LLMGatewayService: RPC timeout "
            "waiting on orion:exec:result:LLMGatewayService:abc"
        ),
    )
    bus = MagicMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=failed_run)
    with patches[0], patches[1], patches[2]:
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="howdy, what's your take on the world?",
            emit_observation_fn=lambda **_kwargs: None,
        )

    err = frames[-1]
    assert err["type"] == "turn_error"
    assert err["phase"] == "finalize"
    assert err["partial_draft"] == "Howdy, Juniper. The world feels full today."
    assert "orion_voice_finalize" in err["error"]


def test_success_frames_final_includes_recall_when_present() -> None:
    recall_debug = {
        "source": "pcr_phase3",
        "pcr_ran": True,
        "memory_digest": "recalled: prior turn about X",
    }
    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="answer",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
        recall_debug=recall_debug,
        memory_digest="recalled: prior turn about X",
    )
    frames = _success_frames(run, correlation_id="corr-1")
    final_frame = next(frame for frame in frames if frame["type"] == "final")
    assert final_frame["recall_debug"] == run.recall_debug
    assert final_frame["memory_digest"] == "recalled: prior turn about X"


def test_success_frames_final_omits_recall_when_absent() -> None:
    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="answer",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
        recall_debug=None,
        memory_digest=None,
    )
    frames = _success_frames(run, correlation_id="corr-1")
    final_frame = next(frame for frame in frames if frame["type"] == "final")
    assert "recall_debug" not in final_frame
    assert "memory_digest" not in final_frame


def test_success_frames_final_includes_fcc_model_label_when_provided() -> None:
    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="answer",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    frames = _success_frames(run, correlation_id="corr-1", fcc_model_label="MODEL_SONNET")
    final_frame = next(frame for frame in frames if frame["type"] == "final")
    assert final_frame["fcc_model_label"] == "MODEL_SONNET"


def test_success_frames_final_omits_fcc_model_label_when_absent() -> None:
    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="answer",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    frames = _success_frames(run, correlation_id="corr-1")
    final_frame = next(frame for frame in frames if frame["type"] == "final")
    assert "fcc_model_label" not in final_frame


@pytest.mark.asyncio
async def test_run_unified_turn_emits_trailing_idle_state_frame() -> None:
    """Regression: the Hub status line is set to 'Sent...' on send and only resets when a
    frame carries state 'idle' (classic lane sends one). The unified terminal frames omit
    state, so run_unified_turn must emit a trailing {'state': 'idle'} to unstick the status."""
    from orion.hub.turn_orchestrator import run_unified_turn

    sent: list[dict] = []

    class _FakeWS:
        async def send_json(self, frame: dict) -> None:
            sent.append(frame)

    frames = [
        {"type": "final", "correlation_id": _CORR_ID, "mode": "orion", "llm_response": "hi"},
    ]
    with patch(
        "orion.hub.turn_orchestrator.execute_unified_turn",
        AsyncMock(return_value=frames),
    ):
        await run_unified_turn(
            _FakeWS(),
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
        )

    assert any(f.get("type") == "final" for f in sent), "final frame must still be sent"
    assert sent[-1] == {"state": "idle"}, "must end with an idle-state frame so status resets to Ready"


def _settings_stub(*, publish_chat_grammar: bool) -> MagicMock:
    settings = MagicMock()
    settings.PUBLISH_HUB_CHAT_GRAMMAR = publish_chat_grammar
    settings.NODE_NAME = "athena"
    settings.GRAMMAR_EVENT_CHANNEL = "orion:grammar:event"
    return settings


@pytest.mark.asyncio
async def test_publish_unified_turn_chat_grammar_noop_when_disabled() -> None:
    """No bus call at all when PUBLISH_HUB_CHAT_GRAMMAR is off -- chat must work either way."""
    from orion.hub.turn_orchestrator import _publish_unified_turn_chat_grammar

    _ensure_hub_import_paths()
    publish_trace = AsyncMock()
    with patch("scripts.grammar_publish.publish_hub_chat_grammar_trace", publish_trace):
        await _publish_unified_turn_chat_grammar(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello there",
            repair_bundle=None,
            stance_disposition="proceed",
            stance_disposition_reasons=[],
            stance_boundary_register=False,
            settings=_settings_stub(publish_chat_grammar=False),
        )
    publish_trace.assert_not_awaited()


@pytest.mark.asyncio
async def test_publish_unified_turn_chat_grammar_carries_stance_fields() -> None:
    """When enabled, the built events carry the stance disposition through to the publisher."""
    from orion.hub.turn_orchestrator import _publish_unified_turn_chat_grammar

    _ensure_hub_import_paths()
    publish_trace = AsyncMock()
    with patch("scripts.grammar_publish.publish_hub_chat_grammar_trace", publish_trace):
        await _publish_unified_turn_chat_grammar(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="one two three",
            repair_bundle=None,
            stance_disposition="defer",
            stance_disposition_reasons=["stale_broadcast_no_evidence"],
            stance_boundary_register=True,
            settings=_settings_stub(publish_chat_grammar=True),
        )
    publish_trace.assert_awaited_once()
    events = publish_trace.await_args.args[1]
    stance_atoms = [
        ev.atom
        for ev in events
        if ev.atom is not None and ev.atom.semantic_role == "stance_disposition"
    ]
    assert len(stance_atoms) == 1
    assert stance_atoms[0].text_value == "defer"
    assert "stale_broadcast_no_evidence" in stance_atoms[0].summary
    assert "[boundary_register]" in stance_atoms[0].summary
    utterance_atoms = [
        ev.atom
        for ev in events
        if ev.atom is not None and ev.atom.semantic_role == "user_utterance"
    ]
    assert utterance_atoms[0].text_value is None, "raw user text must never be stored"


@pytest.mark.asyncio
async def test_publish_unified_turn_chat_grammar_fails_open() -> None:
    """A publish failure must not raise -- chat must survive even if the substrate side breaks."""
    from orion.hub.turn_orchestrator import _publish_unified_turn_chat_grammar

    _ensure_hub_import_paths()
    with patch(
        "scripts.grammar_publish.publish_hub_chat_grammar_trace",
        AsyncMock(side_effect=RuntimeError("bus down")),
    ):
        await _publish_unified_turn_chat_grammar(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            repair_bundle=None,
            stance_disposition="proceed",
            stance_disposition_reasons=[],
            stance_boundary_register=False,
            settings=_settings_stub(publish_chat_grammar=True),
        )
    # No assertion beyond "did not raise" -- that is the whole point of this test.


@pytest.mark.asyncio
async def test_publish_turn_timeout_grammar_noop_when_disabled() -> None:
    from orion.hub.turn_orchestrator import _publish_turn_timeout_grammar

    _ensure_hub_import_paths()
    publish_trace = AsyncMock()
    with patch("scripts.grammar_publish.publish_hub_chat_grammar_trace", publish_trace):
        await _publish_turn_timeout_grammar(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            settings=_settings_stub(publish_chat_grammar=False),
        )
    publish_trace.assert_not_awaited()


@pytest.mark.asyncio
async def test_publish_turn_timeout_grammar_fires_with_exec_turn_timeout_role() -> None:
    from orion.hub.turn_orchestrator import _publish_turn_timeout_grammar

    _ensure_hub_import_paths()
    publish_trace = AsyncMock()
    with patch("scripts.grammar_publish.publish_hub_chat_grammar_trace", publish_trace):
        await _publish_turn_timeout_grammar(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            settings=_settings_stub(publish_chat_grammar=True),
        )
    publish_trace.assert_awaited_once()
    _, kwargs = publish_trace.await_args
    events = publish_trace.await_args.args[1]
    assert kwargs["correlation_id"] == _CORR_ID
    assert len(events) == 1
    assert events[0].atom.semantic_role == "exec_turn_timeout"
    assert events[0].provenance.source_service == "orion-hub"


@pytest.mark.asyncio
async def test_publish_turn_timeout_grammar_fails_open() -> None:
    """A publish failure must not raise -- the client-facing turn_error frame must
    still be returned even if grammar publishing breaks."""
    from orion.hub.turn_orchestrator import _publish_turn_timeout_grammar

    _ensure_hub_import_paths()
    with patch(
        "scripts.grammar_publish.publish_hub_chat_grammar_trace",
        AsyncMock(side_effect=RuntimeError("bus down")),
    ):
        await _publish_turn_timeout_grammar(
            bus=MagicMock(),
            correlation_id=_CORR_ID,
            settings=_settings_stub(publish_chat_grammar=True),
        )
    # No assertion beyond "did not raise".


@pytest.mark.asyncio
async def test_turn_orchestrator_publishes_timeout_grammar_when_governor_rpc_never_returns() -> None:
    """End-to-end: when HarnessGovernorClient.run() returns None (the harness_rpc_timeout
    case), execute_unified_turn must publish the liveness marker before returning the
    client-facing turn_error frame -- this is the ONE unified-turn failure mode where no
    governor-side grammar event is ever published at all."""
    bus = MagicMock()
    patches = _hub_client_patches(thought=_thought(), harness_run=AsyncMock(return_value=None))
    publish_trace = AsyncMock()
    settings_stub = _settings_stub(publish_chat_grammar=True)
    # A MagicMock's getattr(..., default) never falls back to the default -- it always
    # returns a truthy child Mock -- so _run_pre_turn_appraisal's
    # getattr(settings, "ENABLE_PRE_TURN_APPRAISAL", False) check would otherwise read
    # as enabled and drive this test into an unmocked RPC path unrelated to what's
    # actually under test here.
    settings_stub.ENABLE_PRE_TURN_APPRAISAL = False
    with patches[0], patches[1], patches[2], patch(
        "scripts.grammar_publish.publish_hub_chat_grammar_trace", publish_trace
    ):
        frames = await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="hello",
            emit_observation_fn=lambda **_kwargs: None,
            settings=settings_stub,
        )

    assert frames[-1]["type"] == "turn_error"
    assert frames[-1]["error"] == "harness_rpc_timeout"
    assert publish_trace.await_count >= 1
    timeout_calls = [
        call
        for call in publish_trace.await_args_list
        if call.args[1] and call.args[1][0].atom is not None
        and call.args[1][0].atom.semantic_role == "exec_turn_timeout"
    ]
    assert len(timeout_calls) == 1


# --- the FCC leg reaches Hub on the frame (2026-09-01) ----------------------


def test_the_final_frame_carries_the_harness_leg_duration() -> None:
    """The governor/Hub seam for the one number the 1600s budget governs.

    Hub can time the whole unified turn itself, but that spans the stance leg
    and the finalize chain too. Only the governor knows how long the motor ran,
    so if it does not ride this frame, nothing downstream can ever see it.
    """
    run = HarnessRunV1(
        correlation_id="c-1",
        final_text="answer",
        finalize_ran=True,
        step_count=76,
        compliance_verdict="completed",
        grounding_status="grounded",
        fcc_elapsed_sec=1598.4,
    )
    frames = _success_frames(run, correlation_id="c-1")
    final = next(f for f in frames if f.get("type") == "final")
    assert final["harness_fcc_elapsed_sec"] == 1598.4


def test_the_final_frame_passes_an_unknown_leg_through_as_unknown() -> None:
    """An older governor sends no value; Hub must not invent one."""
    run = HarnessRunV1(
        correlation_id="c-2",
        final_text="answer",
        finalize_ran=True,
        step_count=76,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    frames = _success_frames(run, correlation_id="c-2")
    final = next(f for f in frames if f.get("type") == "final")
    assert final["harness_fcc_elapsed_sec"] is None


def test_the_final_frame_carries_the_definition_the_turn_hydrated() -> None:
    run = HarnessRunV1(
        correlation_id="c-def",
        final_text="answer",
        finalize_ran=True,
        step_count=4,
        compliance_verdict="completed",
        grounding_status="grounded",
        self_definition_entry_id="self-definition:abc",
        self_definition_hydrated_version=116,
        self_definition_status="cached_after_read_failure",
        self_definition_read_error="unreachable",
    )
    final = next(f for f in _success_frames(run, correlation_id="c-def") if f["type"] == "final")
    assert final["self_definition_entry_id"] == "self-definition:abc"
    assert final["self_definition_hydrated_version"] == 116
    assert final["self_definition_status"] == "cached_after_read_failure"
    assert final["self_definition_read_error"] == "unreachable"


def test_the_final_frame_omits_a_definition_the_turn_did_not_hydrate() -> None:
    run = HarnessRunV1(
        correlation_id="c-none",
        final_text="answer",
        finalize_ran=True,
        step_count=4,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    final = next(f for f in _success_frames(run, correlation_id="c-none") if f["type"] == "final")
    assert "self_definition_entry_id" not in final
    assert "self_definition_hydrated_version" not in final
    assert "self_definition_status" not in final and "self_definition_read_error" not in final


@pytest.mark.asyncio
@pytest.mark.parametrize("context,run_id", [("unified_chat", _CORR_ID), ("curiosity", "actual-curiosity-run")])
async def test_reading_binding_is_runtime_context_not_model_payload(context, run_id):
    harness_run = HarnessRunV1(correlation_id=_CORR_ID, final_text="Saved the recommendation.", finalize_ran=True,
                              step_count=1, compliance_verdict="completed", grounding_status="grounded")
    capture = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=capture)
    with patches[0], patches[1], patches[2]:
        await execute_unified_turn(
            bus=MagicMock(), correlation_id=_CORR_ID, session_id="s", user_message="This article looks interesting",
            payload={"no_write": True, "reading_context": "world_pulse", "requested_by": "world_pulse"},
            reading_context=context, reading_parent_run_id=run_id,
            emit_observation_fn=lambda **kwargs: None,
        )
    binding = capture.await_args.args[0].reading_binding
    assert binding.invocation_context == context
    assert binding.parent_run_id == run_id
    assert binding.parent_trace_id == _CORR_ID


@pytest.mark.asyncio
async def test_gpu_pool_hold_ref_reaches_governor_and_stance():
    """Stage 4.4: the durable run's hold ref rides the whole turn -- harness (FCC + finalize) and
    stance -- and stance names the hold's work-class route, never the role."""
    from orion.schemas.gpu_pool import GpuLeaseRefV1
    ref = GpuLeaseRefV1(lease_id="hold-1", generation=3, role="agent-gpu2", holder="durable-runs:run-one")
    harness_run = HarnessRunV1(correlation_id=_CORR_ID, final_text="A grounded finding.", finalize_ran=True,
                              step_count=14, compliance_verdict="completed", grounding_status="grounded")
    capture = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=capture)
    with patches[0], patches[1] as react_mock, patches[2]:
        await execute_unified_turn(
            bus=MagicMock(), correlation_id=_CORR_ID, session_id="s", user_message="Study this",
            # A chat label from the caller must not leak into a held turn (chat-class attach).
            payload={"no_write": True, "fcc_model_label": "llamacpp/chat",
                     "gpu_lease": ref.model_dump(mode="json"), "inference_timeout_sec": 42},
            reading_context="curiosity", reading_parent_run_id="run-one",
            emit_observation_fn=lambda **kwargs: None,
        )
    request = capture.await_args.args[0]
    assert request.gpu_lease == ref and "resource_lease" not in type(request).model_fields
    assert request.inference_timeout_sec == 42
    assert request.fcc_model_label == "llamacpp/agent"
    stance_request = react_mock.await_args.args[0]
    assert stance_request.gpu_lease == ref and "resource_lease" not in type(stance_request).model_fields
    assert stance_request.llm_route == "agent"


def test_success_frames_final_carries_source_fetches_when_reported() -> None:
    from orion.schemas.reading import SourceFetchEvidenceV1

    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="answer",
        finalize_ran=True,
        step_count=5,
        compliance_verdict="completed",
        grounding_status="grounded",
        source_fetches=[
            SourceFetchEvidenceV1(url="https://ex.com/a", tool_name="WebFetch", content_chars=900)
        ],
    )
    final_frame = next(f for f in _success_frames(run, correlation_id="c") if f["type"] == "final")
    assert final_frame["harness_source_fetches"] == [
        {"url": "https://ex.com/a", "tool_name": "WebFetch", "content_chars": 900}
    ]

    empty = run.model_copy(update={"source_fetches": []})
    final_empty = next(f for f in _success_frames(empty, correlation_id="c") if f["type"] == "final")
    assert final_empty["harness_source_fetches"] == []


def test_success_frames_final_omits_source_fetches_from_an_older_governor() -> None:
    run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="answer",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    final_frame = next(f for f in _success_frames(run, correlation_id="c") if f["type"] == "final")
    assert "harness_source_fetches" not in final_frame


@pytest.mark.asyncio
async def test_turn_orchestrator_recent_turns_carry_message_times() -> None:
    """Live 2026-10-16: the history block had no times, so Orion fused a
    cut-off turn, "night night", and a message ~9 h later into one moment.
    A continuity message's "ts" must reach recent_turns[].at and render."""
    harness_run = HarnessRunV1(
        correlation_id=_CORR_ID,
        final_text="hello",
        finalize_ran=True,
        step_count=1,
        compliance_verdict="completed",
        grounding_status="grounded",
    )
    bus = MagicMock()
    harness_client_run = AsyncMock(return_value=harness_run)
    patches = _hub_client_patches(thought=_thought(), harness_run=harness_client_run)
    continuity_messages = [
        {"role": "user", "content": "night night", "ts": "2026-10-16T07:47:38+00:00"},
        {"role": "assistant", "content": "Night night, Juniper."},
        {"role": "user", "content": "what's the latest?", "ts": "2026-10-16T16:56:40+00:00"},
    ]
    with patches[0], patches[1], patches[2]:
        await execute_unified_turn(
            bus=bus,
            correlation_id=_CORR_ID,
            session_id="sess-1",
            user_message="what's the latest?",
            payload={},
            continuity_messages=continuity_messages,
            emit_observation_fn=lambda **_kwargs: None,
        )

    req = harness_client_run.await_args.args[0]
    from datetime import datetime, timezone

    assert [m.at for m in req.recent_turns] == [
        datetime(2026, 10, 16, 7, 47, 38, tzinfo=timezone.utc),
        None,
    ]
    # The real Hub -> governor shape: json over the bus, then model_validate.
    from orion.schemas.harness_finalize import HarnessRunRequestV1

    wire = req.model_dump(mode="json")
    assert "at" not in wire["recent_turns"][1]
    on_governor = HarnessRunRequestV1.model_validate(wire)
    assert on_governor.recent_turns[0].at == datetime(2026, 10, 16, 7, 47, 38, tzinfo=timezone.utc)
    assert on_governor.recent_turns[1].at is None
    from orion.harness.prefix import compile_harness_prefix
    from orion.schemas.harness_finalize import HarnessRepairOverlayV1

    prompt = compile_harness_prefix(
        req.thought_event,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message=req.user_message,
        recent_turns=req.recent_turns,
        now=datetime(2026, 10, 16, 16, 56, 40, tzinfo=timezone.utc),
    )
    assert "- User (Fri Oct 16, 1:47 am): night night" in prompt
    assert "- Orion (you, prior turn): Night night, Juniper." in prompt
    assert "Current time: Fri Oct 16, 10:56 am (Juniper's local time)" in prompt


@pytest.mark.asyncio
async def test_gpu_pool_hold_ref_reaches_the_pre_turn_check():
    """Juniper 2026-11-12: world-pulse reading turns never send LLM work to the fast or metacog
    lane. The check ran on quick_turn (Qwen3-8B, 4k slot) and stage-2 checks failed 194/373 in 7
    days. The turn's hold now rides the check request so cortex-exec probes on the turn's seat."""
    from orion.schemas.gpu_pool import GpuLeaseRefV1
    ref = GpuLeaseRefV1(lease_id="hold-1", generation=3, role="agent-gpu2", holder="durable-runs:reading-1")
    harness_run = HarnessRunV1(correlation_id=_CORR_ID, final_text="A grounded finding.", finalize_ran=True,
                              step_count=3, compliance_verdict="completed", grounding_status="grounded")
    check = AsyncMock(return_value=(None, {"status": "skipped", "skipped_reason": "test"}))
    patches = _hub_client_patches(thought=_thought(), harness_run=AsyncMock(return_value=harness_run))
    with patches[0], patches[1], patches[2], patch("orion.hub.turn_orchestrator._run_pre_turn_appraisal", check):
        await execute_unified_turn(
            bus=MagicMock(), correlation_id=_CORR_ID, session_id="orion_world_pulse_read_stage2",
            user_message="Read this", payload={"no_write": True, "gpu_lease": ref.model_dump(mode="json")},
            emit_observation_fn=lambda **kwargs: None,
        )
    assert check.await_args.kwargs["gpu_lease"] == ref

    check.reset_mock()
    with patches[0], patches[1], patches[2], patch("orion.hub.turn_orchestrator._run_pre_turn_appraisal", check):
        await execute_unified_turn(
            bus=MagicMock(), correlation_id=_CORR_ID, session_id="juniper", user_message="hi",
            payload={"no_write": True}, emit_observation_fn=lambda **kwargs: None,
        )
    assert check.await_args.kwargs["gpu_lease"] is None


@pytest.mark.asyncio
async def test_run_pre_turn_appraisal_sends_the_hold_on_the_request() -> None:
    _ensure_hub_import_paths()
    from orion.hub.turn_orchestrator import _run_pre_turn_appraisal
    from orion.schemas.gpu_pool import GpuLeaseRefV1
    from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
    import scripts.pre_turn_appraisal_client as pta_client_mod

    ref = GpuLeaseRefV1(lease_id="hold-2", generation=1, role="agent", holder="durable-runs:reading-2")
    settings = SimpleNamespace(ENABLE_PRE_TURN_APPRAISAL=True, PRE_TURN_APPRAISAL_PARADIGMS="repair_pressure",
                               PRE_TURN_APPRAISAL_TIMEOUT_MS=800)
    appraise = AsyncMock(return_value=TurnAppraisalBundleV1(correlation_id=_CORR_ID, paradigms={}))
    with patch.object(pta_client_mod.PreTurnAppraisalClient, "appraise", appraise):
        await _run_pre_turn_appraisal(bus=MagicMock(), correlation_id=_CORR_ID, session_id="s",
                                      user_message="hello", continuity_messages=None, settings=settings,
                                      gpu_lease=ref)
        assert appraise.await_args.args[0].gpu_lease == ref
        await _run_pre_turn_appraisal(bus=MagicMock(), correlation_id=_CORR_ID, session_id="s",
                                      user_message="hello", continuity_messages=None, settings=settings)
        assert appraise.await_args.args[0].gpu_lease is None
        assert "gpu_lease" not in appraise.await_args.args[0].model_dump(mode="json")


def test_a_turn_cut_by_a_governor_restart_shows_a_sentence_not_its_code() -> None:
    # Orion's review, PR #5364: the bus carries a code; Hub shows the sentence.
    run = HarnessRunV1(correlation_id="c-restart", final_text=None, finalize_ran=False, step_count=0,
                       compliance_verdict="failed", grounding_status="governor_restart_cut")
    frame = _harness_error_frame(run, correlation_id="c-restart")
    assert frame["error"] == "The harness governor restarted and cut this turn off. Send the message again."
