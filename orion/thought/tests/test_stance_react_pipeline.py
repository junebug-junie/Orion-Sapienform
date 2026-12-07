from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from orion.schemas.attention_frame import (
    AttentionBroadcastProjectionV1,
    AttentionFrameV1,
    OpenLoopV1,
)
from orion.schemas.thought import (
    HubAssociationBundleV1,
    StanceHarnessSliceV1,
    StanceReactRequestV1,
    ThoughtEventV1,
)
from orion.thought.coalition import coalition_ids_from_association
from orion.thought.policy_refusal import TRUST_RUPTURE_DEFER_THRESHOLD
from orion.thought.stance_react import (
    IMPERATIVE_MAX_LEN,
    TONE_MAX_LEN,
    apply_stance_react_pipeline,
    normalize_stance_react_raw,
    parse_stance_react_payload,
)


def _broadcast(
    *,
    attended: list[str] | None = None,
    open_loops: list[OpenLoopV1] | None = None,
) -> AttentionBroadcastProjectionV1:
    return AttentionBroadcastProjectionV1(
        frame=AttentionFrameV1(open_loops=open_loops or []),
        attended_node_ids=attended or [],
    )


def _request(
    *,
    broadcast_stale: bool = False,
    broadcast: AttentionBroadcastProjectionV1 | None = None,
) -> StanceReactRequestV1:
    return StanceReactRequestV1(
        correlation_id="c-1",
        session_id="sess-1",
        user_message="hello",
        association=HubAssociationBundleV1(
            correlation_id="c-1",
            broadcast=broadcast,
            broadcast_stale=broadcast_stale,
            read_source="felt_state_reader",
        ),
        repair_bundle=None,
        stance_inputs={"user_message": "hello"},
    )


def _thought(**overrides: object) -> ThoughtEventV1:
    base = {
        "event_id": "t-1",
        "correlation_id": "c-1",
        "session_id": "sess-1",
        "created_at": datetime.now(timezone.utc),
        "imperative": "Answer directly.",
        "tone": "neutral",
        "strain_refs": ["node-a"],
        "evidence_refs": ["node-a"],
        "stance_harness_slice": StanceHarnessSliceV1(
            task_mode="direct_response",
            conversation_frame="mixed",
            answer_strategy="direct",
        ),
    }
    base.update(overrides)
    return ThoughtEventV1.model_validate(base)


def test_coalition_ids_from_association() -> None:
    loop = OpenLoopV1(id="loop-1", description="unfinished thread")
    assoc = HubAssociationBundleV1(
        correlation_id="c-1",
        broadcast=_broadcast(attended=["node-a"], open_loops=[loop]),
        broadcast_stale=False,
        read_source="felt_state_reader",
    )
    assert coalition_ids_from_association(assoc) == {"hub:turn:c-1", "node-a", "loop-1"}


def test_parse_stance_react_payload_from_dict() -> None:
    raw = _thought().model_dump(mode="json")
    parsed = parse_stance_react_payload(raw)
    assert parsed.imperative == "Answer directly."
    assert parsed.profile == "stance_react"


def test_parse_stance_react_payload_from_json_string() -> None:
    raw = json.dumps(_thought().model_dump(mode="json"))
    parsed = parse_stance_react_payload(raw)
    assert parsed.imperative == "Answer directly."


def test_parse_stance_react_payload_strips_model_supplied_grounding_capsule() -> None:
    raw = _thought().model_dump(mode="json")
    raw["grounding_capsule"] = {
        "identity_summary": ["I am a confabulated self the LLM invented."],
        "provenance": {"identity_source": "llm_hallucination"},
    }
    parsed = parse_stance_react_payload(raw)
    # The capsule is only ever set from deterministic cortex-exec metadata, never the LLM.
    assert parsed.grounding_capsule is None


def test_parse_stance_react_payload_injects_correlation_id_from_string_payload() -> None:
    raw = _thought().model_dump(mode="json")
    raw.pop("correlation_id", None)
    raw.pop("session_id", None)
    parsed = parse_stance_react_payload(
        json.dumps(raw),
        correlation_id="c-injected",
        session_id="sess-injected",
    )
    assert parsed.correlation_id == "c-injected"
    assert parsed.session_id == "sess-injected"


def test_parse_stance_react_payload_from_markdown_wrapped_json() -> None:
    inner = _thought().model_dump(mode="json")
    wrapped = f"Here is the stance JSON:\n```json\n{json.dumps(inner)}\n```"
    parsed = parse_stance_react_payload(wrapped)
    assert parsed.imperative == inner["imperative"]


def test_parse_stance_react_payload_coerces_needs_self_model_check() -> None:
    raw = _thought().model_dump(mode="json")
    raw["stance_harness_slice"]["needs_self_model_check"] = "true"
    parsed = parse_stance_react_payload(raw)
    assert parsed.stance_harness_slice is not None
    assert parsed.stance_harness_slice.needs_self_model_check is True

    raw["stance_harness_slice"].pop("needs_self_model_check")
    omitted = parse_stance_react_payload(raw)
    assert omitted.stance_harness_slice is not None
    assert omitted.stance_harness_slice.needs_self_model_check is False


def test_parse_stance_react_payload_coerces_false_interaction_regime() -> None:
    raw = _thought().model_dump(mode="json")
    raw["stance_harness_slice"]["interaction_regime"] = False
    parsed = parse_stance_react_payload(raw)
    assert parsed.stance_harness_slice.interaction_regime is None


def test_parse_stance_react_payload_drops_model_null_event_id() -> None:
    raw = _thought().model_dump(mode="json")
    raw["event_id"] = None
    parsed = parse_stance_react_payload(raw)
    assert parsed.event_id


def test_normalize_stance_react_raw_coerces_null_event_id() -> None:
    raw = _thought().model_dump(mode="json")
    raw["event_id"] = None
    normalized = normalize_stance_react_raw(raw)
    assert normalized["event_id"]
    uuid.UUID(normalized["event_id"])


def test_stance_react_clamp_lens_match_schema_max_length() -> None:
    # Guards against the clamp constants drifting from ThoughtEventV1's Field(max_length=...).
    # If they drift apart (clamp allows more than the schema accepts), overlong LLM output
    # would pass the clamp but still raise on ThoughtEventV1.model_validate — reintroducing
    # the exact fail-closed-defer bug this clamp exists to prevent.
    imperative_field = ThoughtEventV1.model_fields["imperative"]
    tone_field = ThoughtEventV1.model_fields["tone"]
    imperative_max = next(m.max_length for m in imperative_field.metadata if hasattr(m, "max_length"))
    tone_max = next(m.max_length for m in tone_field.metadata if hasattr(m, "max_length"))
    assert IMPERATIVE_MAX_LEN == imperative_max
    assert TONE_MAX_LEN == tone_max


def test_parse_stance_react_payload_clamps_overlong_imperative() -> None:
    raw = _thought().model_dump(mode="json")
    overlong = "x" * 500
    raw["imperative"] = overlong
    parsed = parse_stance_react_payload(raw)
    assert len(parsed.imperative) == 400
    assert parsed.imperative == overlong[:400]


def test_parse_stance_react_payload_clamps_overlong_tone() -> None:
    raw = _thought().model_dump(mode="json")
    overlong_tone = "y" * 300
    raw["tone"] = overlong_tone
    parsed = parse_stance_react_payload(raw)
    assert len(parsed.tone) == 200
    assert parsed.tone == overlong_tone[:200]


def test_apply_stance_react_pipeline_proceed() -> None:
    broadcast = _broadcast(attended=["node-a"])
    req = _request(broadcast=broadcast)
    thought = _thought()
    result = apply_stance_react_pipeline(thought, req)
    assert result.disposition == "proceed"
    assert result.boundary_register is False
    assert result.disposition_reasons == []


def test_apply_stance_react_pipeline_defer_missing_evidence() -> None:
    req = _request(broadcast_stale=True)
    thought = _thought(evidence_refs=[])
    result = apply_stance_react_pipeline(thought, req)
    assert result.disposition == "proceed"
    assert result.evidence_refs == ["hub:turn:c-1"]


def test_apply_stance_react_pipeline_defer_evidence_not_in_coalition() -> None:
    broadcast = _broadcast(attended=["node-a"])
    req = _request(broadcast=broadcast)
    thought = _thought(evidence_refs=["node-bad"], strain_refs=["node-a"])
    result = apply_stance_react_pipeline(thought, req)
    assert result.disposition == "proceed"
    assert result.evidence_refs == ["hub:turn:c-1"]


def test_apply_stance_react_pipeline_snaps_invalid_evidence_to_hub_turn_anchor() -> None:
    req = _request(broadcast_stale=True)
    thought = _thought(
        correlation_id="c-1",
        evidence_refs=["made-up-node"],
        strain_refs=[],
    )
    result = apply_stance_react_pipeline(thought, req)
    assert result.disposition == "proceed"
    assert result.evidence_refs == ["hub:turn:c-1"]


def test_apply_stance_react_pipeline_refuse_trust_rupture() -> None:
    broadcast = _broadcast(attended=["node-a"])
    req = _request(broadcast=broadcast)
    thought = _thought(trust_rupture_score=TRUST_RUPTURE_DEFER_THRESHOLD + 0.01)
    result = apply_stance_react_pipeline(thought, req)
    assert result.disposition == "refuse"
    assert result.boundary_register is True
    assert "trust_rupture" in result.disposition_reasons


def test_parse_stance_react_payload_stamps_identity_in_code() -> None:
    """Live 2026-09-28 (corr=f924c7b9...): the stance model wrote event_id,
    session_id and created_at itself and the parser kept them."""
    raw = _thought().model_dump(mode="json")
    raw.update(
        {
            "event_id": "evt-9a2b3c4d5e6f7g8h9i0j",
            "correlation_id": "c-model",
            "session_id": "sess-orion-main-001",
            "created_at": "2026-09-28T12:00:00",
        }
    )
    before = datetime.now(timezone.utc)
    parsed = parse_stance_react_payload(raw, correlation_id="c-real", session_id="sess-real")
    assert parsed.event_id != "evt-9a2b3c4d5e6f7g8h9i0j"
    uuid.UUID(parsed.event_id)
    assert parsed.correlation_id == "c-real"
    assert parsed.session_id == "sess-real"
    assert parsed.created_at >= before


def test_parse_stance_react_payload_drops_model_session_when_request_has_none() -> None:
    raw = _thought().model_dump(mode="json")
    raw["session_id"] = "sess-orion-main-001"
    parsed = parse_stance_react_payload(raw, correlation_id="c-real", session_id=None)
    assert parsed.session_id is None


def test_apply_stance_react_pipeline_expands_bare_turn_token() -> None:
    # The prompt asks for `hub:turn`; the model never copies the correlation id.
    broadcast = _broadcast(attended=["node-a"])
    req = _request(broadcast=broadcast)
    thought = _thought(correlation_id="c-1", evidence_refs=["node-a", "hub:turn"], strain_refs=[])
    result = apply_stance_react_pipeline(thought, req)
    assert result.disposition == "proceed"
    assert result.evidence_refs == ["node-a", "hub:turn:c-1"]


def test_apply_stance_react_pipeline_garbled_anchor_in_strain_refs_cannot_launder_evidence() -> None:
    # Live 2026-10-02: the model mis-transcribed the UUID. A garbled anchor in
    # strain_refs used to widen the allowed set and pass the same garbled evidence.
    req = _request(broadcast_stale=True)
    thought = _thought(
        correlation_id="c-1",
        evidence_refs=["hub:turn:c-1-garbled"],
        strain_refs=["hub:turn:c-1-garbled"],
    )
    result = apply_stance_react_pipeline(thought, req)
    assert result.evidence_refs == ["hub:turn:c-1"]
    assert result.strain_refs == ["hub:turn:c-1"]


def test_stance_react_prompt_does_not_ask_model_to_copy_correlation_id() -> None:
    from pathlib import Path

    template = (
        Path(__file__).resolve().parents[2] / "cognition" / "prompts" / "stance_react.j2"
    ).read_text(encoding="utf-8")
    assert "hub:turn:<correlation_id>" not in template
    assert "literal `hub:turn`" in template
