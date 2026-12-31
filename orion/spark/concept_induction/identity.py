from __future__ import annotations

import hashlib
import re
from datetime import timezone
from typing import Any, Dict, Optional

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.core.schemas.drives import ArtifactProvenance, IdentitySnapshotV1

from .dossier import build_evidence_items, build_source_event_ref, extract_trace_id, extract_turn_id

SELF_SUBJECT = "orion"
USER_SUBJECT = "juniper"
RELATIONSHIP_SUBJECT = "relationship"
WORLD_FALLBACK_SUBJECT = "world:external-fallback"


def _slug(value: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")
    return norm or "unknown"


def _payload_dict(payload: Any) -> Dict[str, Any]:
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump()
    return payload if isinstance(payload, dict) else {}


def _source_name(env: BaseEnvelope) -> str:
    return (getattr(env.source, "name", None) or "").strip().lower()


def infer_external_subject(env: BaseEnvelope, intake_channel: str) -> str:
    payload = _payload_dict(env.payload)
    for key in ("service", "service_name", "component", "component_name", "subsystem"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return f"service:{_slug(value)}"

    tool_value = payload.get("tool_name") or payload.get("tool") or payload.get("tool_id") or payload.get("verb")
    if isinstance(tool_value, str) and tool_value.strip():
        return f"tooling:{_slug(tool_value)}"

    channel = (intake_channel or "").lower()
    source_name = _source_name(env)
    if "telemetry" in channel or env.kind.endswith("telemetry") or "telemetry" in source_name:
        return "telemetry"
    if any(token in channel for token in ("system", "hardware", "equilibrium", "infra")):
        return "infra"
    if source_name:
        return f"service:{_slug(source_name)}"
    return WORLD_FALLBACK_SUBJECT


def stored_speaker(payload: dict[str, Any]) -> Any:
    """``speaker`` of an event that is about that speaker. On a chat turn (prompt and response) it only says who typed
    the prompt (orion/schemas/said.py); the turn is still about the relationship."""
    is_turn = isinstance(payload.get("prompt"), str) and isinstance(payload.get("response"), str)
    return None if is_turn else payload.get("speaker")


def resolve_subject_identity(env: BaseEnvelope, intake_channel: str) -> str:
    payload = _payload_dict(env.payload)
    explicit = payload.get("subject") or payload.get("entity_id")
    if isinstance(explicit, str) and explicit.strip():
        norm = explicit.strip().lower()
        if norm in {SELF_SUBJECT, USER_SUBJECT, RELATIONSHIP_SUBJECT}:
            return norm
        if norm == "world":
            return infer_external_subject(env, intake_channel)
        if norm.startswith("service:"):
            return f"service:{_slug(norm.split(':', 1)[1])}"
        if norm.startswith("tooling:"):
            return f"tooling:{_slug(norm.split(':', 1)[1])}"
        if norm in {"infra", "telemetry"}:
            return norm

    ch = (intake_channel or "").lower()
    user = payload.get("user") or stored_speaker(payload)
    role = payload.get("role")
    if isinstance(user, str) and user.lower().startswith("juniper"):
        return USER_SUBJECT
    # Dyadic chat turns (Hub WS/HTTP, GPT log, etc.) are relationship-scoped: drives/tensions must
    # land on `relationship` so Graph autonomy + Hub cards match what chat_stance queries.
    if any(tok in ch for tok in ("chat:history", "chat:gpt", "chat:social")):
        if isinstance(payload.get("prompt"), str) and isinstance(payload.get("response"), str):
            return RELATIONSHIP_SUBJECT
    role_norm = str(role or "").strip().lower()
    if role_norm == "assistant":
        return SELF_SUBJECT
    # Avoid classifying Hub as "self": source names like "orion-hub" contain "orion" but are not
    # the assistant agent identity for autonomy graph keys.
    source_name = _source_name(env)
    if "orion" in source_name and "hub" not in source_name:
        return SELF_SUBJECT
    if any(token in ch for token in ("telemetry", "system", "hardware", "infra")):
        return infer_external_subject(env, intake_channel)
    return RELATIONSHIP_SUBJECT


def model_layer_for_subject(subject: str) -> str:
    if subject == SELF_SUBJECT:
        return "self-model"
    if subject == USER_SUBJECT:
        return "user-model"
    if subject == RELATIONSHIP_SUBJECT:
        return "relationship-model"
    return "world-model"


def entity_id_for_subject(subject: str, model_layer: str) -> str:
    if model_layer == "self-model":
        return "self:orion"
    if model_layer == "user-model":
        return f"user:{_slug(subject)}"
    if model_layer == "relationship-model":
        return "relationship:orion|juniper"
    if subject == WORLD_FALLBACK_SUBJECT:
        return "world:fallback:external-unknown"
    return f"world:{subject}"


def anchor_strategy_for_subject(subject: str, model_layer: str) -> str:
    if model_layer != "world-model":
        return "canonical-subject"
    if subject == WORLD_FALLBACK_SUBJECT:
        return "explicit-world-fallback"
    return "concrete-world-entity"


def _artifact_id(subject: str, correlation_id: str | None, suffix: str) -> str:
    base = f"{subject}|{correlation_id or 'na'}|{suffix}"
    return f"{suffix}-{hashlib.sha256(base.encode('utf-8')).hexdigest()[:16]}"


def build_identity_snapshot(
    *,
    env: BaseEnvelope,
    intake_channel: str,
    subject: str,
    model_layer: str,
    entity_id: str,
    confidence: float = 0.72,
) -> IdentitySnapshotV1:
    """Build a subject-anchoring snapshot for this turn.

    Decoupled from `DriveStateV1` 2026-07-30 (drive-pressure system deletion,
    orion/sentience_striving_program/README.md sec8): this function's real
    content -- subject/model_layer/entity_id anchoring via
    `anchor_strategy_for_subject` -- never depended on drive pressures, it
    only borrowed `DriveStateV1` as a convenient carrier for provenance/
    correlation fields shared with the now-deleted drive-tick machinery.
    `drive_pressures` is set to `{}`: nothing computes drive pressures
    anymore, and fabricating a non-empty value here would be exactly the
    empty-shell-cognition failure mode this deletion was meant to remove.
    """
    ts = env.created_at if env.created_at.tzinfo else env.created_at.replace(tzinfo=timezone.utc)
    trace_id = extract_trace_id(env)
    turn_id = extract_turn_id(env)
    correlation_id = str(env.correlation_id) if env.correlation_id else None
    source_event_ref = build_source_event_ref(env, intake_channel)
    evidence_items = build_evidence_items(env, intake_channel, None)
    anchor_strategy = anchor_strategy_for_subject(subject, model_layer)
    summary = f"{subject} anchored as {entity_id} in {model_layer}"
    return IdentitySnapshotV1(
        artifact_id=_artifact_id(subject, correlation_id, "identity-snapshot"),
        subject=subject,
        model_layer=model_layer,
        entity_id=entity_id,
        kind="memory.identity.snapshot.v1",
        ts=ts,
        confidence=confidence,
        correlation_id=correlation_id,
        trace_id=trace_id,
        turn_id=turn_id,
        provenance=ArtifactProvenance(
            intake_channel=intake_channel,
            correlation_id=correlation_id,
            trace_id=trace_id,
            turn_id=turn_id,
            evidence_summary=evidence_items[0].summary if evidence_items else None,
            source_event_refs=[source_event_ref],
            evidence_items=evidence_items,
        ),
        related_nodes=[f"subject:{subject}"],
        anchor_strategy=anchor_strategy,
        summary=summary,
        source_event_refs=[source_event_ref],
        evidence_items=evidence_items,
        tension_kinds=[],
        drive_pressures={},
    )
