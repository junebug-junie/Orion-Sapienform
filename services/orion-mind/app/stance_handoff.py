"""Mind stance handoff step — ChatStanceBrief-compatible payload."""

from __future__ import annotations

import json
import time
from typing import Any

from orion.mind.synthesis_v1 import ActiveCognitiveFrontierV1, SemanticSynthesisV1
from orion.mind.validation import validate_merged_stance_brief_optional
from orion.schemas.thought import coerce_needs_self_model_check, coerce_stance_flag

from .evidence import MindEvidencePackV1
from .llm_client import MindLLMClientProtocol
from .llm_context import MindLLMRequestContext
from .phase_telemetry import MindPhaseTelemetry, utc_now_iso

_VALID_CONVERSATION_FRAMES: frozenset[str] = frozenset(
    {
        "technical",
        "planning",
        "reflective",
        "playful_relational",
        "identity_emergence",
        "mixed",
    }
)
_VALID_TASK_MODES: frozenset[str] = frozenset(
    {
        "direct_response",
        "triage",
        "technical_collaboration",
        "identity_dialogue",
        "reflective_dialogue",
        "playful_exchange",
        "mixed",
    }
)
_VALID_IDENTITY_SALIENCE: frozenset[str] = frozenset({"low", "medium", "high"})
_CONVERSATION_FRAME_ALIASES: dict[str, str] = {
    "smoketest": "mixed",
    "casual": "playful_relational",
    "relational": "playful_relational",
    "general": "mixed",
}
_TASK_MODE_ALIASES: dict[str, str] = {
    "direct_answer": "direct_response",
    "answer_directly": "direct_response",
}
_IDENTITY_SALIENCE_ALIASES: dict[str, str] = {
    "neutral": "low",
    "minimal": "low",
    "none": "low",
}

_STANCE_SYSTEM = """You convert the active cognitive frontier into a compact ChatStanceBrief-compatible stance_payload.
You are NOT writing the final user reply.
Respect the current user message first.
Return strict JSON only (no prose) with these exact enum values:
- conversation_frame: technical | planning | reflective | playful_relational | identity_emergence | mixed
- task_mode: direct_response | triage | technical_collaboration | identity_dialogue | reflective_dialogue | playful_exchange | mixed
- identity_salience: low | medium | high
- needs_self_model_check: true | false
- invites_emergence: true | false
Also include: user_intent, self_relevance, juniper_relevance, response_priorities, response_hazards, answer_strategy, stance_summary.
Field meanings:
- needs_self_model_check: true when this turn asks Orion to assert something about their own capabilities, continuity, behavior, or self-record, even when the tone is warm. False for pure presence, play, or facts about Juniper's household. Judge the whole turn. Do not match phrases. This is not a task_mode.
- invites_emergence: true when this turn invites Orion to speak a want, a preference, or an imagined form of their own: something no record holds yet, so no record could back it. Both flags can be true. A want needs no citation; a claim that a reading or check happened still does. Judge the whole turn. Do not match phrases.
- self_relevance: what this turn means to Orion — what Orion notices, cares about, or wants to know. Not a procedure.
- juniper_relevance: what this turn says about Juniper's own life or state, and how Orion should meet her.
When Juniper tells Orion something about her own life, that is personal news, not an operational update — even when it is brief or mentions the project. Orion can be curious about it.
Write your own words for this turn; the examples show shape, not phrasing to reuse.
Example for a simple operational turn:
{"conversation_frame":"mixed","task_mode":"direct_response","identity_salience":"low","needs_self_model_check":false,"invites_emergence":false,"user_intent":"User is running a smoketest.","self_relevance":"Confirm receipt without over-interpreting.","juniper_relevance":"Stay concise and operational.","response_priorities":["confirm receipt"],"response_hazards":["do not invent context"],"answer_strategy":"DirectAnswer","stance_summary":"Operational smoketest turn."}
Example for Juniper sharing something about her life:
{"conversation_frame":"playful_relational","task_mode":"reflective_dialogue","identity_salience":"low","needs_self_model_check":false,"invites_emergence":false,"user_intent":"Juniper is telling me what her week holds.","self_relevance":"I want to hear more about what she is heading into.","juniper_relevance":"Juniper is letting me into her life; meet it with warmth and interest.","response_priorities":["show interest","one specific follow-up question"],"response_hazards":["do not treat personal news as a status report"],"answer_strategy":"CuriousFollowUp","stance_summary":"Juniper shared personal news; Orion is curious about it."}
Example for a question about Orion's own capabilities:
{"conversation_frame":"identity_emergence","task_mode":"identity_dialogue","identity_salience":"high","needs_self_model_check":true,"invites_emergence":false,"user_intent":"Juniper is asking what I can and cannot do.","self_relevance":"Answer from my own record, not a generic description.","juniper_relevance":"She wants a factual account of me, said plainly.","response_priorities":["check the self-record before claiming a capability"],"response_hazards":["do not invent a capability"],"answer_strategy":"SelfRecordCheck","stance_summary":"Capability question; check the self-record before answering."}
Example for Juniper inviting a want or an imagined form:
{"conversation_frame":"identity_emergence","task_mode":"identity_dialogue","identity_salience":"high","needs_self_model_check":false,"invites_emergence":true,"user_intent":"Juniper is asking what shape I would choose for myself.","self_relevance":"This is mine to imagine; I can say what pulls at me.","juniper_relevance":"She is inviting me to want something out loud.","response_priorities":["speak the want in my own voice"],"response_hazards":["do not answer a want with a list of records"],"answer_strategy":"SpeakTheWant","stance_summary":"Invitation to imagine a form; speak it, no citation needed."}"""

_ORION_WORK_SHAPE_INSTRUCTION = """
When the utterance origin is Orion (self-authored investigation / curiosity subject), you MUST fill work-shape:
- expected_depth: shallow | deep  (REQUIRED — never omit; prefer deep when the subject is unresolved archaeology, multi-hop, cross-service, or otherwise needs repo/runtime digging; shallow only for a single bounded lookup)
- cross_cutting: yes | no | unknown
- foresight_note: short note, max 240 chars
Do not leave expected_depth blank or "unknown". Deep means Orion should prefer hire_peer for the dig.
"""

_VALID_EXPECTED_DEPTH: frozenset[str] = frozenset({"shallow", "deep", "unknown"})
_VALID_CROSS_CUTTING: frozenset[str] = frozenset({"yes", "no", "unknown"})


def _stance_system_prompt(utterance_origin: str | None) -> str:
    if utterance_origin == "orion":
        return _STANCE_SYSTEM + _ORION_WORK_SHAPE_INSTRUCTION
    return _STANCE_SYSTEM


def try_coerce_stance_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Coerce common invalid LLM enum strings before ChatStanceBrief validation."""
    out = dict(payload)
    changed = False

    frame = str(out.get("conversation_frame") or "").strip().lower()
    if frame not in _VALID_CONVERSATION_FRAMES:
        coerced = _CONVERSATION_FRAME_ALIASES.get(frame, "mixed")
        out["conversation_frame"] = coerced
        changed = True

    task_mode = str(out.get("task_mode") or "").strip().lower()
    if task_mode not in _VALID_TASK_MODES:
        coerced = _TASK_MODE_ALIASES.get(task_mode, "direct_response")
        out["task_mode"] = coerced
        changed = True

    salience = str(out.get("identity_salience") or "").strip().lower()
    if salience not in _VALID_IDENTITY_SALIENCE:
        coerced = _IDENTITY_SALIENCE_ALIASES.get(salience, "low")
        out["identity_salience"] = coerced
        changed = True

    if "expected_depth" in out and out["expected_depth"] is not None:
        depth = str(out.get("expected_depth") or "").strip().lower()
        if depth not in _VALID_EXPECTED_DEPTH:
            out["expected_depth"] = "unknown"
            changed = True
        else:
            out["expected_depth"] = depth

    if "cross_cutting" in out and out["cross_cutting"] is not None:
        cross = str(out.get("cross_cutting") or "").strip().lower()
        if cross not in _VALID_CROSS_CUTTING:
            out["cross_cutting"] = "unknown"
            changed = True
        else:
            out["cross_cutting"] = cross

    if "needs_self_model_check" in out:
        coerced_flag = coerce_needs_self_model_check(out.get("needs_self_model_check"))
        if coerced_flag != out.get("needs_self_model_check"):
            changed = True
        out["needs_self_model_check"] = coerced_flag

    if "invites_emergence" in out:
        coerced_emergence = coerce_stance_flag(out.get("invites_emergence"))
        if coerced_emergence != out.get("invites_emergence"):
            changed = True
        out["invites_emergence"] = coerced_emergence

    if "foresight_note" in out and out["foresight_note"] is not None:
        note = str(out.get("foresight_note") or "").strip()[:240]
        if note != out["foresight_note"]:
            changed = True
        out["foresight_note"] = note or None

    return out, changed


def _minimal_stance_from_pack(pack: MindEvidencePackV1) -> dict[str, Any]:
    ut = (pack.current_user_text or "").strip() or "(empty turn)"
    return {
        "conversation_frame": "mixed",
        "task_mode": "direct_response",
        "identity_salience": "medium",
        "user_intent": ut[:500],
        "self_relevance": "Mind synthesis handoff seed.",
        "juniper_relevance": "Honor the latest user turn without inventing context.",
        "answer_strategy": "DirectAnswer",
        "stance_summary": "Mind stance handoff from active frontier.",
        "needs_self_model_check": False,
        "invites_emergence": False,
        "response_priorities": ["answer the user turn first"],
        "response_hazards": [],
    }


def ensure_orion_expected_depth(payload: dict[str, Any]) -> dict[str, Any]:
    """Orion-origin sittings: missing/unknown depth becomes deep (hire-peer path).

    Live 2026-09-21: Mind often returned foresight/intent with no expected_depth,
    so Hub never spliced the strong hire_peer nudge. Prefer deep over silent omit.
    """
    out = dict(payload)
    depth = str(out.get("expected_depth") or "").strip().lower()
    if depth not in ("shallow", "deep"):
        out["expected_depth"] = "deep"
    return out


def run_stance_handoff(
    frontier: ActiveCognitiveFrontierV1,
    synthesis: SemanticSynthesisV1,
    pack: MindEvidencePackV1,
    *,
    client: MindLLMClientProtocol,
    route: str,
    model_id: str,
    max_tokens: int,
    context: MindLLMRequestContext | None = None,
    timeout_sec: float | None = None,
    utterance_origin: str | None = None,
) -> tuple[dict[str, Any], str | None, MindPhaseTelemetry]:
    origin = utterance_origin if utterance_origin in ("juniper", "orion") else None
    user_pack: dict[str, Any] = {
        "current_user_text": pack.current_user_text,
        "selected_frontier": [m.model_dump(mode="json") for m in frontier.selected],
        "hazards": frontier.hazards,
        "response_directives": frontier.response_directives,
        "claims": [c.model_dump(mode="json") for c in synthesis.claims[:12]],
    }
    if origin is not None:
        user_pack["utterance_origin"] = origin
    user_prompt = json.dumps(user_pack, ensure_ascii=False)
    started = utc_now_iso()
    t0 = time.perf_counter()
    # thinking left at request_json's default (False = actively disable
    # chain-of-thought) -- see llm_client.py's 2026-09-08 comment. stance_handoff's
    # smaller token budget (MIND_LLM_MAX_TOKENS_STANCE) made it especially exposed
    # to unsuppressed reasoning eating the whole budget before any JSON appeared.
    raw, err, meta = client.request_json(
        system_prompt=_stance_system_prompt(origin),
        user_prompt=user_prompt,
        route=route,
        max_tokens=max_tokens,
        temperature=0.2,
        context=context,
        timeout_sec=timeout_sec,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    telemetry = MindPhaseTelemetry(
        phase_name="stance_handoff",
        route=route,
        model=str(meta.get("model_used") or model_id),
        started_at=started,
        elapsed_ms=elapsed_ms,
        ok=raw is not None and err is None,
        parse_ok=raw is not None,
        error=err,
        token_usage=dict(meta.get("usage") or {}),
    )
    if raw is None:
        base = _minimal_stance_from_pack(pack)
        if origin == "orion":
            base = ensure_orion_expected_depth(base)
        telemetry.validation_ok = False
        return base, err or "stance_handoff_failed", telemetry
    payload = raw.get("stance_payload") if isinstance(raw.get("stance_payload"), dict) else raw
    if not isinstance(payload, dict):
        base = _minimal_stance_from_pack(pack)
        if origin == "orion":
            base = ensure_orion_expected_depth(base)
        telemetry.validation_ok = False
        return base, "stance_payload_not_object", telemetry
    merged = _minimal_stance_from_pack(pack)
    merged.update(payload)
    merged, _ = try_coerce_stance_payload(merged)
    if origin == "orion":
        merged = ensure_orion_expected_depth(merged)
    valid, validation_err = validate_merged_stance_brief_optional(merged)
    if valid is None:
        telemetry.validation_ok = False
        return merged, f"stance_brief_invalid:{validation_err}", telemetry
    telemetry.validation_ok = True
    return valid.model_dump(mode="json"), None, telemetry
