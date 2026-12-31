"""Mind semantic synthesis step."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, get_args

from pydantic import ValidationError

from orion.mind.synthesis_v1 import (
    ClaimAnchorV1,
    ClaimKindV1,
    MindEvidencePackV1,
    RecommendedEffectV1,
    SemanticClaimV1,
    SemanticSynthesisV1,
    SuppressedMindCandidateV1,
)

# Read from the contract's Literal types so the prompt, the coercion, and the schema can never drift.
_CLAIM_KIND_ORDER: tuple[str, ...] = get_args(ClaimKindV1)
_RECOMMENDED_EFFECT_ORDER: tuple[str, ...] = get_args(RecommendedEffectV1)
_CLAIM_ANCHOR_ORDER: tuple[str, ...] = get_args(ClaimAnchorV1)
_VALID_CLAIM_KINDS: frozenset[str] = frozenset(_CLAIM_KIND_ORDER)
_VALID_RECOMMENDED_EFFECTS: frozenset[str] = frozenset(_RECOMMENDED_EFFECT_ORDER)
_VALID_CLAIM_ANCHORS: frozenset[str] = frozenset(_CLAIM_ANCHOR_ORDER)
_RECOMMENDED_EFFECT_ALIASES: dict[str, RecommendedEffectV1] = {
    "acknowledge": "answer_directly",
    "ack": "answer_directly",
    "warm_ack": "receive_warmly",
}
# Public name for appraisal.py (the frontier judge maps the same invented effects).
RECOMMENDED_EFFECT_ALIASES = _RECOMMENDED_EFFECT_ALIASES
from .guardrails import (
    SemanticClaimFilterStats,
    evaluate_semantic_handoff_authorization,
    filter_semantic_claims_with_stats,
)
from .llm_client import MindLLMClientProtocol
from .llm_context import MindLLMRequestContext
from .phase_telemetry import MindPhaseTelemetry
from .settings import settings
from .uncertainty_metacog import maybe_publish_llm_surface_instability_trigger

_SEMANTIC_SYSTEM = """You extract grounded semantic claims from evidence for an internal cognition organ.
You are NOT writing the user-facing reply.
Every claim MUST cite evidence_refs from evidence_refs_available in the user payload (exact strings only).
Labels must be semantic meanings, never source tags like identity_yaml, projection, autonomy, or social_bridge.
Identity background is not primary evidence unless the current turn explicitly involves identity, selfhood, role boundaries, or Orion/Juniper relationship framing.
Prefer uncertainty over invention.
Return strict JSON matching SemanticSynthesisV1 with schema_version mind.semantic_synthesis.v1.
Each claim object MUST include: claim_id, label, summary, claim_kind, evidence_refs, source_kinds.
claim_kind MUST be exactly one of: """ + ", ".join(_CLAIM_KIND_ORDER) + """.
anchor MUST be exactly one of: """ + ", ".join(_CLAIM_ANCHOR_ORDER) + """.
recommended_effect MUST be exactly one of: """ + ", ".join(_RECOMMENDED_EFFECT_ORDER) + """.
Do not invent other values for these three fields (no event_claim, state_claim, technical, acknowledge, ...).
Example claim:
{"claim_id":"c1","label":"shared evening plan","summary":"User mentions watching a show with Robin.","claim_kind":"relationship_claim","evidence_refs":["current_turn:0"],"source_kinds":["current_turn"],"anchor":"relationship","confidence":0.85,"salience_hint":0.8,"recommended_effect":"receive_warmly"}
Do NOT emit legacy shapes like {"claim":"...","evidence":[...]} without the required fields."""


def _pack_prompt(pack: MindEvidencePackV1) -> str:
    items = [
        {
            "evidence_ref": it.evidence_ref,
            "source_kind": it.source_kind,
            "label": it.label,
            "text": it.text,
            "metadata": it.metadata,
        }
        for it in pack.items
    ]
    return json.dumps(
        {
            "current_user_text": pack.current_user_text,
            "evidence_refs_available": [it.evidence_ref for it in pack.items],
            "evidence_items": items,
        },
        ensure_ascii=False,
    )


def _short_label(text: str, *, max_len: int = 48) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[: max_len - 1].rstrip()}…"


def _legacy_claim_id(index: int, claim_text: str) -> str:
    digest = hashlib.sha256(claim_text.encode("utf-8")).hexdigest()[:12]
    return f"legacy_{index}_{digest}"


def _has_current_claim_shape(item: dict[str, Any]) -> bool:
    return all(item.get(k) for k in ("claim_id", "label", "summary", "claim_kind"))


def _is_legacy_claim_shape(item: dict[str, Any]) -> bool:
    if _has_current_claim_shape(item):
        return False
    claim_text = item.get("claim")
    return isinstance(claim_text, str) and bool(claim_text.strip())


def _float_field(item: dict[str, Any], key: str, default: float) -> float:
    if key not in item:
        return default
    value = item.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _coerce_evidence_refs(item: dict[str, Any]) -> list[str]:
    refs = item.get("evidence_refs")
    if isinstance(refs, list):
        return [str(r).strip() for r in refs if str(r).strip()]
    evidence = item.get("evidence")
    if isinstance(evidence, list):
        out: list[str] = []
        for entry in evidence:
            if isinstance(entry, str) and entry.strip():
                out.append(entry.strip())
            elif isinstance(entry, dict):
                ref = entry.get("evidence_ref") or entry.get("ref")
                if ref:
                    out.append(str(ref).strip())
        return [r for r in out if r]
    return []


def _claims_list_empty(raw: dict[str, Any]) -> bool:
    claims_in = raw.get("claims")
    return not isinstance(claims_in, list) or len(claims_in) == 0


def _is_bare_semantic_claim_root(raw: dict[str, Any]) -> bool:
    if not _claims_list_empty(raw):
        return False
    if _has_current_claim_shape(raw):
        return True
    label = str(raw.get("label") or "").strip()
    summary = str(raw.get("summary") or "").strip()
    if not label or not summary:
        return False
    return bool(_coerce_evidence_refs(raw) or raw.get("claim_id") or raw.get("claim_kind"))


def _coerce_semantic_claim_item(item: dict[str, Any], *, index: int = 0) -> dict[str, Any]:
    out = dict(item)
    claim_id = str(out.get("claim_id") or "").strip()
    if not claim_id:
        seed = str(out.get("label") or out.get("summary") or f"claim_{index}")
        out["claim_id"] = _legacy_claim_id(index, seed)
    claim_kind = str(out.get("claim_kind") or "").strip()
    if claim_kind not in _VALID_CLAIM_KINDS:
        refs = _coerce_evidence_refs(out)
        out["claim_kind"] = "current_turn_claim" if refs else "situation_claim"
    effect = str(out.get("recommended_effect") or "").strip()
    if effect in _RECOMMENDED_EFFECT_ALIASES:
        out["recommended_effect"] = _RECOMMENDED_EFFECT_ALIASES[effect]
    elif effect not in _VALID_RECOMMENDED_EFFECTS:
        out["recommended_effect"] = "no_effect"
    anchor = str(out.get("anchor") or "").strip()
    if anchor not in _VALID_CLAIM_ANCHORS:
        out["anchor"] = "unknown"
    source_kinds = out.get("source_kinds")
    if not isinstance(source_kinds, list) or not source_kinds:
        out["source_kinds"] = ["current_turn"] if _coerce_evidence_refs(out) else []
    # Same provenance record as try_coerce_off_vocab_claim_fields: keep any invented value we replaced.
    off_vocab = {
        field: item[field]
        for field in ("claim_kind", "anchor", "recommended_effect")
        if item.get(field) not in (None, "") and item.get(field) != out.get(field)
    }
    metadata = out.get("metadata")
    if off_vocab and (metadata is None or isinstance(metadata, dict)):
        out["metadata"] = {**(metadata or {}), OFF_VOCAB_METADATA_KEY: off_vocab}
    return out


def try_wrap_singleton_semantic_claim(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    if not _is_bare_semantic_claim_root(raw):
        return None, False
    claim = _coerce_semantic_claim_item(raw, index=0)
    out: dict[str, Any] = {
        "schema_version": "mind.semantic_synthesis.v1",
        "claims": [claim],
        "suppressed": list(raw.get("suppressed") or []) if isinstance(raw.get("suppressed"), list) else [],
        "diagnostics": dict(raw.get("diagnostics") or {}) if isinstance(raw.get("diagnostics"), dict) else {},
    }
    diagnostics = dict(out["diagnostics"])
    notes = list(diagnostics.get("notes") or [])
    notes.append("normalized_from_singleton_claim_root")
    diagnostics["notes"] = notes
    out["diagnostics"] = diagnostics
    return out, True


def _coerce_array_claim_item(item: dict[str, Any], *, index: int) -> dict[str, Any] | None:
    if _has_current_claim_shape(item) or _is_bare_semantic_claim_root(item):
        return _coerce_semantic_claim_item(item, index=index)
    if not _is_legacy_claim_shape(item):
        return None
    claim_text = str(item.get("claim") or "").strip()
    evidence_refs = _coerce_evidence_refs(item)
    source_kinds = item.get("source_kinds")
    if not isinstance(source_kinds, list) or not source_kinds:
        source_kinds = ["current_turn"] if evidence_refs else []
    default_kind = "current_turn_claim" if evidence_refs else "situation_claim"
    return {
        "claim_id": _legacy_claim_id(index, claim_text),
        "label": _short_label(claim_text),
        "summary": claim_text,
        "claim_kind": default_kind,
        "evidence_refs": evidence_refs,
        "source_kinds": [str(k) for k in source_kinds if str(k).strip()],
        "anchor": item.get("anchor") or "unknown",
        "confidence": _float_field(item, "confidence", 0.5),
        "salience_hint": _float_field(item, "salience_hint", 0.5),
        "recommended_effect": item.get("recommended_effect") or "no_effect",
        "metadata": {
            **(item.get("metadata") if isinstance(item.get("metadata"), dict) else {}),
            "normalized_from_legacy_claim_shape": True,
        },
    }


def try_wrap_claims_array_root(raw: list[Any]) -> tuple[dict[str, Any] | None, bool]:
    """Wrap a top-level JSON array of claim objects into SemanticSynthesisV1."""
    if not raw:
        return None, False
    normalized_claims: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            return None, False
        coerced = _coerce_array_claim_item(item, index=index)
        if coerced is None:
            return None, False
        normalized_claims.append(coerced)
    out: dict[str, Any] = {
        "schema_version": "mind.semantic_synthesis.v1",
        "claims": normalized_claims,
        "suppressed": [],
        "diagnostics": {"notes": ["normalized_from_claims_array_root"]},
    }
    return out, True


_WRAPPER_KEY = "semantic_synthesis"
_WRAPPER_PARENT_KEY = "mind"
WRAPPED_ROOT_NOTE = "normalized_from_wrapped_root"


def unwrap_semantic_root(raw: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Lift claims the model nested under ``semantic_synthesis`` back to the root.

    The 9B on typed turns often returns a complete reply one level too deep. In a replay of real
    typed messages on 2026-12-16, 12 of the 18 with 300 characters or more came back in one of these shapes:
    ``{"semantic_synthesis": [claims]}``, ``{"semantic_synthesis": {"claims": [claims]}}``,
    ``{"mind": {"semantic_synthesis": [claims]}}``. ``claims`` defaults to [] in the contract, so every
    one validated as an empty synthesis and the claims were lost with no error.

    Only the nesting changes: the lifted reply then takes the same validation as an unwrapped one."""
    if not _claims_list_empty(raw) or _is_bare_semantic_claim_root(raw):
        return raw, False
    holder = raw
    if _WRAPPER_KEY not in holder and isinstance(raw.get(_WRAPPER_PARENT_KEY), dict):
        holder = raw[_WRAPPER_PARENT_KEY]
    inner = holder.get(_WRAPPER_KEY)
    if isinstance(inner, list):
        out = {"claims": inner}
    elif isinstance(inner, dict):
        out = dict(inner)
    else:
        return raw, False
    if _claims_list_empty(out) and not _is_bare_semantic_claim_root(out):
        if "claims" in raw:
            return raw, False
        if holder is not raw and (not _claims_list_empty(holder) or _is_bare_semantic_claim_root(holder)):
            # An empty wrapper with the claims beside it, all under ``mind``.
            kept = ("claims",) if not _claims_list_empty(holder) else tuple(SemanticClaimV1.model_fields)
            out = {k: holder[k] for k in kept if k in holder}
    notes, suppressed = _beside_the_wrapper([holder] if holder is raw else [holder, raw])
    own_suppressed = out.get("suppressed") or []
    if suppressed and isinstance(own_suppressed, list):
        out["suppressed"] = [*own_suppressed, *(s for s in suppressed if s not in own_suppressed)]
    diagnostics = out.get("diagnostics")
    if diagnostics is None or isinstance(diagnostics, dict):
        diagnostics = dict(diagnostics or {})
        own_notes = diagnostics.get("notes")
        if own_notes is None or isinstance(own_notes, list):
            own_notes = own_notes or []
            diagnostics["notes"] = [*own_notes, *(n for n in notes if n not in own_notes), WRAPPED_ROOT_NOTE]
        out["diagnostics"] = diagnostics
    return out, True


def _beside_the_wrapper(levels: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    """Notes and suppressed candidates the model wrote next to the wrapper instead of inside it.

    Only well-formed ones that can be sent and stored: a malformed sibling must not sink the claims
    it sits beside."""
    notes: list[str] = []
    suppressed: list[dict[str, Any]] = []
    for level in levels:
        diagnostics = level.get("diagnostics")
        found = diagnostics.get("notes") if isinstance(diagnostics, dict) else None
        if isinstance(found, list):
            notes.extend(n for n in found if isinstance(n, str) and _storable(n))
        candidates = level.get("suppressed")
        for item in candidates if isinstance(candidates, list) else []:
            try:
                SuppressedMindCandidateV1.model_validate(item)
            except ValidationError:
                continue
            if _storable(item):
                suppressed.append(item)
    return notes, suppressed


_NUL_IN_JSON = json.dumps(chr(0))[1:-1]


def _storable(value: Any) -> bool:
    """False for half an emoji escape (the JSON response cannot encode it) or a NUL (Postgres refuses it)."""
    text = json.dumps(value, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return _NUL_IN_JSON not in text


def _claims_missing(raw: dict[str, Any]) -> bool:
    """No ``claims`` key at all, which is not the same as ``"claims": []`` (nothing to claim)."""
    return "claims" not in raw and not _is_bare_semantic_claim_root(raw)


_KNOWN_ROOT_KEYS = frozenset({"claims", "suppressed", "diagnostics", _WRAPPER_KEY, _WRAPPER_PARENT_KEY})


def _has_unread_claims(raw: dict[str, Any], unwrapped: dict[str, Any]) -> bool:
    """Zero claims read, but the reply holds claim-shaped items under a key this reader does not know."""
    if not _claims_list_empty(unwrapped) or _is_bare_semantic_claim_root(unwrapped):
        return False
    levels = [raw]
    for level in levels:  # grows: raw, then ``mind``, then the wrapper inside either
        levels.extend(level[k] for k in (_WRAPPER_PARENT_KEY, _WRAPPER_KEY) if isinstance(level.get(k), dict))
    return any(
        isinstance(item, dict) and _is_bare_semantic_claim_root(item)
        for level in levels
        for key, value in level.items()
        if key not in _KNOWN_ROOT_KEYS and isinstance(value, list)
        for item in value
    )


def _root_keys_for_error(raw: dict[str, Any]) -> str:
    """The keys the model sent, one level into a known wrapper. ASCII only: a lone surrogate or a NUL
    in a key would break the JSON response or the stored row."""
    names: list[str] = []
    for key, value in list(raw.items())[:5]:
        name = ascii(str(key))[1:-1][:40]
        if key in (_WRAPPER_KEY, _WRAPPER_PARENT_KEY) and isinstance(value, dict) and value:
            names.extend(f"{name}>{ascii(str(k))[1:-1][:40]}" for k in list(value)[:5])
        else:
            names.append(name)
    return ",".join(names) or "none"


def coerce_semantic_llm_root(raw: Any) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Normalize common non-object LLM JSON roots before schema validation.

    Returns (coerced_dict, normalized_from_root, failure_reason).
    failure_reason is set when raw is a list that could not be coerced.
    """
    if isinstance(raw, dict):
        return raw, False, None
    if isinstance(raw, list):
        if not raw or any(not isinstance(item, dict) for item in raw):
            return None, False, None
        wrapped, did_wrap = try_wrap_claims_array_root(raw)
        if did_wrap and wrapped is not None:
            return wrapped, True, None
        return None, False, "array_root_not_claims"
    return None, False, None


def try_normalize_legacy_semantic_raw(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """Convert obvious legacy claim objects into SemanticSynthesisV1 claim shape."""
    claims_in = raw.get("claims")
    if not isinstance(claims_in, list) or not claims_in:
        return None, False

    normalized_claims: list[dict[str, Any]] = []
    saw_legacy = False
    for index, item in enumerate(claims_in):
        if not isinstance(item, dict):
            return None, False
        if _has_current_claim_shape(item):
            normalized_claims.append(item)
            continue
        if not _is_legacy_claim_shape(item):
            return None, False
        saw_legacy = True
        claim_text = str(item.get("claim") or "").strip()
        evidence_refs = _coerce_evidence_refs(item)
        source_kinds = item.get("source_kinds")
        if not isinstance(source_kinds, list) or not source_kinds:
            source_kinds = ["current_turn"] if evidence_refs else []
        default_kind = "current_turn_claim" if evidence_refs else "situation_claim"
        normalized_claims.append(
            {
                "claim_id": _legacy_claim_id(index, claim_text),
                "label": _short_label(claim_text),
                "summary": claim_text,
                "claim_kind": default_kind,
                "evidence_refs": evidence_refs,
                "source_kinds": [str(k) for k in source_kinds if str(k).strip()],
                "anchor": item.get("anchor") or "unknown",
                "confidence": _float_field(item, "confidence", 0.5),
                "salience_hint": _float_field(item, "salience_hint", 0.5),
                "recommended_effect": item.get("recommended_effect") or "no_effect",
                "metadata": {
                    **(item.get("metadata") if isinstance(item.get("metadata"), dict) else {}),
                    "normalized_from_legacy_claim_shape": True,
                },
            }
        )

    if not saw_legacy:
        return None, False

    out = dict(raw)
    out["schema_version"] = "mind.semantic_synthesis.v1"
    out["claims"] = normalized_claims
    diagnostics = dict(out.get("diagnostics") or {})
    notes = list(diagnostics.get("notes") or [])
    notes.append("normalized_from_legacy_claim_shape")
    diagnostics["notes"] = notes
    diagnostics["normalized_from_legacy_claim_shape"] = True
    out["diagnostics"] = diagnostics
    return out, True


# Leading underscore: a key the model is not asked to write, so it cannot fake or clobber the record.
OFF_VOCAB_METADATA_KEY = "_orion_off_vocab_fields"
OFF_VOCAB_NOTE = "normalized_off_vocab_claim_fields"
_CLAIM_CONTENT_KEYS: tuple[str, ...] = ("claim_id", "label", "summary", "claim_kind")


def _has_real_claim_content(item: dict[str, Any]) -> bool:
    return all(isinstance(item.get(k), str) and item[k].strip() for k in _CLAIM_CONTENT_KEYS)


def _on_vocab(value: Any, vocab: frozenset[str]) -> bool:
    return isinstance(value, str) and value in vocab


def _kind_for_off_vocab_claim(claim: dict[str, Any]) -> str:
    # current_turn_claim becomes a turn anchor in appraisal: only a claim that cites the current turn earns it.
    refs = _coerce_evidence_refs(claim)
    return "current_turn_claim" if any(r.startswith("current_turn:") for r in refs) else "situation_claim"


def try_coerce_off_vocab_claim_fields(raw: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """Map invented ``claim_kind`` / ``anchor`` / ``recommended_effect`` values onto the contract.

    Held seats (Strata flash-next on gpu1, Bonsai 27B on gpu2; issue #3274) return complete claims
    with real summaries and evidence refs, but make up the three label fields ("event_claim",
    "technical", "acknowledge") -- the whole reply then failed schema validation and Mind gave the
    turn nothing. Only those three advisory labels are mapped (kind -> current_turn_claim when a ref
    cites the current turn, else situation_claim; anchor -> unknown; effect -> alias or no_effect);
    every original value is kept in the claim's metadata, so the record stays honest. Everything
    else still has to be real: every claim must carry non-blank string claim_id, label, summary and
    claim_kind, and a dict (or absent) metadata, or nothing is coerced and the reply fails as before.
    Evidence refs are still checked by the guardrail filter afterwards."""
    claims_in = raw.get("claims")
    if not isinstance(claims_in, list) or not claims_in:
        return None, False
    out_claims: list[dict[str, Any]] = []
    saw_off_vocab = False
    for item in claims_in:
        if not isinstance(item, dict) or not _has_real_claim_content(item):
            return None, False
        if "metadata" in item and item["metadata"] is not None and not isinstance(item["metadata"], dict):
            return None, False
        claim = dict(item)
        off_vocab: dict[str, Any] = {}
        if not _on_vocab(claim.get("claim_kind"), _VALID_CLAIM_KINDS):
            off_vocab["claim_kind"] = claim.get("claim_kind")
            claim["claim_kind"] = _kind_for_off_vocab_claim(claim)
        if "anchor" in claim and not _on_vocab(claim.get("anchor"), _VALID_CLAIM_ANCHORS):
            off_vocab["anchor"] = claim.get("anchor")
            claim["anchor"] = "unknown"
        if "recommended_effect" in claim and not _on_vocab(claim.get("recommended_effect"), _VALID_RECOMMENDED_EFFECTS):
            effect = claim.get("recommended_effect")
            off_vocab["recommended_effect"] = effect
            alias_key = effect.strip() if isinstance(effect, str) else ""
            claim["recommended_effect"] = _RECOMMENDED_EFFECT_ALIASES.get(alias_key, "no_effect")
        if off_vocab:
            saw_off_vocab = True
            metadata = dict(claim.get("metadata") or {})
            metadata[OFF_VOCAB_METADATA_KEY] = off_vocab
            claim["metadata"] = metadata
        out_claims.append(claim)
    if not saw_off_vocab:
        return None, False
    out = dict(raw)
    out["claims"] = out_claims
    diagnostics = dict(out.get("diagnostics") or {}) if isinstance(out.get("diagnostics"), dict) else {}
    notes = list(diagnostics.get("notes") or [])
    notes.append(OFF_VOCAB_NOTE)
    diagnostics["notes"] = notes
    out["diagnostics"] = diagnostics
    return out, True


def _validate_semantic_raw(raw: dict[str, Any]) -> tuple[SemanticSynthesisV1 | None, bool]:
    candidate = raw
    normalized_from_shape = False

    wrapped, did_wrap = try_wrap_singleton_semantic_claim(raw)
    if did_wrap and wrapped is not None:
        candidate = wrapped
        normalized_from_shape = True

    try:
        synthesis = SemanticSynthesisV1.model_validate(candidate)
        if not synthesis.claims and not normalized_from_shape:
            wrapped2, did_wrap2 = try_wrap_singleton_semantic_claim(raw)
            if did_wrap2 and wrapped2 is not None:
                return SemanticSynthesisV1.model_validate(wrapped2), True
        return synthesis, normalized_from_shape
    except ValidationError:
        if not normalized_from_shape:
            wrapped, did_wrap = try_wrap_singleton_semantic_claim(raw)
            if did_wrap and wrapped is not None:
                try:
                    return SemanticSynthesisV1.model_validate(wrapped), True
                except ValidationError:
                    pass
        normalized, did_normalize = try_normalize_legacy_semantic_raw(candidate)
        if not did_normalize or normalized is None:
            normalized, did_normalize = try_normalize_legacy_semantic_raw(raw)
        base = normalized if did_normalize and normalized is not None else candidate
        coerced, did_coerce = try_coerce_off_vocab_claim_fields(base)
        if did_coerce and coerced is not None:
            base = coerced
        if not did_normalize and not did_coerce:
            return None, False
        try:
            return SemanticSynthesisV1.model_validate(base), True
        except ValidationError:
            return None, True


def run_semantic_synthesis(
    pack: MindEvidencePackV1,
    *,
    client: MindLLMClientProtocol,
    route: str,
    model_id: str,
    max_tokens: int,
    context: MindLLMRequestContext | None = None,
    timeout_sec: float | None = None,
) -> tuple[SemanticSynthesisV1 | None, str | None, MindPhaseTelemetry]:
    from .phase_telemetry import utc_now_iso

    started = utc_now_iso()
    t0 = time.perf_counter()
    # thinking is left at request_json's default (False = actively disable
    # chain-of-thought via chat_template_kwargs.enable_thinking, see
    # llm_client.py). semantic_synthesis wants a compact claims JSON, not a
    # reasoning trace -- see llm_client.py's 2026-09-08 comment for why this
    # must actually be enforced, not merely defaulted.
    extra_options: dict[str, Any] | None = None
    if settings.MIND_LLM_RETURN_LOGPROBS_SEMANTIC:
        extra_options = {
            "return_logprobs": True,
            "logprobs_top_k": 5,
            "logprob_summary_only": True,
        }
        probe_mode = str(getattr(settings, "MIND_LLM_LOGPROB_PROBE_MODE", "") or "").strip()
        if probe_mode:
            extra_options["logprob_probe_mode"] = probe_mode
    raw, err, meta = client.request_json(
        system_prompt=_SEMANTIC_SYSTEM,
        user_prompt=_pack_prompt(pack),
        route=route,
        max_tokens=max_tokens,
        temperature=0.15,
        context=context,
        timeout_sec=timeout_sec,
        extra_options=extra_options,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    telemetry = MindPhaseTelemetry(
        phase_name="semantic_synthesis",
        route=route,
        model=str(meta.get("model_used") or model_id),
        started_at=started,
        elapsed_ms=elapsed_ms,
        ok=False,
        parse_ok=raw is not None,
        error=err,
        token_usage=dict(meta.get("usage") or {}),
    )
    if isinstance(meta.get("llm_uncertainty"), dict):
        telemetry.llm_uncertainty = meta["llm_uncertainty"]
    if raw is None:
        telemetry.status = "failed"
        return None, err or "semantic_synthesis_failed", telemetry
    raw, normalized_from_root, coerce_failure = coerce_semantic_llm_root(raw)
    if raw is None:
        telemetry.validation_ok = False
        telemetry.status = "schema_invalid"
        if coerce_failure == "array_root_not_claims":
            telemetry.error = "semantic_schema_invalid:array_root_not_claims"
        else:
            telemetry.error = "semantic_schema_invalid:not_object"
        return None, "semantic_schema_invalid", telemetry

    unwrapped, normalized_from_wrapper = unwrap_semantic_root(raw)
    telemetry.normalized_from_wrapped_root = normalized_from_wrapper
    if _claims_missing(unwrapped) or _has_unread_claims(raw, unwrapped):
        # The contract defaults claims to [], so without this a reply in an unknown shape reads as
        # "the model had nothing to claim". Name the keys it did send, so a new shape can be found.
        telemetry.validation_ok = False
        telemetry.status = "schema_invalid"
        telemetry.error = f"semantic_schema_invalid:claims_missing:root_keys={_root_keys_for_error(raw)}"
        return None, "semantic_schema_invalid", telemetry

    synthesis, normalized_from_shape = _validate_semantic_raw(unwrapped)
    normalized_from_shape = normalized_from_shape or normalized_from_root or normalized_from_wrapper
    if synthesis is None:
        telemetry.validation_ok = False
        telemetry.ok = False
        telemetry.status = "schema_invalid"
        telemetry.error = "semantic_schema_invalid"
        return None, "semantic_schema_invalid", telemetry

    diag_notes = list(synthesis.diagnostics.notes)
    synthesis = synthesis.model_copy(
        update={
            "model_id": model_id,
            "extraction_mode": "llm",
            "diagnostics": synthesis.diagnostics.model_copy(
                update={
                    "evidence_item_count": len(pack.items),
                    "projection_item_count_seen": int(pack.diagnostics.get("projection_item_count") or 0),
                    "recall_fragments_seen": int(pack.diagnostics.get("recall_fragment_count") or 0),
                    "social_fields_seen": int(pack.diagnostics.get("social_fields_seen") or 0),
                    "llm_ok": True,
                    "llm_error": None,
                    "notes": diag_notes,
                }
            ),
        }
    )
    raw_claim_count = len(synthesis.claims)
    filter_stats = SemanticClaimFilterStats(raw_claim_count=raw_claim_count)
    filtered, filter_stats = filter_semantic_claims_with_stats(synthesis, pack, stats=filter_stats)
    advisory_ok, stance_skip_ok, auth_reason, auth_reasons = evaluate_semantic_handoff_authorization(
        synthesis=filtered,
        llm_errors=[],
    )
    telemetry.raw_claim_count = filter_stats.raw_claim_count
    telemetry.normalized_claim_count = filter_stats.normalized_claim_count
    telemetry.schema_valid_claim_count = filter_stats.schema_valid_claim_count
    telemetry.retained_claim_count = filter_stats.retained_claim_count
    telemetry.filtered_claim_count = filter_stats.filtered_claim_count
    telemetry.filter_reasons_by_count = dict(filter_stats.filter_reasons_by_count)
    telemetry.sample_filter_reasons = list(filter_stats.sample_filter_reasons)
    telemetry.authorization_reason = auth_reason
    telemetry.authorized_for_stance_use = advisory_ok
    telemetry.authorized_for_stance_skip = stance_skip_ok
    telemetry.validation_ok = bool(filtered.claims)
    if filtered.claims:
        telemetry.ok = True
        telemetry.status = "ok"
        if normalized_from_shape:
            telemetry.error = None
    else:
        telemetry.ok = True
        telemetry.status = "filtered"
        dominant = filter_stats.dominant_filter_reason()
        telemetry.error = "semantic_synthesis_empty"
        diag_notes = list(filtered.diagnostics.notes)
        diag_notes.append(
            f"claims_generated={filter_stats.raw_claim_count};"
            f"claims_filtered={filter_stats.filtered_claim_count};"
            f"dominant_filter_reason={dominant or 'unknown'}"
        )
        if auth_reasons:
            diag_notes.append(f"authorization_failed:{';'.join(auth_reasons[:4])}")
        filtered = filtered.model_copy(
            update={
                "diagnostics": filtered.diagnostics.model_copy(update={"notes": diag_notes}),
            }
        )
    if telemetry.status == "ok":
        maybe_publish_llm_surface_instability_trigger(telemetry, context=context)
    return filtered, None, telemetry
