from __future__ import annotations

from typing import Any

from orion.memory.consolidation_gate import ConsolidationGateResult
from orion.memory.crystallization.schemas import (
    STANCE_PROCEDURE_DECISION_KINDS,
    CrystallizationEvidenceRefV1,
    CrystallizationGovernanceV1,
    MemoryCrystallizationV1,
    _utc_now,
    new_crystallization_id,
)

_PROPOSED_BY = "memory_consolidation_intake"
_POLICY = "consolidation_window_gate_v1"

_KIND_FOR_SHIFT = {
    "STANCE": "stance",
    "REPAIR": "open_loop",
    "TOPIC": "semantic",
}

# Retrieval intent keyed off the crystallization kind. The validator requires
# non-empty planning_effects for stance/procedure/decision, and additionally
# non-empty retrieval_affordances for stance. These derive real affordances
# from the resolved kind rather than emitting hollow placeholders. This mapping
# is the single source of truth for which kinds get enriched at intake; its
# keys must match the validator's STANCE_PROCEDURE_DECISION_KINDS.
_RETRIEVAL_INTENT_FOR_KIND = {
    "stance": "relational",
    "procedure": "procedural",
    "decision": "semantic",
}
assert set(_RETRIEVAL_INTENT_FOR_KIND) == set(STANCE_PROCEDURE_DECISION_KINDS)


def _planning_and_retrieval_for_kind(kind: str, summary: str) -> tuple[list[str], list[str]]:
    """Derive content-grounded planning_effects/retrieval_affordances for a kind.

    Only stance/procedure/decision get enrichment (they are the kinds the
    validator hard-requires it for). All other kinds return empty lists so
    their behavior is unchanged.
    """
    if kind not in _RETRIEVAL_INTENT_FOR_KIND:
        return [], []
    grounded = summary.strip()[:120]
    planning_effects = [f"Carry forward this {kind} when planning: {grounded}"]
    retrieval_affordances = [f"retrieve_when:{_RETRIEVAL_INTENT_FOR_KIND[kind]}"]
    return planning_effects, retrieval_affordances


def _appraisal_from_turn(turn: dict[str, Any]) -> dict[str, Any]:
    spark = turn.get("spark_meta") if isinstance(turn.get("spark_meta"), dict) else {}
    appraisal = spark.get("turn_change_appraisal")
    return appraisal if isinstance(appraisal, dict) else {}


def _evidence_note_for_turn(turn: dict[str, Any]) -> str | None:
    appraisal = _appraisal_from_turn(turn)
    parts: list[str] = []
    sig = turn.get("memory_significance_score")
    if isinstance(sig, (int, float)):
        parts.append(f"memory_sig={float(sig):.2f}")
    novelty = appraisal.get("novelty_score")
    if isinstance(novelty, (int, float)):
        parts.append(f"novelty={float(novelty):.2f}")
    shift = appraisal.get("shift_kind")
    if shift:
        parts.append(f"shift={shift}")
    bnd = turn.get("conversation_boundary_score")
    if isinstance(bnd, (int, float)):
        parts.append(f"boundary={float(bnd):.2f}")
    return "; ".join(parts) if parts else None


def _window_summary_turn(turns: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The turn whose prompt becomes the row's summary.

    Still the raw last prompt (Stage 1 replaces this with a real writer), but
    never a greeting or Hub command when the window holds something real: the
    gate keeps a window like ["[leaving on a trip]...", "sup yo"] for the trip
    line, and taking the last prompt blindly saved it as "sup yo".
    """
    from orion.memory.intake_junk import prompt_junk_reason

    for turn in reversed(turns):
        prompt = str(turn.get("prompt") or "").strip()
        if prompt and prompt_junk_reason(prompt) is None:
            return turn
    for turn in reversed(turns):
        if str(turn.get("prompt") or "").strip():
            return turn
    return None


def _window_summary(turns: list[dict[str, Any]]) -> str:
    turn = _window_summary_turn(turns)
    if turn is None:
        return "Consolidated chat window"
    return str(turn.get("prompt") or "").strip()[:500]


def _window_source_platform(turns: list[dict[str, Any]]) -> str | None:
    """The external platform this whole window came from, or None.

    Unanimity is required, and it is required in both directions:

      - Every turn must name the same non-empty platform. One dissenting turn
        (including one whose platform is None, i.e. a direct conversation with
        Juniper) makes the window "mixed" and returns None.
      - None is the safe answer, because None routes the window down the normal
        governor-queue path. The failure mode this avoids is auto-activating a
        window that contains Juniper's own words without her ever seeing it;
        the reverse failure (an all-NPC window landing in her queue) is merely
        the status quo she is already asking us to fix.

    An empty turn list is not external.
    """
    if not turns:
        return None
    platforms = {str(t.get("source_platform")) if t.get("source_platform") else None for t in turns}
    if len(platforms) != 1:
        return None
    only = platforms.pop()
    return only or None


def _kind_for_gate(gate: ConsolidationGateResult, turns: list[dict[str, Any]]) -> str:
    if gate.dominant_shift:
        return _KIND_FOR_SHIFT.get(gate.dominant_shift, "episode")
    if len(turns) > 1:
        return "episode"
    return "episode"


def build_crystallization_from_window(
    *,
    memory_window_id: str,
    turns: list[dict[str, Any]],
    gate: ConsolidationGateResult,
) -> MemoryCrystallizationV1:
    now = _utc_now()
    summary = _window_summary(turns)
    evidence: list[CrystallizationEvidenceRefV1] = []
    for turn in turns:
        corr = str(turn.get("correlation_id") or "").strip()
        if not corr:
            continue
        excerpt = f"{turn.get('prompt', '')}\n{turn.get('response', '')}"[:2000] or None
        evidence.append(
            CrystallizationEvidenceRefV1(
                source_kind="chat_turn",
                source_id=corr,
                excerpt=excerpt,
                strength=0.75,
                note=_evidence_note_for_turn(turn),
            )
        )
    grammar_ids = list(dict.fromkeys(gate.grammar_event_ids))
    for event_id in grammar_ids:
        evidence.append(
            CrystallizationEvidenceRefV1(
                source_kind="grammar_event",
                source_id=event_id,
                strength=0.6,
            )
        )

    # Defense in depth: collapse to one entry per (source_kind, source_id),
    # keeping the LAST occurrence so a chat turn's freshest reclassification
    # note wins. WindowStore.append_turn no longer appends a second entry for a
    # reclassified turn, but a window already open when that fix ships still
    # carries whatever it accumulated before then, and this is also the only
    # place that would ever catch a future producer making the same mistake.
    # dict preserves first-seen key position even when a later value overwrites
    # it, so ordering is unaffected.
    deduped_evidence: dict[tuple[str, str], CrystallizationEvidenceRefV1] = {}
    for ev in evidence:
        deduped_evidence[(ev.source_kind, ev.source_id)] = ev
    evidence = list(deduped_evidence.values())

    kind = _kind_for_gate(gate, turns)
    planning_effects, retrieval_affordances = _planning_and_retrieval_for_kind(kind, summary)
    return MemoryCrystallizationV1(
        crystallization_id=new_crystallization_id(),
        kind=kind,
        subject=summary,
        summary=summary,
        status="proposed",
        scope=[f"memory_window:{memory_window_id}"],
        tags=["consolidation_window"],
        evidence=evidence,
        planning_effects=planning_effects,
        retrieval_affordances=retrieval_affordances,
        source_grammar_event_ids=grammar_ids,
        governance=CrystallizationGovernanceV1(
            proposed_by=_PROPOSED_BY,
            requires_manual_review=True,
            sensitivity="private",
            created_from_policy=_POLICY,
        ),
        provenance={
            "memory_window_id": memory_window_id,
            "dominant_shift": gate.dominant_shift,
            "window_novelty_max": gate.window_novelty_max,
            "window_significance_max": gate.window_significance_max,
            "gate_reasons": gate.reasons,
            "source_platform": _window_source_platform(turns),
        },
        created_at=now,
        updated_at=now,
    )
