from __future__ import annotations

from typing import Any

import json

from orion.schemas.thought import ThoughtEventV1
from orion.thought.json_extract import extract_first_json_object_text

_RELATIONAL_TASK_MODES = frozenset({"reflective_dialogue", "playful_exchange"})
_RELATIONAL_FRAMES = frozenset({"reflective", "playful_relational"})

# Epic 3 tags. Added from the invites_emergence flag only (never from the user's
# words). prefix.py renders slice priorities/hazards into the motor prefix, and
# the chat path's compile_speech_contract reads the same pair, so the tags are
# the visible, stored trace of which contract this turn ran under.
EMERGENCE_PRIORITY = "speak_own_want_or_form"
EMERGENCE_HAZARD = "citation_spine_on_emergence"


def stance_flag_supplied(raw: Any, key: str = "invites_emergence") -> bool:
    """True when the stance model's own JSON carried this slice key (Orion r2 q6).

    Lets a log line tell "the model said false" from "the key was missing and
    the schema default made it false". Never raises; anything unreadable is False."""
    data = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            blob = extract_first_json_object_text(raw)
            try:
                data = json.loads(blob) if blob else None
            except (TypeError, ValueError):
                data = None
    if not isinstance(data, dict):
        return False
    sl = data.get("stance_harness_slice")
    return isinstance(sl, dict) and key in sl


def _is_relational(thought: ThoughtEventV1) -> bool:
    sl = thought.stance_harness_slice
    return sl.task_mode in _RELATIONAL_TASK_MODES or sl.conversation_frame in _RELATIONAL_FRAMES


def _unique(items: list[str], *, limit: int = 8) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
        if len(out) >= limit:
            break
    return out


def enforce_thought_stance_quality(
    thought: ThoughtEventV1,
    stance_inputs: dict[str, Any],
) -> tuple[ThoughtEventV1, bool]:
    """Harness profile of enforce_chat_stance_quality — no business-mode compressor on relational turns."""
    _ = stance_inputs
    changed = False
    enriched = thought.model_copy(deep=True)
    sl = enriched.stance_harness_slice

    if not _is_relational(enriched) and sl.task_mode == "triage":
        hazards = list(sl.response_hazards)
        for hazard in ("self_intro_on_operational_turn", "generic_sympathy_script"):
            if hazard not in hazards:
                hazards.append(hazard)
                changed = True
        sl.response_hazards = _unique(hazards, limit=8)
        priorities = list(sl.response_priorities)
        if "triage_operational_blockers_first" not in priorities:
            sl.response_priorities = _unique(
                ["triage_operational_blockers_first"] + priorities,
                limit=8,
            )
            changed = True

    if getattr(sl, "invites_emergence", False):
        if EMERGENCE_PRIORITY not in sl.response_priorities:
            # Front of the list: _unique caps at 8, and this tag must survive it.
            sl.response_priorities = _unique([EMERGENCE_PRIORITY] + list(sl.response_priorities), limit=8)
            changed = True
        if EMERGENCE_HAZARD not in sl.response_hazards:
            sl.response_hazards = _unique([EMERGENCE_HAZARD] + list(sl.response_hazards), limit=8)
            changed = True

    # A chosen refuse stays a refuse: these two gates only stop a turn that would go ahead.
    if not enriched.imperative.strip():
        if enriched.disposition != "refuse":
            enriched.disposition = "defer"
        enriched.disposition_reasons = list(enriched.disposition_reasons) + ["empty_imperative"]
        changed = True

    if not enriched.evidence_refs:
        if enriched.disposition != "refuse":
            enriched.disposition = "defer"
        enriched.disposition_reasons = list(enriched.disposition_reasons) + ["missing_evidence_refs"]
        changed = True

    return enriched, changed
