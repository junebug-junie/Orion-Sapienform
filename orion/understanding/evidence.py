"""What Understanding may cite, and the words each cited event shows. Pure.

One function, ``evidence_text``, feeds the prompt, the verifier, the restatement check, the grader and the stored
citation. It builds on ``now_label`` (the words Orion's now shows), never on the raw ``label`` column, which is blank on
many kinds. Raw ``payload_json`` is never rendered: ``curiosity_run`` keeps its blinded experiment arm there.

Every allowed kind declares where its content comes from. Counts alone are not content (Orion's round 3 on PR #5641):
a render whose content fields are missing is unreadable, and an unreadable event can never support a claim.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping, Optional

from orion.schemas.carried import noted_reply
from orion.temporal_self.now import now_label

ContentSource = Literal["label", "template", "body", "finding", "none"]
UnreadableReason = Literal["no_content", "label_missing", "fields_missing", "body_missing", "numbers_only"]

CHAT_BODY_MAX = 600  # each of prompt and response
MEMORY_BODY_MAX = 400
READING_BODY_MAX = 600
_HOLE = re.compile(r"\bNone\b")  # what a template prints for a value the row does not hold
PRIOR_ENTRIES_MAX = 3


@dataclass(frozen=True)
class EvidenceRule:
    """``fields``: payload keys that must hold content, whatever the label says."""

    source: ContentSource
    fields: tuple[str, ...] = ()


_LABEL = EvidenceRule("label")
_BODY = EvidenceRule("body")
_NONE = EvidenceRule("none")

EVIDENCE_RULES: dict[str, EvidenceRule] = {
    # conversation and social
    "chat_turn": _BODY,  # chat_history_log.prompt / response
    "day_letter": _LABEL,  # its template carries only a date and a count
    "orion_want": EvidenceRule("template", ("words",)),
    "pursuit_moment": EvidenceRule("template", ("words",)),
    "way_moment": _LABEL,
    "chore": EvidenceRule("template", ("verdict", "issue")),
    "body_change_review": _LABEL,
    # cognition and inquiry
    "prime_thought": _LABEL,
    "curiosity_run": _BODY,  # curiosity_run_outcomes.per_prior (holds no arm)
    "finding_bet": _LABEL,
    "replica_thought": _LABEL,
    # "memory_episode:<id> and chat_turn:<id> are joined through referent:<id>": all 223 labels of the last 14 days were
    # ids and joining words (2026-12-22), and a claim about an id would be a guess, as with a reading's bare URL. So its label never
    # counts. With UNDERSTANDING_FINDINGS_ENABLED the caller passes the words of what it is about as ``body``
    # (orion/exploration/words.py, issue #5744). Without them it can support nothing.
    "exploration_finding": EvidenceRule("finding"),
    "reading_turn": _BODY,  # Orion's journal entry about the reading; the label is often a bare URL
    "reverie_question": _LABEL,
    "dream_day": _LABEL,
    "dream_cycle": _NONE,  # "dream cycle: pressure" on every row
    "memory_episode": _BODY,  # episode_memory.statement
    "consolidation_window_close": _NONE,  # says only that a window closed
    "goal_episode": _LABEL,
    "project_step": _LABEL,
    "intention_close": _LABEL,
    "personality_choice": _LABEL,
    # world and perception
    "vision_percept": EvidenceRule("template", ("entities",)),
    "presence_transition": EvidenceRule("template", ("from_state", "to_state")),
    "room_arrival": EvidenceRule("template", ("stream_id",)),
    # Hub's button. The words are the stored label. It names the button, never who pressed or why. Nothing here compares the
    # label with the state, and the chronicle never rewrites a stored one: Hub's write_camera_switch_event is the only
    # writer and makes both from one argument.
    "camera_switch": EvidenceRule("template", ("stream_id", "state")),
    "street_event": _LABEL,
    "office_session": _LABEL,
    "retro_play": _LABEL,
    "retro_look": _LABEL,
    "visual_run": _NONE,  # renders as "visual run" until issue #3892 gives it words
    "embodied_action": EvidenceRule("template", ("status",)),
    "embodied_body_event": EvidenceRule("template", ("kind",)),
    "embodied_roam": EvidenceRule("template", ("ended_reason",)),
    # Who was on camera (Juniper's yes of 2026-12-30). The words say who said it: a camera told a name, or Juniper did. One she took back
    # supports nothing (_TAKEN_BACK), nor does a name she then called wrong (gather). No live name_told row was there to read: no camera
    # may tell a name yet. Its words are pinned by a test on the writer's own function.
    "name_told": _LABEL,
    "name_correction": _LABEL,
    "who_told": _LABEL,
    # body and reliability
    "arousal_transition": _LABEL,
    "faculty_status_changed": EvidenceRule("label", ("faculty",)),  # the label is only the new status (issue #5673)
    "prediction_surprise": _LABEL,
    "expectation_result": _LABEL,  # one settled guess of Orion's own (orion-prediction): what I expected, and what came of it
    "experiment_result": _LABEL,
    "rest_transition": EvidenceRule("template", ("host", "from", "to")),
    # Feeling Patch 2: the now label already carries kind, valence, activation and causes. No region words.
    "feeling_transition": EvidenceRule("template", ("kind", "valence", "activation")),
}
ALLOWED_KINDS: frozenset[str] = frozenset(EVIDENCE_RULES)

# Never evidence in Step 1a. With ALLOWED_KINDS this must partition TemporalSourceKind exactly
# (test_understanding_kind_partition). At runtime an unknown kind is refused because it is not in ALLOWED_KINDS.
EXCLUDED_KINDS: frozenset[str] = frozenset({
    # bookkeeping and high-frequency telemetry
    "gpu_wait", "body_binding", "attention_row", "attention_loop_raised", "attention_loop_verdict",
    "field_dominance_run", "metacog_observation", "hub_browse", "visual_deferral", "rhythm_measure",
    "action_outcome",  # joins in Step 1b (issue #5658)
    # A new kind starts excluded. It had no live row when it was added (PR #5802), so nobody has read what it renders.
    # To allow it: EvidenceRule("template", ("verdict", "day")), like its sibling "chore".
    "letter_chore",
    "dream_hypothesis",  # blind experiment join key: never cited
    # The same: allow it as _LABEL once a live row was read (issue #5348).
    "choice_sitting",
    "camera_answer",  # the same: allow it as EvidenceRule("template", ("question", "answer")) once a live row was read
    "integration_measure",  # shadow-only, and a number nothing may use (issue #3296)
    "autopilot_turn",  # what the small model said unread is no evidence of what Orion thinks
    "understanding_version",  # an earlier picture is never evidence for a later one (design rule 5)
    "wonder_sitting",  # a sitting is not evidence for a later picture of what is going on
    "look_back_day",  # what Orion said of an act is read by nothing (spec 2026-12-24), and the row holds only that they looked
    "feeling_noticed",  # the change behind it is the evidence, and Orion's words about it are not for judging
    "mind_change",  # what Orion makes of things now is no evidence of what happened, and the row holds no words
    "someone_moment",  # had no live row when it was added: allow it as _LABEL once one was read
    "with_you_ask",  # had no live row when it was added: allow it as _LABEL once one was read
    "feeling_rollup_lane_failed",  # a diagnostic that the daily rollup write failed; not a feeling
    "reverie_chain", "expectation_verdict",  # retired
})

# A blank stored label on one of these loses the event's words, so the first blank row raises the alert. No stored
# row of any of them was blank on 2026-12-22 (all history). reading_turn needs its body as well, and so does an
# exploration_finding: its own label is only ids.
LABEL_DEPENDENT_KINDS: frozenset[str] = frozenset(
    {k for k, r in EVIDENCE_RULES.items() if r.source == "label"} | {"reading_turn", "exploration_finding"})


_TAKEN_BACK = frozenset({"name_correction", "who_told"})     # payload.withdrawn_at: the same row, rewritten by the store


@dataclass(frozen=True)
class Evidence:
    text: str
    readable: bool
    reason: Optional[UnreadableReason] = None


def event_payload(event: Mapping[str, Any]) -> Mapping[str, Any]:
    """The stored payload under either name a reader gives it (``payload`` in the now, ``payload_json`` in the table)."""
    for key in ("payload", "payload_json"):
        if isinstance(event.get(key), Mapping):
            return event[key]
    return {}


def _clean(value: Any, limit: Optional[int] = None) -> str:
    text = " ".join(str(value if value is not None else "").split())
    return text if limit is None or len(text) <= limit else text[: limit - 1] + "…"


def _has_content(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return any(_has_content(v) for v in value)
    return _clean(value) not in ("", "None", "null")  # the last two are a missing value that was written out as text


def _chat_body(body: Mapping[str, Any]) -> str:
    parts = [("message", _clean(body.get("prompt"), CHAT_BODY_MAX)), ("reply", _clean(noted_reply(body), CHAT_BODY_MAX))]
    if not any(ch.isalpha() for _, text in parts for ch in text):
        return ""  # "message:" and "reply:" are this function's words, not the turn's
    return " | ".join(f"{word}: {text}" for word, text in parts if text)


def _memory_body(body: Mapping[str, Any]) -> str:
    return "" if body.get("invalid_at") is not None else _clean(body.get("statement"), MEMORY_BODY_MAX)


def _reading_body(body: Mapping[str, Any]) -> str:
    return _clean(body.get("body"), READING_BODY_MAX)


def _number(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _curiosity_body(body: Mapping[str, Any]) -> str:
    """At most 3 priors, largest confidence change first, then newly formed ones, then unchanged ones."""
    ranked: list[tuple[int, float, str]] = []
    for entry in body.get("per_prior") or []:
        if not isinstance(entry, Mapping) or not _clean(entry.get("prior_id")):
            continue
        before, after = _number(entry.get("before")), _number(entry.get("after"))
        prior = _clean(entry.get("prior_id"), 160)
        if after is None:
            continue
        if before is None:
            ranked.append((1, 0.0, f"formed {prior} at {after:.2f}"))
        elif before != after:
            ranked.append((0, -abs(after - before), f"moved {prior} from {before:.2f} to {after:.2f}"))
        else:
            ranked.append((2, 0.0, f"tested {prior}, stayed at {after:.2f}"))
    ranked.sort(key=lambda r: r[:2])  # stable: ties keep the stored order
    return "; ".join(text for _, _, text in ranked[:PRIOR_ENTRIES_MAX])


_BODY_WORDS = {
    "chat_turn": _chat_body,
    "memory_episode": _memory_body,
    "reading_turn": _reading_body,
    "curiosity_run": _curiosity_body,
}


def evidence_text(event: Mapping[str, Any], body: Optional[Mapping[str, Any]] = None) -> Evidence:
    """The words of one stored event, and whether they can support a claim.

    ``body`` is the row the caller read by ``source_ref`` for a ``body`` kind: {prompt, response}, {statement, invalid_at},
    {body} or {per_prior}. For an exploration_finding: {words}. For an ``arousal_transition`` it may be {shift}. The caller checks
    ALLOWED_KINDS first; a kind with no rule raises KeyError."""
    kind = str(event["source_kind"])
    rule = EVIDENCE_RULES[kind]
    payload = event_payload(event)
    own = _clean(event.get("label"))
    text = now_label(kind, event.get("label"), event.get("verdict"), payload)

    def no(reason: UnreadableReason) -> Evidence:
        return Evidence(text=text, readable=False, reason=reason)

    if rule.source == "none" or (rule.source == "finding" and body is None):
        return no("no_content")
    if kind in LABEL_DEPENDENT_KINDS and not own:
        return no("label_missing")
    if kind in _TAKEN_BACK and payload.get("withdrawn_at"):
        return no("no_content")
    worded = any(ch.isalpha() for ch in own)  # a label of digits alone says nothing, on any kind
    if rule.source == "label" and not worded:
        return no("numbers_only")
    if not own and _HOLE.search(text):
        return no("fields_missing")  # "room presence None -> absent" would tell the model something false
    if not all(_has_content(payload.get(f)) for f in rule.fields):
        return no("fields_missing")  # a label does not make up for it: "room presence None -> home" can be a label too
    if rule.source == "label" and rule.fields:
        text = f"{text} | " + ", ".join(f"{f}: {_clean(payload[f], 200)}" for f in rule.fields)
    if kind == "arousal_transition" and (shift := _clean((body or {}).get("shift"))):
        text = f"{text} | {shift}"  # only when AROUSAL_SPELL_UNDERSTANDING_ENABLED: orion/feeling/shift.py
    if rule.source == "body":
        words = _BODY_WORDS[kind](body or {})
        if not any(ch.isalpha() for ch in words):
            return no("body_missing")
        text = f"{text} | {words}"
    if rule.source == "finding":  # in place of the label, which is ids: a small model copies those badly
        words = _clean((body or {}).get("words"))
        if not any(ch.isalpha() for ch in words):
            return no("body_missing")
        text = f"exploration finding: {words}"
    return Evidence(text=text, readable=True)


def said_first(event: Mapping[str, Any], body: Optional[Mapping[str, Any]], text: str) -> str:
    """The part of ``text`` that is a source for words that "Who am I now?" also has: what somebody else said in a chat turn, and a want
    where Orion spoke it (the story names wants, so it has their words from there). A reply, a thought, a reverie or a letter can
    repeat the answer, so it is no source. Not seen: a message that quotes Orion, and a want that repeats the answer."""
    kind = str(event["source_kind"])
    return _clean((body or {}).get("prompt"), CHAT_BODY_MAX) if kind == "chat_turn" else text if kind == "orion_want" else ""


def label_lost_by_kind(events: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Kinds whose words come from the stored label, with a blank one. Any entry is an alert, not a rate."""
    return dict(Counter(str(e["source_kind"]) for e in events
                        if str(e["source_kind"]) in LABEL_DEPENDENT_KINDS and not _clean(e.get("label"))))
