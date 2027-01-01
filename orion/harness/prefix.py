from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from datetime import datetime, timezone, tzinfo

from orion.schemas.carried import BROUGHT_ROLE, is_carried_line
from orion.fcc.self_index_brief import append_self_index_harness_brief
from orion.gpu_pool.placement import ServingPlacement
from orion.harness.operator_brief import (
    HARNESS_UNIFIED_OPERATOR_BRIEF,
    harness_motor_instruction as _stance_motor_instruction,
)
from orion.dig.brief import append_dig_harness_brief
from orion.harness.situation_brief import append_situation_block_harness_brief
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.harness_finalize import HarnessEarlierLineV1, HarnessRepairOverlayV1
from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1
from orion.schemas.reading import ReadingToolBindingV1
from orion.schemas.thought import (
    AutonomySliceV1,
    CorePageV1,
    GroundingCapsuleV1,
    StanceHarnessSliceV1,
    ThoughtEventV1,
)
from orion.introspect.binding import introspect_binding_for_turn
from orion.substrate.relational.adapters.self_definition_ctx import lived_gist_lines
from orion.person_model.person import own_pronouns_line
from orion.introspect.brief import append_introspect_harness_brief
from orion.world_pulse_read.tools import append_reading_mcp_harness_brief

HARNESS_TASK_HEADER = (
    "TASK THIS TURN (respond to this message, read with the recent conversation above):"
)
HARNESS_STANCE_GUIDANCE_HEADER = (
    "STANCE GUIDANCE (how to approach the task above, not a replacement for it; "
    "anything here the task did not ask for is optional: do it only if it is cheap "
    "and directly serves the answer; a follow-up question the guidance asks you to "
    "pose is not extra work, so ask it after answering):"
)
PRIME_BLOCK_BRIEF = (
    "PRIME block: your own slow loop's state, read from Redis this turn. When you say what you "
    "are holding, last thought or asked for, keep the line's [prime_concern:...] / [thought:...] ref. "
    "If it says absent or not ticked, say you cannot see it; do not guess."
)
HARNESS_TURN_RULES_HEADER = (
    "TURN RULES AND TOOLS (binding for the task above; each tool note says when it applies):"
)


def _format_stance_slice(sl: StanceHarnessSliceV1) -> list[str]:
    lines = [
        f"Task mode: {sl.task_mode}",
        f"Conversation frame: {sl.conversation_frame}",
        f"Answer strategy: {sl.answer_strategy}",
    ]
    if sl.interaction_regime:
        lines.append(f"Interaction regime: {sl.interaction_regime}")
    if sl.response_priorities:
        lines.append(f"Response priorities: {', '.join(sl.response_priorities)}")
    if sl.response_hazards:
        lines.append(f"Response hazards: {', '.join(sl.response_hazards)}")
    return lines


def _format_autonomy_slice(sl: AutonomySliceV1) -> list[str]:
    """Compact self-signal block for the harness system prefix. Only emits
    lines for fields that are actually present -- never fabricates content."""
    lines: list[str] = ["SELF SIGNAL (autonomy)"]
    if sl.dominant_drive:
        lines.append(f"Dominant drive: {sl.dominant_drive}")
    if sl.active_tensions:
        lines.append(f"Active tensions: {', '.join(sl.active_tensions)}")
    if sl.pressure_trend:
        lines.append(f"Pressure trend: {sl.pressure_trend}")
    if sl.recent_actions:
        lines.append(f"Recent actions: {'; '.join(sl.recent_actions)}")
    return lines


_PROVENANCE_LABELS: dict[str, str] = {
    "live_runtime_projection": "live now",
    "derived_summary": "derived from context",
    "memory_recall": "retrieved memory",
    "static_identity_config": "static identity/config",
    "user_input": "user input",
}


def _format_context_provenance_block(context_provenance: dict[str, str]) -> list[str]:
    """One line per source kind present this turn, so the motor (which has its
    own tool access, e.g. MCP file reads) can tell live substrate signal apart
    from retrieved/static/tool-fetched content instead of guessing. See
    project_orion_substrate_bridge_confabulation for the incident this closes:
    a GitHub file fetch narrated as live computation "this turn"."""
    if not context_provenance:
        return []
    by_kind: dict[str, list[str]] = {}
    for key, kind in context_provenance.items():
        by_kind.setdefault(kind, []).append(key)
    lines = ["CONTEXT PROVENANCE (only 'live now' items are happening this turn)"]
    for kind in sorted(by_kind):
        label = _PROVENANCE_LABELS.get(kind, kind)
        lines.append(f"- {label}: {', '.join(sorted(by_kind[kind]))}")
    return lines


CORE_PAGE_RELATIONSHIP = "page:juniper"
# Juniper's fixed lines (orion/memory/pages/anchor.py, issue #3460): shown first in RELATIONSHIP.
CORE_PAGE_ANCHOR = "page:anchor"
# Orion's "how I came to be" (orion/memory/pages/origin.py, issue #3462): in WHO YOU ARE, right after
# Orion's own self-definition lines.
CORE_PAGE_ORIGIN = "page:origin"
# Orion's "what has mattered lately" (orion/memory/pages/lately.py, issue #3463): at the top of
# DURABLE MEMORY, before the recall digest.
CORE_PAGE_LATELY = "page:lately"
# The prefix of Orion's own identity lines (self-definition, lived answers). Same value as
# orion/substrate/relational/adapters/self_definition_ctx.py SELF_DEFINITION_MARKER.
_OWN_WORDS_MARKER = "In my own words"


def _core_page(capsule: GroundingCapsuleV1, concept_id: str) -> CorePageV1 | None:
    for page in capsule.core_pages:
        if page.concept_id == concept_id and page.text.strip():
            return page
    return None


def _relationship_page(capsule: GroundingCapsuleV1) -> CorePageV1 | None:
    return _core_page(capsule, CORE_PAGE_RELATIONSHIP)


def _relationship_policy_lines(bullets: list[str]) -> list[str]:
    """The identity-yaml relationship bullets, kept under RESPONSE POLICY once Orion's own page
    holds RELATIONSHIP. Bare role words ("co-architect", "steward") read as one line; the
    how-to-meet-her bullets stay as they are."""
    roles = [b.strip() for b in bullets if b.strip() and len(b.split()) <= 3 and not b.strip().endswith(".")]
    rest = [b for b in bullets if b.strip() and b.strip() not in roles]
    out = [f"My roles with Juniper: {', '.join(roles)}."] if roles else []
    return out + rest


def _voice_note_lines(capsule: GroundingCapsuleV1) -> list[str]:
    """Orion's voice note (voice mirror), cut at VOICE_NOTE_RENDER_CHARS by fit_to_budget (sentence end, else word + "…")."""
    from orion.personality.voice_mirror import VOICE_NOTE_CONCEPT_ID, VOICE_NOTE_RENDER_CHARS, voice_note_header
    from orion.text_fit import fit_to_budget

    note = _core_page(capsule, VOICE_NOTE_CONCEPT_ID)
    if note is None:
        return []
    text = fit_to_budget(note.text.strip(), VOICE_NOTE_RENDER_CHARS)
    if not text:
        return []
    return [voice_note_header(note.version, note.written_at), text]


def _who_you_are_lines(capsule: GroundingCapsuleV1) -> list[str]:
    """Identity bullets, with Orion's chat showing note (whole, never cut), one-line self:body
    pointer, and page:origin right after the leading self-definition lines ("In my own words ..."),
    or first when there are none. Then Orion's voice note, then the lived block (Orion's short
    versions of the pinned lived answers, plus at most one full answer; `lived_gist_lines`), then
    the positions they hold as theirs (orion/curiosity/wonder_shown.py), then the authored bullets. Without any of them the bullets render as before."""
    from orion.self_state.formatting import format_body_pointer_line, format_showing_lines

    identity = [f"- {item}" for item in capsule.identity_summary]
    showing = format_showing_lines(getattr(capsule, "showing_note", None))
    body_line = format_body_pointer_line(getattr(capsule, "self_body", None))
    body = [f"- {body_line}"] if body_line else []
    origin = _core_page(capsule, CORE_PAGE_ORIGIN)
    voice = _voice_note_lines(capsule)
    lived = lived_gist_lines(capsule.lived_gists, capsule.lived_full) + list(getattr(capsule, "positions", None) or [])
    if not showing and not body and origin is None and not voice and not lived:
        return identity
    at = 0
    while at < len(capsule.identity_summary) and str(capsule.identity_summary[at]).startswith(_OWN_WORDS_MARKER):
        at += 1
    page: list[str] = []
    if origin is not None:
        stamp = f", written {origin.written_at}" if origin.written_at else ""
        page = [f"How I came to be, in my own words ({origin.concept_id} v{origin.version}{stamp}, "
                f"from {origin.evidence_count} cited records):", origin.text.strip()]
    return identity[:at] + showing + body + page + voice + lived + identity[at:]


def _format_grounding_self_block(capsule: GroundingCapsuleV1) -> list[str]:
    """Compact motor self block: identity + relationship + continuity/memory + policy.

    RELATIONSHIP is Orion's own page:juniper when the capsule carries one (core memory pages,
    Phase 1a); the identity-yaml relationship bullets then move under RESPONSE POLICY. Juniper's
    fixed page:anchor lines, when present, come first in RELATIONSHIP, with or without a page
    (issue #3460). Orion's page:origin sits in WHO YOU ARE right after the self-definition (issue
    #3462). Orion's page:lately opens DURABLE MEMORY, above the recall digest (issue #3463). Without
    any page, the slots render exactly as before."""
    lines: list[str] = ["WHO YOU ARE"]
    lines.extend(_who_you_are_lines(capsule))
    # Orion's own pronouns, last in WHO YOU ARE (issue #4211). Built from people.yaml, never from the
    # self-definition: a model rewrites that each run and could drop the line.
    pronouns = own_pronouns_line()
    if pronouns:
        lines.append(f"- {pronouns}")
    # Measured by code, so it has its own heading and never sits among Orion's own words (Patch 6).
    operational = getattr(capsule, "operational_self", None) or []
    lines.extend(operational)
    if operational:
        lines.append("- (If I use one of these, I use it exactly as shown and say it was measured.)")
    page = _relationship_page(capsule)
    anchor = _core_page(capsule, CORE_PAGE_ANCHOR)
    policy = list(capsule.response_policy_summary)
    page_label = ""
    if page is not None:
        stamp = f", written {page.written_at}" if page.written_at else ""
        page_label = (f"{page.concept_id} v{page.version}{stamp}, from {page.evidence_count} cited records")
    if anchor is not None:
        # Juniper's fixed lines first, whatever else is there; the fold never writes them.
        lines.append("RELATIONSHIP")
        lines.append(anchor.text.strip())
        if page is not None:
            lines.append(f"Who Juniper is to me, in my own words ({page_label}):")
            lines.append(page.text.strip())
            policy = _relationship_policy_lines(list(capsule.relationship_summary)) + policy
        else:
            lines.extend(f"- {item}" for item in capsule.relationship_summary)
    elif page is not None:
        lines.append(f"RELATIONSHIP (who Juniper is to me, in my own words: {page_label})")
        lines.append(page.text.strip())
        policy = _relationship_policy_lines(list(capsule.relationship_summary)) + policy
    elif capsule.relationship_summary:
        lines.append("RELATIONSHIP")
        lines.extend(f"- {item}" for item in capsule.relationship_summary)
    digest = (capsule.memory_digest or capsule.continuity_digest or "").strip()
    lately = _core_page(capsule, CORE_PAGE_LATELY)
    concept_titles = [str(t).strip() for t in (getattr(capsule, "concept_page_titles", None) or []) if str(t).strip()]
    if digest or lately is not None or concept_titles:
        lines.append("DURABLE MEMORY / CONTINUITY")
    if lately is not None:
        stamp = f", written {lately.written_at}" if lately.written_at else ""
        lines.append(f"What has mattered lately, in my own words ({lately.concept_id} v{lately.version}{stamp}, "
                     f"from {lately.evidence_count} cited records):")
        lines.append(lately.text.strip())
    if concept_titles:
        shown = concept_titles[:20]
        extra = f" and {len(concept_titles) - 20} more" if len(concept_titles) > 20 else ""
        lines.append(
            "Guarded concept pages (open with `orion.dig page <slug>`): "
            + ", ".join(shown) + extra
        )
    if digest:
        lines.append(digest)
    if policy:
        lines.append("RESPONSE POLICY")
        lines.extend(f"- {item}" for item in policy)
    lines.extend(_format_context_provenance_block(capsule.context_provenance))
    return lines


_RECENT_TURN_ROLE_LABELS: dict[str, str] = {
    "user": "User",
    "assistant": "Orion (you, prior turn)",
    "system": "System",
    BROUGHT_ROLE: "Other people's words, brought by Juniper",
}
# Of a line like that the stance reads this much. The usual trim would leave it some 200 characters of the thread.
_BROUGHT_TRIM_CHARS = 2000


# Juniper's wall clock. Hosts run UTC; a bare UTC time reads wrong to both
# Juniper and the motor ("6 pm" vs "midnight"), so history renders local.
# Same key and default as the Situation block's own timezone
# (orion/situational/context.py, ORION_SITUATION_TIMEZONE) so the two can
# never disagree inside one prompt.
_JUNIPER_TZ_DEFAULT = "America/Denver"
# Gaps up to this read as one sitting; longer gets an explicit marker so the
# motor cannot fold an overnight silence into "just now".
_RECENT_TURN_GAP_MARKER_SEC = 3600.0

_logger = logging.getLogger(__name__)


def _juniper_tz() -> tuple[tzinfo, str]:
    """(tz, label). Falls back to UTC -- labeled UTC, never 'local' -- when
    the zone cannot load, so the prompt never states a false local time."""
    name = (os.environ.get("ORION_SITUATION_TIMEZONE") or "").strip() or _JUNIPER_TZ_DEFAULT
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name), "Juniper's local time"
    except Exception:  # noqa: BLE001 -- missing tzdata must not break a turn
        _logger.warning("recent_turn_timezone_unavailable tz=%s; rendering UTC", name)
        return timezone.utc, "UTC"


def _format_local_time(at: datetime, tz: tzinfo) -> str:
    """'Thu Oct 15, 6:08 pm' in Juniper's timezone. Naive means UTC."""
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    local = at.astimezone(tz)
    hour = local.hour % 12 or 12
    ampm = "am" if local.hour < 12 else "pm"
    return f"{local:%a %b} {local.day}, {hour}:{local:%M} {ampm}"


def _format_gap(seconds: float) -> str | None:
    """'(-- about 16 hours pass --)' when the gap is over the threshold."""
    if seconds <= _RECENT_TURN_GAP_MARKER_SEC:
        return None
    hours = seconds / 3600.0
    if hours < 48:
        n = max(1, int(hours + 0.5))
        span = f"{n} hour" + ("" if n == 1 else "s")
    else:
        n = int(hours / 24.0 + 0.5)
        span = f"{n} day" + ("" if n == 1 else "s")
    return f"(\u2014 about {span} pass \u2014)"


def _gap_line(earlier: datetime | None, later: datetime | None) -> str | None:
    if earlier is None or later is None:
        return None
    if earlier.tzinfo is None:
        earlier = earlier.replace(tzinfo=timezone.utc)
    if later.tzinfo is None:
        later = later.replace(tzinfo=timezone.utc)
    return _format_gap((later - earlier).total_seconds())


_EARLIER_LINE_ENDS = {
    "stopped": "Juniper stopped that turn, so no answer came.",
    "failed": "That turn failed, so no answer came.",
    "deferred": "You put that turn off, so no answer came.",
    "dropped": "That message never got a turn, so no answer came.",
    "answered": "You answered.",
}
_NO_END_FOUND = "No answer of yours to it was found, and how that turn ended is not known."
# Only what is known. "The check" is the 5b judge, and it can be wrong.
_EARLIER_LINE_SETTLED = {
    "open": "The check of that answer said that something of this line still stands.",
    "unseen": "That answer was written without knowing of this line.",
    "unknown": "Whether that answer settled this line was not checked.",
    "told_open": "A later reply of yours was told of it, and the check said that something of it still stands.",
    "told_unknown": "A later reply of yours was told of it, and whether that settled it was not checked.",
}


def earlier_lines_text(lines: Sequence[HarnessEarlierLineV1]) -> str:
    """The autopilot lines that no reply settled, one per line, as the motor and the 5b judge read them. Empty for none."""
    tz, _label = _juniper_tz()
    out = []
    for item in lines:
        known = " ".join(p for p in (_NO_END_FOUND if item.end_inferred else _EARLIER_LINE_ENDS[item.turn_end], _EARLIER_LINE_SETTLED.get(item.settled or "")) if p)
        to = f', to her message "{" ".join(item.her_message.split())}"' if (item.her_message or "").strip() else ""
        out.append(f'- {_format_local_time(item.said_at, tz)}{to}, you said: "{" ".join(item.line.split())}" {known}')
    return "\n".join(out)


def format_recent_turns(
    recent_turns: list[TurnWindowMessageV1],
    *,
    now: datetime | None = None,
    max_content_chars: int | None = None,
) -> list[str]:
    """Bounded recent-history block for the harness prompt.

    Named as a distinct, explicitly-labeled section (not folded into 'DURABLE
    MEMORY / CONTINUITY', which is a periodic long-term digest, not verbatim
    recent turns) so the motor has a concrete, checkable reason not to answer
    each turn in isolation or default to an opening greeting past turn 1. See
    HarnessRunRequestV1.recent_turns's docstring for the gap this closes.
    Returns [] (no section at all) when there is no history -- an empty list
    means a genuinely fresh session, not a fabricated absence.

    Each line carries its own local time when the message has a real
    timestamp (TurnWindowMessageV1.at), and a gap marker sits between
    messages (and after the last one, measured to ``now``) when more than an
    hour passed. Without times the motor read "cut off" -> "night night" ->
    16 h silence -> "what's the latest?" as one continuous moment and
    invented a causal story (live 2026-10-16). Untimed messages render as
    before; no time or gap is ever guessed.

    ``max_content_chars`` trims each message: the stance pass reads the same
    block but needs the thread, not every word of a long reply.
    """
    if not recent_turns:
        return []
    tz, _ = _juniper_tz()
    # The header is chosen from the messages that render: it stops saying
    # "this session so far" only when at least one rendered line carries the
    # cross-chat mark (TurnWindowMessageV1.other_chat). If the copy patch is
    # missing and every message lacks the mark, the old header stays -- a
    # header claiming another chat with no marked line under it would be a lie.
    has_other_chat = any(getattr(msg, "other_chat", False) for msg in recent_turns)
    if has_other_chat:
        # A brand-new tab has none of its own chat lines: every user or
        # assistant line came from another chat. The system priming line is
        # unmarked and is not a chat line, so it must not hide this header.
        # Claiming "you are mid-conversation" there would be true of a
        # different window, so that case says where the thread actually is.
        chat_lines = [msg for msg in recent_turns if getattr(msg, "role", "") != "system"]
        only_other = bool(chat_lines) and all(
            getattr(msg, "other_chat", False) for msg in chat_lines
        )
        if only_other:
            header = (
                f"RECENT CONVERSATION (all from another chat, {len(recent_turns)} "
                "message(s) -- this chat has no lines of its own yet; the thread "
                "below is somewhere else)"
            )
        else:
            header = (
                f"RECENT CONVERSATION (across chats, {len(recent_turns)} prior "
                "message(s), including another chat -- you are mid-conversation, "
                "not opening a new one)"
            )
    else:
        header = (
            f"RECENT CONVERSATION (this session so far, {len(recent_turns)} prior "
            "message(s) -- you are mid-conversation, not opening a new one)"
        )
    lines = [header]
    prev_at: datetime | None = None
    for msg in recent_turns:
        gap = _gap_line(prev_at, msg.at)
        if gap:
            lines.append(gap)
        label = _RECENT_TURN_ROLE_LABELS.get(msg.role, msg.role)
        if msg.at is not None:
            when = _format_local_time(msg.at, tz)
            label = f"{label[:-1]}, {when})" if label.endswith(")") else f"{label} ({when})"
        if getattr(msg, "other_chat", False):
            # The row has no device name, so the mark honestly says other chat,
            # never phone or laptop (missing question 1 in the design doc).
            label = f"{label[:-1]}, other chat)" if label.endswith(")") else f"{label} (other chat)"
        # Turns on different compute lanes run at once: say what is still open and what a late reply is for.
        for mark in (
            "another turn of yours is still answering this" if msg.still_answering else None,
            # Her own double quotes become single ones, so the quoted part ends where it should.
            "answering \"" + msg.answers.replace('"', "'") + "\"" if msg.answers else None,
        ):
            if mark:
                label = f"{label[:-1]}, {mark})" if label.endswith(")") else f"{label} ({mark})"
        content = msg.content
        limit = max_content_chars
        if limit is not None and is_carried_line(msg):
            limit = max(limit, _BROUGHT_TRIM_CHARS)
            if len(content) > limit:
                content = f"{content[:limit].rstrip()} … (cut here: {len(content) - limit} more characters, which you will see when you answer)"
        elif limit is not None and len(content) > limit:
            content = content[:limit].rstrip() + " …"
        lines.append(f"- {label}: {content}")
        prev_at = msg.at
    tail_gap = _gap_line(prev_at, now)
    if tail_gap:
        lines.append(tail_gap)
    return lines


def harness_motor_instruction(
    *,
    thought: ThoughtEventV1,
    answer_contract: AnswerContract | None,
) -> str:
    _ = answer_contract  # deprecated on unified motor path; kept for signature compat
    return _stance_motor_instruction(thought=thought)


def compile_harness_prefix(
    thought: ThoughtEventV1,
    *,
    repair_overlay: HarnessRepairOverlayV1,
    user_message: str = "",
    answer_contract: AnswerContract | None = None,
    workspace: str | None = None,
    prior_tool_fetch_names: list[str] | None = None,
    serving_placement: ServingPlacement | None = None,
    recent_turns: list[TurnWindowMessageV1] | None = None,
    situation_prompt_fragment: str | None = None,
    reading_binding: ReadingToolBindingV1 | None = None,
    reading_only: bool = False,
    wonder_binding: dict[str, Any] | None = None,
    working_notes_block: str | None = None,
    map_reminder_block: str | None = None,
    now: datetime | None = None,
    prime_block: str | None = None,
    first_reply: str | None = None,
    earlier_lines: Sequence[HarnessEarlierLineV1] = (),
) -> str:
    """Orion capability: motor-context assembly for the unified turn.

    Deterministically materializes the stance-conditioned context of the FCC
    motor prompt, in render order: the unified operator brief, grounding self
    block, backend self-context, situation context, prior tool-fetch line,
    recent-turn history, the task header and user message, the stance guidance
    header with Thought imperative, stance slice, autonomy slice and strain
    refs, then (under the turn-rules header on user-message turns) the repair
    overlay, enabled MCP tool briefs (including orion-introspect),
    and (when a situation fragment was rendered) the canonical Situation-block explainer
    (orion/harness/situation_brief.py). The full `claude -p` prompt is this
    prefix plus the harness_motor_instruction that build_harness_prompt
    (runner.py) appends on user-message turns — check both when chasing
    unexpected motor context.

    Runtime evidence: the compiled prompt is what run_fcc_turn spawns with.
    Start here when the motor acted without stance or grounding context it
    should have had, or with context it should not have had.
    """
    _ = answer_contract  # deprecated on unified motor path; kept for signature compat
    if wonder_binding is not None:
        from orion.curiosity.wonder import wonder_prefix as _wonder_prefix
        from orion.wonder.hands import called_names

        now_utc = now if now is not None else datetime.now(timezone.utc)
        tz, tz_label = _juniper_tz()
        when = str(wonder_binding.get("when") or f"{_format_local_time(now_utc, tz)} ({tz_label})")
        place = str(wonder_binding.get("place") or "here")
        holding = str(wonder_binding.get("holding") or "")
        head = _wonder_prefix(place=place, when=when, holding=holding,
                              hands=called_names(allow_living_it=bool(wonder_binding.get("allow_living_it"))))
        return f"{head}\n\n{user_message.strip()}" if user_message.strip() else head

    parts: list[str] = [HARNESS_UNIFIED_OPERATOR_BRIEF.strip()]

    capsule = thought.grounding_capsule
    if capsule is not None and (
        capsule.identity_summary
        or capsule.lived_gists
        or capsule.lived_full
        or getattr(capsule, "showing_note", None)
        or getattr(capsule, "self_body", None)
        or getattr(capsule, "operational_self", None)
        or getattr(capsule, "positions", None)
    ):
        parts.extend(_format_grounding_self_block(thought.grounding_capsule))

    serving_line = serving_placement.self_line() if serving_placement is not None else None
    if serving_line:
        # Answers "which real backend am I running on right now". Resolved by
        # the caller BEFORE this function runs (runner.py: the turn's GPU pool
        # lease role -> the pool's discovered profile for that role, else the
        # route's default model) so this stays a pure formatter. Never the
        # route's default stated as fact: under the GPU pool a call
        # can be served by another role (agent -> agent-gpu2 or chat), and the
        # old "currently serving this turn" line was then false about Orion
        # itself (docs/superpowers/specs/2026-09-24-gpu-pool-design.md,
        # "Transport-metric and reader impacts" item 5). Omitted entirely when
        # nothing true is known, rather than shown as a placeholder.
        parts.append(serving_line)

    if situation_prompt_fragment:
        # Resolved by orion-hub BEFORE this function runs (turn_orchestrator.py::
        # execute_unified_turn calls orion.situational.context.build_situation_for_ctx),
        # same treatment as serving_placement above -- this stays a pure
        # formatter, no network/DB calls of its own. Omitted entirely when falsy
        # (situation context disabled or failed to build) rather than shown as a
        # placeholder, so a turn with no situation data renders byte-identical to
        # before this parameter existed.
        parts.append(situation_prompt_fragment)

    if prime_block:
        # Rendered by orion-hub before the request is built (orion/prime/block.py::fetch_prime_block,
        # living Prime design Part 1): Prime's concerns, last thought, open asks and body read, each
        # line cited. Same treatment as the situation fragment: verbatim, omitted when falsy (the
        # HUB_PRIME_BLOCK_ENABLED kill switch, or an older Hub), so the prompt is then unchanged.
        parts.append(prime_block)

    stance_lines: list[str] = [
        f"Imperative: {thought.imperative}",
        f"Tone: {thought.tone}",
    ]
    stance_lines.extend(_format_stance_slice(thought.stance_harness_slice))
    if thought.autonomy_slice is not None:
        stance_lines.extend(_format_autonomy_slice(thought.autonomy_slice))
    if thought.strain_refs:
        stance_lines.append(f"Strain refs: {', '.join(thought.strain_refs)}")

    if prior_tool_fetch_names:
        # Cross-turn continuity within this same session (see
        # orion/harness/last_tool_fetch_cache.py): what you fetched via a
        # tool last turn, not what's computing live right now -- named
        # explicitly so it isn't confused with the latter (see
        # project_orion_substrate_bridge_confabulation for why that
        # distinction matters).
        parts.append(
            "Last turn you fetched content via tool: " + ", ".join(prior_tool_fetch_names)
        )

    # Prompt assembly time stands in for "when the message arrived": the
    # governor builds this right after the RPC lands. `now` is injectable
    # for tests only.
    now_utc = now if now is not None else datetime.now(timezone.utc)
    parts.extend(format_recent_turns(recent_turns or [], now=now_utc))
    if working_notes_block:
        # Rendered by the runner (orion/harness/working_notes.py): carried step notes, quoted,
        # plus where this turn writes its own. Omitted on non-chat turns.
        parts.append(working_notes_block)
    if map_reminder_block:
        # Pre-resolved by runner.py: title-only 'On your map:' lines (<=2, never bodies), or the weekly sitting's one line of counts.
        parts.append(map_reminder_block)

    if user_message.strip():
        parts.append(HARNESS_TASK_HEADER)
        tz, tz_label = _juniper_tz()
        parts.append(f"Current time: {_format_local_time(now_utc, tz)} ({tz_label})")
        parts.append(f"User message: {user_message.strip()}")
        if first_reply:
            parts.append(
                "On autopilot, to let Juniper know you hear her and are working on a response, you already said:\n"
                f"<first_reply>\n{first_reply.strip()}\n</first_reply>\n"
                "You had not thought about her message, looked at anything or done anything yet. This is that response. Do not "
                "say it again. If it promised something, that promise is not free: in this response do it, take it on in your own words, "
                "or take it back. Saying nothing about it is not allowed. If it said you did something, or got something wrong, own that "
                "in your own words and put it right."
            )
        if earlier_lines:
            parts.append(
                "Earlier in this conversation you said these on autopilot, before you had thought or looked, and no reply of yours "
                "is known to have settled them:\n<earlier_lines>\n" + earlier_lines_text(earlier_lines) + "\n</earlier_lines>\n"
                "Settle them in this response, whatever her new message is about: do what a line promised, take it on in your own words, "
                "or take it back. Saying nothing about a promise is not allowed. A line that promised and claimed nothing needs no word, and neither does "
                "one that you can see was settled in this conversation."
            )
        parts.append(HARNESS_STANCE_GUIDANCE_HEADER)
    parts.extend(stance_lines)

    trailing: list[str] = []
    if repair_overlay.mode != "default":
        trailing.append(f"Repair mode: {repair_overlay.mode}")

    if repair_overlay.prefix_overlay:
        trailing.append(repair_overlay.prefix_overlay)

    if repair_overlay.rule_lines:
        trailing.append("Rules: " + "; ".join(repair_overlay.rule_lines))

    append_self_index_harness_brief(trailing)
    append_reading_mcp_harness_brief(
        trailing, reading_binding=reading_binding, reading_only=reading_only
    )
    append_introspect_harness_brief(
        trailing, binding=introspect_binding_for_turn(reading_binding, reading_only=reading_only)
    )
    append_situation_block_harness_brief(
        trailing,
        situation_prompt_fragment=situation_prompt_fragment,
    )
    if prime_block:
        trailing.append(PRIME_BLOCK_BRIEF)
    append_dig_harness_brief(trailing, reading_only=reading_only)

    if trailing and user_message.strip():
        parts.append(HARNESS_TURN_RULES_HEADER)
    parts.extend(trailing)

    return "\n".join(parts)
