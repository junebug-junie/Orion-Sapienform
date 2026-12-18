"""Pure helpers for the cortex-generated town speech bridge.

No I/O. The worker owns the cortex RPC + AI Town injection; these helpers only
decide *whether* Orion should speak, *what* to prompt the cortex with, and
*whether* a candidate reply is safe to inject (anti empty-shell guard).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from orion.schemas.embodiment import WorldPerceptionV1

_MAX_RECENT_LINES = 4


def _participants(conversation: dict[str, Any]) -> list[str]:
    for key in ("participants", "members", "player_ids"):
        raw = conversation.get(key)
        if isinstance(raw, list) and raw:
            return [str(p) for p in raw]
    return []


def should_speak(perception: WorldPerceptionV1, own_player_id: str) -> bool:
    """True only when ``own_player_id`` is a participant of an active conversation."""
    own = str(own_player_id or "").strip()
    if not own:
        return False
    convo = perception.active_conversation
    if not isinstance(convo, dict) or not convo:
        return False
    return own in _participants(convo)


def _interlocutor_name(perception: WorldPerceptionV1, own_player_id: str) -> str:
    convo = perception.active_conversation or {}
    other = convo.get("other") if isinstance(convo, dict) else None
    if isinstance(other, dict):
        name = other.get("name") or other.get("player_id")
        if name:
            return str(name)
    # Fall back to the nearest known nearby player's name.
    parts = [p for p in _participants(convo) if p != str(own_player_id)]
    by_id = {str(n.get("player_id")): n for n in (perception.nearby_players or [])}
    for pid in parts:
        n = by_id.get(pid)
        if n and n.get("name"):
            return str(n["name"])
        if pid:
            return pid
    return "the other person"


def _recent_lines(conversation: dict[str, Any]) -> list[str]:
    msgs = conversation.get("messages")
    lines: list[str] = []
    if isinstance(msgs, list):
        for m in msgs[-_MAX_RECENT_LINES:]:
            if not isinstance(m, dict):
                continue
            author = m.get("author") or m.get("name") or m.get("player_id") or "?"
            text = str(m.get("text") or m.get("message") or "").strip()
            if text:
                lines.append(f"{author}: {text}")
    return lines


def latest_partner_line(perception: WorldPerceptionV1, own_player_id: str) -> Optional[str]:
    """Return the latest non-Orion utterance in the active town conversation."""
    convo = perception.active_conversation or {}
    if not isinstance(convo, dict):
        return None
    own = str(own_player_id or "").strip()
    msgs = convo.get("messages")
    if not isinstance(msgs, list):
        return None
    for m in reversed(msgs):
        if not isinstance(m, dict):
            continue
        author_id = str(m.get("author_id") or m.get("player_id") or "").strip()
        author = str(m.get("author") or m.get("name") or "").strip().lower()
        # The id decides when there is one: a partner named "Orion" is still a partner.
        if (author_id == own) if author_id else (author == "orion"):
            continue
        text = str(m.get("text") or m.get("message") or "").strip()
        if text:
            return text
    return None


def _nearby_landmarks_clause(perception: WorldPerceptionV1) -> str:
    """Scene-grounding clause, reference only -- not a required topic.

    Landmarks come from EMBODIMENT_LOCATIONS_JSON via perception.py's
    nearby_landmarks; empty when the registry is empty/unconfigured, in which
    case this degrades to an empty string rather than an awkward mention.
    Only visible landmarks are surfaced -- is_visible is an approximate
    line-of-sight check (perception.py's _has_line_of_sight), so Orion isn't
    prompted to reference something a wall/obstacle would actually be blocking.
    """
    landmarks = getattr(perception, "nearby_landmarks", None) or []
    named = [
        str(lm.get("name")) for lm in landmarks
        if lm.get("name") and lm.get("is_visible", True)
    ]
    if not named:
        return ""
    return f"Nearby: {', '.join(named)}.\n"


def build_speech_prompt(perception: WorldPerceptionV1, own_player_id: str) -> str:
    """Prompt for a town utterance anchored on the latest partner line."""
    convo = perception.active_conversation or {}
    interlocutor = _interlocutor_name(perception, own_player_id)
    lines = _recent_lines(convo) if isinstance(convo, dict) else []
    context = "\n".join(lines) if lines else "(no prior lines)"
    latest = latest_partner_line(perception, own_player_id)
    landmarks_clause = _nearby_landmarks_clause(perception)
    if not latest:
        # Orion opens the conversation. The old reply prompt here said "answer this
        # latest line: (no partner line yet) ... or reply with an empty string", and
        # the model reasoned at length over whether to speak at all; live 2026-10-29
        # that reasoning (c:608777) and "[]" (c:609091) were posted as Orion's lines.
        # Turn-taking in the worker already decides when Orion speaks.
        return (
            f"You are Orion, embodied in the town. You just started a conversation with {interlocutor}.\n"
            f"{landmarks_clause}"
            f"Recent context, reference only:\n{context}\n\n"
            f"Say your opening line to {interlocutor}, in character. A short greeting is enough. "
            f"One or two short spoken sentences. Stay in-scene — no stage directions, no list. "
            f"A nearby place is optional, not the subject."
        )
    latest_line = latest
    return (
        f"You are Orion, embodied in the town, in a conversation with {interlocutor}.\n"
        f"{landmarks_clause}"
        f"Your task is to answer this latest line from {interlocutor}:\n"
        f"{latest_line}\n\n"
        f"Recent context, reference only:\n{context}\n\n"
        f"Speak to {interlocutor} in character, as a real reply to the latest line above — "
        f"not a dismissive acknowledgment and not a chat-bubble scrap. "
        f"Match substance to what they said: a greeting can stay brief; a question, plan, "
        f"or technical point deserves a clear answer (a few short spoken sentences is fine). "
        f"Stay spoken and in-scene — no essay, no list dump, no stage directions. "
        f"Do not copy, paraphrase, or continue Orion's previous line unless the latest line asks for it. "
        f"If the latest line is a goodbye or departure, acknowledge the departure naturally."
    )


def is_injectable(reply_text: Optional[str]) -> bool:
    """Anti empty-shell guard: a reply is speech only if it holds a letter or digit
    and is not a plumbing error report.

    Live 2026-10-29 (c:609091) Orion posted ``[]``: an empty structured answer is a
    non-empty string, so a bare whitespace check let it through.
    """
    from orion.cognition.cortex_payload_extract import looks_like_error_text

    text = str(reply_text or "")
    return any(ch.isalnum() for ch in text) and not looks_like_error_text(text)


def _normalize_spoken_line(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text).lower())).strip()


def own_recent_lines(perception: WorldPerceptionV1, own_player_id: str) -> list[str]:
    """Orion's own spoken lines in the active conversation (most recent last).

    Capped to ``_MAX_RECENT_LINES`` so short early tokens (ok/thanks) do not
    permanently block legitimate reuse later in a long chat.
    """
    own = str(own_player_id or "").strip()
    convo = perception.active_conversation or {}
    messages = convo.get("messages") if isinstance(convo, dict) else None
    if not isinstance(messages, list):
        return []
    out: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        author_id = str(msg.get("author_id") or msg.get("author") or "").strip()
        author_name = str(msg.get("author_name") or msg.get("author") or "").strip().lower()
        if author_id != own and author_name not in {"orion", "oríon"}:
            continue
        line = str(msg.get("text") or "").strip()
        if line:
            out.append(line)
    return out[-_MAX_RECENT_LINES:]


def is_self_repeat(reply_text: Optional[str], perception: WorldPerceptionV1, own_player_id: str) -> bool:
    """True when the candidate reply matches one of Orion's own prior lines exactly (normalized)."""
    if not is_injectable(reply_text):
        return False
    norm = _normalize_spoken_line(str(reply_text))
    if not norm:
        return False
    return any(_normalize_spoken_line(line) == norm for line in own_recent_lines(perception, own_player_id))


# Same cut as the NPC gate in orion-live-turn-roles.patch. Measured there on
# 9,391 town turns: overlap >= 0.7 is a copy; below that is a shared topic.
# Lines under 4 words are exempt. After a question only an exact copy counts,
# because a real answer restates the question.
# A negation-only change still scores over 0.7 ("is fine" vs "is not fine"
# is 6/7) but it is a denial, not a copy. The score stays raw Jaccard.
_PARTNER_ECHO_MIN_OVERLAP = 0.7
_PARTNER_ECHO_MIN_WORDS = 4
# Shapes left after the spoken-line normalizer strips the apostrophe.
# "isn't" becomes "isn" and "t". "isn't" typed without an apostrophe stays "isnt".
# A lone "t" is not a denial. It counts only when a contraction stem is in the
# same difference, because that is the other half of "isn't".
_NEGATION_TOKENS = frozenset({
    "not", "no", "never", "nor", "neither", "t",
    "isnt", "arent", "wasnt", "werent",
    "dont", "doesnt", "didnt",
    "cant", "couldnt", "wouldnt", "shouldnt",
    "hasnt", "havent", "hadnt", "wont", "mustnt",
    "isn", "aren", "wasn", "weren",
    "don", "doesn", "didn",
    "couldn", "wouldn", "shouldn",
    "hasn", "haven", "hadn", "mustn", "needn", "won",
})
_CONTRACTION_STEMS = _NEGATION_TOKENS - {"not", "no", "never", "nor", "neither", "t"}
_AUXILIARY_TOKENS = frozenset({
    "is", "are", "was", "were",
    "do", "does", "did",
    "can", "could", "would", "should",
    "have", "has", "had", "will", "must", "need",
})


def _word_set(text: str) -> set[str]:
    return {word for word in _normalize_spoken_line(text).split() if word}


def partner_echo_overlap(
    reply_text: Optional[str], perception: WorldPerceptionV1, own_player_id: str,
) -> Optional[float]:
    """Word-set overlap of the reply against the latest partner line.

    None when the gate does not apply (empty reply, under 4 words, or no
    partner line). Otherwise the Jaccard score, including a question, so a
    drop can be counted later. The score still counts "not" as just another
    word. ``is_partner_echo`` is what spares a negation-only change.
    """
    if not is_injectable(reply_text):
        return None
    partner = latest_partner_line(perception, own_player_id) or ""
    reply_words = _word_set(str(reply_text))
    partner_words = _word_set(partner)
    if len(reply_words) < _PARTNER_ECHO_MIN_WORDS or not partner_words:
        return None
    if partner.rstrip().endswith("?"):
        same = _normalize_spoken_line(str(reply_text)) == _normalize_spoken_line(partner)
        return 1.0 if same else 0.0
    shared = len(reply_words & partner_words)
    return shared / len(reply_words | partner_words)


def _negation_only_change(reply_words: set[str], partner_words: set[str]) -> bool:
    """True when the two lines differ only by a negation.

    Inserting "not", or swapping "is" for "isn't", keeps almost every word.
    That is a denial. Dropping or adding any other word is still a copy
    when the overlap is high enough.
    """
    extra_reply = reply_words - partner_words
    extra_partner = partner_words - reply_words
    if not extra_reply and not extra_partner:
        return False
    allowed = set(_NEGATION_TOKENS)
    if not ((extra_reply | extra_partner) & _CONTRACTION_STEMS):
        allowed.discard("t")
    if not extra_reply <= allowed:
        return False
    if not extra_partner <= (allowed | _AUXILIARY_TOKENS):
        return False
    return bool((extra_reply | extra_partner) & allowed)


def reply_adds_negation(
    reply_text: Optional[str], perception: WorldPerceptionV1, own_player_id: str,
) -> bool:
    """True when the reply's new words are a negation, not a dropped one.

    Taking "not" out of the partner's line is not a denial. The live count
    uses this so an affirmation is not logged as one.
    """
    partner = latest_partner_line(perception, own_player_id) or ""
    extra_reply = _word_set(str(reply_text or "")) - _word_set(partner)
    extra_partner = _word_set(partner) - _word_set(str(reply_text or ""))
    allowed = set(_NEGATION_TOKENS)
    if not ((extra_reply | extra_partner) & _CONTRACTION_STEMS):
        allowed.discard("t")
    return bool(extra_reply & allowed)


def is_partner_echo(reply_text: Optional[str], perception: WorldPerceptionV1, own_player_id: str) -> bool:
    """True when the reply copies the partner's latest line.

    Live 2026-12-10: Orion posted Sofia's line back to her word for word
    ("The mesh hum is fine, Orion..."). Exact self-repeat does not see that,
    because the line was hers, not Orion's. A one-word denial is not that
    copy: "is fine" answered with "is not fine" stays in the conversation.
    """
    score = partner_echo_overlap(reply_text, perception, own_player_id)
    if score is None:
        return False
    partner = latest_partner_line(perception, own_player_id) or ""
    if partner.rstrip().endswith("?"):
        return score == 1.0
    if score < _PARTNER_ECHO_MIN_OVERLAP:
        return False
    return not _negation_only_change(_word_set(str(reply_text)), _word_set(partner))
