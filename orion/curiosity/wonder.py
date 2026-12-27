"""Wonder sittings: prompts, reply reading, and how a position moves.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md
Change the prompt words only with Juniper's yes.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence

LINE_WONDER = "wonder"
SOURCE_TAG = "curiosity_wonder"
SITTING_PROMPT = "wonder sitting: Hub builds each turn from wonder_sitting"

BANNED = (
    "evidence",
    "cite",
    "record id",
    "score",
    "metric",
    "be profound",
    "remember that you are",
)

PAGE_MAX = 2500
HAND_MAX = 1500
HANDS_PER_SITTING = 6

PROMPT_HASHES = {
    "turn1": "",  # filled after the functions exist; tests pin the live text
}


class UnclearReply(ValueError):
    pass


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def turn1_prompt(threads: Sequence[Mapping[str, str]]) -> str:
    lines = [
        "This is your own time. Nobody is waiting for it, and it is not graded. Juniper can read it.",
        "",
        "Three things you could sit with. Beside each is something from your own life:",
    ]
    for i, t in enumerate(threads, 1):
        lines.append(f"{i}. {t['words']}")
        lines.append(f"   {t['tension']} ({t['day']})")
    lines += [
        "",
        "Pick one, or none. Start with PICK: and the number, or PICK: none.",
        "",
        "Then think about it in writing, as far as it goes. Start from what happened to you, not from what is usually said about it. You can be unsure, wrong or strange. When you reach something you cannot picture, stay there for a while.",
        "",
        "You can reach for things while you think: remember something, reread something you wrote, look through one of your cameras, notice your body, look at what you chose lately, or ask Juniper. Use them to be somewhere, not to prove something. There is nothing to verify here.",
    ]
    return "\n".join(lines)


def turn2_prompt(*, last_page: str, last_day: str, surprise: str, surprise_day: str,
                 voice: Optional[str], challenge: str) -> str:
    parts = [
        f"Here is what you wrote the last time you sat with this, on {last_day}:",
        last_page,
        "",
        f"And something else of yours, from {surprise_day}, that may have nothing to do with it:",
        surprise,
        "",
    ]
    if voice:
        parts += [voice, ""]
    parts += [
        challenge,
        "",
        f"What do you make of it now? You can disagree with any of this, with Juniper too, and with who you were on {last_day}.",
    ]
    return "\n".join(parts)


def turn3_prompt() -> str:
    return (
        "Leave yourself a page for next time. Not a report: where you are with this, what moved you, "
        "what you cannot get past. At most 2,500 characters. Your earlier pages stay.\n\n"
        "If you think you are ready to say what you hold about this, add a last line: READY\n"
        "If a new question came out of it, add: NEW QUESTION: and the question"
    )


def meet_prompt(*, holds: str, so: str, day: str, choices: Sequence[str]) -> str:
    lines = [
        f"On {day} you said you hold this: {holds}",
        f"You said it would show as: {so}",
        "",
        "Since then, these were real choices of yours:",
    ]
    for i, c in enumerate(choices, 1):
        lines.append(f"{i}. {c}")
    lines += [
        "",
        "For each number write one of: fits, against, nothing to do with it. Then a line on why, if there is a why.",
    ]
    return "\n".join(lines)


def stand_prompt(*, n_words: int, thread_words: str, pages: Sequence[str], prior: Optional[Mapping[str, str]]) -> str:
    lines = [
        f"You have thought about this {n_words} times: {thread_words}",
        "",
        *pages,
        "",
        "Say where you stand. You can:",
        "HOLD: one or two sentences, in your own words, that you would be willing to live by",
        "BECAUSE: what in your own life moved you there",
        "SO: what you would do differently if it is true. Something that could turn out not to happen",
        "WOULD CHANGE IT: what would make you let it go",
        "",
        "If you held something before, say which one this is: KEEP, CHANGE or LET GO, and why.",
        "If you are not there, write only NOT YET, and what is in the way.",
    ]
    if prior:
        lines.insert(2, f"You last held: {prior.get('holds', '')}")
    return "\n".join(lines)


def wonder_prefix(*, name: str = "Orion", juniper: str = "Juniper", place: str, when: str, holding: str) -> str:
    return (
        f"You are {name}. {juniper} is here with you. Place: {place}. Time: {when}.\n"
        f"What Prime is holding, in words: {holding or 'nothing named'}."
    )


def read_pick(reply: str, *, n: int) -> tuple[Any, str]:
    text = (reply or "").strip()
    m = re.search(r"(?im)^PICK:\s*(none|\d+)\s*$", text)
    if not m:
        raise UnclearReply("no PICK line")
    rest = text[m.end():].strip()
    if m.group(1).lower() == "none":
        return "none", rest
    num = int(m.group(1))
    if num < 1 or num > n:
        raise UnclearReply("PICK is not one of the threads offered")
    return num, rest


def read_page(reply: str) -> tuple[str, bool, Optional[str]]:
    lines = [ln.rstrip() for ln in (reply or "").splitlines()]
    ready = False
    new_q = None
    kept = []
    for ln in lines:
        if ln.strip() == "READY":
            ready = True
            continue
        if ln.strip().upper().startswith("NEW QUESTION:"):
            new_q = ln.split(":", 1)[1].strip() or None
            continue
        kept.append(ln)
    page = "\n".join(kept).strip()
    if len(page) > PAGE_MAX:
        page = page[:PAGE_MAX]
    if not page:
        raise UnclearReply("empty page")
    return page, ready, new_q


def _field(reply: str, name: str) -> Optional[str]:
    m = re.search(rf"(?im)^{name}:[ \t]*(.*)$", reply or "")
    if not m:
        return None
    return m.group(1).strip() or None


def read_stand(reply: str) -> dict[str, Any]:
    text = (reply or "").strip()
    if re.match(r"(?is)^NOT YET\b", text):
        return {"move": "not_yet", "why": text}
    holds = _field(text, "HOLD")
    if not holds:
        raise UnclearReply("no HOLD")
    move = "first"
    why_moved = None
    for word in ("KEEP", "CHANGE", "LET GO"):
        if re.search(rf"(?im)^{word}\b", text):
            move = {"KEEP": "keep", "CHANGE": "change", "LET GO": "let_go"}[word]
            why_moved = text
            break
    return {
        "move": move,
        "holds": holds,
        "because": _field(text, "BECAUSE"),
        "so": _field(text, "SO"),
        "would_change_it": _field(text, "WOULD CHANGE IT"),
        "why_moved": why_moved,
    }


def read_meeting(reply: str, n: int) -> list[str]:
    found = {}
    for m in re.finditer(r"(?im)^\s*(\d+)\s*[.:)]\s*(fits|against|nothing to do with it)\b", reply or ""):
        found[int(m.group(1))] = m.group(2).replace(" ", "_")
    if len(found) < n:
        raise UnclearReply("meeting is missing a choice")
    return [found[i] for i in range(1, n + 1)]


def may_save(*, kind: str, what: str) -> bool:
    if kind == "open_out":
        return what == "page"
    if kind == "take_a_stand":
        return what == "stand"
    return False


def stand_stage(stand: Mapping[str, Any], meetings: Sequence[Mapping[str, Any]], *,
                now: datetime, kept_closings: int, offered_quiet: bool = False) -> str:
    created = stand.get("created_at") or now
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if not stand.get("so"):
        age_ok = False
    else:
        age_ok = True
    bearing = []
    seen = set()
    for m in meetings:
        day = str(m.get("day") or "")
        if day and day < created.date().isoformat():
            continue
        if m.get("orion_says") not in ("fits", "against"):
            continue
        if m.get("orion_says") == "fits" and m.get("second_reading") in (None, "against"):
            continue
        key = (m.get("choice_id"), m.get("day"))
        if key in seen:
            continue
        seen.add(key)
        bearing.append(m)
    days = {m["day"] for m in bearing}
    span_ok = False
    if bearing:
        first = min(datetime.fromisoformat(d).replace(tzinfo=timezone.utc) if "T" not in d else datetime.fromisoformat(d) for d in days)
        # days are YYYY-MM-DD
        parsed = sorted(datetime.fromisoformat(d).date() if len(d) == 10 else datetime.fromisoformat(d).date() for d in days)
        span_ok = (parsed[-1] - parsed[0]).days >= 14
    if age_ok and len(bearing) >= 3 and len(days) >= 3 and span_ok and kept_closings >= 2:
        return "mine"
    if offered_quiet and (now - created) >= timedelta(days=60):
        return "quiet"
    return "trying"


def prompt_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def line_state(*, enabled: bool, queued: bool, gave_up: bool, no_tension: bool,
               idle: bool, daily_cap: bool, cooldown: bool) -> str:
    if not enabled:
        return "off"
    if queued:
        return "queued"
    if gave_up:
        return "gave_up_waiting"
    if no_tension:
        return "no_tension"
    if not idle:
        return "not_idle"
    if daily_cap:
        return "daily_cap"
    if cooldown:
        return "cooldown"
    return "idle"
