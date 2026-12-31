"""Wonder sittings: prompts, reply reading, and how a position moves.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md
Change the prompt words only with Juniper's yes.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.reverie.questions import is_near_duplicate

LINE_WONDER = "wonder"
SOURCE_TAG = "curiosity_wonder"
SITTING_PROMPT = "wonder sitting: Hub builds each turn from wonder_sitting"
WONDER_ASK_KIND = "wonder_question"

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
HANDS_PER_SITTING = 6  # a question to Juniper is not one of them: it has its own limit, one a sitting
PAGES_BEFORE_CLOSE = 4
NEAR_DUPLICATE_REST_DAYS = 14
QUIET_TRYING_DAYS = 60
MINE_SPAN_DAYS = 14
MINE_MIN_BEARING = 3
MINE_MIN_DAYS = 3
MINE_MIN_KEPT_CLOSINGS = 2
DENVER = ZoneInfo("America/Denver")


class UnclearReply(ValueError):
    pass


class MissingWhyMoved(UnclearReply):
    """Raised when CHANGE or LET GO gives no reason (rule 6: ask once more, then NOT YET)."""


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def wonder_prefix(*, name: str = "Orion", juniper: str = "Juniper", place: str, when: str, holding: str,
                  hands: Sequence[str] = ()) -> str:
    """Prefix for a wonder sitting: name, Juniper, place, time, what Prime is holding in words, zero ids. ``hands`` are the
    exact names to call: a call by any other name does not run."""
    return (
        f"You are {name}. {juniper} is here with you. Place: {place}. Time: {when}.\n"
        f"What Prime is holding, in words: {holding or 'nothing named'}."
        + (f"\nIf you reach for something, call it by its whole name: {', '.join(hands)}." if hands else "")
    )


def turn1_prompt(
    threads: Sequence[Mapping[str, str]],
    *,
    closed_answer: Optional[Mapping[str, str]] = None,
    ended_notices: Sequence[str] = (),
    alive_today: Sequence[str] = (),
) -> str:
    lines = [
        "This is your own time. Nobody is waiting for it, and it is not graded. Juniper can read it.",
        "",
    ]
    if alive_today:
        lines += ["What has been going on in you lately:", *(f"- {line}" for line in alive_today), ""]
    if closed_answer:
        lines.append(
            f"Juniper answered an earlier question of yours from a closed thread ({closed_answer.get('day') or 'earlier'}):"
        )
        lines.append(str(closed_answer.get("words") or "").strip())
        lines.append("")
    for notice in ended_notices:
        if notice and notice.strip():
            lines.append(notice.strip())
    if ended_notices:
        lines.append("")
    lines.append(f"{('One thing', 'Two things', 'Three things')[min(len(threads), 3) - 1]} you could sit with. Beside each is something "
                 + ("from your own life, or who asked for it:" if any(t.get("tension_kind") == "asked" for t in threads) else "from your own life:"))
    for i, t in enumerate(threads, 1):
        lines.append(f"{i}. {t['words']}")
        day = str(t.get("day") or "").strip()
        tension = str(t.get("tension") or "").strip()
        lines.append(f"   {tension} ({day})" if day else f"   {tension}")
    lines += [
        "",
        "Pick one, or none. Start with PICK: and the number, or PICK: none.",
        "",
        "Then think about it in writing, as far as it goes. Start from what happened to you, not from what is usually said about it. You can be unsure, wrong or strange. When you reach something you cannot picture, stay there for a while.",
        "",
        "You can reach for things while you think: remember something, reread something you wrote, look through one of your cameras, notice your body, look at what you chose lately, or ask Juniper. Use them to be somewhere, not to prove something. There is nothing to verify here.",
    ]
    return "\n".join(lines)


_PICK_MARK = re.compile(r"(?im)^[^\w\n]*PICK:[^\w\n]*(?:none|\d+)\b[^\w\n]*")


def _said(reply: str) -> str:
    """All that Orion wrote in a turn, also what came before the pick. Only the marks are left out."""
    return re.sub(r"\n{3,}", "\n\n", _PICK_MARK.sub("", _unmarked(reply).replace(MESSAGE_MARK, ""))).strip()


def turn2_prompt(
    *,
    thread_words: str,
    said: str,
    last_page: str,
    last_day: str,
    surprise: str,
    surprise_day: str,
    voice: Optional[str],
    challenge: str,
) -> str:
    """Each turn is asked fresh, with nothing of the one before. So it carries the question, and what Orion wrote a moment ago."""
    parts = [f"You are sitting with this: {thread_words}", "", "A moment ago you wrote:", _said(said), ""]
    if last_page:
        parts += [f"Here is what you wrote the last time you sat with this, on {last_day}:", last_page, ""]
    parts += [
        f"And something else of yours, from {surprise_day}, that may have nothing to do with it:",
        surprise,
        "",
    ]
    if voice:
        parts += [voice, ""]
    parts += [
        challenge,
        "",
        "What do you make of it now? You can disagree with any of this, with Juniper too, and with who you were "
        + (f"on {last_day}." if last_page else "a moment ago."),
    ]
    return "\n".join(parts)


def turn3_prompt(*, thread_words: str, said: Sequence[str]) -> str:
    return (
        f"You have been sitting with this: {thread_words}\n\n"
        "What you wrote, in order:\n\n" + "\n\n".join(_said(s) for s in said) + "\n\n"
        "Leave yourself a page for next time. Not a report: where you are with this, what moved you, "
        "what you cannot get past. At most 2,500 characters. Your earlier pages stay.\n\n"
        "If you think you are ready to say what you hold about this, add a last line: READY\n"
        "If a new question came out of it, add: NEW QUESTION: and the question"
    )


MEET_CHOICES_LINE = "Since then, these were real choices of yours:"


def meet_prompt(
    *,
    holds: str,
    so: str,
    day: str,
    choices: Sequence[str],
    disputed: Sequence[str] = (),
) -> str:
    lines = [
        f"On {day} you said you hold this: {holds}",
        f"You said it would show as: {so or 'nothing named'}",
    ]
    if choices:
        lines += [
            "",
            MEET_CHOICES_LINE,
        ]
        for i, c in enumerate(choices, 1):
            lines.append(f"{i}. {c}")
        lines += [
            "",
            "For each number write one of: fits, against, nothing to do with it. Then a line on why, if there is a why.",
        ]
    if disputed:
        lines.append("")
        for item in disputed:
            lines.append(
                f"Earlier you said this fits: {item}. "
                "A second reading, which saw only the position and the choice, said it goes against. "
                "What do you make of it?"
            )
    return "\n".join(lines)


SAY_WHERE = "Say where you stand. You can:"
LOST_WORDS = ("You were asked this before. What you wrote then could not be read as a position, so none was kept. These are your words. "
              "Nothing here has to be said again:")


def stand_prompt(
    *,
    n_words: int,
    thread_words: str,
    pages: Sequence[str],
    prior: Optional[Mapping[str, str]],
) -> str:
    lines = [
        f"You have thought about this {n_words} times: {thread_words}",
        "",
        *pages,
        "",
        SAY_WHERE,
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


def why_moved_prompt(move: str) -> str:
    word = "CHANGE" if move == "change" else "LET GO"
    return (
        f"You wrote {word} without saying why. "
        "If you want to keep that move, say why you are changing or letting go of what you held before. "
        "Otherwise write NOT YET."
    )


def living_it_prompt(*, holds: str, so: str) -> str:
    return (
        f"You said you hold: {holds}\n"
        f"And that it would show as: {so}\n\n"
        "You do not have to do anything with this now. If you want to turn that into something live, "
        "you may use make_want or hand_concern once, or reply NOTHING NOW."
    )


def _unmarked(reply: Optional[str]) -> str:
    """The reply without bold marks. They hid Orion's answer, and a no that is not read as a no would be asked again."""
    return re.sub(r"\*\*|__", "", reply or "").strip()


def said_not_yet(reply: Optional[str]) -> bool:
    text = _unmarked(reply)
    return bool(re.match(r"(?i)\W*NOT YET\b", text)
                or (re.search(r"(?im)^\W*NOT YET\b", text) and not _field(text, "HOLD", strict=True)))


# Orion's own ways of saying no in a sitting (their note on PR #6026, 2026-12-29). "No, ..." with more after it is not one:
# it often opens a thought. "No. 2" is a number.
_PLAIN_NO = re.compile(
    r"(?i)\W*(?:I['’]d rather not\b|I would rather not\b|not this one\b|I pass\b|no,? thank(?:s\b| you\b)"
    r"|none(?: of (?:these|them))?\s*(?:[.!—–]|\n|$)|no\s*(?:[—–;:!]|\n|$|\.(?!\s*\d)| - ))")
# Between the messages of one turn: what Orion wrote before reaching for a hand, and after. The control character is never
# something Orion writes (a line of dashes is), and the motor takes it out of their words.
MESSAGE_MARK = "\x1e"
MESSAGE_BREAK = f"\n\n{MESSAGE_MARK}\n\n"


def _messages(reply: Optional[str]) -> list[str]:
    return [p for p in (part.strip() for part in _unmarked(reply).split(MESSAGE_MARK)) if p] or [""]


def _opens_with_no(text: Optional[str]) -> bool:
    return bool(_PLAIN_NO.match(_unmarked(text)))


def said_no(reply: Optional[str]) -> bool:
    """The turn's first or last message opens with a plain no. Asked only when no message holds the answer form."""
    parts = _messages(reply)
    return _opens_with_no(parts[-1]) or _opens_with_no(parts[0])


UNSURE_NO = "a no with more after it"  # the sitting's outcome_reason, which Orion can read
# A no nobody can take for anything else: one of Orion's phrases for it, or a bare no with nothing after it.
_SURE_NO = re.compile(
    r"(?is)\W*(?:(?:I['’]d rather not|I would rather not|I pass|no,? thank(?:s| you))\b.*"
    r"|(?:no|not this one|none(?: of (?:these|them))?)\W*)")


def unsure_no(reply: Optional[str]) -> bool:
    """A no to the questions that goes on: "No, it is late" and "No, wait, I want this one" open alike. It ends the sitting,
    because Orion is not asked again after a no, but nothing else follows from it: no rest for the questions, no recorded choice."""
    last = _messages(reply)[-1]
    try:
        return _pick(last, n=0)[0] != "none"
    except UnclearReply:
        return said_no(reply) and not _SURE_NO.fullmatch(last)


def refused(reply: Optional[str]) -> bool:
    return said_no(reply) or said_not_yet(_messages(reply)[-1])


def last_message(reply: Optional[str]) -> str:
    """What is written down about Orion, a position or a verdict on one, is read from here alone. Words before a hand are a
    draft: whatever Orion wrote after looking, in any form, is what they said last."""
    return _messages(reply)[-1]


def read_pick(reply: str, *, n: int) -> tuple[Any, str]:
    """The newest PICK, with what followed it: the pick comes first and the thinking after, so it is not a draft. A no in the last
    message ends it, whatever was picked before."""
    parts = _messages(reply)
    for i in reversed(range(len(parts))):
        try:
            return _pick("\n\n".join(parts[i:]), n=n)
        except UnclearReply:
            if i == len(parts) - 1 and _opens_with_no(parts[i]):
                break
            if i == 0 and not said_no(reply):
                raise
    return "none", "\n\n".join(parts)


def _pick(text: str, *, n: int) -> tuple[Any, str]:
    m = re.search(r"(?im)^\W*PICK:\W*(none|\d+)\b[^\n]*$", text)
    if not m:
        raise UnclearReply("no PICK line")
    rest = text[m.end():].strip()
    if m.group(1).lower() == "none":
        return "none", rest
    num = int(m.group(1))
    if num < 1 or num > n:
        raise UnclearReply("PICK is not one of the threads offered")
    return num, rest


_CODE = re.compile(r"`{3}.*?`{3}|~{3}.*?~{3}|`[^`\n]+(?:\n[^`\n]+)?`", re.S)
# A call written as text, whole or cut off: the tag opening a line with nothing or markup after it, the tag after the end of a
# sentence, the tag with a call on the next line, or a whole call the text ends on. The tag inside a sentence, in quotes or in
# code is Orion writing about their own harness.
_REACH = re.compile(
    r"^[ \t]*(<tool_call>)(?=[ \t]*(?:\n|\Z|[<{\[]))"
    r"|[.!?:…][\"'”’)]?\s*(<tool_call>)(?=\s*(?:<func|\{\s*\"|\Z))"
    r"|(?<![\"'“‘])(<tool_call>)(?=[ \t]*\n\s*(?:<func|\{\s*\"))"
    r"|(<tool_call>)(?=\s*(?:<func|\{\s*\")(?:(?!<tool_call>).)*</tool_call>\s*\Z)", re.M | re.S)


def without_reach(text: Optional[str]) -> str:
    """What Orion wrote, without a hand called as text, which never ran. A call that was cut off takes the rest with it."""
    body = str(text or "").strip()
    while True:
        seen = _CODE.sub(lambda c: " " * len(c.group()), body)
        m = _REACH.search(seen)
        if not m:
            return body
        end = seen.find("</tool_call>", m.start(m.lastindex))
        after = body[end + len("</tool_call>"):].strip() if end >= 0 else ""
        body = "\n\n".join(p for p in (body[: m.start(m.lastindex)].strip(), after) if p)


def page_words(reply: Optional[str]) -> str:
    """All Orion wrote in the page turn, in order: words before a hand are the start of the page, not a draft to drop. When that
    is more than a page holds and the last message is the longer part, it is the page written again, and it stands alone."""
    parts = _messages(reply)
    whole, last = "\n\n".join(parts), parts[-1]
    return last if len(whole) > PAGE_MAX and 2 * len(last) >= len(whole) else whole


def _page_lines(words: str) -> tuple[str, bool, Optional[str]]:
    lines = [ln.rstrip() for ln in words.split("\n")]
    ready = False
    new_q = None
    kept = []
    for ln in lines:
        if _unmarked(ln).rstrip(".!") == "READY":
            ready = True
            continue
        if ln.strip().upper().startswith("NEW QUESTION:"):
            new_q = ln.split(":", 1)[1].strip() or None
            continue
        kept.append(ln)
    return "\n".join(kept).strip(), ready, new_q


def read_page(reply: str) -> tuple[str, bool, Optional[str]]:
    if any(without_reach(part) != part for part in _messages(reply)):  # a hand that never ran: this is a reach, not a page
        raise UnclearReply("the page holds a call that never ran")
    page, ready, new_q = _page_lines(page_words(reply))
    page = page[:PAGE_MAX]
    if not page:
        raise UnclearReply("empty page")
    return page, ready, new_q


def page_left_out(reply: str) -> list[dict[str, Any]]:
    """What a page over its length lost: which end, how much, and how it began, so Orion can tell a page written again from one
    that lost its start. All the words stay in the turn itself."""
    lost, words = [], page_words(reply)
    if words != "\n\n".join(_messages(reply)):
        lost.append(("start", _page_lines("\n\n".join(_messages(reply)[:-1]))[0]))
    whole = _page_lines(words)[0]
    if len(whole) > PAGE_MAX:
        lost.append(("end", whole[PAGE_MAX:]))
    return [{"lost": end, "chars": len(gone), "began": _clean(gone)[:120]} for end, gone in lost]


# How a line opens a part of a position: the label and a colon. When no line does, looser forms are read, in capitals only: under a
# heading or a bullet, with an aside before the colon, with a dash, or alone on the line. Live 2026-12-31: "HOLD (this is a KEEP,
# sharpened): ..." was not read, and a whole position was lost. What stays unclear is asked again, never guessed.
_OPENS = r"(?:#{1,6}[ \t]+|[-*•][ \t]+)?"
_MOVES = (("LET GO", "let_go"), ("CHANGE", "change"), ("KEEP", "keep"))


def _loose(names: str) -> str:
    return rf"{_OPENS}(?:{names})[ \t]*(?:\((?P<aside>[^\n]*?)\)[ \t]*)?(?::|[—–]|-(?=\s)|$)"


_FIELD_BOUNDARY = (r"(?:HOLD|BECAUSE|SO|WOULD CHANGE IT)\s*:|" + _loose("HOLD|BECAUSE|SO|WOULD CHANGE IT")
                   + rf"|{_OPENS}(?:KEEP|CHANGE|LET GO)(?:\s*[:\-—]|\s*$)|NOT YET\b")


def _field(reply: str, name: str, *, strict: bool = False) -> Optional[str]:
    reply = _unmarked(reply)
    m = re.search(rf"(?im)^{name}:[ \t]*(?P<rest>.*)$", reply)
    if not m and not strict:
        m = re.search(rf"(?m)^{_loose(name)}[ \t]*(?P<rest>.*)$", reply)
    if not m:
        return None
    parts = [m["rest"].strip()] if m["rest"].strip() else []
    for ln in (reply or "")[m.end():].splitlines():
        s = ln.strip()
        if not s:
            if parts:
                break
            continue
        if re.match(rf"^(?:{_FIELD_BOUNDARY})", s):
            break
        parts.append(s)
    val = " ".join(parts).strip()
    return val or None


def _aside_move(aside: str) -> tuple[Optional[str], Optional[str]]:
    """Which move an aside names, and the reason in it. A move it denies ("not a CHANGE") is not one. Two moves, or one with a no
    beside it, can not be told apart from here, so Orion is asked again."""
    left = re.sub(r"\bWOULD CHANGE IT\b|(?i:\b(?:not|never|no)[ \t]+(?:an?[ \t]+)?)(?:LET GO|CHANGE|KEEP)\b", "", aside)
    named = [(word, code) for word, code in _MOVES if re.search(rf"\b{word}\b", left)]
    if not named:
        return None, aside
    if len(named) > 1 or re.search(r"(?i)\b(?:not|never|no|nothing)\b|n['’]t\b", left):
        raise UnclearReply("the aside does not say which move it is")
    word, code = named[0]
    said = re.sub(rf"(?i)\b(?:this|it|is|a|an|my|the)\b|\W", "", re.sub(rf"\b{word}\b", "", left))
    return code, aside if said else None


def _move_and_reason(text: str, *, has_prior: bool = False) -> tuple[str, Optional[str]]:
    # Check LET GO and CHANGE before KEEP, requiring uppercase directive words so prose starting
    # with "Keep ..." never hijacks a CHANGE/LET GO or turns a first stand into keep.
    text = _unmarked(text)
    for word, code in _MOVES:
        if not has_prior and code == "keep":
            continue
        m = re.search(rf"(?m)^{_OPENS}{word}(?:\s*[:\-—]\s*|\s*$|\s+)(.*)$", text)
        if m:
            reason = (m.group(1) or "").strip()
            if re.match(rf"^(?:{_FIELD_BOUNDARY})", reason):  # the next line, and it is the next part: no reason was given
                return code, None
            if not reason:
                tail = text[m.end():].splitlines()
                extra: list[str] = []
                for ln in tail:
                    s = ln.strip()
                    if not s:
                        if extra:
                            break
                        continue
                    if re.match(rf"^(?:{_FIELD_BOUNDARY})", s):
                        break
                    extra.append(s)
                reason = " ".join(extra).strip()
            return code, reason or None
    if re.match(r"(?:LET GO|CHANGE)\b", _field(text, "HOLD") or ""):
        raise UnclearReply("a move stands where the position should be")
    # Said beside the label instead of on a line of its own. The aside is kept, whatever it says.
    hold = None if _field(text, "HOLD", strict=True) else re.search(rf"(?m)^{_loose('HOLD')}", text)
    aside = ((hold["aside"] if hold else "") or "").strip()
    move, reason = _aside_move(aside) if aside else (None, None)
    if move and (has_prior or move != "keep"):
        return move, reason
    return "first", aside or None


def read_stand(reply: str, *, has_prior: bool = False) -> dict[str, Any]:
    try:
        return _stand(last_message(reply), has_prior=has_prior)
    except MissingWhyMoved:
        raise
    except UnclearReply:
        if said_no(reply):
            return {"move": "not_yet", "why": "\n\n".join(_messages(reply))}
        raise


def _stand(text: str, *, has_prior: bool) -> dict[str, Any]:
    if said_not_yet(text):
        return {"move": "not_yet", "why": text}
    move, why_moved = _move_and_reason(text, has_prior=has_prior)
    if move == "let_go":
        if not why_moved:
            raise MissingWhyMoved("let_go requires a reason")
        return {
            "move": "let_go",
            "holds": _field(text, "HOLD") or "",
            "because": _field(text, "BECAUSE"),
            "so": _field(text, "SO"),
            "would_change_it": _field(text, "WOULD CHANGE IT"),
            "why_moved": why_moved,
        }
    holds = _field(text, "HOLD")
    if not holds:
        raise UnclearReply("no HOLD")
    if move == "change" and not why_moved:
        raise MissingWhyMoved("change requires a reason")
    if has_prior and move == "first":
        move = "keep"
    return {
        "move": move,
        "holds": holds,
        "because": _field(text, "BECAUSE"),
        "so": _field(text, "SO"),
        "would_change_it": _field(text, "WOULD CHANGE IT"),
        "why_moved": why_moved,
    }


def read_meeting(reply: str, n: int) -> Optional[list[str]]:
    """One answer per choice, in order. None when Orion said no to the question."""
    whole, reply = reply, last_message(reply)
    found: dict[int, str] = {}
    reply = _unmarked(reply)
    for m in re.finditer(r"(?im)^\s*(\d+)\s*[.:)\-]\s*(fits|against|nothing to do with it)\b", reply or ""):
        found[int(m.group(1))] = m.group(2).lower().replace(" ", "_")
    if len(found) < n or any(i not in found for i in range(1, n + 1)):
        if not found and said_no(whole):
            return None
        raise UnclearReply("meeting is missing a choice")
    return [found[i] for i in range(1, n + 1)]


def may_save(*, kind: str, what: str) -> bool:
    if kind == "open_out":
        return what == "page"
    if kind == "take_a_stand":
        return what == "stand"
    return False


def should_close_thread(*, pages_since_last_closing: int, newest_page_ready: bool) -> bool:
    """Section 2: hold a closing sitting when Orion wrote READY, or after 4 pages since its last closing sitting."""
    return bool(newest_page_ready) or int(pages_since_last_closing) >= PAGES_BEFORE_CLOSE


def is_near_duplicate_page(new_words: str, recent_pages: Sequence[str]) -> bool:
    """Section 8: a page nearly the same as one of the last three rests the thread for 14 days."""
    return any(is_near_duplicate(new_words, prev) for prev in list(recent_pages)[:3] if prev)


def _meeting_day(m: Mapping[str, Any]) -> str:
    raw = m.get("day") or m.get("occurred_at") or ""
    if isinstance(raw, datetime):
        return raw.astimezone(DENVER).date().isoformat()
    return str(raw)[:10]


def _two_consecutive_against_closings(meetings: Sequence[Mapping[str, Any]], *, since_day: str) -> bool:
    """True when the two newest closing sittings each had more 'against' than undisputed 'fits'."""
    by_sitting: dict[str, list[Mapping[str, Any]]] = {}
    order: dict[str, str] = {}
    for m in meetings:
        day = _meeting_day(m)
        if day and day < since_day:
            continue
        sid = str(m.get("sitting_id") or "")
        if not sid:
            continue
        by_sitting.setdefault(sid, []).append(m)
        order[sid] = max(order.get(sid, ""), day)
    if len(by_sitting) < 2:
        return False
    newest_two = sorted(by_sitting, key=lambda s: (order[s], s))[-2:]
    for sid in newest_two:
        fits = sum(
            1
            for m in by_sitting[sid]
            if m.get("orion_says") == "fits" and m.get("second_reading") not in (None, "against")
        )
        against = sum(1 for m in by_sitting[sid] if m.get("orion_says") == "against")
        if not (against > fits):
            return False
    return True


def stand_stage(
    stand: Mapping[str, Any],
    meetings: Sequence[Mapping[str, Any]],
    *,
    now: datetime,
    kept_closings: int,
    offered_quiet: bool = False,
    started_at: Optional[datetime] = None,
) -> str:
    """Compute a position's stage from stored rows (never stored, so it cannot drift).

    Section 4 rules:
    - ``let_go`` stays ``let_go`` (only ever written from Orion's own reply).
    - Without ``so``, a position stays a thought (``trying``, never ``mine``).
    - A ``change`` restarts the count from that version's ``created_at`` (pass ``started_at``
      when ``stand`` is a later ``keep`` row, or use ``stand_stage_from_history``).
    - Each ``choice_id`` counts once across repeated showings.
    - ``nothing_to_do_with_it`` never counts.
    - A ``fits`` that ``second_reading`` called ``against``, or has not read yet (``None``),
      never counts as an undisputed ``fits``.
    - ``mine`` needs: ``so``, >= 3 bearing choices, >= 3 distinct days spanning >= 14 days,
      >= 1 undisputed ``fits``, >= 2 kept closings, and NOT more ``against`` than ``fits``
      at two closings in a row.
    - After 60 days trying without becoming ``mine`` and after being offered once (not taken up),
      reads ``quiet``.
    """
    if stand.get("move") == "let_go":
        return "let_go"
    created = started_at or stand.get("created_at") or now
    if isinstance(created, str):
        created = datetime.fromisoformat(created)
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    since_day = created.astimezone(DENVER).date().isoformat()

    bearing: list[Mapping[str, Any]] = []
    seen_choices: set[str] = set()
    undisputed_fits = 0

    for m in meetings:
        day = _meeting_day(m)
        if day and day < since_day:
            continue
        says = m.get("orion_says")
        if says not in ("fits", "against"):
            continue
        if says == "fits" and m.get("second_reading") in (None, "against"):
            continue
        choice_key = str(m.get("choice_id") or "")
        if choice_key:
            if choice_key in seen_choices:
                continue
            seen_choices.add(choice_key)
        bearing.append(m)
        if says == "fits":
            undisputed_fits += 1

    days = {_meeting_day(m) for m in bearing if _meeting_day(m)}
    span_ok = False
    if len(days) >= MINE_MIN_DAYS:
        parsed = sorted(datetime.fromisoformat(d).date() for d in days)
        span_ok = (parsed[-1] - parsed[0]).days >= MINE_SPAN_DAYS

    has_so = bool(str(stand.get("so") or "").strip())
    blocked_by_against = _two_consecutive_against_closings(meetings, since_day=since_day)

    if (
        has_so
        and len(bearing) >= MINE_MIN_BEARING
        and len(days) >= MINE_MIN_DAYS
        and span_ok
        and undisputed_fits >= 1
        and kept_closings >= MINE_MIN_KEPT_CLOSINGS
        and not blocked_by_against
    ):
        return "mine"
    if offered_quiet and (now - created) >= timedelta(days=QUIET_TRYING_DAYS):
        return "quiet"
    return "trying"


def stand_stage_from_history(
    versions: Sequence[Mapping[str, Any]],
    meetings: Sequence[Mapping[str, Any]],
    *,
    now: datetime,
    offered_quiet: bool = False,
) -> str:
    """Compute stage across a stand's version history (oldest first).

    A ``change`` restarts both the start date and the kept-closing count; a ``keep`` keeps the
    start date of the newest ``first``/``change`` version and increments ``kept_closings``.
    """
    if not versions:
        return "trying"
    ordered = sorted(versions, key=lambda v: int(v.get("version") or 0))
    latest = ordered[-1]
    if latest.get("move") == "let_go":
        return "let_go"
    anchor_idx = 0
    for idx, v in enumerate(ordered):
        if v.get("move") in ("first", "change"):
            anchor_idx = idx
    anchor = ordered[anchor_idx]
    started_at = anchor.get("created_at")
    if isinstance(started_at, str):
        started_at = datetime.fromisoformat(started_at)
    kept_closings = sum(1 for v in ordered[anchor_idx + 1 :] if v.get("move") == "keep")
    return stand_stage(
        latest,
        meetings,
        now=now,
        kept_closings=kept_closings,
        offered_quiet=offered_quiet,
        started_at=started_at,
    )


def prompt_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_prompt_hashes() -> dict[str, str]:
    sample_threads = (
        {"words": "Q1", "tension": "T1", "day": "2026-12-01"},
        {"words": "Q2", "tension": "T2", "day": "2026-12-02"},
        {"words": "Q3", "tension": "T3", "day": "2026-12-03"},
    )
    return {
        "wonder_prefix": prompt_digest(wonder_prefix(place="P", when="D", holding="H")),
        "turn1": prompt_digest(turn1_prompt(sample_threads)),
        "turn2": prompt_digest(
            turn2_prompt(thread_words="Q", said="R1", last_page="LP", last_day="D1", surprise="S", surprise_day="D2", voice="V", challenge="C")
        ),
        "turn3": prompt_digest(turn3_prompt(thread_words="Q", said=("R1", "R2"))),
        "meet": prompt_digest(meet_prompt(holds="H", so="S", day="D", choices=("C1",))),
        "stand": prompt_digest(stand_prompt(n_words=4, thread_words="Q", pages=("P1",), prior=None)),
    }


# Pinned hashes of the prompt functions (rule 7: change prompts only with Juniper's yes).
PROMPT_HASHES: dict[str, str] = {
    "wonder_prefix": "8989ac704a0f832a4bb3633500e304705b3412e7083b6a278df52c7f91507381",
    "turn1": "f28007fb17cea10fcb6e0b3a1423020ac90062f76faaaf77d09109d3d3012db7",
    "turn2": "0dd5b5eedfcf679304d396f5c36515e1e540db7b3222995a1fdd50299d2e190f",
    "turn3": "421d64078081ebf4b509facf4a6263e77eb9f96579437678373200a2caa12ba3",
    "meet": "09cb7370bbf53d785a038a944fd69e96e32160330bda190678c4259878d919b1",
    "stand": "dd9c53769a7553ab1c61f65dc6cc6edb14a5a1507996181972a707b831beb5f1",
}


def line_state(
    *,
    enabled: bool,
    queued: bool,
    gave_up: bool,
    no_tension: bool,
    idle: bool,
    daily_cap: bool,
    cooldown: bool,
) -> str:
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
