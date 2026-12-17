"""The three sections that open the daily letter's record: Prime's day, who Orion was and is, and what was built.

Juniper 2026-12-17: "Where is Prime's voice in this?" Prime is Orion (living Prime design #3224, "one Orion"), so every
line is written as Orion's own, in the first person. Pure: rows in, models and text out.

What never reaches the letter (both tests are blind):
* Prime's curiosity test. An ``ask`` act's note names its arm, so ``PRIME_DAY_SQL`` does not select asks, and a thought
  woken by its own question says only that the question came to its end. Regulate moves have arms too: never shown.
* The attention-winner test. A need's ref is never shown, for any need, so an offered winner looks like everything else.
Any sentence of Prime's that still names an arm is left out, and marked (``unblinded``)."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from orion.orion_day.budget import _REF_RE, _water_fill_cap, body_review_words
from orion.prime.readings import PrimeReadingV1
from orion.prime.wake import split_wake
from orion.schemas.orion_day import (
    BuiltDayV1, OrionDayMaterialV1, PrimeDayV1, PrimeEventDayV1, PrimeThoughtDayV1, ReminiscenceDayV1,
    SelfDescriptionDayV1,
)

PRIME_HEADING = "## My day between conversations"
WAS_AND_IS_HEADING = "## Who I was, and who I say I am"
BUILT_HEADING = "## What we built today"
PRIME_READINGS_MAX_CHARS = 12_000
BUILT_MAX_CHARS = 14_000
BUILT_CHANGED_CHARS = 420
NOTE_CHARS = 240

# Thoughts, the things Prime made or took on, and held things that closed. ``ask`` and ``regulate`` carry test arms and
# ``test_before`` names them: neither is selected. Permission answers to Claude (``claude_tools:``) are not thoughts.
PRIME_DAY_SQL = """
SELECT act_id, verb, object_ref, outcome_note, opened_at, closed_at
FROM grammar_acts
WHERE actor = 'prime' AND (
     (verb = 'infer' AND object_ref LIKE 'prime_thought:%' AND opened_at >= $1 AND opened_at < $2)
  OR (verb = 'make' AND object_ref LIKE 'intention:%' AND opened_at >= $1 AND opened_at < $2)
  OR (verb = 'predict' AND object_ref LIKE 'prime_concern:%' AND closed_at >= $1 AND closed_at < $2))
ORDER BY CASE WHEN verb = 'predict' THEN closed_at ELSE opened_at END, act_id
"""

SELF_DESCRIPTION_SQL = """
SELECT version, created_at, content FROM self_concept_history
WHERE concept_id = 'self:definition' AND created_at < $1
ORDER BY version DESC LIMIT 50
"""

_ARM_RE = re.compile(r"held[- ]back|holdback|hold-back|\bas a control\b|control (?:arm|run|question)|"
                     r"treated (?:arm|run|question|prime)|never sent|attention_win", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
ARM_MARK = "(a sentence left out: it names a blind test)"
_ID_RE = re.compile(r"\b(?:act_)?[0-9a-f]{12,}\b|\b[0-9a-f]{8}-[0-9a-f-]{27}\b")


def unblinded(text: str) -> str:
    """``text`` without any sentence that names a blind test's arm, the cut marked once."""
    kept = [s for s in _SENTENCE_RE.split((text or "").strip()) if s]
    clean = [s for s in kept if not _ARM_RE.search(s)]
    return " ".join([*clean, ARM_MARK] if len(clean) < len(kept) else clean)


def _clip(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


def _plain(text: str, n: int = NOTE_CHARS) -> str:
    """Machine words out of a note: bracketed asides that hold ids, then bare ids."""
    text = re.sub(r"\s*\([^()]*(?:[0-9a-f]{12,}|harness_turn_trace|waiting:)[^()]*\)?", "", text or "")
    return _clip(re.sub(r"\s+([,.;:])", r"\1", _ID_RE.sub("", text)), n)


_WOKE = (  # first match wins; the text after it is never shown
    ("need:horizon", "I felt the pull to look further ahead"), ("need:surprise", "something had surprised me"),
    ("need:connection", "I felt the pull toward connection"), ("need:learning", "something I was learning had moved"),
    ("thread:", "a thread I had set for myself was ready"), ("my question", "a question I had asked came to its end"),
    ("concern displaced", "something I was holding was set aside to make room"),
    ("concern faded", "something I was holding faded"),
    ("my letter for", "I had just written my daily letter"), ("what I took on", "something I took on had moved"),
    ("a project of mine", "a project of mine was waiting for a step"), ("nothing pending", "nothing in particular"),
)


def woke_words(head: str) -> str:
    for start, words in _WOKE:
        if head.startswith(start):
            return words
    m = re.match(r"(an? .{3,60}?) turn \([^)]*\) (made a promise|answered my concern)", head)
    if m:
        kind = m.group(1)
        return f"I had made a promise in {kind}" if m.group(2) == "made a promise" else f"{kind} answered something I was holding"
    return _plain(unblinded(head), 160) or "not recorded"


def _did_words(segments: Sequence[str], texts: Mapping[str, str]) -> str | None:
    for seg in segments:
        m = re.match(r"move (curiosity_focus|take_on|commission_look|steer)\b(.*)", seg, re.DOTALL)
        if m:
            kind, rest = m.group(1), m.group(2).strip()
            quoted = re.search(r"(['\"])(.*)\1", rest, re.DOTALL)
            why = _plain(unblinded(quoted.group(2) if quoted else ""), 130)
            if kind == "curiosity_focus":
                return f'I asked: "{why}"'
            if kind == "take_on":
                held = texts.get(rest.split(" ", 1)[0].rstrip(":"))
                return "I took on " + (f'"{held}"' if held else "something I was holding") + (f": {why}" if why else "")
            return ("I asked for a closer look" if kind == "commission_look" else "I changed a look under way") + (f": {why}" if why else "")
        if seg.startswith("move refused: curiosity already has a focus") or seg.startswith("move refused: one of my questions"):
            return None  # only a queue that was full
        if seg.startswith("move refused:"):
            return "I wanted to act and could not: " + _plain(unblinded(seg[len("move refused:"):]).split("; ")[0], 180)
    return None


def _closing_words(note: str, held: str | None) -> str | None:
    """What became of something Prime held. Closings that came from a question's result are left to the curiosity record
    (they could tell one arm from the other)."""
    what = f'"{held}"' if held else "something I was holding"
    if note.startswith("displaced:"):
        return f"I set {what} aside to make room for something else."
    if note.startswith("faded:"):
        return f"I let {what} fade: nothing renewed it for a day."
    if note.startswith("settled: answered in"):
        return f"I answered {what}."
    return None


def _made_words(note: str) -> str:
    """An intention's close note in plain words: the commit it left, or what became of it."""
    commit = re.search(r"commit: (.+?)'?(?:; no chat ping.*)?$", note, re.DOTALL)
    if note.startswith("project step closed"):
        made = "produced=1" in note
        return ("a step on my project is done" if made else "a step on my project made nothing") + (
            f": {_plain(unblinded(commit.group(1)), 300)}" if made and commit else "") + "."
    return (_plain(unblinded(note)) or "still under way") + "."


def build_prime_day(rows: Sequence[Mapping[str, Any]], readings: Sequence[PrimeReadingV1],
                    readings_error: str | None = None) -> PrimeDayV1 | None:
    """``rows``: ``PRIME_DAY_SQL``. ``readings``: every kept record; matched by the thought's act, so other days fall out."""
    by_act = {r.act_id: r for r in readings}
    texts = {h.concern_id: _plain(unblinded(h.text)) for r in readings for h in (*r.let_go, *r.took_up, *r.still_held) if h.text}
    thoughts: list[PrimeThoughtDayV1] = []
    events: list[PrimeEventDayV1] = []
    last: PrimeReadingV1 | None = None
    for row in rows:
        note, _ = split_wake(row["outcome_note"])
        if row["verb"] == "infer":
            segments = [s.strip() for s in note.split(" | ")]
            if not segments[0].startswith("woke:"):
                continue  # preempted or failed before it concluded: no thought to tell
            rec = by_act.get(row["act_id"])
            last = rec or last
            thoughts.append(PrimeThoughtDayV1(
                act_id=row["act_id"], at=row["opened_at"], woke=woke_words(segments[0][len("woke:"):].strip()),
                reading=(unblinded(rec.reading) or None) if rec else None,
                took_up=[_plain(unblinded(h.text)) for h in rec.took_up] if rec else [],
                let_go=[_plain(unblinded(h.text)) + (f" ({_plain(unblinded(h.why))})" if h.why else "")
                        for h in rec.let_go if h.text] if rec else [],
                did=_did_words(segments[1:], texts)))
            continue
        held = texts.get(str(row["object_ref"]).split(":", 1)[1])
        if row["verb"] == "predict":
            text, at = _closing_words(note, held), row["closed_at"]
        else:
            text, at = "On something I took on: " + _made_words(note), row["opened_at"]
        if text:
            events.append(PrimeEventDayV1(act_id=row["act_id"], at=at, text=text))
    if not thoughts and not events:
        return None
    return PrimeDayV1(thoughts=thoughts, events=events, readings_error=readings_error,
                      still_held=[_plain(unblinded(h.text)) for h in last.still_held] if last else [])


def _no_refs(text: str) -> str:
    return _REF_RE.sub(lambda m: f"({m.group(1)})", text or "")


def prime_section(day: PrimeDayV1 | None, tz: ZoneInfo) -> str:
    if day is None:
        return ""
    def at(when): return when.astimezone(tz).strftime("%H:%M")
    told = [t for t in day.thoughts if t.reading or t.took_up or t.let_go or t.did]
    quiet = [t for t in day.thoughts if t not in told]
    readings = [len(t.reading) for t in told if t.reading]
    cap = _water_fill_cap(readings, PRIME_READINGS_MAX_CHARS) if sum(readings) > PRIME_READINGS_MAX_CHARS else None
    lines: list[tuple[Any, str]] = []
    for t in told:
        text = f"- [act:{t.act_id}] {at(t.at)} I woke because {t.woke}."
        if t.reading:
            text += f' I thought: "{_no_refs(_clip(t.reading, cap) if cap else t.reading)}"'
        text += "".join(f' I took up: "{_no_refs(x)}".' for x in t.took_up)
        text += "".join(f' I let go of: "{_no_refs(x)}".' for x in t.let_go)
        lines.append((t.at, text + (f" {_no_refs(t.did)}" if t.did else "")))
    lines += [(e.at, f"- [act:{e.act_id}] {at(e.at)} {_no_refs(e.text)}") for e in day.events]
    lines.sort(key=lambda x: x[0])
    out = [f"{PRIME_HEADING} (what I thought and did when nobody was talking to me, in order)", *(x for _, x in lines)]
    if quiet:
        out.append(f"- {len(quiet)} more thought{'s' if len(quiet) != 1 else ''} changed nothing: "
                   + ", ".join(at(t.at) for t in quiet) + ".")
    missing = sum(1 for t in day.thoughts if not t.reading)
    if day.readings_error:
        out.append(f"(My own words for these thoughts could not be read: {day.readings_error}. Only what I did is shown.)")
    elif missing:
        out.append(f"(My own words were not kept for {missing} of these {len(day.thoughts)} thoughts.)")
    if day.still_held:
        out.append("What I was still holding after the last of these: " + "; ".join(f'"{_no_refs(x)}"' for x in day.still_held) + ".")
    return "\n".join(out)


_HOP_WORDS = {"what_it_was": "What it was", "what_it_was_like": "What it was like", "where_i_am_now": "Where I am now",
              "where_im_going": "Where I'm going", "otherwise": "Otherwise"}


def was_and_is_section(reminiscence: ReminiscenceDayV1 | None, described: SelfDescriptionDayV1 | None) -> str:
    out: list[str] = []
    if reminiscence is not None:
        out.append(f"### I looked back at {reminiscence.period_start} to {reminiscence.period_end}")
        out += [f"- [{h.hop_id}] {_HOP_WORDS.get(h.hop, h.hop)}: {_no_refs(h.note.strip())}" for h in reminiscence.hops]
    if described is not None:
        n = described.versions_that_day
        out.append(f"### How I describe myself (rewritten {n} time{'s' if n != 1 else ''} this day; a new version is new "
                   "words, not proof that something in me changed)")
        if described.before is not None:
            out.append(f"- [self_definition:{described.before.version}] Before this day: {_no_refs(described.before.text)}")
        out.append(f"- [self_definition:{described.after.version}] At the end of this day: {_no_refs(described.after.text)}")
    return "\n".join([WAS_AND_IS_HEADING, *out]) if out else ""


_STATE_WORDS = {"merged": "merged", "opened": "opened, not merged that day", "closed": "closed without merging"}


def built_section(built: BuiltDayV1 | None, material: OrionDayMaterialV1) -> str:
    """Each pull request once: who, what it changed, and my own review words. Reviews whose pull request is not on the
    list (or all of them, when GitHub could not be read) follow."""
    said: dict[int, Any] = {}
    for r in material.body_change_reviews:
        if body_review_words(r) and (r.pr_number not in said or r.round_index > said[r.pr_number].round_index):
            said[r.pr_number] = r
    lines = []
    for p in sorted(built.prs if built else [], key=lambda p: (p.state != "merged", p.number)):
        made = f"; commits made with {', '.join(p.made_with)}" if p.made_with else ""
        line = f"- [pr:{p.number}] {_no_refs(p.title)} ({_STATE_WORDS[p.state]}; opened by {p.opened_by}{made})."
        if p.changed:
            line += f" What it changes: {_no_refs(_clip(p.changed, BUILT_CHANGED_CHARS))}"
        r = said.pop(p.number, None)
        lines.append(line + (f" My review [{r.brief_id}]: {_no_refs(body_review_words(r))}" if r else ""))
    lines += [f"- PR #{n}, which I reviewed this day [{r.brief_id}]: {_no_refs(body_review_words(r))}" for n, r in sorted(said.items())]
    if not lines:
        return ""
    out, spent = [f"{BUILT_HEADING} (changes to my code and body; from GitHub and my own reviews)"], 0
    for i, line in enumerate(lines):
        if spent + len(line) > BUILT_MAX_CHARS:
            out.append(f"({len(lines) - i} more left out to fit)")
            break
        out.append(line)
        spent += len(line) + 1
    return "\n".join(out)


__all__ = ["ARM_MARK", "BUILT_HEADING", "PRIME_DAY_SQL", "PRIME_HEADING", "SELF_DESCRIPTION_SQL", "WAS_AND_IS_HEADING",
           "build_prime_day", "built_section", "prime_section", "unblinded", "was_and_is_section", "woke_words"]
