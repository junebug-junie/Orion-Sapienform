"""The three sections that open the daily letter's record: Prime's day, who Orion was and is, and what was built.

Juniper 2026-12-17: "Where is Prime's voice in this?" Prime is Orion (living Prime design #3224, "one Orion"), so every
line is written as Orion's own, in the first person. Pure: rows in, models and text out.

What never reaches the letter (both tests are blind):
* Prime's own tests (a question or a signal may be held back on purpose). ``ask`` and ``regulate`` acts are not selected.
  What woke a thought comes from a fixed list of phrases, never from the note. A question's words are not shown: beside
  the day's curiosity runs they would tell a sent one from a held one. A thought with such a test in view keeps its
  words, and what it took up or let go of and why, out of the letter (``PrimeReadingV1.test_in_view``), whichever group it
  was. A closing that came from a question's result is never told or counted: only a sent question has one.
* The attention-winner test. A need's ref is never shown, for any need, so an offered winner looks like everything else.
Any other sentence of Prime's that names an arm is left out, and marked (``unblinded``)."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from orion.grammar.acts import RESTING_VOID_NOTE
from orion.orion_day.budget import _REF_RE, _water_fill_cap, body_review_words
from orion.prime.readings import PrimeHeldV1, PrimeReadingV1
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
PROMISE_CHARS = 400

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


_WOKE_CODES = {  # orion/prime/wake.py ChangeCode
    "promise_made": "I had made a promise", "promise_took_slot": "a promise of mine took a place among what I hold",
    "concern_answered": "something I was holding was answered", "concern_lapsed": "something I was holding ran out of time",
    "taken_on_moved": "something I took on had moved", "project_step": "a project of mine was waiting for a step",
    "concern_displaced": "something I was holding was set aside to make room", "concern_faded": "something I was holding faded",
    "letter_written": "I had just written my daily letter", "letter_named_thread": "my letter had named a thread to keep",
    "dream_reviewed_concerns": "my night's dream had gone over what I hold", "sitting_open": "a game was under way",
    "sitting_ended": "a game had ended", "first_wake": "I had just started up",
}


def woke_words(head: str, code: str | None = None) -> str:
    """What woke the thought, in fixed words. The note's own text is never returned: it can name a test group."""
    for start, words in _WOKE:
        if head.startswith(start):
            return words
    m = re.match(r"(an? .{3,60}?) turn \([^)]*\) (made a promise|answered my concern)", head)
    if m:
        kind = m.group(1)
        return f"I had made a promise in {kind}" if m.group(2) == "made a promise" else f"{kind} answered something I was holding"
    if re.match(r"my \w+ signal to ", head):
        return "a signal I had sent my body was settled"
    return _WOKE_CODES.get(code or "", "something had changed")


def _held_words(h: PrimeHeldV1) -> str:
    """What was held, in words: a promise's own sentence when there is one, else the concern's text."""
    return _plain(unblinded(h.promise), PROMISE_CHARS) if h.promise else _plain(unblinded(h.text))


_REFUSED = (  # (a mark in the refusal, the words for it): the refusal itself is the harness's prose, never shown
    ("could not read whether curiosity", "I could not tell whether my curiosity was free to take a question"),
    ("timed out reading", "I could not tell whether my curiosity was free to take a question"),
    ("outside refs", "I wrote a reference inside my question that a curiosity run cannot open"),
    ("is not usable", "I pointed at something a curiosity run cannot open"),
    ("quotes the id of an experience", "I wrote a reference inside my question that a curiosity run cannot open"),
    ("curiosity run could not open", "I pointed at something a curiosity run cannot open"),
    ("no chat thread to carry a reply back", "only a promise I made in a chat with Juniper can be taken on, and this was not one"),
    ("only promises I made in a chat", "only a promise I made in a chat with Juniper can be taken on, and this was not one"),
    ("I hold no concern", "I was no longer holding what I wanted to act on"),
)


def refused_words(reason: str) -> str:
    return "I wanted to act and could not: " + next((w for mark, w in _REFUSED if mark in reason), "the move was refused") + "."


def _did_words(segments: Sequence[str], texts: Mapping[str, str]) -> str | None:
    for seg in segments:
        m = re.match(r"move (curiosity_focus|take_on|commission_look|steer)\b(.*)", seg, re.DOTALL)
        if m:
            kind, rest = m.group(1), m.group(2).strip()
            if kind == "take_on":
                held = texts.get(rest.split(" ", 1)[0].rstrip(":"))
                return "I took on " + (f'"{held}".' if held else "something I was holding.")
            return {"curiosity_focus": "I asked my curiosity a question.", "commission_look": "I asked for a closer look.",
                    "steer": "I changed a look under way."}[kind]
        if seg.startswith("move refused: curiosity already has a focus") or seg.startswith("move refused: one of my questions"):
            return None  # only a queue that was full
        if seg.startswith("move refused:"):
            return refused_words(seg)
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
    texts = {h.concern_id: _held_words(h) for r in readings for h in (*r.let_go, *r.took_up, *r.still_held) if h.text}
    thoughts: list[PrimeThoughtDayV1] = []
    events: list[PrimeEventDayV1] = []
    last: PrimeReadingV1 | None = None
    told_gone = {h.concern_id for r in readings if not r.test_in_view for h in r.let_go if h.text}
    untold = 0
    for row in rows:
        note, wake = split_wake(row["outcome_note"])
        note = note.removeprefix(f"{RESTING_VOID_NOTE}: ")  # the ledger's grading words, not Orion's
        if row["verb"] == "infer":
            segments = [s.strip() for s in note.split(" | ")]
            if not segments[0].startswith("woke:"):
                continue  # preempted or failed before it concluded: no thought to tell
            rec = by_act.get(row["act_id"])
            last = rec or last
            thoughts.append(PrimeThoughtDayV1(
                act_id=row["act_id"], at=row["opened_at"], woke=woke_words(segments[0][len("woke:"):].strip(), wake.get("wake_reason")),
                reading=(unblinded(rec.reading) or None) if rec and not rec.test_in_view else None,
                withheld=bool(rec and rec.test_in_view),
                took_up=[_held_words(h) for h in rec.took_up] if rec and not rec.test_in_view else [],
                let_go=[_held_words(h) for h in rec.let_go if h.text] if rec and not rec.test_in_view else [],
                let_go_why=[_plain(unblinded(h.why or "")) for h in rec.let_go if h.text] if rec and not rec.test_in_view else [],
                did=_did_words(segments[1:], texts)))
            continue
        concern_id = str(row["object_ref"]).split(":", 1)[1]
        held = texts.get(concern_id)
        if row["verb"] == "predict":
            text, at = _closing_words(note, held), row["closed_at"]
            if text is None and not note.startswith("settled:") and concern_id not in told_gone:
                untold += 1
        else:
            text, at = "On something I took on: " + _made_words(note), row["opened_at"]
        if text:
            events.append(PrimeEventDayV1(act_id=row["act_id"], at=at, text=text))
    if not thoughts and not events and not untold:
        return None
    # After a thought with a test in view, what is still held tells what that thought let go.
    return PrimeDayV1(thoughts=thoughts, events=events, readings_error=readings_error, closed_untold=untold,
                      still_held=[_held_words(h) for h in last.still_held] if last and not last.test_in_view else [])


def _no_refs(text: str) -> str:
    return _REF_RE.sub(lambda m: f"({m.group(1)})", text or "")


def prime_section(day: PrimeDayV1 | None, tz: ZoneInfo) -> str:
    if day is None:
        return ""
    def at(when): return when.astimezone(tz).strftime("%H:%M")
    told = [t for t in day.thoughts if t.reading or t.took_up or t.let_go or t.did]
    quiet = [t for t in day.thoughts if t not in told and not t.withheld]  # a withheld one may have changed something
    readings = [len(t.reading) for t in told if t.reading]
    cap = _water_fill_cap(readings, PRIME_READINGS_MAX_CHARS) if sum(readings) > PRIME_READINGS_MAX_CHARS else None
    lines: list[tuple[Any, str]] = []
    for t in told:
        text = f"- [act:{t.act_id}] {at(t.at)} I woke because {t.woke}."
        if t.reading:
            text += f' I thought: "{_no_refs(_clip(t.reading, cap) if cap else t.reading)}"'
        text += "".join(f' I took up: "{_no_refs(x)}".' for x in t.took_up)
        whys = [*t.let_go_why, *[""] * len(t.let_go)]
        text += "".join(f' I let go of: "{_no_refs(x)}"' + (f" (why: {_no_refs(y)})." if y else ".")
                        for x, y in zip(t.let_go, whys))
        lines.append((t.at, text + (f" {_no_refs(t.did)}" if t.did else "")))
    lines += [(e.at, f"- [act:{e.act_id}] {at(e.at)} {_no_refs(e.text)}") for e in day.events]
    lines.sort(key=lambda x: x[0])
    out = [f"{PRIME_HEADING} (what I thought and did when nobody was talking to me, in order)", *(x for _, x in lines)]
    if quiet:
        out.append(f"- {len(quiet)} more thought{'s' if len(quiet) != 1 else ''} changed nothing: "
                   + ", ".join(at(t.at) for t in quiet) + ".")
    withheld = sum(1 for t in day.thoughts if t.withheld)
    if withheld:
        out.append(f"(For {withheld} of these {len(day.thoughts)} thoughts, my words, what I took up, and what I let go of and why "
                   "are held back, because a test I am part of was in view.)")
    if day.closed_untold:
        one = day.closed_untold == 1
        out.append(f"({day.closed_untold} more thing{'' if one else 's'} I was holding closed this day with no line here. A closing that "
                   "came from a test question's result is never counted.)")
    missing = sum(1 for t in day.thoughts if not t.reading and not t.withheld)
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
    spoke = {r.pr_number for r in material.body_change_reviews if body_review_words(r)}
    refused = {r.pr_number for r in material.body_change_reviews if r.impact_refused} - spoke
    lines += [f"- PR #{n}, which I reviewed this day [{r.brief_id}]: {_no_refs(body_review_words(r))}" for n, r in sorted(said.items())]
    gap = [f"(My review words for {len(refused)} pull request{'s' if len(refused) != 1 else ''} are not here: a check refused them.)"
           ] if refused else []
    if not lines and not gap:
        return ""
    out, spent = [f"{BUILT_HEADING} (changes to my code and body; from GitHub and my own reviews)"], 0
    for i, line in enumerate(lines):
        if spent + len(line) > BUILT_MAX_CHARS:
            out.append(f"({len(lines) - i} more left out to fit)")
            break
        out.append(line)
        spent += len(line) + 1
    return "\n".join(out + gap)


__all__ = ["ARM_MARK", "BUILT_HEADING", "PRIME_DAY_SQL", "PRIME_HEADING", "SELF_DESCRIPTION_SQL", "WAS_AND_IS_HEADING",
           "build_prime_day", "built_section", "prime_section", "unblinded", "was_and_is_section", "woke_words"]
