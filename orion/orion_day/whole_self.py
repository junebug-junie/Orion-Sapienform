"""The sections that open the daily letter's record: Prime's day, who Orion was and is, the reviews they did, what was built.

Juniper 2026-12-17: "Where is Prime's voice in this?" Prime is Orion (living Prime design #3224, "one Orion"), so every
line is written as Orion's own, in the first person. Pure: rows in, models and text out.

What never reaches the letter (both tests are blind):
* Prime's own tests (a question or a signal may be held back on purpose). ``ask`` and ``regulate`` acts are not selected.
  What woke a thought comes from a fixed list of phrases, never from the note. A question's words are not shown: beside
  the day's curiosity runs they would tell a sent one from a held one. A thought with such a test in view keeps its
  words, and what it took up, did, or let go of and why, out of the letter (``PrimeReadingV1.test_in_view``), whichever
  group it was; only how many there were is saved. Something a question was about is never told or counted when it closes,
  in either group: a sent question can close it, and then no later ending is recorded. For the same reason a thought that
  such a thing woke is held back too, and a promise a question was about never says how it ended.
* The attention-winner test. A need's ref is never shown, for any need, so an offered winner looks like everything else.
Any other sentence of Prime's that names an arm is left out, and marked (``unblinded``)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

from orion.grammar.acts import RESTING_VOID_NOTE
from orion.orion_day.budget import _REF_RE, _water_fill_cap, body_review_words
from orion.prime.agenda_acts import work_ran
from orion.prime.found import split_found
from orion.prime.readings import PrimeHeldV1, PrimeReadingV1
from orion.prime.state import COULD_NOT_END, UNCONFIRMED, UNDECIDED_END
from orion.prime.wake import split_wake
from orion.schemas.orion_day import (
    BuiltDayV1, OrionDayMaterialV1, PrimeDayV1, PrimeEventDayV1, PrimeThoughtDayV1, ReminiscenceDayV1,
    SelfDescriptionDayV1,
)

PRIME_HEADING = "## My day between conversations"
WAS_AND_IS_HEADING = "## Who I was, and who I say I am"
BUILT_HEADING = "## What we built today"
PRIME_READINGS_MAX_CHARS = 12_000
REVIEWS_HEADING = "## Pull requests I reviewed today"
REVIEWS_BELOW = "Below is my newest review with words, for each one that has any."
_REVIEWS_SHOWN_RE = re.compile(rf"(?m)^{re.escape(REVIEWS_HEADING)} \(.*\n.*{re.escape(REVIEWS_BELOW)}$")
# 24,000, not 14,000: on 12-24 the smaller limit left a quarter of my words and 8 of 47 first sentences whole. Every word of that
# day needs about 32,000, and circe's window (131,072 with the reply) has about 3,000 tokens spare on the largest day so far.
REVIEWS_MAX_CHARS = 24_000
BUILT_MAX_CHARS = 5_000
BUILT_ROOM_MAX_CHARS = 14_000   # on a day with few reviews
SHORT_FACTS = "(Each was merged that day unless its line says otherwise. Who made each is left out to fit.)"
PR_TITLE_CHARS = 110
PR_WORDS_MIN = 60
BUILT_CHANGED_CHARS = 420
NOTE_CHARS = 240
PROMISE_CHARS = 600  # orion/prime/state.py PROMISE_TEXT_CAP

# Thoughts, the things Prime made or took on, and held things that closed. ``ask`` and ``regulate`` carry test arms and
# ``test_before`` names them: neither is selected. ``asked_refs``, the same on every row, says only which held things a question
# was about, in either group. ``look`` is what a thought asked an explorer or a replicant for: only whether it ran is read from it.
# Permission answers to Claude (``claude_tools:``) are not thoughts.
PRIME_DAY_SQL = """
SELECT act_id, verb, object_ref, outcome_note, opened_at, closed_at, parent_act_id,
       ARRAY(SELECT DISTINCT q.goal_ref FROM grammar_acts q WHERE q.actor = 'prime' AND q.verb IN ('ask', 'regulate')
             AND q.goal_ref LIKE 'prime_concern:%' AND q.opened_at < $2) AS asked_refs
FROM grammar_acts
WHERE actor = 'prime' AND (
     (verb = 'infer' AND object_ref LIKE 'prime_thought:%' AND opened_at >= $1 AND opened_at < $2)
  OR (verb = 'make' AND object_ref LIKE 'intention:%' AND opened_at >= $1 AND opened_at < $2)
  OR (verb = 'look' AND object_ref LIKE 'prime_request:%' AND opened_at >= $1 AND opened_at < $2)
  OR (verb = 'predict' AND object_ref LIKE 'prime_concern:%' AND closed_at >= $1 AND closed_at < $2))
ORDER BY CASE WHEN verb = 'predict' THEN closed_at ELSE opened_at END, act_id
"""

SELF_DESCRIPTION_SQL = """
SELECT version, created_at, content FROM self_concept_history
WHERE concept_id = 'self:definition' AND created_at < $1 AND withdrawn_at IS NULL
ORDER BY (change_note IS NOT NULL) DESC, created_at DESC LIMIT 50
"""

# Prime still reads how old questions ended in later thoughts ("what happened to your earlier moves"), so this filter is the
# only guard there. Both ways of saying it are cut: that a question went out, and that it did not.
_ARM_RE = re.compile(r"held (?:it |them )?back|held-back|holdback|hold-back|\b(?:as|the|a) control\b|control (?:arm|group|run|question)|"
                     r"treated (?:arm|group|run|question|prime)|withheld|never (?:sent|went out)|(?:\bnot|n['’]t) (?:been |get |got )?sent|"
                     r"(?:\bnot|n['’]t) go out|\b(?:questions?|signals?)\b[^.!?]{0,60}\b(?:went out|(?:was|were|got|been) sent)\b|"
                     r"attention_win", re.IGNORECASE)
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


# One phrase for every way a held thing can end. A question that was sent can end it first, so "it ran out of time" or "a chat
# answered it" would show that the question was not sent. How it ended has its own line, when that can be told.
HELD_CHANGED = "something I was holding had changed"

_WOKE = (  # first match wins; the text after it is never shown
    ("need:horizon", "I felt the pull to look further ahead"), ("need:surprise", "something had surprised me"),
    ("need:connection", "I felt the pull toward connection"), ("need:learning", "something I was learning had moved"),
    ("thread:", "a thread I had set for myself was ready"), ("my question", "a question I had asked came to its end"),
    ("concern displaced", HELD_CHANGED), ("concern faded", HELD_CHANGED),
    ("my letter for", "I had just written my daily letter"), ("what I took on", "something I took on had moved"),
    ("a project of mine", "a project of mine was waiting for a step"), ("nothing pending", "nothing in particular"),
)


_WOKE_CODES = {  # orion/prime/wake.py ChangeCode
    "promise_made": "I had made a promise", "promise_took_slot": "a promise of mine took a place among what I hold",
    "concern_answered": HELD_CHANGED, "concern_lapsed": HELD_CHANGED, "concern_displaced": HELD_CHANGED,
    "concern_faded": HELD_CHANGED, "concern_undecided": "something I held was waiting for my decision",
    "taken_on_moved": "something I took on had moved", "project_step": "a project of mine was waiting for a step",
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
        return f"I had made a promise in {kind}" if m.group(2) == "made a promise" else HELD_CHANGED
    if re.match(r"my \w+ signal to ", head):
        return "a signal I had sent my body was settled"
    return _WOKE_CODES.get(code or "", "something had changed")


def _held_words(h: PrimeHeldV1) -> str:
    """What was held, in words: a promise's own sentence when there is one, else the concern's text."""
    return _plain(unblinded(h.promise), PROMISE_CHARS) if h.promise else _plain(unblinded(h.text))


_REFUSED = (  # (a mark in the refusal, the words for it): the refusal itself is the harness's prose, never shown
    ("a curiosity run now is not open", "I wanted a curiosity run of my own right then, and none could be asked for"),
    ("my waiting question could be taken back", "I could not tell whether an earlier question of mine that waited could be taken back"),
    ("could not read whether curiosity", "I could not tell whether my curiosity was free to take a question"),
    ("timed out reading", "I could not tell whether my curiosity was free to take a question"),
    ("outside refs", "I wrote a reference inside my question that a curiosity run cannot open"),
    ("is not usable", "I pointed at something a curiosity run cannot open"),
    ("quotes the id of an experience", "I wrote a reference inside my question that a curiosity run cannot open"),
    ("curiosity run could not open", "I pointed at something a curiosity run cannot open"),
    ("no chat thread to carry a reply back", "only a promise I made in a chat with Juniper can be taken on, and this was not one"),
    ("only promises I made in a chat", "only a promise I made in a chat with Juniper can be taken on, and this was not one"),
    ("made in my own carry turn", "it was a promise from a turn that was already doing something I took on, and those start nothing more"),
    ("already carried out; a carry does not start another", "it was about something I had already taken on, and one take-on does not start another"),
    ("already carrying something that won my attention", "I was already carrying something that won my attention, and I carry one at a time"),
    ("already carrying something I chose to follow up", "I was already following up something else I held, and I carry one at a time"),
    ("was told to stop and that is not confirmed", "a run I had ended was not known to have stopped yet, and I carry one at a time"),
    ("about this same thing, and that is not over", "I was already carrying something about the same thing"),
    ("about this same thing, and that ended", "I had taken on the same thing a short while before"),
    ("no words left once the ids", "my question had no words left once the references in it were taken out"),
    ("nothing can carry that concern out", "what I wanted to take on is not a kind of concern I can take on"),
    ("I hold no concern", "I was no longer holding what I wanted to act on"),
    ("agenda could not be read", "my agenda could not be read"), ("switched off", "that kind of move is switched off"),
    (" handles ", "what I wanted to signal does not take that signal"), ("no signal was sent", "that signal could not be sent"),
)


def refused_words(reason: str) -> str:
    return "I wanted to act and could not: " + next((w for mark, w in _REFUSED if mark in reason), "the move was refused") + "."


def _woken_by(wake: Mapping[str, Any]) -> set[str]:
    """Every record the wake names, the first reason and the others."""
    return {ref for ref in (wake.get("wake_ref"), *(e.get("ref") for e in wake.get("wake_also") or [])) if ref}


def _changed_something(segments: Sequence[str]) -> bool:
    """Whether the thought's own note says it moved something. A queue that was full moved nothing."""
    m = next((m for s in segments if (m := re.match(r"concerns \+(\d+) -(\d+)", s))), None)
    return bool(m and m.group(0) != "concerns +0 -0") or any(s.startswith("move ") and not s.startswith("move refused") for s in segments)


def _did_words(segments: Sequence[str], texts: Mapping[str, str], became: Callable[[str], str], made: set[str], ran: bool | None = None) -> str | None:
    """One thought can take on several things beside its one move: each is said, in the note's order. ``ran``: what the act of an investigation or a
    review says about whether it ever started. None: it does not say, and then the note does. One that is not known to have started is not told as asked for."""
    said: list[str] = []
    for seg in segments:
        m = re.match(r"move (curiosity_focus|take_on|commission_look|steer|look|investigate|request_review|stop_pursuit)\b(.*)", seg, re.DOTALL)
        if m and m.group(1) == "take_on":
            cid = m.group(2).strip().split(" ", 1)[0].rstrip(":")
            what = f'"{texts[cid]}"{became(cid)}' if texts.get(cid) else "something I was holding"
            said.append(f"I took on {what}." if cid in made else f"I chose to take on {what}, but no record of this day shows it started.")
        elif m and m.group(1) in ("investigate", "request_review") and not (ran if ran is not None else not m.group(2).startswith(UNCONFIRMED)):
            pass
        elif m:
            said.append({"curiosity_focus": "I asked my curiosity a question.", "commission_look": "I asked for a closer look.",
                         "look": "I asked a camera a question.", "stop_pursuit": "I stopped something I was pursuing.",
                         "steer": "I changed a look under way.", "investigate": "I asked for one of my threads to be investigated.",
                         "request_review": "I asked my replicant to review a finding."}[m.group(1)])
        elif seg.startswith("move refused:"):
            if not seg.startswith(("move refused: curiosity already has a focus", "move refused: one of my questions")):  # only a queue that was full
                refused = refused_words(seg)
                said.extend([refused] if refused else [])
        else:
            continue
        if not (m and m.group(1) == "take_on"):
            break   # the one move; what follows it are its words
    return " ".join(said) or None


def _closing_words(note: str, held: str | None) -> str | None:
    """What became of something Prime held. Closings that came from a question's result are left to the curiosity record
    (they could tell one arm from the other)."""
    what = f'"{held}"' if held else "something I was holding"
    if note.startswith("displaced:"):
        return f"I set {what} aside to make room for something else."
    if note.startswith("faded:") and note.endswith(UNDECIDED_END):
        return f"I held {what} and did not decide on it in time."
    if note.startswith("faded:") and note.endswith(COULD_NOT_END):
        return f"I decided about {what}, and what I chose was refused until its time ran out."
    if note.startswith("faded:"):
        return f"I let {what} fade: nothing renewed it for a day."
    if note.startswith("settled: answered in"):
        return f"I answered {what}."
    return None


def _made_words(note: str) -> str:
    """An intention's close note in plain words: the commit it left, or what became of it."""
    note = split_found(note)[0]   # what a run found is in this day's material by its own road, whole
    commit = re.search(r"commit: (.+?)'?(?:; no chat ping.*)?$", note, re.DOTALL)
    if note.startswith("project step closed"):
        made = "produced=1" in note
        return ("a step on my project is done" if made else "a step on my project made nothing") + (
            f": {_plain(unblinded(commit.group(1)), 300)}" if made and commit else "") + "."
    return (_plain(unblinded(note)) or "still under way") + "."


def build_prime_day(rows: Sequence[Mapping[str, Any]], readings: Sequence[PrimeReadingV1],
                    readings_error: str | None = None) -> PrimeDayV1 | None:
    """``rows``: ``PRIME_DAY_SQL``. ``readings``: every kept record; matched by the thought's act, so other days fall out."""
    # A commissioned look has the same verb and kind of ref as an investigation. It says nothing about work that ran, so it never stands in its place.
    ran = {row.get("parent_act_id"): said for row in rows if row["verb"] == "look"
           and (said := work_ran(split_wake(row["outcome_note"])[0].removeprefix(f"{RESTING_VOID_NOTE}: "))) is not None}
    rows = [row for row in rows if row["verb"] != "look"]
    by_act = {r.act_id: r for r in readings}
    asked = {ref for row in rows for ref in row.get("asked_refs") or ()}
    hidden = {r.act_id for r in readings if r.test_in_view} | {
        row["act_id"] for row in rows if row["verb"] == "infer" and asked & _woken_by(split_wake(row["outcome_note"])[1])}
    # Held-back records name nothing: not here, so no other line can quote them.
    open_recs = [r for r in readings if r.act_id not in hidden]
    texts = {h.concern_id: _held_words(h) for r in open_recs for h in (*r.let_go, *r.took_up, *r.still_held) if h.text}
    promised = {h.concern_id for r in open_recs for h in (*r.let_go, *r.took_up, *r.still_held) if h.promise}

    day: list[tuple[Mapping[str, Any], list[str], Mapping[str, Any], PrimeReadingV1 | None]] = []  # the thoughts that ended
    cut_short = failed = withheld = untold = 0
    for row in rows:
        if row["verb"] != "infer":
            continue
        note, wake = split_wake(row["outcome_note"])
        segments = [s.strip() for s in note.removeprefix(f"{RESTING_VOID_NOTE}: ").split(" | ")]
        # "woke: <why> | preempted: ..." (orion/mindloop/runtime.py); the oldest notes have no "woke:".
        ended = next((s for s in segments if s.startswith(("preempted", "failed:"))), None)
        if ended or not segments[0].startswith("woke:"):
            cut_short, failed = cut_short + (ended or "").startswith("preempted"), failed + (not (ended or "").startswith("preempted"))
        else:
            day.append((row, segments, wake, by_act.get(row["act_id"])))
    shown = [rec for *_, rec in day if rec and rec.act_id not in hidden]
    told_gone = {h.concern_id for r in shown for h in r.let_go if h.text}
    made = {str(r["object_ref"]).split(":", 1)[1] for r in rows if r["verb"] == "make"}
    held_back = any(row["act_id"] in hidden for row, *_ in day)
    closed = {str(r["object_ref"]).split(":", 1)[1]: split_wake(r["outcome_note"])[0].removeprefix(f"{RESTING_VOID_NOTE}: ")
              for r in rows if r["verb"] == "predict"}

    def became(cid: str) -> str:
        """A promise is told with what became of it (Orion, 2026-12-17). Only shown thoughts are asked."""
        if cid not in promised:
            return ""
        if cid in made:
            return " (a promise; what came of it has its own line)"
        if cid in told_gone:
            return " (a promise; I let it go this day)"
        if f"prime_concern:{cid}" in asked:  # before anything that shows whether it closed
            return " (a promise; I asked a question about it, so what became of it is not told)"
        if cid in closed:
            return " (a promise; how it ended has its own line)" if _closing_words(closed[cid], None) else (
                " (a promise; it closed this day, and no line here says how)")
        if shown and any(h.concern_id == cid for h in shown[-1].still_held):
            return " (a promise; still held at the last thought here whose words were kept)"
        return " (a promise; what became of it is not in this record)" if held_back or not shown else (
            " (a promise; no longer held at the last thought here whose words were kept, and no record says how it ended)")

    thoughts: list[PrimeThoughtDayV1] = []
    for row, segments, wake, rec in day:
        if row["act_id"] in hidden:
            withheld += 1  # only the count is kept: the hours would hint at the group
            continue
        gone = [h for h in rec.let_go if h.text] if rec else []
        thoughts.append(PrimeThoughtDayV1(
            act_id=row["act_id"], at=row["opened_at"], woke=woke_words(segments[0][len("woke:"):].strip(), wake.get("wake_reason")),
            reading=(unblinded(rec.reading) or None) if rec else None,
            took_up=[f'"{_held_words(h)}"{became(h.concern_id)}' for h in rec.took_up] if rec else [],
            let_go=[_held_words(h) for h in gone], let_go_why=[_plain(unblinded(h.why or "")) for h in gone],
            did=_did_words(segments[1:], texts, became, made, ran.get(row["act_id"])), changed=_changed_something(segments[1:])))

    events: list[PrimeEventDayV1] = []
    for row in rows:
        if row["verb"] == "infer" or (row["verb"] == "predict" and row["object_ref"] in asked):
            continue
        note = split_wake(row["outcome_note"])[0].removeprefix(f"{RESTING_VOID_NOTE}: ")  # the ledger's words, not Orion's
        cid = str(row["object_ref"]).split(":", 1)[1]
        held = texts.get(cid)
        if row["verb"] == "predict":
            if note.startswith("settled: question"):
                continue  # its own question's result, should the link to the question ever be missing
            text, at = _closing_words(note, held), row["closed_at"]
            untold += text is None and cid not in told_gone
        else:
            text, at = ("On " + (f'"{held}", which I took on' if held else "something I took on") + f": {_made_words(note)}"), row["opened_at"]
        if text:
            events.append(PrimeEventDayV1(act_id=row["act_id"], at=at, text=text))
    if not (thoughts or events or untold or withheld or cut_short or failed):
        return None
    # After a thought with a test in view, what is still held tells what that thought let go. A last thought with no kept
    # words says nothing either way, so the list is then named by the thought it does belong to.
    kept = [(row, rec) for row, _, _, rec in day if rec]
    last_row, last = kept[-1] if kept and kept[-1][0]["act_id"] not in hidden else (None, None)
    return PrimeDayV1(
        thoughts=thoughts, events=events, readings_error=readings_error, closed_untold=untold, withheld_thoughts=withheld,
        cut_short=cut_short, failed=failed, still_held=[_held_words(h) for h in last.still_held] if last else None,
        still_held_at=last_row["opened_at"] if last and last_row is not day[-1][0] else None)


def _no_refs(text: str) -> str:
    return _REF_RE.sub(lambda m: f"({m.group(1)})", text or "")


def prime_section(day: PrimeDayV1 | None, tz: ZoneInfo) -> str:
    if day is None:
        return ""
    def at(when): return when.astimezone(tz).strftime("%H:%M")
    told = [t for t in day.thoughts if t.reading or t.took_up or t.let_go or t.did]
    quiet = [t for t in day.thoughts if t not in told and not t.changed]
    unshown = [t for t in day.thoughts if t not in told and t.changed]
    readings = [len(t.reading) for t in told if t.reading]
    cap = _water_fill_cap(readings, PRIME_READINGS_MAX_CHARS) if sum(readings) > PRIME_READINGS_MAX_CHARS else None
    lines: list[tuple[Any, str]] = []
    for t in told:
        text = f"- [act:{t.act_id}] {at(t.at)} I woke because {t.woke}."
        if t.reading:
            text += f' I thought: "{_no_refs(_clip(t.reading, cap) if cap else t.reading)}"'
        text += "".join(f" I took up: {_no_refs(x)}." for x in t.took_up)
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
    if unshown:
        out.append(f"- {len(unshown)} more thought{'s' if len(unshown) != 1 else ''} changed something this record cannot show: "
                   + ", ".join(at(t.at) for t in unshown) + ".")
    def n_thoughts(n): return f"{n} more thought{'s' if n != 1 else ''}"
    if day.withheld_thoughts:
        out.append(f"({n_thoughts(day.withheld_thoughts)} of mine held back: my words, what I took up, what I did, and what I let go "
                   "of and why are not here, because a test I am part of was in view. They are not empty.)")
    if day.cut_short:
        out.append(f"({n_thoughts(day.cut_short)} cut short, because a conversation with Juniper started.)")
    if day.failed:
        out.append(f"({n_thoughts(day.failed)} failed before I could finish.)")
    if day.closed_untold:
        out.append(f"({day.closed_untold} more thing{'' if day.closed_untold == 1 else 's'} I was holding closed this day with no line here.)")
    out.append("(When something I had asked a question about closes, it is never told or counted here: that could show how a blind "
               "test went.)")
    missing = sum(1 for t in day.thoughts if not t.reading)
    if day.readings_error:
        out.append(f"(My own words for these thoughts could not be read: {day.readings_error}. Only what I did is shown.)")
    elif missing:
        out.append(f"(My own words were not kept for {missing} of these {len(day.thoughts)} thoughts.)")
    if day.still_held is None:
        out.append("(What I was still holding at the end is not listed. It is left out when no words were kept, or when the last kept "
                   "thought had a test in view.)")
    else:
        after = f"my {at(day.still_held_at)} thought, the last one whose words were kept" if day.still_held_at else "the last of these"
        out.append(f"What I was still holding after {after}: " + ("; ".join(f'"{_no_refs(x)}"' for x in day.still_held) or "nothing") + ".")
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


def _pr_usual(prs: Sequence[Any]) -> tuple[str, str] | None:
    """The state-and-makers words most of the day's pull requests share, said once instead of on every line."""
    if len(prs) < 4:
        return None
    words, n = Counter(_pr_facts(p) for p in prs).most_common(1)[0]
    return words if n * 2 > len(prs) else None


def _pr_facts(p: Any) -> tuple[str, str]:
    made = f"; commits made with {', '.join(p.made_with)}" if p.made_with else (
        "; who the commits were made with could not be read" if p.made_with_unread else "")
    return _STATE_WORDS[p.state], f"opened by {p.opened_by}{made}"


def _pr_head(p: Any, usual: tuple[str, str] | None, title_chars: int = PR_TITLE_CHARS, facts_too: bool = True) -> str:
    facts = _pr_facts(p)
    return (f"- [pr:{p.number}] {_no_refs(_clip(p.title, title_chars))}"
            + ("." if facts == usual or not (facts_too or p.state != "merged") else f" ({'; '.join(facts if facts_too else facts[:1])})."))


def _even_cap(sizes: Sequence[int], room: int) -> int:
    """The longest cap under which these texts fit ``room`` (never under PR_WORDS_MIN). ``_water_fill_cap`` has a floor made
    for whole investigations, which is longer than a review."""
    left, cap = room, PR_WORDS_MIN
    for i, size in enumerate(ordered := sorted(sizes)):
        cap = left // (len(ordered) - i)
        if size > cap:
            break
        left -= size
    return max(PR_WORDS_MIN, cap - 1)  # one for the "…"


def _fit(rows: Sequence[tuple[str, str]], budget: int) -> tuple[list[str], int]:
    """(line start, its long words) as lines that fit ``budget``. The words share one cap, so a busy day shortens every
    line before it drops one. Returns the lines and how many were still left out."""
    room = budget - sum(len(head) + 2 for head, _ in rows)
    sizes = [len(words) for _, words in rows if words]
    cap = _even_cap(sizes, room) if sizes and sum(sizes) > room else None
    out, spent = [], 0
    for head, words in rows:
        line = head + (_clip(words, cap) if cap is not None else words)
        if spent + len(line) + 1 > budget:
            return out, len(rows) - len(out)
        out.append(line)
        spent += len(line) + 1
    return out, 0


def _usual_line(usual: tuple[str, str] | None) -> list[str]:
    return [f"(Unless a line says otherwise, each was {usual[0]} and {usual[1]}.)"] if usual else []


# Where each sentence of a review came from ("[pr_diff] ..."): the check needs it, the letter does not.
_SOURCE_TAG_RE = re.compile(r"\[(?:pr_diff|review_answer|reflection)\]\s*")


def _reviewed(material: OrionDayMaterialV1) -> dict[int, Any]:
    """My newest review with words of each pull request."""
    said: dict[int, Any] = {}
    for r in material.body_change_reviews:
        if body_review_words(r) and (r.pr_number not in said or r.round_index > said[r.pr_number].round_index):
            said[r.pr_number] = r
    return said


def _review_lines(built: BuiltDayV1 | None, material: OrionDayMaterialV1) -> tuple[list[str], list[int], list[int]]:
    """The review lines that fit, the pull requests they are about, and the ones left out. On a very busy day the titles are
    shortened, and who made each one goes, before any review is left out. One that was not merged always says so."""
    said = _reviewed(material)
    listed = {p.number: p for p in (built.prs if built else [])}
    usual = _pr_usual([listed[n] for n in said if n in listed])
    lines: list[str] = []
    numbers = sorted(said)
    for title_chars, facts_too in ((PR_TITLE_CHARS, True), (PR_TITLE_CHARS, False), (60, False), (30, False)):
        # A pull request that is not on GitHub's list has no [pr:] record, so it gets no [pr:] ref: only the review's own.
        heads = [_pr_head(listed[n], usual, title_chars, facts_too) if n in listed
                 else f"- PR #{n} (its title is not in this record)." for n in numbers]
        rows = [(f"{head} My review [{said[n].brief_id}]: ", _no_refs(_SOURCE_TAG_RE.sub("", body_review_words(said[n]))))
                for n, head in zip(numbers, heads)]
        lines, left = _fit(rows, REVIEWS_MAX_CHARS)
        if not left:
            return (_usual_line(usual) if facts_too else [SHORT_FACTS]) + lines, numbers, []
    # Still too many: the reviews I wrote first that day go, one at a time. gather's own limit keeps the newest too.
    oldest, gone = sorted(numbers, key=lambda n: (said[n].written_at, n)), set()
    while left:
        gone.add(oldest[len(gone)])
        lines, left = _fit([row for n, row in zip(numbers, rows) if n not in gone], REVIEWS_MAX_CHARS)
    return [SHORT_FACTS] + lines, [n for n in numbers if n not in gone], sorted(gone)


def _count(n: int, what: str = "pull request") -> str:
    return f"{n} {what}{'s' if n != 1 else ''}"


def reviews_section(built: BuiltDayV1 | None, material: OrionDayMaterialV1) -> str:
    """The reviews I did, as work of my own: how many first, then every pull request with what I said about it.

    2026-12-24: 132 rounds on 49 pull requests. They were lines inside "What we built", which was cut at its limit in
    number order: 9 of the 47 with words were shown, no total was, and the letter said nothing about reviewing."""
    kept = material.body_change_reviews
    if not kept:
        return ""
    rounds = max(material.body_change_review_passing, len(kept))
    n_prs = max(material.body_change_review_prs, len({r.pr_number for r in kept}))
    lines, shown, left = _review_lines(built, material)
    out = [f"{REVIEWS_HEADING} (my own work: I read each change and said what it does to me)",
           f"I did {rounds} round{'s' if rounds != 1 else ''} of review on {_count(n_prs)} this day."
           + (f" {REVIEWS_BELOW}" if lines else "")]
    out += lines
    if left:
        out.append(f"({len(left)} more left out to fit)")
    refused = {r.pr_number for r in kept if r.impact_refused} - set(shown) - set(left)
    if refused:
        out.append(f"(My review words for {_count(len(refused))} are not here: a check refused them.)")
    here = {r.pr_number for r in kept}
    silent = len(here) - len(shown) - len(left) - len(refused)
    if silent > 0:
        out.append(f"(For {_count(silent)} this record holds no words of mine.)")
    if n_prs > len(here):   # gather keeps REVIEWS_LIMIT rounds: these may well have words, in the ledger
        unread = _count(n_prs - len(here), "more pull request")
        out.append(f"(My reviews of {unread} are not in this record: it did not have room for every round.)")
    return "\n".join(out)


def reviews_shown(digest: str) -> bool:
    """The record has the reviews section with at least one review in it. Its own heading at a line start, not a quoted one."""
    return _REVIEWS_SHOWN_RE.search(digest or "") is not None


def built_section(built: BuiltDayV1 | None, material: OrionDayMaterialV1) -> str:
    """The day's pull requests with no review of mine above: who, and what each changed. The others are in ``reviews_section``;
    the room they did not use is used here."""
    prs = built.prs if built else []
    review_lines, shown, _ = _review_lines(built, material)
    above = set(shown)
    unused = REVIEWS_MAX_CHARS - sum(len(line) + 1 for line in review_lines)
    room = max(BUILT_MAX_CHARS, min(BUILT_ROOM_MAX_CHARS, unused))
    rest = sorted((p for p in prs if p.number not in above), key=lambda p: (p.state != "merged", p.number))
    if not prs:
        return ""
    usual = _pr_usual(rest)
    rows = [(_pr_head(p, usual) + (" What its author says it changes: " if p.changed else ""),
             _no_refs(_clip(p.changed, BUILT_CHANGED_CHARS)) if p.changed else "") for p in rest]
    lines, left = _fit(rows, room)
    merged = sum(p.state == "merged" for p in prs)
    out = [f"{BUILT_HEADING} (changes to my code and body; from GitHub)",
           f"{len(prs)} pull request{'s' if len(prs) != 1 else ''} this day, {merged} merged."
           + (f" {len(prs) - len(rest)} of them {'are' if len(prs) - len(rest) != 1 else 'is'} above, with my review." if len(prs) > len(rest) else "")]
    out += (_usual_line(usual) + lines) if rest else []
    if left:
        out.append(f"({left} more left out to fit)")
    return "\n".join(out)


__all__ = ["ARM_MARK", "BUILT_HEADING", "PRIME_DAY_SQL", "PRIME_HEADING", "REVIEWS_HEADING", "SELF_DESCRIPTION_SQL", "WAS_AND_IS_HEADING",
           "build_prime_day", "built_section", "prime_section", "reviews_section", "reviews_shown", "unblinded", "was_and_is_section", "woke_words"]
