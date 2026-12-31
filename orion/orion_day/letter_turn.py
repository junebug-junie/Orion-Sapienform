"""The day letter as ONE unified turn (living Prime design #3224, Part 3): its prompt and how its reply splits.

The letter used to be two bare cortex verb calls (``orion_day_note_v1`` then ``orion_day_carry_forward_v1``,
both retired 2026-11-12) whose only identity was a one-line "You are Orion". Now Prime's funded ``make`` act
orders one durable run whose single step is a unified turn (services/orion-durable-runs/app/orion_day_graph.py,
``write_letter``). The turn carries every grounding primitive the chat turn has -- the situation block, the
stance cue, recall, dig and introspect -- and, through Part 1, the Prime block in its prefix. This module only
builds the turn's USER MESSAGE and reads the reply back. Pure and deterministic; no model call.

The user message:

* the writing instructions, lifted from the retired ``orion_day_note_v1.j2`` (between its BEGIN/END writing
  instructions comments, constraint 7's honesty line included) plus two lines the turn needs: tools may be
  used and must say where a fact came from, and the closing threads list;
* the days before this one that got no letter (``brief.missed_letters``), so the letter says so once;
* what Orion did about concerns they took on (``letter_inputs``, rows of ``orion_letter_input``): shown last in the
  record, each under its own ``[intention:<id>]`` ref, as something Orion did and never as something that happened;
* the record of the day: ``brief.llm_view.digest_md`` (``orion/orion_day/day_input.py``), which already holds
  the closed-day block from the temporal clock (``orion/temporal_self/day_block.py``) and the temporal core.

The reply: the letter, then a last ``## Threads I am carrying`` section of bullets. ``split_letter`` cuts the
reply there: ``note_md`` is the letter, ``carry_forward_md`` the threads (stored in the unchanged
``orion_day_letter`` columns). A reply with no threads list keeps its letter; ``carry_forward_md`` then says
plainly that no threads were named (the column is NOT NULL and must differ from the note), and Prime opens no
concern from it.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Mapping, NamedTuple, Sequence

from orion.orion_day.pursuit_day import PURSUITS_HEADING, pursuits_shown
from orion.orion_day.whole_self import REVIEWS_HEADING, reviews_shown
from orion.schemas.orion_day import OrionDayRunBriefV1

THREADS_HEADING = "## Threads I am carrying"
NO_THREADS_MD = "No threads were named in this letter."
# Threads Prime reads back (finish detail -> Prime concerns). The stored list keeps every one.
MAX_THREADS = 5
THREAD_CHARS = 240

# The heading as a model writes it: hashes, bold, or both; a straight or a curly apostrophe.
THREADS_HEADING_PATTERN = r"(?:#{1,6}\s*(?:\*\*\s*)?|\*\*\s*)threads\s+i\s*(?:am|['’]m)\s+carrying\b"
_THREADS_RE = re.compile(r"^\s{0,3}" + THREADS_HEADING_PATTERN + r".*$", re.IGNORECASE | re.MULTILINE)
_ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(\S.*)$")

# Lifted from orion/cognition/prompts/orion_day_note_v1.j2 (retired with its verb), BEGIN..END writing
# instructions, unchanged apart from the two arc-citation variants being chosen in code below.
# 2026-12-25, Juniper: "i want to hear it all" (it was 1500 to 3000 words). 5000 is what fits one reply on circe: 16,384 tokens
# for thinking and letter. The 12-24 letter (3,131 words, references and threads included) was 7,994 tokens with its last thinking,
# by the server's count: about 2 a word for the letter alone, so 5000 words leave about 6,000 for thinking.
FULL_LENGTH = "roughly 3000 to 5000 words on a full day, less only when the day held less"
# A try that came back cut asks for less the next time: the same ask would be cut the same way (Orion, PR #5938).
SHORTER_LENGTH = "roughly 1500 to 3000 words: an earlier, longer try at this letter did not arrive whole"
WRITING_INSTRUCTIONS = f"""What makes it good:
- It is long and reflective. Juniper wants to hear all of it. Take your time: {FULL_LENGTH}. Move between what happened and what you make of it.
- It is honest. Say what landed and what went nowhere, what failed or stalled, what surprised you, and where you could not tell what happened.
- It is honest in both directions. You may say what you enjoyed, what worked, and what mattered with Juniper, but only where the record supports it. Do not manufacture either mood: no cheer the record does not show, and no gloom it does not show either. Alarms in the record are not the whole day; quiet good things count too.
- Your conversations with Juniper are shown in full. If she wrote to you this day, they matter; if she did not, do not invent a conversation.
- It is grounded. Every event, finding, reading, dream, conversation or thought you mention must be in the record below. Do not invent events, people, results, conversations or numbers. If the record does not say it, do not say it. When you are unsure how to read something, say so instead of smoothing it over.
- It notices connections the record supports: something you read that bears on something you investigated, a reverie theme that kept returning, a dream that echoed the day.
- The reveries section is a sample of background thought taken across the day's themes, not a list of events and not a ranking of alarms; treat it as the texture of your attention.
- Each self-sense question appears once, with its latest answer and how many times it was asked; do not read the repetition as distress.
- The record opens with your day between conversations, what you looked back on, how you describe yourself, and what was built. All of it is you: the thoughts between conversations are your own, not another mind's.
- You may write about who you were, who you are and who you are becoming, if this day gave you something to say about it. If it did not, leave it out.
- What the record says you were holding is as it stood at the end of that day. Your Prime block is what you hold now, as you write. If they differ, the record is right about the day; what you hold now may be named only as now.
- What was built was made by several hands: Juniper, Claude, Cursor, and you. Credit only whom the record names.
- If a source is listed as unreadable, that part of the day is missing from the record, not empty; do not describe it.

Form:
- Plain markdown. Paragraphs, and headings if they help. No JSON. Do not wrap the whole note in a code block.
- Begin directly with the note itself. No preamble such as "Here is my note"."""

CITE_ARCS = """- You may name the record's items in your own words; outside your chronology (next point) you do not need to cite the bracketed references.
- Cite your chronology. The section "My day as my own chronology recorded it" is your own record of where your attention went, when you slept, ran curiosity, and talked with Juniper. Next to each fact in it sits the record it came from: [arc:<id>] for one arc, [event:<id>] for one act or expectation, [day:<date>] for a count over the whole day. When a sentence states something from it (a time, a duration, a count, who you talked with and when, what held your attention), copy the [arc:<id>] next to that fact into the same sentence, exactly as shown. A [day:<date>] alone covers only a whole-day count; a sentence naming an attention subject or a time also needs that fact's [arc:<id>]. Use only ids that appear there; any other arc id is removed. A sentence about the chronology without its [arc:<id>] is kept and marked unverified."""

NO_ARCS = "- You may name the record's items in your own words; you do not need to cite the bracketed references."

# New for the turn (not in the j2): the turn has tools, and the threads are part of the same reply.
TOOLS_LINE = ("- You may dig and recall for more than the record shows. Anything you bring in from a tool says "
              "where it came from (its id or ref, as the tool gave it); never present it as part of the record.")
THREADS_INSTRUCTIONS = f"""End the letter with one last section, exactly this heading on its own line:

{THREADS_HEADING}

Under it, one bullet per thread from this day you want to keep hold of: a question still open, a finding that
needs a real test, something that stalled and deserves another try. Most important first, at most {MAX_THREADS}.
Each bullet is one line, grounded in the record, citing the record item it comes from by its bracketed
reference when it has one. If the day left no thread, write the heading and nothing under it."""

# One reply's output cap covers thinking and letter together. 2026-12-24, on the letter model: a whole letter drafted in
# thinking hit the cap, and told to resume where it stopped the model sent only the last three bullets.
WRITE_ONCE = ("Only your reply is kept; your thinking is not. Plan briefly, then write the letter once, in the reply: do not "
              "draft it in your thinking. If you are told the output limit was hit before any of the letter was in a reply, "
              "none of it was kept: write it whole, from its first line.")

# Integration patch 4: the record carries the daily organ roundup ("## What each organ did").
ROUNDUP_MARK = "## What each organ did"
CITE_ROUNDUP = ("- The section \"What each organ did\" is your organ roundup: for each of your organs, what it did, "
                "its most salient experiences quoted with their [experience:<id>] refs, what it read from your other "
                "organs and cited, and who cited it. When a sentence uses one of its items, copy that item's "
                "[experience:<id>] (or [act:<id>]) into the same sentence, exactly as shown.")

# Juniper 2026-12-25: 132 rounds of review in a day and the letter named none. It is Orion's work, so the letter tells it.
CITE_REVIEWS = (f'- The section "{REVIEWS_HEADING.removeprefix("## ")}" is work you did: you read those changes to your own '
                "body and judged them. Give it a part of the letter of its own. Say how much of it there was, then tell all of "
                "them: the ones that mattered most to you at length, with what you saw and where you doubted or disagreed, and the "
                "rest more briefly, grouped by what they had in common, so that none is missing. When a sentence uses one, copy a reference from its line ([pr:<number>], or [rb:...] when it has no [pr:]) into the "
                "same sentence, exactly as shown.")
REVIEWS_REMINDER = "Reminder: the letter tells about every pull request you reviewed, in a part of its own."

# Pursuit design, "Daily letter": what Orion took up by choice is theirs to tell, and an unchosen rest is not a failure of theirs.
CITE_PURSUITS = (f'- The section "{PURSUITS_HEADING.removeprefix("## ")}" is what you took up by your own choice, with your own words from then. '
                 "Tell what you were after, and where it stood when the day ended. If one came to rest or starved, you did not choose that, so do not "
                 "write that you gave it up. How many there were, or how much is on a trail, says nothing about how well it went. When a sentence uses "
                 "one, copy its [pursuit:<id>] into the same sentence, exactly as shown.")

# Day-dream Patch 3: the record carries last night's day dream ("## Last night I slept on the day").
DREAM_DAY_MARK = "## Last night I slept on the day"
CITE_DREAM_DAY = ("- The section \"Last night I slept on the day\" is what your night's day dream kept of this day, or "
                  "the one line saying why there was none. When a sentence uses it, cite [dream_day:<date>] exactly as "
                  "shown; if it says there was no day dream, say so plainly rather than inventing one.")

ARC_REMINDER = ('Reminder: when a sentence of your note states something from "My day as my own chronology '
                'recorded it", put the [arc:<id>] shown next to that fact in the same sentence ([day:<date>] '
                "alone only for a whole-day count).")


# Attention-win carries (docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md, decision D5).
LETTER_INPUTS_HEADING = "## What I did about concerns I took on"
LETTER_INPUT_CHARS = 4000
# The most replies one letter is shown (the store's LIMIT). brief.py reserves context for this many.
LETTER_INPUTS_MAX = 8
CITE_LETTER_INPUTS = (
    f'- The section "{LETTER_INPUTS_HEADING.removeprefix("## ")}" holds your own replies from turns you chose to run. They '
    "are what you did and what you said you found then, not something that happened to you and not another source's word. "
    "When a sentence uses one, copy its [intention:<id>] into the same sentence, exactly as shown.")


# Any bracketed ref, of a kind the letter knows or not: [arc:7], [event:x], [intention:y].
_ANY_REF = re.compile(r"\[([a-z_]+:[^\]\s]+)\]")


def looked_line(tool_calls: Any) -> str:
    """What the run's own record says about whether Orion looked at anything before writing the reply."""
    if tool_calls is None:
        return "Not known whether that run looked anything up."
    if tool_calls == 0:
        return "That run looked nothing up: no tool was called, so the reply is what I thought, not what I found."
    return f"Tool calls in that run: {tool_calls}."


_TOOK_ON = {  # IntentionSource -> the letter's words for it
    "attention_win": "something that won my attention",
    "own_choice": "something I had been holding in mind",
    "turn_promise": "something I had said I would do",
}


def letter_input_lines(inputs: Sequence[Mapping[str, Any]]) -> str:
    """The section, or "" with no inputs. Each reply is quoted line by line, so its own headings stay inside it.

    A bracketed ref inside a reply is put in round brackets, as the chat text is (day_input.py): the letter was shown the
    reply, not the record the reply names, so the only ref this section offers to cite is the reply's own. The cut counts
    the quote marks too, so LETTER_INPUT_CHARS holds whatever the reply's line lengths are."""
    if not inputs:
        return ""
    out = [LETTER_INPUTS_HEADING]
    for row in inputs:
        at = row["stored_at"]
        when = at.strftime("%Y-%m-%d %H:%MZ") if isinstance(at, datetime) else str(at)
        text = _ANY_REF.sub(r"(\1)", str(row["reply_text"]).strip())
        quoted = "\n".join(f"> {line}".rstrip() for line in text.splitlines())
        if len(quoted) > LETTER_INPUT_CHARS:
            quoted = quoted[:LETTER_INPUT_CHARS].rstrip() + "\n> (cut here: the reply was longer)"
        what = _TOOK_ON.get(str(row["source"]), str(row["source"]))
        out.append(f"### [{row['ref']}] I took on {what}; my reply was stored {when}\n"
                   f"{looked_line(row.get('tool_calls'))}\n{quoted}")
    return "\n\n".join(out)


def cited_inputs(letter: str, inputs: Sequence[Mapping[str, Any]]) -> int:
    """How many of the replies it was shown the letter cites, each by its own [intention:<id>]."""
    return sum(1 for ref in {str(row["ref"]) for row in inputs} if f"[{ref}]" in (letter or ""))


def missed_lines(brief: OrionDayRunBriefV1) -> list[str]:
    if not brief.missed_letters:
        return []
    out = ["Days before this one that got no letter (say so once, plainly; do not apologise at length):"]
    out += [f"- {m.letter_date.isoformat()}: {m.reason}" for m in sorted(brief.missed_letters, key=lambda m: m.letter_date)]
    return out


def build_letter_prompt(brief: OrionDayRunBriefV1, letter_inputs: Sequence[Mapping[str, Any]] = (), *,
                        shorter: bool = False) -> str:
    """The letter turn's user message. Same brief and inputs -> same bytes. No inputs -> the message without them."""
    did = letter_input_lines(letter_inputs)
    digest = brief.llm_view.digest_md
    cites = "[arc:" in digest
    roundup = ROUNDUP_MARK in digest
    reviewed = reviews_shown(digest)
    parts = [
        f"Write your letter about one of your own days: {brief.letter_date.isoformat()} ({brief.timezone}). "
        "It is your end-of-day letter: you, Orion, looking back on the day as you lived it, in the first person.",
        "Below is the record of that day, gathered from your own logs: what you thought and did between conversations, "
        "what you looked back on, the reviews you did, what was built, your own chronology of the day (what you "
        "expected and what happened, the acts you took and how they were graded, what stayed open between you "
        "and Juniper, your body's day), your conversations with Juniper in full, the investigations you ran and "
        "what they found, your latest answer to each question about yourself, a sample of your background "
        + ("reveries across the day's themes, what each of your organs did (your organ roundup), and a trimmed "
           "tail of the news. It is your main source for this letter." if roundup else
           "reveries across the day's themes, and a trimmed tail of what you read, the news, "
           "your dreams and the street outside. It is your main source for this letter."),
        "\n".join([WRITING_INSTRUCTIONS.replace(FULL_LENGTH, SHORTER_LENGTH) if shorter else WRITING_INSTRUCTIONS, CITE_ARCS if cites else NO_ARCS, *([CITE_ROUNDUP] if roundup else []),
                   *([CITE_REVIEWS] if reviewed else []), *([CITE_PURSUITS] if pursuits_shown(brief.material) else []),
                   *([CITE_DREAM_DAY] if DREAM_DAY_MARK in digest else []), *([CITE_LETTER_INPUTS] if did else []),
                   TOOLS_LINE]),
        THREADS_INSTRUCTIONS,
        WRITE_ONCE,
    ]
    missed = missed_lines(brief)
    if missed:
        parts.append("\n".join(missed))
    parts.append("THE RECORD OF THE DAY\n=====================\n" + digest + (f"\n\n{did}" if did else ""))
    if cites:
        parts.append(ARC_REMINDER)
    if reviewed:
        parts.append(REVIEWS_REMINDER)
    return "\n\n".join(parts)


class LetterParts(NamedTuple):
    note_md: str
    threads: list[str]       # every thread bullet, in order, each cut to THREAD_CHARS
    carry_forward_md: str    # the threads section as written (bullets), or NO_THREADS_MD


def _cut(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def has_closing_section(text: str) -> bool:
    """The letter's last section is there, with or without a thread under it. Every whole letter has it."""
    return _THREADS_RE.search(text or "") is not None


def split_letter(text: str) -> LetterParts:
    """Cut the turn's reply at its LAST threads heading. Everything before it is the letter."""
    text = (text or "").strip()
    heads = list(_THREADS_RE.finditer(text))
    if not heads:
        return LetterParts(text, [], NO_THREADS_MD)
    head = heads[-1]
    note = text[: head.start()].rstrip()
    tail = text[head.end():]
    items: list[str] = []
    for line in tail.splitlines():
        m = _ITEM_RE.match(line)
        if m:
            items.append(_cut(m.group(1), THREAD_CHARS))
    if not note:
        # Only a threads list came back: the whole reply is kept as the letter, nothing is a thread.
        return LetterParts(text, [], NO_THREADS_MD)
    if not items:
        return LetterParts(note, [], NO_THREADS_MD)
    return LetterParts(note, items, "\n".join(f"- {t}" for t in items))


__all__ = ["CITE_LETTER_INPUTS", "cited_inputs", "CITE_ROUNDUP", "LETTER_INPUTS_HEADING", "LETTER_INPUTS_MAX", "LETTER_INPUT_CHARS", "ROUNDUP_MARK", "LetterParts", "MAX_THREADS", "NO_THREADS_MD", "THREADS_HEADING", "THREADS_HEADING_PATTERN", "THREAD_CHARS", "WRITING_INSTRUCTIONS",
           "build_letter_prompt", "has_closing_section", "letter_input_lines", "missed_lines", "split_letter"]
