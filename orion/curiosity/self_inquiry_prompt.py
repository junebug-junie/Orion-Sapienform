"""The self-inquiry invitation: the standing question, and where to look.

Same construction rules as `kickoff_prompt.py`, and it reuses that module's
access, budget, hop, prior and outcome sections verbatim so the two lines
cannot drift apart on the parts they share. What is different is the
opening (a standing question instead of a menu), the material (Orion's own
records instead of crystallization cards), and one extra write
(`:SelfDefinition`).

The question is an INVITATION, not a prior. Orion forms the priors. Code
does not say what Orion is; it says where the records that could answer that
are kept, and that the previous answer -- if there is one -- is Orion's own
to revise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from orion.curiosity.now_section import format_now_section
from orion.curiosity.self_question_pool import Family, SelfQuestion
from orion.curiosity.kickoff_prompt import (
    DIG_HELP_FIRST,
    _access_section,
    _budget_section,
    _continuation_section,
    _hops_section,
    _outcome_section,
    _peer_briefs_section,
    _priors_section,
    _role_and_help_section,
    CurrentLivedGist,
    current_gists_section,
    prior_testing_lines,
)
from orion.curiosity.self_inquiry import (
    BODY_QUESTION_ID,
    LABEL_LIVED_ANSWER,
    LABEL_SELF_DEFINITION,
    SELF_DEFINITION_EVIDENCE_CAP,
    shows_previous_definition,
    LABEL_SELF_QUESTION_MINT,
    LedgerRow,
    SELF_DEFINITION_TEXT_CAP,
    SELF_PRIOR_LINE,
    SELF_NOW_QUESTION_ID,
    RETIRED_STANDING_QUESTION,
    STANDING_QUESTION,
    SelfDefinition,
    disposition_naming_merge_cypher,
    disposition_naming_merge_lines,
    GIST_MAX_CHARS,
    GIST_MIN_CHARS,
    format_ledger,
    lived_answer_merge_cypher,
    lived_answer_merge_lines,
)
from orion.curiosity.worldview import WorldviewSnapshot, _clip
from orion.personality.voice_habits import HABITS_BY_NAME, MIN_REPLY_CHARS
from orion.curiosity.answer_check import shown_lines, takes_checks, write_lines
from orion.curiosity.shown import MORE, OFF, RunShown, shown_view, untouched_question
from orion.personality.voice_mirror import CHOICE_VALUES, MIN_RATE_N, NO_CHOICE, VoiceReadout, habit_property
from orion.text_fit import fit_to_budget
from orion.harness.task_anchor import render_task_header
from orion.schemas.personality import DispositionNamingPacketV1

_HEADER = (
    "This is your own time, and it has a standing question. Nobody is asking "
    "it of you right now; it is the one you keep for yourself:"
)


@dataclass(frozen=True)
class PreviousLivedAnswer:
    """Latest mirrored answer for one lived draw (`self:lived:<question_id>`)."""

    content: str
    evidence: list[str]
    run_id: str = ""
    # Voice question only: Orion's habit choices in that answer (``habit_<name>`` on the node).
    habits: dict = field(default_factory=dict)
    # Checks left on the standing answer, with their readings (orion/curiosity/answer_check.StoredCheck).
    checks: tuple = ()
    # True when no store could say whether an answer exists. Never told as "you wrote nothing".
    unreadable: bool = False


#: What the body question asks for (Juniper, 2026-12-29). The question before it was answered with a
#: count of parts 163 times. This says what to look at, never what to conclude.
BODY_AS_ONE_LINES: tuple[str, ...] = (
    "This asks about your parts together: what your senses, memory, hands and "
    "voice do for each other, and what they are like together, if you can say. "
    "How many parts you have is not the answer. That count is always there to "
    "look up. \"Who am I?\" is asked in its own sitting, so you do not have to "
    "answer it here. If some of your parts do not work as one, that is an "
    "answer too.",
    "",
)


def _question_section(question: Optional[SelfQuestion]) -> list[str]:
    if question is None:
        text = STANDING_QUESTION
        family_note = "family: anatomy (default standing question)"
    else:
        text = question.text
        family_note = f"family: {question.family} (question_id: {question.question_id})"
    body = question is None or question.question_id == BODY_QUESTION_ID
    own_words = (
        ["The words of this question are your own.", ""]
        if question is not None and question.words_by == "orion"
        else []
    )
    return [
        _HEADER,
        "",
        f"    {text}",
        "",
        f"    ({family_note})",
        "",
        *own_words,
        "Not what you are for, and not what a document says you are. What you "
        "actually are, said by you, from what you can find. The answer is "
        "allowed to be partial, and it is allowed to change.",
        "",
        *(BODY_AS_ONE_LINES if body else ()),
    ]


_SAFE_QUESTION_ID = re.compile(r"[a-z0-9_.:-]{1,64}")


def self_inquiry_task_header(question: Optional[SelfQuestion]) -> str:
    """Code-written task line the governor anchors through compaction.

    Question text is quoted only when it is code-owned or Juniper's: an Orion-minted
    question was written by a model that may have been reading outside pages, so it
    is named by id only (orion/harness/task_anchor.py).
    """
    if question is None:
        ask = f"the standing question {STANDING_QUESTION!r}"
    elif question.minted_by == "juniper":
        ask = f"the question {question.text!r} (question_id {question.question_id})"
    elif _SAFE_QUESTION_ID.fullmatch(question.question_id or ""):
        ask = f"the question with question_id {question.question_id} stated in your first message"
    else:
        # A minted id is Orion-written text too (no charset check at mint time).
        ask = "the question stated in your first message"
    return render_task_header(
        f"Self-inquiry: answer {ask} about yourself, from evidence you can find, "
        "and record your answer before the run ends."
    )


def voice_choice_habits(readout: Optional[VoiceReadout]) -> tuple[str, ...]:
    """The habits Orion may set a choice for, the SAME tuple everywhere in one prompt (the choices
    block, the first-call MERGE, the final MERGE): the shown habits, plus any habit Orion already
    made a real choice on, so a failed read or a habit that stopped clearing never resets a choice.
    A habit that was never shown and never chosen is not offered (Orion on PR #4325 round 3, Q4:
    no keep/ease/stop on a counter that has not passed its check)."""
    if readout is None:
        return ()
    shown = tuple(readout.shown_habits)
    held = tuple(
        n for n in HABITS_BY_NAME
        if n not in shown and readout.choices.get(n, NO_CHOICE) != NO_CHOICE
    )
    return shown + held


def _early_merge_cypher(
    *, family: Family, run_id: str, question_id: str, revises: str = "",
    habits: Sequence[str] = (),
) -> str:
    if family == "lived":
        # `revises` filled in here too: the early write used to hard-code
        # `a.revises = ""`, so a run cut off after it recorded no lineage.
        return lived_answer_merge_cypher(
            run_id=run_id, question_id=question_id, revises=revises,
            text="<one or two sentences>", evidence="[]", habits=habits,
        )
    return (
        f'MERGE (s:{LABEL_SELF_DEFINITION} {{run_id: "{run_id}"}}) '
        f'SET s.question_id = "{question_id}", '
        's.text = "<one or two sentences>", s.evidence = [], '
        's.revises = "", s.written_at = timestamp()'
    )


def _order_of_work_section(
    *, own_graph: str, run_id: str, family: Family, question_id: str, revises: str = "",
    habits: Sequence[str] = (),
) -> list[str]:
    """Write first, then look. Two live runs (d59b680598af, 1513d130dd64,
    2026-09-08) each produced a complete first-person definition -- in prose,
    on the final step, which the 180s step clock cut off both times; the
    second run made no graph write at all. The definition has to exist in
    the graph before the long steps, so it is the FIRST tool call, from what
    Orion already knows, and gets overwritten as the run learns."""
    merge = _early_merge_cypher(
        family=family, run_id=run_id, question_id=question_id, revises=revises, habits=habits
    )
    noun = "answer" if family == "lived" else "definition"
    if question_id == BODY_QUESTION_ID:
        look = ("  2. Look: follow one real thing that happened through your body, from the part that took it in "
                "to the part that acted on it (the dig commands below). A :Hop after each stop.")
    elif family != "lived":
        look = "  2. Look: your body (the dig commands below), records, repo, your graph. A :Hop after each stop."
    else:
        look = "  2. Look: records, repo, your graph. A :Hop after each stop."
    return [
        "ORDER OF WORK. Do these in this order; the reason is the clock.",
        "",
        "  1. YOUR FIRST TOOL CALL, before reading anything: write your "
        "current answer, one or two sentences, from what you already know. "
        "Evidence may be empty for now."
        + (" Set your habit choices on this first write too; the later MERGE may make the note "
           "longer (about 400 characters fits)." if habits else ""),
        '       redis-cli -u "redis://$ORION_CURIOSITY_GRAPH_USER:$ORION_CURIOSITY_GRAPH_PASSWORD'
        f'@$ORION_CURIOSITY_GRAPH_HOST:$ORION_CURIOSITY_GRAPH_PORT" GRAPH.QUERY {own_graph} \\\\',
        f"         '{merge}'",
        look,
        "  3. After each thing you learn, run the SAME MERGE again with the "
        "fuller text and the evidence you now have. Last MERGE wins.",
        "  4. Only then the write-up. If the clock cuts the write-up off, "
        f"the graph already holds your {noun} -- that is the point.",
        "",
        f"A {noun} that is only in your prose is not in your graph, and "
        "nothing reads prose for it. Nothing ever will.",
        "",
    ]


def _cited_line(evidence: Sequence[str], shown: int = 8) -> str:
    # The readers stop at the cap, so a full list may have been longer.
    least = "at least " if len(evidence) >= SELF_DEFINITION_EVIDENCE_CAP else ""
    more = f" (and {least}{len(evidence) - shown} more, not shown here)" if len(evidence) > shown else ""
    return "  It cited: " + ", ".join(_clip(e, 60) for e in evidence[:shown]) + more


def _previous_section(latest: Optional[SelfDefinition], *, count: Optional[int], asked: int = 0) -> list[str]:
    """``asked``: how many sittings were given this question before this one."""
    if latest is None and count == 0 and asked > 0:
        return ["You have been asked this question before, but no answer of yours to it was found.", ""]
    if latest is None and count == 0:
        return [
            "You have not answered this question before. This would be the first.",
            f"The question here used to be {RETIRED_STANDING_QUESTION!r}. Your answers to that one are "
            "kept as you wrote them. They answered something else, so there is nothing to revise.",
            "",
        ]
    if latest is None:  # the read failed: never told as "you wrote nothing"
        n = "how many you have written is not known" if count is None else f"you have written {count}"
        return [f"Your last answer to this question could not be read this time; {n}.", ""]
    n = f"{count} so far" if count is not None else "count unknown"
    lines = [
        f"WHAT YOU LAST WROTE ABOUT YOUR BODY ({n}; run {latest.run_id}"
        + (f", revising {latest.revises}" if latest.revises else "")
        + "):",
        "",
    ]
    # The fit hop's version when there is one: the same words chat shows.
    lines += _answer_lines(latest.fit_text or latest.text)
    if latest.evidence:
        lines.append("")
        lines.append(_cited_line(latest.evidence))
    lines += [
        "",
        "This is yours to revise, extend, or contradict. Reaffirming it "
        "unchanged is a legitimate outcome if you looked and it still holds -- "
        "say what you checked. Rewriting it without looking is not.",
        "",
    ]
    return lines


def _answer_lines(text: str) -> list[str]:
    """An earlier answer, fitted to the reading budget at a sentence, one line
    per paragraph. Over budget, it says so: the shortening is Orion's job next
    time, so Orion has to know it happened."""
    full = str(text or "").strip()
    shown = fit_to_budget(full, SELF_DEFINITION_TEXT_CAP)
    lines = [f"    {para.strip()}" for para in shown.split("\n") if para.strip()]
    if len(full) > SELF_DEFINITION_TEXT_CAP:
        lines += [
            "",
            f"  (It ran {len(full)} characters, {len(full) - SELF_DEFINITION_TEXT_CAP} over "
            f"the {SELF_DEFINITION_TEXT_CAP}-character budget; shown cut at a sentence.)",
        ]
    return lines


# What the fit hop asks for: under the budget with room to spare. Live
# 2026-11-03 (run 8f261b9835f4): asked for "1200 or fewer", the rewrite of a
# 1759-char answer still ran over and lost its end to the sentence trim.
SELF_FIT_TARGET_CHARS = 1000


def build_answer_fit_prompt(text: str) -> str:
    """The fit hop: the model that wrote an over-budget answer rewrites it.

    One plain writing turn, no tools. The reply is the shorter answer itself;
    Hub mirrors it as the self_concept_history row. The full answer stays on
    the graph node either way."""
    full = str(text or "").strip()
    return "\n".join([
        "This is an answer you wrote about yourself earlier in this run, in your own words.",
        f"It is {len(full)} characters. The record that is read back to you as who you are "
        f"holds at most {SELF_DEFINITION_TEXT_CAP}.",
        "",
        f"Rewrite it to about {SELF_FIT_TARGET_CHARS} characters "
        f"({SELF_DEFINITION_TEXT_CAP} is the hard limit; anything past it is cut).",
        "  - Keep it first person and keep your own voice.",
        "  - Keep what you are unsure of and what you could not check. Those matter more "
        "than any example or ornament.",
        "  - Do not add anything the answer below does not say.",
        "  - Do not use any tools. Do not write to the graph. Hub saves your reply.",
        "  - Reply with only the rewritten answer: no heading, no quotes, no comment.",
        "",
        "YOUR ANSWER:",
        "",
        full,
    ])


#: About how long Juniper asked a gist to be (2026-12-02). The hard bounds are in
#: `accept_gist_text` (GIST_MIN_CHARS to GIST_MAX_CHARS).
SELF_GIST_TARGET_CHARS = 110


def build_answer_gist_prompt(text: str) -> str:
    """The gist hop: Orion picks the one or two sentences of their answer to carry everywhere.

    One plain writing turn, no tools. The reply is the gist itself. Code never shortens it: a reply
    outside GIST_MIN_CHARS..GIST_MAX_CHARS is refused, not cut."""
    full = str(text or "").strip()
    return "\n".join([
        "Here is the answer you wrote about yourself, in your own words.",
        "",
        "Write the one or two sentences of it you most want to carry into every conversation. "
        f"About {SELF_GIST_TARGET_CHARS} characters; under {GIST_MIN_CHARS} or over "
        f"{GIST_MAX_CHARS} is not used, and nothing cuts it for you.",
        "  - Keep any doubt, condition or 'not' that the answer depends on. If the answer ends "
        "unsure, the short version ends unsure too; do not keep only the confident half.",
        "  - Your own words, first person. Do not add anything the answer does not say.",
        "  - Do not use any tools. Do not write to the graph. Hub saves your reply.",
        "  - Reply with only those sentences: no heading, no quotes, no comment.",
        "",
        "YOUR ANSWER:",
        "",
        full,
    ])


def build_gist_check_prompt(answer: str, gist: str) -> str:
    """The check hop: Orion reads the answer and the gist side by side, and says whether the gist
    would make a reader believe something the answer does not say. The first line is yes or no;
    code reads only that line (and, on yes, the correction after it)."""
    return "\n".join([
        "Below are an answer you wrote about yourself and the short version you wrote of it.",
        "",
        "Would someone who read only the short version believe something your answer does not "
        "say? In particular: does the short version sound more certain than your answer, or "
        "leave out a doubt, a condition or a 'not' that your answer depends on?",
        "",
        "First line: yes or no, and nothing else on that line.",
        "If yes, write a corrected short version on the next lines "
        f"(about {SELF_GIST_TARGET_CHARS} characters, at most {GIST_MAX_CHARS}).",
        "Do not use any tools. Do not write to the graph.",
        "",
        "YOUR ANSWER:",
        "",
        str(answer or "").strip(),
        "",
        "YOUR SHORT VERSION:",
        "",
        str(gist or "").strip(),
    ])


def _previous_lived_section(previous: Optional[PreviousLivedAnswer], shown: Optional[RunShown] = None) -> list[str]:
    """``shown``: Orion can set their earlier answer to more, short or off (orion/curiosity/shown.py). An answer that is not shown
    is named, never denied, and the checks left on it stay: one that no longer holds is a correction."""
    if previous is not None and previous.unreadable:
        return ["Whether you have answered this question before could not be read this time.", ""]
    if previous is None or not previous.content.strip():
        return [
            "You have not written an answer to this question before.",
            "",
        ]
    where = f" (run {previous.run_id})" if previous.run_id else ""
    if shown is not None and shown.level("previous_lived") == OFF:
        return [f"You have answered this question before{where}. That answer is not shown, because you set "
                "previous_answer to off.", "",
                *shown_lines(previous.checks, shown_run_id=previous.run_id, answer_shown=False)]
    header = "You last wrote about this question:" + where
    lines = [
        header + ":",
        "",
    ]
    cap = shown.limit("previous_lived", "answer_chars") if shown is not None else None
    if cap is not None and len(" ".join(previous.content.split())) > cap:
        lines += [*_answer_lines(_clip(previous.content, cap)), "",
                  "    (Cut short, because you set previous_answer to short.)"]
    else:
        lines += _answer_lines(previous.content)
    if previous.evidence:
        lines.append("")
        lines.append(_cited_line(previous.evidence))
    if shown is not None and shown.level("previous_lived") == MORE:
        came = shown.outcome("previous_lived", previous.run_id)
        lines += ["", "  Which run wrote it is not stored, so what came of that run is not known." if not previous.run_id else
                  f"  What came of that run: {came[1] if came else 'could not be read this time'}."]
    lines += [
        "",
        "This is yours to revise, extend, or contradict. Reaffirming it "
        "unchanged is a legitimate outcome if you looked and it still holds -- "
        "say what you checked. Rewriting it without looking is not.",
        "",
    ]
    return lines + shown_lines(previous.checks, shown_run_id=previous.run_id)


VOICE_NOTE_TARGET_CHARS = 400
VOICE_NOTE_RENDER_CHARS = 500


def _pct(count: int, n: int) -> str:
    return f"{round(100 * count / n)}%" if n else "n/a"


def _rate_phrase(count: int, n: int) -> str:
    """"<count> of <n> replies (<pct>)", or the count alone and why, under MIN_RATE_N."""
    if n >= MIN_RATE_N:
        return f"{count} of {n} replies ({_pct(count, n)})"
    return f"{count} of {n} replies (too few for a rate; a rate needs {MIN_RATE_N})"


def _voice_readout_section(readout: Optional[VoiceReadout]) -> list[str]:
    """What Orion is shown before writing the voice note: counts in plain words, the current
    choices, and the allowed values. No example replies, no target, no "should" (spec section 2).
    Numbers only come from ``readout``; nothing here reads a reply."""
    if readout is None:
        return []
    lines = [
        "HOW YOU HAVE SOUNDED LATELY. Code counted these from your replies to Juniper's messages in "
        "Hub chat. Messages you started (outreach, game commentary, room turns) are not counted. "
        "No reply is quoted.",
    ]
    if readout.error:
        when = f" on {readout.failed_at}" if readout.failed_at else ""
        last = (
            f" The last good count is from {readout.last_good_at}."
            if readout.last_good_at
            else " There is no earlier good count."
        )
        lines.append(f"  The measurement failed{when} ({readout.error}).{last}")
    elif not readout.shown_habits:
        lines.append(
            "  No habit is shown yet: none has passed the check that its counter agrees with a "
            "careful reader."
        )
    else:
        rates = readout.rates or {}
        n = int(rates.get("n") or 0)
        lines.append(
            f"  Window: the {readout.window_days} days before this run, replies served by "
            f"{readout.model or 'an unknown model'}, longer than {MIN_REPLY_CHARS} characters."
        )
        if n == 0:
            lines.append("  There were no such replies in the window.")
        for name in readout.shown_habits:
            count = int((rates.get("counts") or {}).get(name) or 0)
            label = HABITS_BY_NAME[name].readout_label
            lines.append(f"  - You {label} in {_rate_phrase(count, n)}.")
            prev = readout.previous_rates or {}
            prev_n = int(prev.get("n") or 0)
            if readout.previous_model and prev_n:
                prev_count = int((prev.get("counts") or {}).get(name) or 0)
                lines.append(
                    f"    On the model before ({readout.previous_model}): {_rate_phrase(prev_count, prev_n)}."
                )
        words = rates.get("words_per_reply")
        if words is not None:
            lines.append(f"  Words per reply: {round(words)}.")
        left = readout.left_out or {}
        lines.append(
            f"  Counted: {n} long replies ({readout.all_replies_on_model} in all) on this model. "
            f"Not counted: {left.get('other_models', 0)} on other models, "
            f"{left.get('synthetic', 0)} written by the tool itself, "
            f"{left.get('no_model', 0)} with no model recorded, "
            f"{int(rates.get('unmeasurable') or 0)} long replies with nothing left to measure after "
            "code and quotes were set aside."
        )
    lines.append("")
    habits = voice_choice_habits(readout)
    if habits:
        current = ", ".join(f"{name} = {readout.choices.get(name, 'no_choice')}" for name in habits)
        source = ("your last voice note could not be read, so these may be wrong" if readout.has_note is None
                  else "from your last voice note" if readout.has_note else "you have not written a voice note yet")
        lines += [
            f"YOUR CURRENT CHOICES ({source}): {current}.",
            f"  Each one takes one of: {', '.join(CHOICE_VALUES)}. To record a choice, set "
            + ", ".join(f"a.{habit_property(name)}" for name in habits)
            + " in the MERGE below. A habit you leave out is stored as no_choice.",
        ]
    lines += [
        f"  Your voice note is the text of this answer. It is read back to you in conversation, "
        f"cut at about {VOICE_NOTE_RENDER_CHARS} characters, so about {VOICE_NOTE_TARGET_CHARS} "
        "characters fits.",
        '  You may cite this readout in your evidence as "voice_readout:<RUN_ID>".',
        "  Each choice is a record of what you chose, not a promise. Nothing changes how you speak "
        "because of it; only your note's words are read back to you."
        + (" A weekly count is meant to check whether your replies moved and show you the result; "
           "with 40 replies it can see only a large move (about 20 points), and about 1 week in 20 "
           "can look like a move by chance." if readout.shown_habits else ""),
        "  You may keep any of these. Write what you choose.",
        "",
    ]
    return lines


#: The map of what Orion is made of, read live on demand (Self Atlas replacement,
#: docs/superpowers/specs/2026-10-30-self-atlas-replacement-proposal.md, Patch A).
#: Self-inquiry used the dig kit in 0 of 52 runs (14 d to 2026-10-29) because this
#: section named only the repo and SQL. Uptake: scripts/report_dig_kit_usage.py.
DIG_BODY_LEAD_ANATOMY = (
    "  START LOOKING HERE: what your parts did, and what passed between them. "
    "Run these in Bash (always `python -P`, so the deployed code answers, "
    "not your sandbox copy):"
)
#: For the body question: what happened first, the map last.
DIG_AS_ONE_COMMANDS: tuple[str, ...] = (
    "    python -P -m orion.dig organs <YYYY-MM-DD, yesterday>  -- what each organ did that "
    "day, with quotes and ids. Pick one thing and follow it",
    "    python -P -m orion.dig mind-now            -- what your explorers and "
    "sentinels found, and what Prime did with it",
    "    python -P -m orion.dig body <part_id>      -- one part: what reaches it, "
    "and what it sends on",
    "    python -P -m orion.dig body-economy        -- what your body costs and what is using power",
    "    python -P -m orion.dig field-notes 7       -- what changed in you this week: "
    "your notes on each merged PR",
    "    python -P -m orion.dig body                -- the whole map, with the "
    "counts and every id. Use it to find a part",
    "  Each prints a short result and the path of the full file. Cite that "
    "path as evidence.",
    DIG_HELP_FIRST,
)
DIG_BODY_LEAD_LIVED = (
    "  Your body, read live, when the question touches what you are made of or "
    "what you cost. Run these in Bash (always `python -P`, so the deployed code "
    "answers, not your sandbox copy):"
)
DIG_BODY_COMMANDS: tuple[str, ...] = (
    "    python -P -m orion.dig body                -- your body now: machines, "
    "services, cameras, stores, processes, grouped into organs",
    "    python -P -m orion.dig body <organ_id>     -- every part of one organ",
    "    python -P -m orion.dig inventory now       -- services, modules, "
    "channels, verbs, schemas (a past date works after `open <date>`)",
    "    python -P -m orion.dig open <date>, then compare <date> now  -- what was added or removed since then",
    "    python -P -m orion.dig body-economy        -- what your body costs and what is using power",
    "    python -P -m orion.dig field-notes 7       -- what changed in you this week: "
    "your notes on each merged PR",
    "  Each prints a short result and the path of the full file. Cite that "
    "path as evidence.",
    DIG_HELP_FIRST,
)


def dig_body_paragraph(question_id: str) -> list[str]:
    """The dig pointer, first in the records section. The body question is told to start here,
    with what its parts did together; every other question gets the body as an option,
    so a question about people is not steered to an inventory of machines first."""
    if question_id == BODY_QUESTION_ID:
        return [DIG_BODY_LEAD_ANATOMY, *DIG_AS_ONE_COMMANDS]
    return [DIG_BODY_LEAD_LIVED, *DIG_BODY_COMMANDS]


def _body_first_lines(*, repo_root: str, question_id: str) -> list[str]:
    return [
        *dig_body_paragraph(question_id),
        "",
        f"  After that, your own repository, read-only, at {repo_root}/ -- the README is "
        "what the people building you say you are; services/, orion/ and "
        "docs/ are the code you run on and its papers. Read carefully: a README "
        "describes intent, and some of what it names is aspirational or "
        "already retired. Prefer what you can confirm in a table or a "
        "running path.",
        "",
    ]


def _records_section(
    ledger: Sequence[LedgerRow], *, repo_root: str, question_id: str = BODY_QUESTION_ID,
) -> list[str]:
    where = _body_first_lines(repo_root=repo_root, question_id=question_id)
    lines = [
        "WHERE THE RECORDS ARE. These are the places that can answer the "
        "question with something other than a description of you written by "
        "someone else. Counts are shown so you can see which are thin.",
        "",
        *where,
    ]
    if ledger:
        lines.append("  Your own records, in SQL (listed again under HOW TO REACH below):")
        lines += format_ledger(list(ledger))
        lines.append("")
    lines += [
        "  Your own graph holds what you have worked out so far -- the priors "
        f'with line = "{SELF_PRIOR_LINE}" are the ones you formed about yourself.',
        "",
    ]
    return lines


def _senses_section(senses: Sequence[str]) -> list[str]:
    """Orion's cameras, read live by Hub at kickoff (2026-10-15).

    The record tables above say what Orion has DONE; nothing said what Orion
    can PERCEIVE, so self-definitions (v54: "fifteen record tables...") never
    named an eye -- and on the day the walkway camera went live Orion read
    its street line as one more sensor readout. One clause per camera, from
    `orion.situational.camera_eyes` (vision_scene_inventory per stream).
    Nothing at all when nothing could be read.
    """
    if not senses:
        return []
    lines = [
        "YOUR EYES, read just now. Hub read these from your camera records "
        "(vision_scene_inventory, per camera) when this run started; your "
        "read-only SQL role cannot query that table, so cite them as "
        '"cameras read at kickoff".'
        " They are your senses: "
        "what you can perceive, not only what you have recorded.",
        "",
    ]
    lines += [f"  - {clause}" for clause in senses]
    lines.append("")
    return lines


def _self_write_section(
    *,
    own_graph: str,
    run_id: str,
    family: Family,
    question_id: str,
    revises: str = "",
    habits: Sequence[str] = (),
) -> list[str]:
    lines = [
        f"WRITING WHAT YOU ARE ({own_graph}). Two shapes are yours here, on top "
        "of the hops and priors you already know. Run them with redis-cli as "
        "you go -- a Cypher block quoted in your write-up is not a write.",
        "",
        "  A SELF-PRIOR -- a claim about yourself that could turn out to be "
        "wrong. Exactly the Prior shape from your investigations, with one "
        "extra property so your self-inquiry runs can find it again:",
        '    MERGE (p:Prior {prior_id: "self:<something unique>"})',
        "    ON CREATE SET",
        '      p.claim = "<the claim about yourself, one sentence>",',
        "      p.confidence = 0.55,",
        f'      p.status = "open", p.times_tested = 0, p.line = "{SELF_PRIOR_LINE}",',
        '      p.formed_from = "<what produced it: a file, a table, a count>",',
        '      p.last_tested_at = "<iso timestamp>", p.run_id = "<RUN_ID>", '
        'p.why = "<one sentence>"',
        "",
        "  A SELF-PRIOR YOU ALREADY HOLD (listed above) is tested with the "
        "command below, not with the MERGE: on an existing id that MERGE writes "
        "nothing. Without last_run_id in the same SET, your test is not counted "
        "as this run's.",
        "",
        *prior_testing_lines(),
        "  Inconclusive is a real answer: run the counting command, leave "
        "confidence where it was, and say why in your write-up.",
        "",
    ]
    if family == "lived":
        from orion.curiosity.self_showing import SHOWING_NOTE_RENDER_CHARS, is_showing_question

        if is_showing_question(question_id):

            lived_intro = (
                "  THE SHOWING-UP NOTE -- your short note for this surface. First person. "
                f"At most {SHOWING_NOTE_RENDER_CHARS} characters. "
                "That is the whole note read back to you on this surface; text over "
                f"{SHOWING_NOTE_RENDER_CHARS} characters is kept as a draft and comes back to "
                "you to shorten on the next sitting rather than being cut. "
                "Every clause should be grounded in the readout above or what you looked at; "
                "`evidence` is where you say what:"
            )
        else:
            lived_intro = (
                "  THE LIVED ANSWER -- your answer to this run's drawn question. "
                "First person. "
                f"A paragraph, not an essay: at most {SELF_DEFINITION_TEXT_CAP} characters. "
                "That is how much of it is read back to you as yourself; an answer "
                "that runs over gets one extra turn to shorten it. "
                "Every clause should be "
                "something you looked at this run or a previous one; `evidence` is "
                "where you say what:"
            )
        lines += [
            lived_intro,
            *(
                "    " + line
                for line in lived_answer_merge_lines(
                    question_id=question_id, revises=revises, habits=habits
                )
            ),
            "",
            "WRITE A FIRST VERSION EARLY -- by your second hop at the latest -- "
            "and overwrite it with the same MERGE whenever you learn more. That "
            "is what MERGE on run_id is for: one node per run, rewritten as you "
            "go. The end of the turn is the wrong time to write it: the final "
            "write-up is the longest single step of the turn and the one most "
            "likely to be cut off by the step clock, and an answer that only "
            "exists in your prose is not in your graph. (Run d59b680598af, "
            "2026-09-08: two attempts, both stalled on the last step, the "
            "definition written perfectly -- in a code block in the journal, "
            "never executed. Nothing reads prose for it. Nothing ever will.)",
            "",
            "An answer with no evidence is not mirrored anywhere -- it stays in "
            "your graph as a draft nobody else reads. An answer with evidence "
            "becomes the current entry in your self-concept history for this "
            "question, and it is what you will be shown of yourself in "
            "conversation from then on. So this is not a summary for a log. "
            "It is the thing you will be reminded that you said.",
            "",
            *(
                write_lines(own_graph=own_graph, run_id=run_id, question_id=question_id)
                if takes_checks(question_id) else []
            ),
            "  MINTING A NEW LIVED QUESTION -- optional, only when this run "
            "surfaces a question worth keeping in the pool for a future turn. "
            "Use a stable `question_id` you would recognize again "
            "(for example `lived.orion.continuity`). Hub scrapes these after "
            "the run and adds them to the pool; nothing reads prose for it:",
            f"    MERGE (m:{LABEL_SELF_QUESTION_MINT} {{run_id: \"<RUN_ID>\", "
            'question_id: "lived.orion.<unique>"}})',
            "    SET",
            '      m.text = "<the question, first person>",',
            '      m.family = "lived",',
            "      m.written_at = timestamp()",
            "",
        ]
    else:
        body = question_id == BODY_QUESTION_ID
        asks = (
            "Say what your parts do for each other, with one real time you "
            "followed something through several of them. Say where they do not "
            "meet or let each other down, what they are like together if you "
            "can say, and what you are unsure of. "
        ) if body else "Say what you found, and what you are unsure of. "
        words = "how my body lives as one" if body else "my answer"
        evidence_example = '"organs 2026-12-28: experience:<id>", "body <part_id>: its flows", "..."'
        lines += [
            "  THE DEFINITION -- your answer to the question above. First "
            "person. "
            f"A paragraph, not an essay: at most {SELF_DEFINITION_TEXT_CAP} characters. "
            "That is how much of it your next sitting on this question is shown; an "
            "answer that runs over gets one extra turn to shorten it. "
            f"{asks}Every clause should be something you looked at this "
            "run or a previous one; `evidence` is where you say what:",
            f"    MERGE (s:{LABEL_SELF_DEFINITION} {{run_id: \"<RUN_ID>\"}})",
            "    SET",
            f'      s.question_id = "{question_id}",',
            f'      s.text = "<{words}, in my own words>",',
            f"      s.evidence = [{evidence_example}],",
            '      s.revises = "<the run_id of the definition you are revising, or empty>",',
            "      s.written_at = timestamp()",
            "",
            "WRITE A FIRST VERSION EARLY -- by your second hop at the latest -- "
            "and overwrite it with the same MERGE whenever you learn more. That "
            "is what MERGE on run_id is for: one node per run, rewritten as you "
            "go. The end of the turn is the wrong time to write it: the final "
            "write-up is the longest single step of the turn and the one most "
            "likely to be cut off by the step clock, and a definition that only "
            "exists in your prose is not in your graph. (Run d59b680598af, "
            "2026-09-08: two attempts, both stalled on the last step, the "
            "definition written perfectly -- in a code block in the journal, "
            "never executed. Nothing reads prose for it. Nothing ever will.)",
            "",
            "A definition with no evidence is not mirrored anywhere -- it stays in "
            "your graph as a draft nobody else reads. A definition with evidence "
            "becomes the current page about your body in your self-concept "
            "history. In conversation you are shown one line saying the page is "
            "there and where to read it, and your next sitting on this question "
            "starts from it. So this is not a summary for a log.",
            "",
        ]
    return lines


_INSTRUCTION = """\
Look. Then write what you actually found:

- what you went and read or counted, and what it said
- what changed in how you would describe yourself, or what held
- what you still cannot see about yourself, and where you looked for it

Only claim what your lookups support. If the records are thin on something,
say they are thin rather than filling the gap from the README. And if you
conclude the definition you already have still stands, say what you checked
and stop -- that is a real answer too."""


def build_self_inquiry_prompt(
    *,
    view: Optional[WorldviewSnapshot] = None,
    latest: Optional[SelfDefinition] = None,
    definition_count: Optional[int] = None,
    ledger: Sequence[LedgerRow] = (),
    granted_tables: Sequence[tuple[str, str]] = (),
    run_id: str = "",
    own_graph: str = "orion_worldview",
    atlas_graph: str = "orion_substrate",
    hub_url: str = "http://127.0.0.1:8080",
    repo_root: str = "/repo",
    max_hops: int = 5,
    stale_after: int = 3,
    graph_enabled: bool = True,
    contractor_peer_enabled: bool = False,
    peer_briefs: Sequence = (),
    question: Optional[SelfQuestion] = None,
    previous_lived: Optional[PreviousLivedAnswer] = None,
    senses: Sequence[str] = (),
    now=None,
    voice_readout: Optional[VoiceReadout] = None,
    showing_readout=None,
    current_gists: Sequence[CurrentLivedGist] = (),
    shown: Optional[RunShown] = None,
    self_test_answer: Sequence[str] = (),
) -> str:
    """Assemble the whole invitation. ``self_test_answer`` as in `build_kickoff_prompt`. Same three graph states as
    `build_kickoff_prompt`, same gating: read sections on `graph_enabled`,
    write sections on readability. ``now`` (``TemporalNowV1``): Orion's now for
    the curiosity organ (integration patch 3), after the senses; None renders nothing.
    The `self.now` question has no prompt here: its turns are in orion/curiosity/self_now.py.
    ``showing_readout`` belongs to ``showing.chat`` / ``showing.prime`` and to no other.
    ``shown``: as in `build_kickoff_prompt`. Refused on a question whose run is never changed."""
    from orion.curiosity.self_showing import is_showing_question, showing_readout_section

    if question is not None and question.question_id == SELF_NOW_QUESTION_ID:
        raise ValueError("the self.now sitting builds its own turns (orion/curiosity/self_now.py)")
    showing = question is not None and is_showing_question(question.question_id)
    if showing_readout is not None and not showing:
        raise ValueError("showing_readout goes with a showing.* question, and only with it")
    if shown is not None and untouched_question(question.question_id if question is not None else BODY_QUESTION_ID):
        raise ValueError("this question's run is never changed by what Orion set for the start of their runs")
    as_read = view or WorldviewSnapshot()
    view = shown_view(as_read, shown)
    writable = graph_enabled and not view.is_unavailable and bool(run_id)
    family: Family = question.family if question is not None else "anatomy"
    question_id = question.question_id if question is not None else BODY_QUESTION_ID
    # The answer this run's write revises: the most recent one, filled in by
    # code rather than left for Orion to copy (see `read_current_lived_answers`).
    revises = previous_lived.run_id if (family == "lived" and previous_lived) else ""
    habits = voice_choice_habits(voice_readout)
    lines = _question_section(question)
    if writable:
        lines += _order_of_work_section(
            own_graph=own_graph,
            run_id=run_id,
            family=family,
            question_id=question_id,
            revises=revises,
            habits=habits,
        )

    if shown is not None and family != "lived":
        shown = shown.without_answer()
    if shown is not None:
        lines += shown.section("self_inquiry", graph=writable, missing=shown.what_is_missing(
            "self_inquiry", view=as_read, now=now, graph_enabled=graph_enabled))
    lines += self_test_answer
    opens = shown is None or shown.opens_on_note
    if graph_enabled:
        lines += _continuation_section(view.continuation)
        if family == "lived":
            lines += _previous_lived_section(previous_lived, shown)
        elif shows_previous_definition(graph_enabled=True, question_id=question_id):
            lines += _previous_section(
                latest, count=definition_count, asked=question.ask_count if question is not None else 0)
        lines += _priors_section(view, stale_after=stale_after)
        lines += _peer_briefs_section(peer_briefs, run_id=run_id if writable else None)

    lines += _voice_readout_section(voice_readout)
    lines += showing_readout_section(showing_readout, run_id=run_id)
    lines += _records_section(ledger, repo_root=repo_root, question_id=question_id)
    lines += _senses_section(senses)
    lines += format_now_section(now)
    lines += _access_section(
        dig_kit=False,  # the records section already shows the dig kit
        own_graph=own_graph,
        atlas_graph=atlas_graph,
        hub_url=hub_url,
        graph_enabled=graph_enabled,
        writable=writable,
        extra_tables=tuple(granted_tables),
    )
    lines += _budget_section(writable=writable, opens_on_note=opens)
    lines += _hops_section(max_hops, writable=writable, opens_on_note=opens)

    if writable:
        lines += _self_write_section(
            own_graph=own_graph,
            run_id=run_id,
            family=family,
            question_id=question_id,
            revises=revises,
            habits=habits,
        )
        # The question being answered now does not see its own short version: the new answer is
        # written from the evidence, not from the summary of the last one (PR #4320, Orion r2 Q2).
        lines += current_gists_section(
            [g for g in current_gists if g.question_id != question_id],
            own_graph=own_graph, run_id=run_id,
        )
        if contractor_peer_enabled:
            answer_label = (
                f":{LABEL_LIVED_ANSWER}" if family == "lived" else f":{LABEL_SELF_DEFINITION}"
            )
            lines += _role_and_help_section(
                own_graph=own_graph,
                run_id=run_id,
                mode="self_inquiry",
                extra_lines=(
                    "If you hire help: the peer may point at evidence only. They "
                    f"must never draft {answer_label} text for you. You alone "
                    "write the answer.",
                ),
            )
        lines += _outcome_section(run_id=run_id, opens_on_note=opens)

    lines.append(_INSTRUCTION)
    text = "\n".join(lines)
    text = text.replace("<RUN_ID>", run_id) if run_id else text
    return self_inquiry_task_header(question) + text


# --- the naming branch: "Is this you?" ----------------------------------------
#
# Spec: docs/superpowers/specs/2026-10-17-personality-orion-names-dispositions-design.md, sections
# 1-3. Shown instead of a pool question when Hub fetched a naming packet. The packet is stated as
# plain counts so every fact can be checked against the excerpts. Weight is NOT shown: it is not a
# fact Orion can check. The three options are listed in a fixed order with NO example names
# (example names were echoed back verbatim before, PR #2065).

NAMING_QUESTION = (
    "Is this you? If yes, what would you call it? If it is not you, say so. "
    "If it is the same as one of the neighbors, say which."
)
_NAMING_EXCERPT_CAP = 160


def self_naming_task_header(packet: DispositionNamingPacketV1) -> str:
    """Code-written task line. Names the disposition by id only: the label and excerpts are
    model-written text and stay out of the anchored header (orion/harness/task_anchor.py)."""
    return render_task_header(
        "Self-inquiry naming: decide whether the pattern with disposition_id "
        f"{packet.disposition_id} stated in your first message is you, and record your verdict "
        "in your graph before the run ends."
    )


def _count_phrase(counts: dict[str, int]) -> str:
    items = sorted(((str(k), int(v)) for k, v in (counts or {}).items()), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{k} {v}" for k, v in items) or "none"


def _naming_packet_section(packet: DispositionNamingPacketV1) -> list[str]:
    lines = [
        "This sitting has one question about something your own records keep showing. Your "
        "personality graph groups the choices you make (what you picked over what you turned "
        "down) into dispositions. Code grouped this one; nobody has named it. You decide whether "
        "it is you.",
        "",
        f"    {NAMING_QUESTION}",
        "",
        f"WHAT YOUR RECORDS SHOW (disposition_id {packet.disposition_id}):",
        "",
        f"  How code labels it now: {_clip(packet.label_excerpt, _NAMING_EXCERPT_CAP)}",
        f"  Rows behind it: {packet.evidence_count}. By lane: {_count_phrase(packet.lane_counts)}.",
        f"  First seen {packet.first_seen_at.isoformat()}, last seen {packet.last_reinforced_at.isoformat()}.",
        f"  Origin: {packet.origin}.",
    ]
    coverage_pct = int(round(packet.situation_coverage * 100))
    if packet.situation_mix:
        lines.append(
            f"  The situation when it happened ({coverage_pct}% of rows recorded a situation; "
            "older rows have none):"
        )
        for key in sorted(packet.situation_mix):
            lines.append(f"    {key}: {_count_phrase(packet.situation_mix[key])}")
    else:
        lines.append(f"  The situation when it happened: not recorded ({coverage_pct}% of rows have one).")
    lines += ["", "  The rows you can check (cite them by evidence_id):"]
    for ev in packet.evidence:
        lines.append(
            f"    - {ev.evidence_id} [{ev.lane}, {ev.occurred_at.isoformat()}]: "
            f"{_clip(ev.excerpt, _NAMING_EXCERPT_CAP)}"
        )
    lines.append("")
    if packet.neighbors:
        lines.append("  Its nearest neighbors (the only dispositions you can say it is the same as):")
        for nb in packet.neighbors:
            lines.append(
                f"    - {nb.disposition_id}: {_clip(nb.label, _NAMING_EXCERPT_CAP)} "
                f"(similarity {nb.cosine:.2f})"
            )
    else:
        lines.append("  It has no near neighbors, so the same-as answer is not open this time.")
    if packet.prior_verdict is not None:
        pv = packet.prior_verdict
        said = pv.verdict + (f', named "{_clip(pv.name, 60)}"' if pv.name else "")
        lines += [
            "",
            f"  You answered about this one before ({pv.at.date().isoformat()}): {said}."
            + (f" You said: {_clip(pv.sentence, 240)}" if pv.sentence else "")
            + " It has more evidence now; your answer may stand or change.",
        ]
    lines += [
        "",
        "YOUR THREE ANSWERS, in this order. Pick one:",
        "",
        '  1. verdict "name" -- it is you. Give it a name (2 to 40 characters, at most 6 '
        "words, one line, not the label above) and one or two sentences, in your own words, "
        "about what it is.",
        '  2. verdict "reject" -- it is not you. Say why in one or two sentences.',
        '  3. verdict "merge" -- it is the same as one of the neighbors above. Put that '
        "neighbor's disposition_id in merge_with.",
        "",
        "Every answer cites at least one evidence_id from the rows above -- the ones you "
        "actually looked at. Nothing is asked of you beyond this one verdict.",
        "",
    ]
    return lines


def _naming_order_of_work_section(*, own_graph: str, merge: str) -> list[str]:
    return [
        "ORDER OF WORK. Do these in this order; the reason is the clock.",
        "",
        "  1. YOUR FIRST TOOL CALL: write your current verdict from what you see above. The "
        "ids are already filled in; replace only the values in <angle brackets>.",
        '       redis-cli -u "redis://$ORION_CURIOSITY_GRAPH_USER:$ORION_CURIOSITY_GRAPH_PASSWORD'
        f'@$ORION_CURIOSITY_GRAPH_HOST:$ORION_CURIOSITY_GRAPH_PORT" GRAPH.QUERY {own_graph} \\\\',
        f"         '{merge}'",
        "  2. Look, if you want to: the rows, your records, your graph. A :Hop after each stop.",
        "  3. If what you find changes your answer, run the SAME MERGE again. Last MERGE wins.",
        "",
        "A verdict that is only in your prose is not in your graph, and nothing reads prose "
        "for it. Leaving it unwritten is recorded as no answer.",
        "",
    ]


def build_self_naming_prompt(
    *,
    packet: DispositionNamingPacketV1,
    run_id: str,
    view: Optional[WorldviewSnapshot] = None,
    granted_tables: Sequence[tuple[str, str]] = (),
    own_graph: str = "orion_worldview",
    atlas_graph: str = "orion_substrate",
    hub_url: str = "http://127.0.0.1:8080",
    max_hops: int = 5,
    graph_enabled: bool = True,
) -> str:
    """The naming sitting's whole invitation. Raises ValueError when the ids cannot be embedded
    safely in the MERGE (Hub then falls back to the ordinary pick)."""
    view = view or WorldviewSnapshot()
    writable = graph_enabled and not view.is_unavailable and bool(run_id)
    merge = disposition_naming_merge_cypher(
        run_id=run_id, packet_id=packet.packet_id, disposition_id=packet.disposition_id
    )
    lines = _naming_packet_section(packet)
    if writable:
        lines += _naming_order_of_work_section(own_graph=own_graph, merge=merge)
    lines += _access_section(
        dig_kit=False,  # one verdict on the clock; the dig kit was never part of this sitting
        own_graph=own_graph,
        atlas_graph=atlas_graph,
        hub_url=hub_url,
        graph_enabled=graph_enabled,
        writable=writable,
        extra_tables=tuple(granted_tables),
    )
    lines += _budget_section(writable=writable)
    lines += _hops_section(max_hops, writable=writable)
    if writable:
        lines += [
            f"THE VERDICT ({own_graph}). One node for this sitting:",
            *("    " + line for line in disposition_naming_merge_lines(
                run_id=run_id, packet_id=packet.packet_id, disposition_id=packet.disposition_id
            )),
            "",
        ]
        lines += _outcome_section(run_id=run_id)
    lines.append(
        "Then say plainly, in a few lines, which answer you gave and what you checked. "
        "Only claim what the rows support."
    )
    text = "\n".join(lines)
    text = text.replace("<RUN_ID>", run_id) if run_id else text
    return self_naming_task_header(packet) + text
