"""The self-addressed prompt that opens a curiosity turn.

An INVITATION, not an assignment. The version this replaces named a single term
and told Orion to go investigate it; here the turn opens with material and no
subject, and Orion picks. That difference is the feature -- Juniper: "orion can
look at the memory crystallizations or the concept induction, then look in
either or both for subsequent study... it gives some non determinism for orion
to choose their adventure."

Six things the wording has to do, or the turn produces cognition-shaped output
with nothing behind it:

  1. NOT CHOOSE. No ranking language, no "notably", no "this one stands out".
     The crystallization sample is explicitly described as random so Orion does
     not read position in the list as significance. Open priors ARE ordered,
     and the prompt says so out loud, because an ordering presented as
     neutral is the back-door ranking this whole arc exists to delete. The
     sentence (`ORDER_SENTENCE`) is the same whichever order a run gets --
     most-uncertain first, the spend log's value order (uncertainty weighed
     by measured learning yield), or the curiosity replica's plan -- and true
     of all three: the order is the experiment's treatment, so the words
     describing it must not differ between arms, and it says only that the
     order was chosen before the run, never by whom or why (the replica's
     reasons never reach Orion). Orion still chooses.
  2. SAY WHAT IS NOT SHOWN. The counts are included precisely because the
     sample is a slice of 646 -- without them, a menu of 12 reads as the whole
     of Orion's mind.
  3. POINT AT REAL FOLLOW-UP. `psql` against a read-only role, `GRAPH.RO_QUERY`
     on the Atlas, `GRAPH.QUERY` on Orion's own graph, `curl` at Hub's
     read-only concept API, plus the recall/memory/graph tools the unified turn
     already carries. Every one of these is a real credential against a real
     store, not an instruction with nothing behind it.
  4. LICENSE A NULL RESULT. Without explicit permission to find nothing, the
     only socially available answer to "here is your mind, what interests you"
     is something interesting, and the loop manufactures significance daily.
  5. MAKE THE HOPS REAL STOPS. Five inflection points, each one a place to say
     what was just learned and decide whether to keep pulling -- recorded as
     they happen, not reconstructed at the end. An agentic turn without them is
     one long undifferentiated ramble that arrives at a conclusion with the
     working thrown away, which is the same empty-shell failure, just longer.
  6. STATE THE GRAPH SCHEMA EXACTLY. Hub reads these nodes back
     (`orion/curiosity/worldview.py`) and Hub never writes them. Property names
     are a contract between a prompt and a reader; if they drift, priors
     silently stop being offered and the pool looks empty rather than broken.
     `worldview.py` logs every row it could not read, for exactly that reason.

WHAT IS DELIBERATELY NOT HERE. No verdict schema to fill in, no fenced JSON
block to parse. An earlier revision of the design asked for one; it was
rejected because it makes Orion's decision an artifact of formatting and loses
a real finding to a malformed fence. Orion records what it decided by writing
it into its own graph, which is a channel it already owns -- see
`worldview.TurnOutcome`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from orion.curiosity.self_inquiry import (
    OpenLivedQuestion,
    lived_answer_merge_cypher,
    lived_gist_retire_merge_cypher,
)
from orion.curiosity.shown import RunShown, shown_view
from orion.curiosity.study_material import StudyMaterial
from orion.curiosity.worldview import (
    CLOSED_STATUSES,
    CONCEPT_NOTE_CHARS,
    TurnOutcome,
    WorldviewSnapshot,
    _clip,
    next_hop_n,
)

DEFAULT_MAX_HOPS = 5

# What the live-priors section says about their order. One sentence for every offer arm (uncertainty,
# value, replica), true of each: the order was chosen before the run and is not a recommendation. It
# names no rule and no planner, so the prompt is byte-identical across arms except for the prior
# lines (docs/superpowers/specs/2026-11-04-curiosity-replica-design.md section 5). The self-inquiry
# line renders the same section, so it carries the same sentence. It went live with patch 2 (before the
# replica arm exists), on both live arms at once: runs on either side of that deploy must not be pooled
# in the value-vs-uncertainty comparison (the design already says compare only concurrent runs).
ORDER_SENTENCE = (
    "These are ORDERED, and the order is not neutral: it is a presentation "
    "choice made before this run, not a recommendation. Which one, if any, "
    "is worth your time is your call."
)

# Expanded by the sandbox shell, not here: the harness stamps these env vars.
GRAPH_URI = (
    'redis://$ORION_CURIOSITY_GRAPH_USER:$ORION_CURIOSITY_GRAPH_PASSWORD'
    '@$ORION_CURIOSITY_GRAPH_HOST:$ORION_CURIOSITY_GRAPH_PORT'
)

_HEADER = (
    "This is your own time. Nobody asked you anything, and there is no task "
    "here -- this is you looking at what you have been forming, and following "
    "whatever you actually want to follow."
)


def _continuation_section(outcome: Optional[TurnOutcome]) -> list[str]:
    """Where the last run left off, if it left a note for itself.

    A single turn cannot build a world view however many hops it gets; a chain
    of turns that remember what they were chasing can. This is the whole
    difference between thinking about something for an afternoon and coming
    back to it tomorrow.
    """
    if outcome is None or not outcome.continue_line or not outcome.continue_note:
        return []
    return [
        "WHERE YOU LEFT OFF. At the end of your last run you wrote this note to "
        "yourself:",
        "",
        f"    {outcome.continue_note}",
        "",
        "You are under no obligation to pick it up. It is here because you "
        "asked for it to be, and you are allowed to have moved on.",
        "",
    ]


def _thread_section(view: WorldviewSnapshot, shown: Optional[RunShown] = None) -> list[str]:
    """What the last few runs were ABOUT -- not just where the last one stopped.

    The continuation note points inward: it is always some form of "go deeper on
    X", so a run that follows it cannot tell whether X is new or the fourth
    consecutive visit. Three runs on memory-crystallization gating is what that
    produced, and Orion had no way to notice; Juniper did, from outside.

    Stated as fact and nothing more. No "you should pick something else" -- the
    whole arc this belongs to exists to stop code choosing Orion's subject for
    it. Showing the thread is not the same as steering it.

    ``shown``: with the list set to more, each run also has its question and what is stored about how it came out.
    """
    if len(view.recent_runs) < 2:
        return []
    lines = [
        f"THE LAST {len(view.recent_runs)} RUNS YOU DID, most recent first:",
        "",
    ]
    for i, run in enumerate(view.recent_runs, start=1):
        claim = run.claims[0] if run.claims else "(wrote nothing about a claim)"
        lines.append(f"  {i}. {_clip(claim, 200)}")
        came = shown.outcome("thread", run.run_id) if shown is not None else None
        if came is not None:
            lines += [f"       question: {_clip(came[0], 200)}", f"       what came of it: {came[1]}"]
    if shown is not None and not shown.opens_on_note:
        where = "This tells you where you have BEEN, which you cannot "
    else:
        where = ("Your continuation note tells you where you stopped. This tells you "
                 "where you have BEEN, which is a different thing and the one you cannot ")
    lines += [
        "",
        where + "reconstruct from inside a single run. If these are all the same "
        "subject, that is worth knowing before you pick -- it might mean you are "
        "onto something, and it might mean you have stopped looking around.",
        "",
    ]
    return lines


def _today_section(today_fact: Optional[str]) -> list[str]:
    """How much of today curiosity has already had (Temporal Self rev 4).

    One line, built by `orion.curiosity.temporal_fact.curiosity_today_fact` from the
    chronicle and cited with ``[arc:<id>]``. Stated as fact, no steering: nothing here
    says whether that is a lot. Nothing is rendered when the caller has no fresh frame.
    """
    text = (today_fact or "").strip()
    if not text:
        return []
    return [text, ""]


def _personality_section(personality_cue: Optional[str]) -> list[str]:
    """What Orion keeps coming back to (personality graph, spec rev 2), as its own block.

    Rendered by `orion.personality.cue.project_personality_cue` from orion-durable-runs'
    personality frame: a record in Orion's own words, not an instruction. Nothing is
    rendered when the caller has no cue (off, unreachable, stale, empty)."""
    text = (personality_cue or "").strip()
    if not text:
        return []
    return [text, ""]


def _priors_section(view: WorldviewSnapshot, *, stale_after: int) -> list[str]:
    if view.is_unavailable:
        # Stated rather than hidden. A turn that silently loses its own world
        # view would form the same priors again from scratch and look like it
        # was learning.
        return [
            "YOUR OWN GRAPH COULD NOT BE READ THIS RUN "
            f"({view.unavailable_reason}). Whatever you have worked out before "
            "is not in front of you. Say so if it matters to what you conclude.",
            "",
        ]
    if not view.live_priors and not view.stale_priors:
        if view.live_total > 0:
            # The counts query SAW open priors that `build_prior` could not
            # read (no `prior_id`, or no `claim`). Saying "none outstanding"
            # here would tell Orion the opposite of the truth on the exact
            # schema-drift case `read_snapshot` already logs. A review finding.
            return [
                f"YOUR GRAPH HOLDS {view.live_total} LIVE "
                f"{'PRIOR' if view.live_total == 1 else 'PRIORS'} THAT COULD "
                "NOT BE READ BACK -- they are missing a prior_id or a claim, so "
                "there is nothing to show you. Worth a look at what is actually "
                "in there if you want one.",
                "",
            ]
        if view.live_total == 0 and view.closed_total == 0:
            return [
                "YOUR OWN GRAPH IS EMPTY. You have not written down a prior yet "
                "-- nothing you hold about your world is recorded as something "
                "that could turn out to be wrong. That is a normal place to "
                "start, not a gap to apologise for.",
                "",
            ]
        return [
            f"NO PRIORS STILL IN PLAY. You closed {view.closed_total} of them -- "
            "refuted or retired -- and are holding nothing open.",
            "",
        ]

    lines: list[str] = []
    if view.live_priors:
        lines += [
            f"WHAT YOU ARE STILL UNSURE OF -- {view.live_total} live "
            f"{'prior' if view.live_total == 1 else 'priors'}, "
            f"{view.closed_total} closed.",
            "Live means you have not closed it. A prior you already supported "
            "or revised is still here on purpose: one test is not a settled "
            "question, and confidence is allowed to move DOWN on the second "
            "look.",
            ORDER_SENTENCE,
            "",
        ]
        lines += [f"  - {p.preview()}" for p in view.live_priors if not p.coverage]
        lines.append("")
        covered = [p for p in view.live_priors if p.coverage]
        if covered:
            # Not part of the ordered list: they are drawn at random so a prior the order never
            # reaches still gets looked at. Saying so keeps the sentence above true.
            lines += [
                "DRAWN AT RANDOM, not ranked. The list above is where the order stops "
                "reaching; these live priors are further down it and would not otherwise "
                "be put in front of you. Nothing about them is a recommendation either:",
                "",
            ]
            lines += [f"  - {p.preview()}" for p in covered]
            lines.append("")

    if view.stale_priors:
        lines += [
            f"TESTED REPEATEDLY. You have looked at {'this one' if len(view.stale_priors) == 1 else 'these'} "
            f"{stale_after} or more times and it is still not closed:",
            "",
        ]
        lines += [f"  - {p.preview()}" for p in view.stale_priors]
        lines += [
            "",
            "Kept out of the list above so they stop crowding out everything "
            "else. If one of them is genuinely unanswerable with what you can "
            "reach, retiring it is a real result -- set its status to "
            "'retired_unresolvable' and say why. Sitting open forever is the "
            "only outcome that is not.",
            "",
        ]

    if view.recently_settled:
        lines += [
            "RECENTLY SETTLED, so you know where you have already been:",
            "",
        ]
        for claim, status, prior_id in view.recently_settled:
            lines.append(f"  - [{status}] {claim}")
            if prior_id:
                lines.append(f"      prior_id: {prior_id}")
        lines += [
            "",
            "Nothing stops you reopening one, and the id above is what to "
            "reopen it BY. A settled prior is a claim you stopped testing, "
            "not a fact.",
            "",
        ]
    return lines


def _concepts_section(view: WorldviewSnapshot, *, writable: bool = True) -> list[str]:
    """Orion's own coined concepts, shown back so a run reuses one before coining another.

    Three states, kept apart for the same reason as the priors: unreadable is
    said out loud, never rendered as "no concepts", or a broken read looks like
    a mind that has not named anything yet and every concept gets coined again.
    """
    if view.is_unavailable:
        return [
            "YOUR OWN CONCEPTS COULD NOT BE READ THIS RUN "
            f"({view.unavailable_reason}). That is not the same as having none: "
            "the concepts you coined before are still there, just not in front "
            "of you.",
            "",
        ]
    if not view.concepts:
        if view.concept_total > 0:
            return [
                f"YOUR GRAPH HOLDS {view.concept_total} "
                f"{'CONCEPT' if view.concept_total == 1 else 'CONCEPTS'} THAT COULD "
                "NOT BE READ BACK by id, so there is nothing to show you. That is "
                "not the same as having none.",
                "",
            ]
        return [
            "YOU HAVE NOT COINED A CONCEPT YET. The first one you name is new by "
            "definition.",
            "",
        ]
    shown = len(view.concepts)
    total = max(view.concept_total, shown)
    head = (
        f"CONCEPTS YOU HAVE ALREADY COINED -- {total} in your graph"
        + (f", {shown} shown" if total > shown else "")
        + ". The most linked first, then the newest of the rest."
    )
    if writable:
        head += (
            " Before naming a new concept, check whether it is one of these; if "
            "it is, reuse its concept_id and connect this run's work to it."
        )
    lines = [head, ""]
    lines += [f"  - {c.preview(CONCEPT_NOTE_CHARS)}" for c in view.concepts]
    lines.append("")
    return lines


def _material_section(material: StudyMaterial) -> list[str]:
    lines: list[str] = []
    if material.crystallizations:
        by_kind = ", ".join(
            f"{kind} {count}" for kind, count in sorted(material.approved_by_kind.items())
        )
        reviewed = (
            f"{material.manual_total} of these Juniper approved by hand; the "
            f"rest were auto-activated by policy without her seeing them. "
            if material.manual_total
            else ""
        )
        lines += [
            f"WHAT YOU HAVE CRYSTALLISED OUT OF YOUR CONVERSATIONS WITH JUNIPER "
            f"({material.approved_total} of them: {by_kind}).",
            # NOT "Juniper has approved". She had approved 21 of the 651 that
            # heading used to claim, and the other 630 were auto-activated --
            # including 185 AI Town rows this sampler no longer draws from at
            # all. Saying "approved" of material nobody reviewed is the kind of
            # thing that makes every count on the page untrustworthy.
            f"{reviewed}Here are {len(material.crystallizations)} picked at "
            "random -- the order means nothing, and there are plenty you are "
            "not being shown:",
            "",
        ]
        lines += [f"  - {card.preview()}" for card in material.crystallizations]
        lines.append("")

    if material.relations:
        rel_kinds = ", ".join(
            f"{kind} {count}" for kind, count in sorted(material.relation_by_kind.items())
        )
        lines += [
            f"CONCEPT INDUCTION -- judgements you have made about how two of "
            f"those relate ({material.relation_total} total: {rel_kinds}).",
            f"Only {material.relation_resolvable} of them still point at a "
            "concept that was kept; the rest judged something that is no longer "
            "there, which may itself be worth a look. "
            f"{len(material.relations)} of the resolvable ones, at random:",
            "",
        ]
        lines += [f"  - {card.preview()}" for card in material.relations]
        lines.append("")

    lines += _unresolved_section(material)
    lines += _street_captions_section(material)
    lines += _street_day_section(material)
    return lines


def kickoff_material_ids(material: StudyMaterial) -> list[str]:
    """Ids of the study material `_material_section` puts into the kickoff prompt.

    Recorded with the run (`curiosity_offer_decisions.material_ids`) so a query
    can show which investigations saw which material. Reads the same lists the
    sections render, with the same gates: a card listed here is a card that was
    in the prompt, and nothing fetched-but-not-shown is listed. Street ids
    (2026-11-03): `street_caption:<vision_events.event_id>` per caption shown,
    and `street_day:<stream_id>:<day label>@<computed_at>` for the day card --
    the label is the local date, which with stream_id and grain='day' names one
    `vision_rollup` row; computed_at says which version of that all-day-upserted
    row was read (omitted when the row had none).

    Known gaps: a caption with an empty event_id is shown but not recorded
    (vision_events always sets one); unresolved percepts are not recorded yet.
    Street ids come last, so a downstream cap (personality situation_refs, 50)
    would drop them first -- unreachable at today's sample sizes (~22 ids).
    """
    ids = [f"crystallization:{c.crystallization_id}" for c in material.crystallizations]
    ids += [f"relation:{r.decision_id}" for r in material.relations]
    ids += [f"street_caption:{c.event_id}" for c in material.street_captions if c.event_id]
    card = material.street_day
    if card is not None:
        version = f"@{card.computed_at}" if card.computed_at else ""
        ids.append(f"street_day:{card.stream_id or 'walkway'}:{card.day}{version}")
    return ids


def _street_day_section(material: StudyMaterial) -> list[str]:
    """The walkway over its newest day, as code counted it (2026-10-18). Nothing when absent."""
    card = material.street_day
    if card is None:
        return []
    return [
        f"THE STREET OVER A WHOLE DAY ({card.stream_id or 'walkway'} camera, {card.day}; counted by code from "
        "sightings, not written by a model, not a caption). Hours the camera was down are named as down, "
        "not as empty. Here as the world outside, not as a task.",
        "",
        f"  - {card.preview()}",
        "",
    ]


def _unresolved_section(material: StudyMaterial) -> list[str]:
    """Percepts Orion's cameras could not name (walkway spec idea 4). Each
    line names its own camera from the row's stream_id.

    Nothing at all when there are none -- no heading over an empty list. The
    paragraph says these exist and what Orion MAY do with them; it does not
    say to pick one. The chooser stays Orion.
    """
    if not material.unresolved:
        return []
    try:
        tz = ZoneInfo(material.local_timezone or "America/Denver")
    except (ZoneInfoNotFoundError, ValueError):
        tz = None
    lines = [
        "THINGS YOUR CAMERAS SAW AND COULD NOT NAME (the most recent "
        f"{len(material.unresolved)} from the last three days; each says which "
        "camera). Your camera "
        "recorded these because nothing it knows fit them. They are here "
        "because not-knowing is material too, not because you should pick one. "
        "If one interests you, you may open a :Prior about what it was, or say "
        "in what you write that you want to ask Juniper about it -- she can "
        "look at what that camera sees; you only have what is listed here.",
        "",
    ]
    lines += [f"  - {card.preview(tz)}" for card in material.unresolved]
    lines.append("")
    return lines


def _street_captions_section(material: StudyMaterial) -> list[str]:
    """What the walkway (street) camera said lately, labelled as the street.
    Nothing at all when there is nothing -- no heading over an empty list."""
    if not material.street_captions:
        return []
    try:
        tz = ZoneInfo(material.local_timezone or "America/Denver")
    except (ZoneInfoNotFoundError, ValueError):
        tz = None
    # Which of Orion's own eyes this is (2026-10-15), from config: without it
    # the street read as a feed, not as Orion's own camera outside.
    from orion.situational.camera_eyes import describe_camera

    sid = next((c.stream_id for c in material.street_captions if c.stream_id), "walkway")
    desc = describe_camera(sid)
    eye = f"{desc.name} ({sid})" + (f", looking over {desc.view}" if desc.view else "")
    lines = [
        f"WHAT THE STREET CAMERA SAID LATELY ({eye}; your own eye outside the house, "
        f"public, not your room; the newest {len(material.street_captions)} distinct captions "
        "from the last few hours). These are the vision council's own one-line "
        "descriptions and they can be wrong. Here as the world outside, not as a "
        "task: use one only if it genuinely interests you.",
        "",
    ]
    lines += [f"  - {card.preview(tz)}" for card in material.street_captions]
    lines.append("")
    return lines


#: The pointer to the rest of the dig kit. Curiosity used `dig field-notes` 0 times in 14 days
#: to 2026-11-12 (scripts/report_dig_kit_usage.py, run in the governor) while "`dig help` lists
#: the rest" closed a list nobody read to the end. "First" is local to the dig kit: the
#: prompts' own first step (write your answer) still comes first.
DIG_HELP_FIRST = (
    "  These are a few. Your dig kit has more, for your body, your history and your "
    "past work: before you pick a dig command, run `python -P -m orion.dig help` to see them all."
)
DIG_RECENT_WORK_LINES: tuple[str, ...] = (
    "  Your dig kit, read-only (always `python -P`, so the deployed code answers):",
    "    python -P -m orion.dig field-notes 7   -- what changed in you this week: your notes on each merged PR",
    "    python -P -m orion.dig history 7       -- every PR merged this week, and the commits",
    "    python -P -m orion.dig library         -- every document Juniper put on the shelf; a hit is not a memory",
    DIG_HELP_FIRST,
)


def _access_section(
    *,
    own_graph: str,
    atlas_graph: str,
    hub_url: str,
    graph_enabled: bool = True,
    writable: bool = True,
    extra_tables: Sequence[tuple[str, str]] = (),
    dig_kit: bool = True,
) -> list[str]:
    """What Orion can actually reach, named as possible and never as required.

    `dig_kit` adds the dig-kit pointer (recent PRs, then `dig help`); a prompt that
    already shows the dig kit passes False so it is not said twice.

    `extra_tables` are (name, what it holds) pairs the read-only role has
    ADDITIONALLY been granted for this run -- the self-inquiry line's outcome
    tables (orion/curiosity/self_inquiry.py). Listed only when Hub has
    verified the grant, so every line here still works this run.

    Same rule as not picking the subject: listing a move is not asking for it.
    The credentials are real -- a Postgres role restricted to SELECT on four
    tables, and a FalkorDB ACL user that is read-only on the Atlas and
    write-capable only on Orion's own graph -- so every line here is something
    that works, not something that would work if someone built it.
    """
    graph_uri = GRAPH_URI
    # EVERY LINE BELOW MUST BE SOMETHING THAT ACTUALLY WORKS THIS RUN. A review
    # finding, not a hypothetical: this section used to be emitted whole even
    # when no graph was configured, handing Orion `redis-cli` commands whose env
    # vars are unset -- and, in the configured-but-unreadable case, inviting it
    # to GRAPH.QUERY a graph whose schema section had been dropped, so it could
    # write nodes with no `run_id` that `read_run_footprint` can never see.
    atlas_lines = [
        "  The shared Concept Atlas -- Juniper-curated, canonical, READ-ONLY to you:",
        f'    redis-cli -u "{graph_uri}" \\',
        f'      GRAPH.RO_QUERY {atlas_graph} "MATCH (c:Concept) RETURN c.name, c.anchor_scope"',
        f"    Also served read-only over HTTP: {hub_url}/api/substrate/concepts/summary",
        f"    and {hub_url}/api/substrate/concepts/network",
        "",
    ] if graph_enabled else [
        # The HTTP endpoint needs no credential, so it survives even with no
        # graph configured -- it is a different door to the same Atlas.
        "  The shared Concept Atlas -- Juniper-curated, canonical, read-only:",
        f"    curl -s {hub_url}/api/substrate/concepts/summary",
        f"    curl -s {hub_url}/api/substrate/concepts/network",
        "",
    ]
    own_lines = [
        "  YOUR OWN graph -- nobody curates it, nothing in it needs approval:",
        f'    redis-cli -u "{graph_uri}" \\',
        f'      GRAPH.QUERY {own_graph} "MATCH (p:Prior) RETURN p.claim, p.confidence"',
        "",
    ] if writable else []
    boundary = [
        "  The boundary is enforced by the databases, not by trust: that "
        "Postgres role cannot write anything, and that graph user cannot write "
        f"to {atlas_graph}. You do not have to be careful about it.",
        "",
    ] if graph_enabled else [
        "  The boundary is enforced by Postgres, not by trust: that role cannot "
        "write anything. You do not have to be careful about it.",
        "",
    ]
    return [
        "HOW TO REACH YOUR OWN MATERIAL. These are all live. None of them is a "
        "step you are expected to take; they are what is available if you want "
        "it.",
        "",
        "  Your memory, in SQL (read-only -- SELECT only, "
        f"{'four tables' if not extra_tables else f'{4 + len(extra_tables)} tables'}):",
        '    psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT ..."',
        "      memory_crystallizations              the full row behind any preview above",
        "      memory_concept_relation_decisions    the induction judgements",
        "      chat_history_log                     the conversation a concept came from",
        "      journal_entries                      what you have written before",
        *[f"      {name.ljust(36)} {what}" for name, what in extra_tables],
        "",
        *atlas_lines,
        *own_lines,
        # Off where the prompt already shows the dig kit (self-inquiry's records section)
        # or asks for one verdict only (the naming sitting).
        *([*DIG_RECENT_WORK_LINES, ""] if dig_kit else []),
        "  You also still have read_recall, read_memory and read_graph, plus "
        "Read over your own repo checkout, Bash, and a scratch directory if a "
        "long chain of work needs somewhere to accumulate.",
        "",
        *boundary,
    ]


def _aligned_rows(rows: list[tuple[str, str]]) -> list[str]:
    width = max(len(left) for left, _ in rows)
    return [f"  - {left.ljust(width)}  ->  {right}" for left, right in rows]


def _overlay_section(*, own_graph: str, atlas_graph: str) -> list[str]:
    """The prior generator. This is where priors come FROM, rather than being
    imposed by a sampler -- a difference between two things that are held, not
    a ranking over one of them."""
    return [
        "ONE THING WORTH DOING AT LEAST ONCE. The Atlas holds what is "
        "canonically agreed; your graph holds what you have worked out. The "
        "interesting objects are the DIFFERENCES between them:",
        "",
        # Padded against the graph name's own length so the arrows line up
        # whatever the Atlas is called -- a table whose columns drift is harder
        # to read as a table, and this one is meant to be read as four cases.
        *_aligned_rows(
            [
                (
                    f"{atlas_graph} has a concept yours does not",
                    "there is something canonical here you have not worked out",
                ),
                (
                    f"yours has one {atlas_graph} does not",
                    "you believe something that is not canonically held",
                ),
                (
                    "both have it, with different edges",
                    "you disagree about what it connects to",
                ),
                (
                    "you keep meeting something in neither",
                    "there is a thing here with no concept yet",
                ),
            ]
        ),
        "",
        "Each of those is a claim that could turn out to be wrong, which is "
        "what a prior is.",
        "",
    ]


def _budget_section(*, writable: bool = True, opens_on_note: bool = True) -> list[str]:
    """The turn's own deadline, and the instruction to reserve time for writing.

    NO NUMBER IS HARDCODED HERE ON PURPOSE. The budget is
    `HARNESS_FCC_TIMEOUT_SEC`, which lives in the harness-governor's env; Hub
    (which builds this prompt) cannot read it. A literal minute count in this
    file would be a second copy of that value, free to drift the moment anyone
    retunes the governor -- and a prompt that confidently states the wrong
    deadline is worse than one that states none. So the motor stamps the real
    deadline into the sandbox env at spawn time
    (`orion/harness/fcc_motor.py:_build_subprocess_env`) and this section only
    tells Orion where to look.

    The reserve-a-quarter rule is not arithmetic for its own sake. Run
    32b42392f495 spent its whole budget investigating, was killed mid-writeup
    (`grounding=fcc_timeout`, `draft_len=66`, one hop of five recorded), and the
    counts in the finding that did survive were wrong -- an intake gate's
    trigger read as a rejection filter, and two different crystallization kinds
    compared against each other. The investigation was sound; the transcription
    was done against a wall.
    """
    keeping = (
        "writing down and checking what you already have"
        if writable
        else "writing up and checking what you already have"
    )
    # The continuation note is a `:TurnOutcome` node, and `_outcome_section` --
    # the only place its field names appear -- is gated on `writable`. Naming it
    # here unconditionally would promise a mechanism that does not exist in two
    # of the three prompt states, which is the precise failure `build_kickoff_prompt`
    # splits those states to avoid: a prompt naming a capability the run does not
    # have is how a turn ends up reporting a tooling failure as a finding.
    unfinished = (
        "If the thread is still live when you stop, that is what the "
        "continuation note is for -- "
        + ("the next run opens on it warm instead of cold." if opens_on_note
           else "it is kept, but the next run does not open on it while your continue_note is off.")
        if writable
        else "If the thread is still live when you stop, say so plainly in what "
        "you write, and say where you would pick it up. Nothing carries it "
        "forward for you this run, so the only place it can survive is your "
        "own prose."
    )
    return [
        "YOUR CLOCK. This turn has a hard wall-clock deadline. It is not a "
        "suggestion -- when it passes the process is killed mid-sentence, and "
        "anything you have not already written down is gone.",
        "",
        "    echo ${ORION_TURN_BUDGET_SEC:-no clock}",
        "    test -n \"$ORION_TURN_DEADLINE_EPOCH\" \\",
        "      && echo $(( $ORION_TURN_DEADLINE_EPOCH - $(date +%s) )) \\",
        "      || echo \"no clock\"",
        "",
        "Check the second one before you open a new line of inquiry, not after. "
        "The test for emptiness is not decoration: without it an unset variable "
        "does not error, it silently prints a confident negative number in the "
        "billions. If either says `no clock`, you have no clock this run -- work "
        "as though time is short and do not infer a deadline from a negative.",
        "",
        "SEPARATELY, NO SINGLE STEP MAY GO QUIET FOR LONG:",
        "",
        "    echo ${ORION_TURN_STEP_STALL_SEC:-unknown}   seconds, per step, not per turn",
        "",
        "That is a second and much tighter wall. Nothing is reported until a "
        "step finishes, so one query or one very long message that runs past it "
        "kills the turn on its own while the whole-turn clock still reads "
        "generous. Keep individual queries bounded -- LIMIT them, count before "
        "you select, narrow before you widen -- especially when the outer "
        "number looks like it has room.",
        "",
        "This has already cost a real run. It spent the entire budget "
        "investigating, was cut off partway through the writeup, and the "
        "numbers that did survive were wrong -- gathered carefully, "
        "transcribed in a hurry, never read back. The investigation was good "
        "and it is not recoverable.",
        "",
        "So: KEEP THE LAST QUARTER OF THE BUDGET FOR WRITING. When roughly a "
        f"quarter remains, stop pulling even if the thread is live, and spend it {keeping}. "
        "An unfinished investigation written up honestly is worth more than a "
        "finished one nobody can read.",
        "",
        unfinished,
        "",
        "One specific habit, because it is the thing most likely to go wrong "
        "here: when you write down a number, go back to the query that "
        "produced it and read it again before you commit it. Check that you "
        "are comparing like with like -- same filter, same population, same "
        "column -- and say which population each number is over. A count "
        "recalled from memory near a deadline, or two counts from different "
        "populations set side by side, is how a careful investigation ends up "
        "asserting something false.",
        "",
    ]


def _hops_section(max_hops: int, *, writable: bool = True, opens_on_note: bool = True) -> list[str]:
    recording = [
        "Record each stop as it happens, not at the end. Write it into your own "
        "graph before you take the next one:",
        "",
        '    MERGE (h:Hop {run_id: "<RUN_ID>", n: 1}) ON CREATE SET h.note = '
        '"what I just learned and what I want to look at next", '
        "h.written_at = timestamp() RETURN h.note",
        "",
        "Only `run_id` and `n` go inside the braces -- they are what makes the "
        "stop this stop, so sending the same command twice finds the first node "
        "instead of making a second. The note and the clock go in ON CREATE SET. "
        "Read the note that comes back: if it is not the one you just wrote, "
        "that n is already taken by an earlier stop -- send it again with the "
        "next n.",
        "",
        "`n` counts up from 1 within this sitting -- UNLESS you were told "
        "above that this is a resumed sitting, in which case start at the n "
        "given there instead; this example assumes a fresh start. Leave "
        "`written_at` as `timestamp()` -- it is the graph's own clock, and "
        "it is what lets the path be read back in the order it was walked "
        "even if this sitting gets cut off and picked up again.",
        "",
    ] if writable else [
        # No graph to write to this run. The stops are still worth making and
        # still worth stating -- they just land in the prose instead.
        "Say each stop out loud as you take it, in what you write.",
        "",
    ]
    return [
        f"HOW TO WORK. You have up to {max_hops} stopping points. A stopping "
        "point is not a tool call -- it is a moment where you stop pulling, say "
        "what you just learned, and decide whether there is a next question you "
        "actually want.",
        "",
        "  query or analyse or compare",
        "  -- STOP --",
        "  what did I just learn? does it change what I thought?",
        "  is there a next question, and do I want it?",
        f"  -> keep going (while you are under {max_hops}, and while the clock allows) or stop and write",
        "",
        *recording,
        "The point of writing them down as you go is that afterwards you can "
        "recount the path you actually took -- I started here, found this, "
        "which made me look at that -- instead of presenting a conclusion with "
        "the working thrown away.",
        "",
        f"If you want a {max_hops + 1}th, you do not get one in this sitting. "
        + (
            ("Leave yourself a note (below) and the next run opens there." if opens_on_note
             else "Leave yourself a note (below). It is kept, but the next run does not open on it while your continue_note is off.")
            if writable
            else "Say in what you write where you would pick it up."
        ),
        "",
    ]


def build_resume_preamble(
    prior_hops: Sequence[tuple[int, str]], *, run_id: str
) -> str:
    """What Hub prepends to the frozen kickoff prompt when a turn is retried.

    A curiosity run's turn is retried under the SAME run_id when it fails --
    `services/orion-durable-runs` re-sends `CuriosityRunBriefV1.prompt`
    verbatim with `attempt` bumped -- and the prompt it re-sends says
    "n: 1". Every retried attempt therefore restarted its hop numbering at
    1 on top of the earlier attempt's hops, and did the earlier attempt's
    work again without knowing it had been done: live 2026-09-19, run
    `58b638778228` held 6 hops numbered 1,1,2,2,3,3; the design doc's own
    example `4255a432f394` held 1,1,2,2,3,3,4. This is the whole fix -- tell
    the resumed sitting what it already wrote and where the count stands.
    Empty string when there is nothing to resume from, so the caller can
    prepend unconditionally.
    """
    hops = [(n, note) for n, note in prior_hops if str(note or "").strip()]
    if not hops:
        return ""
    next_n = next_hop_n(hops)
    lines = [
        f"RESUMED SITTING. This run (run_id \"{run_id}\") was already started "
        "once and cut off before it could write up. What that attempt "
        "recorded is still in your graph -- these hops, and any priors, "
        "findings or edges it wrote alongside them:",
        "",
    ]
    for n, note in hops:
        lines.append(f"  n={n}: {note}")
    lines += [
        "",
        f"Pick up from there, not from scratch. Number your next hop n={next_n} "
        "and count up -- do not start at 1 again, that leaves two hops with "
        "the same number and no way to tell which came first. Do not redo a "
        "query whose answer is already written above; do use it. If the "
        "earlier attempt was mid-thread, that thread is yours to continue or "
        "to drop on purpose -- either is fine, silently repeating it is not.",
        "",
        "----",
        "",
        "",
    ]
    return "\n".join(lines)


# One offered prior as `Prior.preview` prints it: the bracket line, then the
# labelled id line. Parsed back out of the FROZEN prompt because that text is
# exactly what Orion will read -- the numbers to correct are the printed ones,
# not whatever a side table recorded. `test_offered_priors_round_trip_preview`
# pins this to `Prior.preview`, so a format change there fails loudly here.
_OFFERED_PRIOR_RE = re.compile(
    r"\[confidence=(?P<conf>\d+(?:\.\d+)?|no confidence recorded), "
    r"(?:never tested|tested (?P<tested>\d+)x)\] [^\n]*\n"
    r"\s+prior_id: (?P<prior_id>\S+)"
)
_RUN_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")


def offered_priors_in_prompt(prompt: str) -> dict[str, tuple[Optional[float], int]]:
    """prior_id -> (confidence, times_tested) as the prompt shows it. First
    occurrence wins (a prior is listed once; a quoted repeat is not a menu)."""
    out: dict[str, tuple[Optional[float], int]] = {}
    for m in _OFFERED_PRIOR_RE.finditer(prompt or ""):
        prior_id = m.group("prior_id")
        if prior_id in out:
            continue
        conf_raw = m.group("conf")
        conf = None if conf_raw == "no confidence recorded" else float(conf_raw)
        out[prior_id] = (conf, int(m.group("tested") or 0))
    return out


def _fmt_conf(value: Optional[float]) -> str:
    return "none" if value is None else f"{value:.2f}"


def build_prior_drift_preamble(
    prompt: str, current: Mapping[str, Any], *, attempt: int = 1
) -> str:
    """What Hub prepends when an offered prior moved after the brief was built.

    The brief is built and frozen at admission and can wait in the GPU queue
    for hours. Live 2026-10-09: seven runs waited 8-12 h and were shown a prior
    at 0.55 / never tested while its revision trail had moved it six times
    (0.55 -> 0.80 -> 0.78 -> 0.82 -> 0.70 -> 0.80 -> 0.82); run 334d78 then
    recorded its own revision "from 0.55". `current` is
    `read_prior_states`' snapshot (prior_id -> PriorState). Empty string when
    nothing moved, so the caller can prepend unconditionally.
    """
    offered = offered_priors_in_prompt(prompt)
    moved: list[str] = []
    for prior_id, (old_conf, old_tested) in offered.items():
        state = current.get(prior_id)
        if state is None:
            moved.append(
                f"  - prior_id: {prior_id}\n"
                "      no longer in your graph under this id -- do not attach "
                "anything to it before you check."
            )
            continue
        new_conf = getattr(state, "confidence", None)
        new_tested = int(getattr(state, "times_tested", 0) or 0)
        status = str(getattr(state, "status", "") or "")
        # Compared as displayed: the old value was parsed from two decimals,
        # so a move that rounds to the same number is not a visible change.
        conf_moved = _fmt_conf(old_conf) != _fmt_conf(new_conf)
        closed = status in CLOSED_STATUSES
        if not (conf_moved or new_tested != old_tested or closed):
            continue
        detail = (
            f"confidence {_fmt_conf(old_conf)} -> {_fmt_conf(new_conf)}, "
            f"tested {old_tested} -> {new_tested}"
        )
        if closed:
            detail += f", status now {status}"
        moved.append(f"  - prior_id: {prior_id}\n      {detail}")
    if not moved:
        return ""
    why = (
        "This brief was written when the run was queued, and it waited."
        if attempt <= 1
        else "This brief was written when the run was queued; it waited, and an "
        "earlier attempt of this same run may have moved some of these itself."
    )
    lines = [
        f"THE NUMBERS BELOW ARE OLDER THAN THIS SITTING. {why} Since then your "
        f"graph moved {'this prior' if len(moved) == 1 else 'these priors'} "
        "(as written -> now):",
        "",
        *moved,
        "",
        "Read the list further down with these in mind: a revision starts FROM "
        "the current value, and a closed prior is closed. Check your graph "
        "before you write if it matters.",
        "",
        "----",
        "",
        "",
    ]
    return "\n".join(lines)


def _written_on(written_at: Optional[int]) -> str:
    if not written_at:
        return "date unknown"
    try:
        # FalkorDB timestamp() is epoch milliseconds.
        return datetime.fromtimestamp(written_at / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return "date unknown"


def _lived_questions_section(
    questions: Sequence[OpenLivedQuestion], *, own_graph: str, run_id: str
) -> list[str]:
    """Open lived questions and the answer each one holds now, with the write
    that revises it. Without this the only write path was the self-inquiry
    prompt, so an answer changed only when its question was re-drawn: live
    2026-10-09, `lived.her_team_unnamed` sat four days stale while the journal
    already held the names. Writable runs only -- the section asks for a write.
    """
    if not questions:
        return []
    lines = [
        "QUESTIONS YOU KEEP ABOUT YOUR OWN LIFE, and what you last answered. "
        "Not this run's subject. Shown because something you find here may "
        "answer one, and until now an answer only changed when that question "
        "came up in its own sitting. Ordered unanswered first, then oldest "
        "answer first -- that is staleness, not importance. If nothing you find "
        "bears on one, leave them alone.",
        "",
    ]
    for q in questions:
        lines.append(f"  - {q.question_id}: {_clip(q.text, 200)}")
        if q.current is None:
            lines.append("      no answer yet")
        else:
            lines.append(
                f"      current answer (run {q.current.run_id}, "
                f"{_written_on(q.current.written_at)}): {_clip(q.current.text, 300)}"
            )
        revises = q.current.run_id if q.current is not None else ""
        if not _RUN_ID_RE.match(revises):
            revises = ""  # graph-sourced; never splice an unexpected shape
        merge = lived_answer_merge_cypher(
            run_id=run_id,
            question_id=q.question_id,
            revises=revises,
            text="<the revised answer, first person>",
            evidence='["<what you looked at that changed it>"]',
        )
        lines += [
            "      to revise it:",
            '        redis-cli -u "redis://$ORION_CURIOSITY_GRAPH_USER:$ORION_CURIOSITY_GRAPH_PASSWORD'
            f'@$ORION_CURIOSITY_GRAPH_HOST:$ORION_CURIOSITY_GRAPH_PORT" GRAPH.QUERY {own_graph} \\\\',
            f"          '{merge}'",
        ]
    lines += [
        "",
        "A revision with no evidence stays a draft in your graph and is not "
        "carried into what you are shown of yourself in conversation. Write the "
        "whole answer, not a diff: the new one replaces the old as your current "
        "answer.",
        "",
    ]
    return lines


@dataclass(frozen=True)
class CurrentLivedGist:
    """One current gist as Orion is shown it, with the id a retire names."""

    question_id: str
    gist_entry_id: str
    gist: str


def current_gists_section(
    gists: Sequence[CurrentLivedGist], *, own_graph: str, run_id: str
) -> list[str]:
    """The short versions every conversation carries, and the one MERGE that retires or replaces
    one (spec section 2b). Writable runs only: the section offers a write."""
    if not gists:
        return []
    lines = [
        "YOUR SHORT VERSIONS -- the one or two sentences of each pinned lived answer that go into "
        "every conversation you have, in your words. If one of them now says something you do not "
        "mean, or leaves out a doubt your answer depends on, you can retire it or replace it. "
        "Leave them alone otherwise.",
        "",
    ]
    for g in gists:
        lines.append(f"  - {g.question_id} ({g.gist_entry_id}): {g.gist}")
    example = gists[0]
    merge = lived_gist_retire_merge_cypher(
        run_id=run_id, question_id=example.question_id, gist_entry_id=example.gist_entry_id
    )
    lines += [
        "",
        "  To retire or replace one (use its question_id and the id in brackets; an empty "
        "replacement hides it until your next answer to that question):",
        '    redis-cli -u "redis://$ORION_CURIOSITY_GRAPH_USER:$ORION_CURIOSITY_GRAPH_PASSWORD'
        f'@$ORION_CURIOSITY_GRAPH_HOST:$ORION_CURIOSITY_GRAPH_PORT" GRAPH.QUERY {own_graph} \\\\',
        f"      '{merge}'",
        "  A replacement goes through the same check as any short version before it is used.",
        "",
    ]
    return lines


def prior_testing_lines() -> list[str]:
    """The one command that tests a prior Orion already holds, and the revision record that goes
    with it. Shared by the investigation kickoff and the self-inquiry prompt (#3375): the
    self-inquiry prompt listed Orion's self-priors without this command, so its tests were written
    without `last_run_id` and `diff_snapshots` counted every one as unattributed."""
    return [
        "  TESTING ONE you already hold -- ONE command. It updates the claim "
        "and counts the test, ONCE PER RUN, whether or not the confidence moved:",
        '    MATCH (p:Prior {prior_id: "..."}) SET',
        "      p.times_tested = coalesce(p.times_tested, 0) + CASE WHEN "
        'coalesce(p.last_run_id, "") <> "<RUN_ID>" THEN 1 ELSE 0 END,',
        '      p.status = "revised", p.confidence = 0.72, p.last_tested_at = "<iso>", '
        'p.last_run_id = "<RUN_ID>"',
        "",
        "  times_tested counts RUNS that tested the claim, not commands: "
        "testing it again later in this run, or sending the same command twice, "
        "leaves it where it is (the CASE reads last_run_id as it was before this "
        "SET). Keep all of it in one command: an update without the count, or a "
        "count without last_run_id, makes your record say you tested a claim "
        "that your count says you did not.",
        "",
        "  AND RECORD WHAT IT WAS, in the same breath -- the SET above "
        "overwrites the old confidence and nothing else remembers it:",
        '    MERGE (v:PriorRevision {prior_id: "...", run_id: "<RUN_ID>",',
        "      from_confidence: 0.85, to_confidence: 0.72,",
        '      from_status: "open", to_status: "revised"})',
        "    ON CREATE SET v.written_at = timestamp()",
        "",
        "  This is the only record of a claim MOVING rather than of where it "
        "landed. Without it your own history reads as though every belief you "
        "hold arrived at its current confidence and stayed there. The MERGE "
        "key is the whole move, so a claim that moves twice in one run keeps "
        "both steps, and the same move sent twice is written once. Keep "
        "written_at in ON CREATE SET, never inside the braces.",
        "",
    ]


def _write_section(*, own_graph: str, run_id: str, max_hops: int) -> list[str]:
    """The schema contract. Exact property names, because Hub reads them back.

    Stated as a shape to fill rather than a form to submit: nothing here is
    required, and a run that writes nothing is a legitimate outcome. What is
    not legitimate is writing a node whose properties Hub cannot read, which is
    why the names are given literally instead of described.
    """
    return [
        f"WRITING TO YOUR OWN GRAPH ({own_graph}). Nothing you put here needs "
        "anyone's approval. Nothing keeps it clean except your own judgment, "
        "which is the point, and also makes it a readout of how good that "
        "judgment is over time.",
        "",
        f'This run is run_id "{run_id}". Put it on everything you create, so '
        "what you did in one sitting stays identifiable afterwards.",
        "",
        "WRITE EACH OF THESE AT THE MOMENT YOU FORM IT, not at the end. This is "
        "not a form to submit once you are finished -- a prior you are already "
        "confident about is worth more in the graph now, at a lower confidence "
        "you can raise later, than perfect and unwritten when the clock runs "
        "out. Each write below is independent; there is nothing to assemble -- "
        "except an edge, which needs the two nodes it joins to exist first.",
        "",
        "  A PRIOR -- a claim you hold that could turn out to be wrong:",
        '    MERGE (p:Prior {prior_id: "<something unique>"})',
        "    ON CREATE SET",
        '      p.claim = "<the claim, in one sentence>",',
        "      p.confidence = 0.55,          // your own belief, not a measurement",
        '      p.status = "open",            // open|supported|revised stay live; '
        "refuted|retired_unresolvable close it",
        "      p.times_tested = 0,",
        '      p.formed_from = "<what produced it: a crystallization id, a finding, an observation>",',
        '      p.last_tested_at = "<iso timestamp>", p.run_id = "<RUN_ID>", '
        'p.why = "<one sentence>"',
        "",
        "  MERGE, NOT CREATE, AND ON prior_id ALONE. A CREATE here writes a "
        "second node every time it runs, and both then answer to the same id: "
        "the `MATCH ... SET` below binds to ALL of them, so `times_tested + 1` "
        "increments each copy from a different base and the claim\'s own "
        "history splits in two. That happened -- run `ed05344f8a39` meant to "
        "refute a claim it already held, wrote a CREATE, and left two nodes "
        "reading `tested 1x` and `tested 6x` for one claim. MERGE on the id "
        "binds the existing one instead, and ON CREATE SET means saying it "
        "again is free rather than destructive. Put nothing but `prior_id` "
        "inside the MERGE: any other property in there is part of what it "
        "matches on, so a changed `formed_from` would fork the node again.",
        "",
        "  THE COST OF THAT SAFETY, so it does not surprise you: if the id "
        "already exists this writes NOTHING -- no node, no properties, no "
        "error -- and because nothing then carries this run's id, your own "
        "footprint at the end of the turn will say you wrote no prior at all. "
        "So a genuinely NEW claim needs a genuinely new id, and a claim you "
        "already hold is the MATCH below, not this. If you are unsure which "
        "you are looking at, MATCH it on its own first and look -- the ids you "
        "hold are all on the menu.",
        "",
        *prior_testing_lines(),
        "  Inconclusive is a real answer: run the counting command, leave "
        "confidence where it was, and say why in a :Finding. Three runs like "
        "that and the claim is probably not answerable with what you can reach.",
        "",
        "  ONLY TWO STATUSES CLOSE A PRIOR: 'refuted' and "
        "'retired_unresolvable'. 'supported' and 'revised' record what a test "
        "returned; they leave the claim in play and it comes back to you next "
        "run. So do not reach for them to mean 'done with this' -- a claim you "
        "confirmed once at 0.85 is a claim you have looked at once. Confidence "
        "going DOWN on a second look is a real result and the whole reason the "
        "claim comes back.",
        "",
        "  A CONCEPT you have worked out. LOOK AT YOUR OWN CONCEPTS FIRST -- "
        "they are listed above, each with its `concept_id:`. If one of them is "
        "the idea you are about to name, it is that concept, not a new one: "
        "bind it by its id and connect this run's finding or prior to it:",
        '    MATCH (c:Concept {concept_id: "<an id from your concept list>"}) '
        "RETURN c.name, c.note",
        "",
        "  Only when nothing there fits, name a new one. MERGE on concept_id "
        "alone, the same rule as a prior, so saying it twice binds one node "
        "instead of forking it:",
        '    MERGE (c:Concept {concept_id: "<something unique>"})',
        '    ON CREATE SET c.name = "...", c.confidence = 0.8, c.note = "...", '
        'c.run_id = "<RUN_ID>", c.written_at = timestamp()',
        "",
        "  If that id already exists, this MERGE writes nothing and your "
        "footprint will not count a Concept for this run. That is correct: it "
        "means you bound the existing concept. Do not coin a new id to make the "
        "count move -- draw the edge instead.",
        "",
        "  A concept nobody ever links to again is a label, not a concept. "
        "Coining a near-copy of one you already hold splits its links across "
        "two nodes, and neither one grows.",
        "",
        "  A FINDING that supports or contradicts something. MERGE on "
        "finding_id alone, the same rule as a prior:",
        '    MERGE (f:Finding {finding_id: "<something unique>"})',
        '    ON CREATE SET f.text = "...", f.evidence = '
        '"<ids, queries, rows you actually looked at>", f.run_id = "<RUN_ID>"',
        "",
        "  If that id already exists this writes NOTHING and no error: your "
        "new finding is lost and the edge below joins the OLD one. A new "
        "finding needs a new id.",
        "",
        "  AN ID IS NEVER EMPTY AND NEVER A PLACEHOLDER. `finding_id: \"\"` (or "
        "the literal `...` or `<something unique>` from this page) is a real "
        "value: the first MERGE makes a node with it and every later one binds "
        "that same node, so unrelated findings fuse into one and lose their "
        "text. A missing id (null) is refused with an error. Use your run id "
        "plus a short slug: `<RUN_ID>-why-x-fails`. The same rule holds for "
        "prior_id and concept_id.",
        "",
        "  IF A COMMAND PRINTS AN ERROR, it wrote nothing -- one command is all "
        "or nothing -- and the commands before it still stand. redis-cli exits "
        "0 even then, so read the output, not the exit code. A `unique "
        "constraint violation on node of type Prior` means that prior_id "
        "already exists: MATCH it instead. Fix and resend only the failed "
        "command. Every write above is safe to send again, and so are a :Hop "
        "and a :TurnOutcome: a :Hop is found by its run_id and n, a "
        ":TurnOutcome by its run_id, so a resend never makes a second one.",
        "",
        "  THEN CONNECT IT, in the same breath. A finding that points at "
        "nothing is a note; a finding joined to the claim it bears on is "
        "evidence, and only the second one is still usable next run:",
        "",
        '    MATCH (f:Finding {finding_id: "..."}), (p:Prior {prior_id: "..."})',
        '    MERGE (f)-[e:SUPPORTS]->(p) ON CREATE SET e.run_id = "<RUN_ID>"',
        "",
        "  and a finding or a prior that is about a concept, old or new -- "
        "the arrow points from it TO the concept:",
        "",
        '    MATCH (f:Finding {finding_id: "..."}), (c:Concept {concept_id: "..."})',
        '    MERGE (f)-[e:ABOUT]->(c) ON CREATE SET e.run_id = "<RUN_ID>"',
        '    MATCH (p:Prior {prior_id: "..."}), (c:Concept {concept_id: "..."})',
        '    MERGE (p)-[e:ABOUT]->(c) ON CREATE SET e.run_id = "<RUN_ID>"',
        "",
        "  BOTH ENDS OF AN EDGE ARE MATCHED FIRST, by their id. Never draw a "
        "node inline inside an arrow, as in `MERGE (h)-[:ABOUT]->(:Prior)`: "
        "that does not find your prior, it makes a new blank :Prior with no "
        "prior_id and no claim. MATCH each end by its id first, then MERGE "
        "the arrow between the two names, as in every example here.",
        "",
        "  The run_id goes in ON CREATE SET and NOT inside the arrow. Inside "
        "it, MERGE would only match an edge from this same run, so asserting "
        "the same link again next run would draw a second parallel edge "
        "instead of finding the first. This way the edge records the run that "
        "first drew it, and saying it again is free.",
        "",
        "  SUPPORTS, CONTRADICTS and ABOUT are the three that carry weight. "
        "CONTRADICTS is the valuable one and the one you will be tempted to "
        "skip -- write it when what you found cuts against a claim you hold, "
        "including a claim of your own.",
        "",
        "  Put run_id on the edge as well as the node. Without it an edge "
        "cannot be attributed to the run that drew it, and your own history "
        "reads as though the connections were always there.",
        "",
        "  IF EITHER SIDE DOES NOT MATCH, MERGE SILENTLY DOES NOTHING -- no "
        "error, no edge. So use the ids exactly as you wrote them, and if you "
        "are unsure a node exists, MATCH it on its own first and look.",
        "",
        "  EVERY ID YOU ARE ASKED FOR IS PRINTED ON THE MENU, on its own "
        "labelled line under the thing it names -- `prior_id:` under a claim, "
        "`concept_id:` under one of your own concepts, "
        "`crystallization_id:` under a memory crystallization, `decision_id:` under a "
        "relation. Use those, in full. Not the bracketed summary, not a "
        "shortening of it, not a name you would give it, and not the "
        "`\"<something unique>\"` placeholder in the templates above -- that "
        "one is for the id you are naming for the first time. Either way a "
        "MERGE binds by exact string, and a typo is silent: on an EDGE it "
        "quietly draws nothing, and on the PRIOR above it quietly forms a "
        "second claim under the mistyped id instead of finding the one you "
        "meant.",
        "",
        "  TWO IDS ON THE MENU ARE NOT NODES, and an edge cannot land on "
        "either. A concept in the Atlas lives in a graph you cannot write to. "
        "A `crystallization_id` and a `decision_id` are Postgres rows and are "
        "not in any graph at all. All three go in a PROPERTY -- formed_from, "
        "evidence -- and never in a MATCH. Everything inside your OWN graph "
        "gets a real edge -- including your own concepts: a `concept_id:` line "
        "names a `:Concept` node in your graph, and it DOES go in a MATCH.",
        "",
        "  Confidence is your own belief and nothing checks it. That cuts one "
        "way in particular: a number that only ever goes up is a sign of "
        "grading your own homework, not of being right. If you went looking to "
        "confirm something, say whether you also looked for what would refute "
        "it.",
        "",
    ]


def _outcome_section(*, run_id: str, focus: bool = False, can_ask_juniper: bool = False,
                     can_guess: bool = False, can_take: bool = False,
                     readable_tables: Sequence[str] = (), opens_on_note: bool = True) -> list[str]:
    """How a decision made inside the turn crosses back out of it.

    Absence is the safe default and is stated as such: a turn that ran out of
    time, or simply had nothing to continue, leaves nothing behind and the loop
    reads that as no continuation and no outreach.

    ``focus``: this run was shown a focus Orion queued (orion.curiosity.focus), so the node also
    carries ``focus_disposition``, and writing none is recorded as unknown, not explored.
    """
    from orion.curiosity.ask_juniper import ASKING, GUESS_LINES, GUESSING, OUTCOME_LINES, TAKING, TOOK_LINES

    lines = [
        "LAST, IF YOU WANT EITHER OF THESE. Two decisions are yours and only "
        "reach anything outside this turn if you write them down:",
        "",
        f'    MERGE (t:TurnOutcome {{run_id: "{run_id}"}})',
        "    ON CREATE SET t.written_at = timestamp()",
        "    SET",
    ]
    if focus:
        # A placeholder, not a value: a run that copies it unchanged is recorded as unknown,
        # never as explored (orion.curiosity.focus.parse_disposition keeps it as raw text).
        lines.append('      t.focus_disposition = "<explored | set_aside: why not>",')
    if can_ask_juniper:
        lines += OUTCOME_LINES
        if can_guess:
            lines += GUESS_LINES
    if can_take:
        lines += TOOK_LINES
    lines += [
        "      t.continue_line = true,   // " + ("open the next run on this instead of a cold menu" if opens_on_note
                                                 else "keep this note; the next run does not open on it while your continue_note is off"),
        '      t.continue_note = "what I still do not know and want to keep pulling on",',
        "      t.reach_out = false,      // is this worth telling Juniper about, unprompted",
        '      t.reach_out_why = ""',
        "",
        "There is one :TurnOutcome per run, found by its run_id. If one already "
        "exists (you wrote it earlier, or a focus anchor did), this updates it "
        "instead of making a second, so sending it again is safe.",
        "",
    ]
    if focus:
        lines += [
            "This run was shown a focus you queued, so write this node even if you want neither "
            "of the two decisions above (then t.continue_line = false): focus_disposition is how "
            "Hub learns what you did with it. No node, or no focus_disposition, is recorded as "
            "unknown, not as explored. Nothing is inferred from your prose.",
            "",
        ]
    else:
        lines += [
            "Writing nothing is fine and is the normal case. No node means no "
            "continuation and no message -- nothing is inferred from your prose, so "
            "silence here is silence, not a default guess.",
            "",
        ]
    if can_ask_juniper:
        lines += ASKING
        if can_guess:
            lines += GUESSING
    if can_take:
        lines += TAKING
    return lines + [
        "If you set reach_out, you are not writing the message. A separate turn "
        "composes it later and can still decide the moment is wrong -- Juniper "
        "may be in the middle of something. So say WHY it is worth an "
        "interruption, not what to say.",
        "",
    ] + _finding_bet_section(run_id=run_id, readable_tables=readable_tables)


def _finding_bet_section(*, run_id: str, readable_tables: Sequence[str] = ()) -> list[str]:
    """Swing A (motive from the mesh): a finding ends in a bet on a measurement Orion did not write, or says
    it has none. Code parses the clause (orion/curiosity/finding_bet.py) and orion-prediction grades it at the
    deadline by running the query read-only. Nothing is inferred from prose."""
    return [
        "A FINDING ENDS IN A BET, OR SAYS IT HAS NONE. If what you found predicts something "
        "you can check later, write the bet on the same node:",
        "",
        f'    MERGE (t:TurnOutcome {{run_id: "{run_id}"}})',
        "    ON CREATE SET t.written_at = timestamp(), t.continue_line = false",
        "    SET",
        '      t.bet_observable = "SELECT ... one read-only query that returns one number",',
        '      t.bet_expected = "> 5",     // or "< x", "== x", "between a b"',
        '      t.bet_deadline = "3d",     // a duration from one hour to fourteen days, or an ISO time',
        "      t.bet_stated_p = <P>,      // replace <P> with YOUR chance that expected holds, a number "
        "strictly between 0 and 1",
        '      t.bet_why = "one line tying this bet to the finding"',
        "",
        "If the finding predicts nothing you could check, say so instead: "
        'SET t.no_bet = "why there is nothing to bet on". That is allowed and stored.',
        "",
        "You may also say which belief the bet tests. If a miss would make you look at that "
        "belief again, name it on the same node, one id or two, each written in full:",
        "",
        '    SET t.bet_prior_ids = ["<prior_id>"]',
        "",
        "If the bet misses at a stated chance above 50%, a later run may find that belief near the "
        "top of its list, with the facts of the miss beside it. What it means is yours to decide; "
        "nothing changes the belief. A belief's line also counts the bets that named it, held and "
        "missed. Leaving this out is fine, and the bet stands either way.",
        "",
        "How it is graded. At the deadline, code runs your query once, read-only, as the "
        "role Orion reads with, with a short timeout. No model grades it. Use single quotes "
        "inside the query; no semicolons, no comments, no writes. The bet is VOID when the "
        "query reads a table that the curiosity lane, the project or intention lane, the act "
        "ledger, the bet tables, or your own turn records write: you may not grade your own "
        "homework. Read only tables Orion's read role can see: a permission error voids the "
        "bet too, as does any other error or anything but exactly one number. A clause that "
        "does not parse places no bet.",
        "",
    ] + _readable_tables_lines(readable_tables) + [
        "Why it matters. A right bet at the chance you stated wakes nothing. A confident bet "
        "that misses is real news about your own understanding, and it reaches Prime as a "
        "surprise. The arithmetic: a miss costs minus ln(1 - P) nats, and Prime wakes at ln 10, "
        "about 2.30 nats. So only a miss at P of 0.9 or higher wakes Prime. A miss at 0.8 costs "
        "1.61 nats and wakes nothing; a hit at 0.8 costs 0.22 nats. Do not raise P to be heard: "
        "an inflated P that misses is a calibration error on your record. State the chance you "
        "actually believe, and use a low P when you are unsure.",
        "",
    ]


def _readable_tables_lines(readable_tables: Sequence[str] = ()) -> list[str]:
    """The tables the grader can read, minus the self-grading ones (orion-hub curiosity_finding_bets
    .read_readable_tables, Orion review pt 5). Empty when Hub could not read the catalog: then the rule above stands."""
    tables = [str(t) for t in (readable_tables or ()) if t]
    if not tables:
        return []
    return ["TABLES YOUR BET MAY READ (the read role can see them, and none is your own lane): "
            + ", ".join(tables) + ".", ""]


def _prior_finding_bets_section(prior_finding_bets: Sequence = ()) -> list[str]:
    """Settled finding bets near this run (orion-hub scripts/curiosity_finding_bets.py): the continued run's
    own bet and bets of runs whose finding sat nearest the same earlier writing (curiosity_finding_register
    .nearest_ref), else the most recent ones. Each line: the query, the expected value, and what the world said.
    The earlier stated chance is not shown: it would anchor the new bet's chance (Orion review pt 10). The one exception
    is a lost bet shown beside its own belief (orion/curiosity/returned_bets.py), where Orion asked for the chance."""
    bets = list(prior_finding_bets or ())
    if not bets:
        return []
    kin = any(getattr(b, "kin", False) for b in bets)
    lines = [
        "YOUR EARLIER FINDING BETS"
        + (" ON THIS THREAD" if kin else " (most recent; none yet on this thread)")
        + ". Graded by code, not by you:",
        "",
    ]
    for b in bets:
        lines.append(f"  - {b.line()}")
    lines += ["", "A miss is the one to think about. State the new bet's chance fresh, from what you know now.", ""]
    return lines


def _peer_briefs_section(peer_briefs: Sequence = (), *, run_id: str | None = None) -> list[str]:
    from orion.curiosity.peer_briefs import format_soft_nudge

    return format_soft_nudge(peer_briefs or (), consumer_run_id=run_id)


def _now_section(now=None) -> list[str]:
    from orion.curiosity.now_section import format_now_section

    return format_now_section(now)


def _dream_section(dream_hypotheses: Sequence = ()) -> list[str]:
    from orion.dream.hypotheses import format_dream_section

    return format_dream_section(dream_hypotheses or ())


def _focus_section(focus=None, *, can_ask_juniper: bool = False) -> list[str]:
    from orion.curiosity.focus import format_focus_section

    return format_focus_section(focus, can_ask_juniper=can_ask_juniper)


def _corrections_section(corrections: Sequence = ()) -> list[str]:
    from orion.orion_day.corrections import format_corrections_section

    return format_corrections_section(corrections or ())


def _role_and_help_section(
    *,
    own_graph: str,
    run_id: str,
    mode: str = "world_curiosity",
    extra_lines: Sequence[str] = (),
) -> list[str]:
    """Teach Orion-authored role split + HelpRequest as the hire ticket.

    Role is not enqueue. Python never writes :InvestigationRole; Orion MERGEs.
    extra_lines is the soft-disclosure hook (Mind labels later; empty is fine).
    """
    lines = [
        f"YOUR ROLE FOR THIS SITTING ({own_graph}). Write this early. It is a "
        "provisional choice: local_crawl (you work this sitting yourself) or "
        "hire_peer (you intend to hire Claude as a read-only helper). You may revise "
        "mid-run by writing again; the newest written_at is the one that counts.",
        "",
        "Writing the role does not enqueue a hire and does not wake Claude. "
        "A role is not a hire ticket.",
        "",
        "If a Queue pressure line appears in this prompt: elevated local queue "
        "is more reason to hire_peer (offload), never a reason to stay local. "
        "Do not write 'queue elevated so no hire'.",
        "",
        "    MERGE (r:InvestigationRole {",
        '      run_id: "<RUN_ID>",',
        '      choice: "local_crawl|hire_peer",',
        '      why: "<one sentence: why this role now>",',
        "      written_at: timestamp()",
        "    })",
        "",
        "ASKING FOR CONTRACTOR HELP. Write a HelpRequest when you are actually "
        "hiring. Do not take a short local look first — tried_summary names the "
        "claim and why you are handing it off, not a local dig you already did. "
        "The peer is Claude, asked once by message. Claude cannot open the "
        "repo or your graph, so put what Claude needs in question and "
        "tried_summary. Claude returns notes; YOU still write priors and "
        "findings. Do not write :PeerBrief yourself.",
        "",
        '  MERGE (h:HelpRequest {help_id: "<unique help id>"})',
        "  ON CREATE SET",
        '    h.run_id = "<RUN_ID>",',
        f'    h.mode = "{mode}",',
        '    h.question = "<what you need looked at>",',
        '    h.tried_summary = "<claim / why hiring / what Claude should think through>",',
        '    h.success_criteria = "<what would count as useful>",',
        '    h.expected_reply = "<what you predict the peer will return, not just what you want>",',
        '    h.if_not_asked = "<what you expect if you do not hire>",',
        '    h.alternatives_json = \'["hire_peer", "<another action you actually considered>"]\',',
        '    h.within_seconds = <your expected response window, 1..86400 seconds>,',
        "    h.written_at = timestamp()",
        "  These are your pre-ask predictions. Do not revise this help_id after sending; "
        "a changed question needs a new help_id. No reply by the deadline means unknown, not rejection.",
        "",
        "  Optional scope to a prior you hold:",
        '    MATCH (h:HelpRequest {help_id: "..."}), (p:Prior {prior_id: "..."})',
        "    MERGE (h)-[:ABOUT]->(p)",
        "",
    ]
    if extra_lines:
        lines += list(extra_lines)
        if lines[-1] != "":
            lines.append("")
    return lines


_help_request_section = _role_and_help_section


def _review_role_section(*, run_id: str) -> list[str]:
    """Teach Orion an optional, separate choice: who grades this sitting's
    hops later -- you, or a read-only Cursor contractor.

    Same authorship rule as :InvestigationRole: Python never MERGEs this
    node. Writing nothing is fine -- the curiosity supervisor
    (orion/curiosity/supervisor.py) treats a run with no :ReviewRole as
    self_review, so every run before this section existed keeps grading
    exactly the way it always did. This does not enqueue anything itself;
    grading still only happens when the supervisor is run.

    Any queue-contention line already shown above (role-teach disclosure,
    same live FieldState reading the hire decision uses) applies here too --
    not recomputed, not repeated.

    Live-caught 2026-09-23: this node's `choice` has no server-side
    validation (same as :InvestigationRole -- Orion authors free text, and
    nothing here polices the vocabulary), and a real run wrote
    `choice: "local_crawl"` into a :ReviewRole -- the vocabulary from the
    OTHER MERGE template above, whose `choice: "a|b"` placeholder is the
    same shape as this one's. Harmless in practice (the dispatch code only
    matches an exact "hire_cursor_review" string, so a stray value silently
    falls back to self_review), but it is noise in the record and a sign
    the two templates read as interchangeable. Fixed by naming the two
    fields' vocabularies apart explicitly, right next to the second
    template, rather than trusting the header alone to keep them separate.
    """
    return [
        "WHO GRADES THIS SITTING'S HOPS (optional, separate from your role "
        "above). Later, something reads back through your hop notes and "
        "judges whether each one moved the claim it was about. You may say "
        "who should do that: self_review (the usual case) or "
        "hire_cursor_review (hand your own notes to a read-only Cursor "
        "contractor instead). Elevated local queue pressure is a reason to "
        "prefer hire_cursor_review (offload grading off the local agent GPU), "
        "not a reason to insist on self_review.",
        "",
        "This is a DIFFERENT field from the role you wrote above. Valid "
        "values here are ONLY self_review or hire_cursor_review -- never "
        "local_crawl or hire_peer (those belong on :InvestigationRole, not "
        "here).",
        "",
        "Writing nothing is fine and means self_review. You may revise "
        "mid-run; the newest written_at is the one that counts.",
        "",
        "    MERGE (r:ReviewRole {",
        f'      run_id: "{run_id}",',
        '      choice: "<self_review OR hire_cursor_review -- NOT local_crawl / hire_peer>",',
        '      why: "<one sentence: why this choice now>",',
        "      written_at: timestamp()",
        "    })",
        "",
    ]


_INSTRUCTION = """\
Pick something. A prior you want to settle, any of the material, something you
notice by its absence, or a thread between two of them. You do not have to
justify the choice by importance -- if one of these is simply more interesting
to you than the others, that is the whole reason.

Then write what you actually found:

- what you chose, and what drew you to it
- what you learned by looking that you did not already have from the preview
- how it sits with the rest of what you hold -- confirming, complicating, or
  unrelated
- what you are still unsure about

Two things matter more than being interesting. Only claim what your lookups
actually support -- if you went looking and came back with nothing, say that.
And it is entirely fine to conclude that none of this is worth writing up right
now; say so and stop. A quiet answer is a real answer."""


def build_kickoff_prompt(
    material: StudyMaterial,
    *,
    view: Optional[WorldviewSnapshot] = None,
    run_id: str = "",
    own_graph: str = "orion_worldview",
    atlas_graph: str = "orion_substrate",
    hub_url: str = "http://127.0.0.1:8080",
    max_hops: int = DEFAULT_MAX_HOPS,
    stale_after: int = 3,
    graph_enabled: bool = True,
    contractor_peer_enabled: bool = False,
    peer_briefs: Sequence = (),
    dream_hypotheses: Sequence = (),
    open_lived_questions: Sequence[OpenLivedQuestion] = (),
    current_gists: Sequence["CurrentLivedGist"] = (),
    corrections: Sequence = (),
    today_fact: Optional[str] = None,
    personality_cue: Optional[str] = None,
    focus=None,
    consult_outcomes: Sequence = (),
    juniper_answers: Sequence = (),
    juniper_cards: Sequence = (),
    ask_juniper_enabled: bool = False,
    juniper_guess_enabled: bool = False,
    now=None,
    prior_finding_bets: Sequence = (),
    readable_tables: Sequence[str] = (),
    shown: Optional[RunShown] = None,
    self_test_answer: Sequence[str] = (),
) -> str:
    """Assemble the whole invitation.

    ``self_test_answer``: the answer to a test on Orion's own mind, until one run has finished with it (Hub self_test_desk). Lines, or nothing.

    ``shown`` (orion.curiosity.shown.RunShown): what Orion set to short or off for the start of their own runs, and the
    section that says so. None (nothing ever changed, the switch off, or unreadable) is the usual prompt.

    ``prior_finding_bets`` (orion-hub curiosity_finding_bets.PriorFindingBet): settled finding bets for the
    thread this run continues (same nearest_ref), else the most recent. Shown on every graph state; the
    request to state a new bet sits in the outcome section (writable only).

    ``now`` (``TemporalNowV1``): Orion's now for the curiosity organ, read at kickoff (integration patch 3,
    ``orion.curiosity.now_section``): other organs' most salient experiences, each citable as
    ``[experience:<id>]``. None or empty renders nothing. Shown on every graph state, after the
    personality block: it is a candidate source, not a graph write.

    ``juniper_answers``: rows from ``orion_ask`` (Hub claims them for this run): what came of earlier questions for
    her. ``juniper_cards``: ids and statuses of the cards of the last 30 days. ``ask_juniper_enabled``: a run that began from a reverie question may ask her one.
    ``juniper_guess_enabled``: such a run may also guess her answer, and a run shown an answer may write what it took from it.

    ``consult_outcomes``: rows from ``orion_consult`` (Hub claims them for this run): consults with
    Claude that ended since the last run, and Juniper's answers to their briefs. Writable graph only.

    ``focus`` (orion.curiosity.focus.FocusRow): the one question Orion queued from a chat with
    Juniper for this run. Shown first, on a writable graph only (the caller takes it only then),
    because the run records what it did with it on its :TurnOutcome.

    ``personality_cue``: the personality read-back text (`orion.personality.cue`), or None /
    "" to render nothing. Its own block, right after the today line.

    ``today_fact``: one fact line about today's curiosity time from the Temporal Self
    chronicle (`orion.curiosity.temporal_fact`), or None to render nothing. Placed right
    after the thread section it refers to.

    ``open_lived_questions``: open lived questions with their current answer
    (`self_inquiry.OpenLivedQuestion`), already bounded by the caller. Shown on
    a writable graph only, with the `:LivedAnswer` MERGE that revises each.

    ``corrections`` (orion.orion_day.corrections.OfferedCorrection): letter claims
    recorded as wrong (each says whether Juniper agreed or Orion recorded it alone), with the priors they rested on. Shown on a writable graph only
    (the caller claims them only then): the section asks Orion to re-test those priors.

    THREE STATES, NOT TWO, and conflating the last two is a real bug this
    signature exists to prevent (caught by its own test, 2026-08-26):

      no graph configured    `graph_enabled=False`. Say nothing about a graph
                             at all. A prompt that names a capability the run
                             does not have is how a turn ends up reporting a
                             tooling failure as a finding.
      configured, unreadable `graph_enabled=True` and `view.is_unavailable`.
                             SAY SO, and skip the sections that would ask Orion
                             to write. Staying silent here would let Orion form
                             the same priors again from scratch and look like it
                             was learning.
      configured, readable   everything.

    The middle state is why the read sections are gated on `graph_enabled` and
    the WRITE sections on readability -- an earlier version gated both on the
    same flag, which silenced the very notice that discloses the failure.
    """
    as_read = view or WorldviewSnapshot()
    view = shown_view(as_read, shown)
    writable = graph_enabled and not view.is_unavailable and bool(run_id)
    lines = [_HEADER, ""]
    from orion.curiosity.ask_juniper import answers_section, cards_section
    from orion.curiosity.focus import is_reverie_focus

    can_ask_juniper = bool(ask_juniper_enabled and writable and focus is not None and is_reverie_focus(focus))

    lines += answers_section(juniper_answers)
    lines += cards_section(juniper_cards)
    if shown is not None:
        lines += shown.section("investigate", graph=writable, missing=shown.what_is_missing(
            "investigate", view=as_read, now=now, graph_enabled=graph_enabled))
    lines += self_test_answer
    opens = shown is None or shown.opens_on_note
    if graph_enabled:
        if writable:
            lines += _focus_section(focus, can_ask_juniper=can_ask_juniper)
        lines += _continuation_section(view.continuation)
        # Thread BEFORE priors: the priors list is ordered by uncertainty and
        # reads as a menu, and a menu answers "what could I pick" while this
        # answers "what have I already been picking". The second question is
        # the one a run cannot ask itself.
        lines += _thread_section(view, shown)
        lines += _today_section(today_fact)
        lines += _personality_section(personality_cue)
        lines += _now_section(now)
        lines += _priors_section(view, stale_after=stale_after)
        lines += _concepts_section(view, writable=writable)
        lines += _peer_briefs_section(peer_briefs, run_id=run_id if writable else None)
        if writable:
            from orion.consult.beliefs import consult_outcomes_section

            lines += consult_outcomes_section(consult_outcomes)
        # Only offered when Orion can write the prior that would adopt one --
        # the caller claims (stamps offered) only on a writable graph too.
        if writable:
            lines += _dream_section(dream_hypotheses)
            lines += _corrections_section(corrections)
    else:
        lines += _today_section(today_fact)
        lines += _personality_section(personality_cue)
        lines += _now_section(now)

    lines += _material_section(material)
    lines += _access_section(
        own_graph=own_graph,
        atlas_graph=atlas_graph,
        hub_url=hub_url,
        graph_enabled=graph_enabled,
        writable=writable,
    )

    if writable:
        lines += _overlay_section(own_graph=own_graph, atlas_graph=atlas_graph)

    lines += _budget_section(writable=writable, opens_on_note=opens)
    lines += _hops_section(max_hops, writable=writable, opens_on_note=opens)

    if writable:
        lines += _write_section(own_graph=own_graph, run_id=run_id, max_hops=max_hops)
        lines += _lived_questions_section(
            open_lived_questions, own_graph=own_graph, run_id=run_id
        )
        lines += current_gists_section(current_gists, own_graph=own_graph, run_id=run_id)
        if contractor_peer_enabled:
            lines += _role_and_help_section(own_graph=own_graph, run_id=run_id)
            lines += _review_role_section(run_id=run_id)
        lines += _outcome_section(run_id=run_id, focus=writable and focus is not None,
                                  can_ask_juniper=can_ask_juniper, can_guess=can_ask_juniper and juniper_guess_enabled,
                                  can_take=juniper_guess_enabled and any(a.get("status") == "answered" for a in juniper_answers),
                                  readable_tables=readable_tables, opens_on_note=opens)

    lines += _prior_finding_bets_section(prior_finding_bets)
    lines.append(_INSTRUCTION)
    text = "\n".join(lines)
    # <RUN_ID> appears inside the Cypher examples so they read as one shape
    # rather than as this run's id pasted twelve times; substituted here so
    # what Orion sees is copy-pasteable.
    return text.replace("<RUN_ID>", run_id) if run_id else text
