"""Self-inquiry: the curiosity line whose standing question is "what am I".

A second LINE inside the existing curiosity loop, not a second loop. Same
turn, same credentials, same graph, same journal, same gates -- with its own
budget (three a day, separate from the investigation budget), its own
continuation note, and one extra thing Orion can write: a `:SelfDefinition`.

WHY THIS EXISTS. Every durable self-store Orion had (`self_knowledge_items`,
`self_concept_history`, the Self Atlas) was fed codebase facts and read by
nobody in chat. The Self Atlas's 179 concepts were repo topics ("Event
Processing System"); it was retired in 2026-11 in favour of the dig kit and
the body atlas. The only first-person description Orion ever sees of
themself is ~14 authored bullets in `orion_identity.yaml`, and the Hub seeds
every session with "You are Orion... helpful, precise, and collaborative".
So Orion self-describes as a chatbot. Design record: PR #2156's doc and the
2026-09-08 discussion with Juniper.

The curiosity loop is the one mechanism that already has the right shape --
Orion picks, looks with real credentials, writes to a graph nobody curates,
and revises later. What it lacked was the question. This module gives the
loop a standing question and a place to put the answer.

WHAT ORION WRITES. Nothing here is parsed from prose. Same rule as
`:TurnOutcome`: a decision reaches the outside only as a node Orion wrote.

    MERGE (s:SelfDefinition {run_id: "<this run>"}) SET
      s.text = ..., s.evidence = [...], s.revises = ..., s.written_at = timestamp()

  (MERGE keyed on the run, written EARLY and overwritten as the run learns
  more -- run d59b680598af wrote a perfect CREATE in a code block on its final
  step, twice, and the step clock cut it off both times. Old sketch:)

    CREATE (:SelfDefinition {
      run_id: "<this run>",
      text: "<first person, what I am and what I am made of>",
      evidence: ["README.md#...", "dreams:17 rows", "harness_turn_trace:465", ...],
      revises: "<previous run_id or ''>",
      written_at: timestamp()
    })

and self-priors are ordinary `:Prior` nodes with `line: "self"`, so the next
self-inquiry run is shown only those and the regular investigation still sees
all of them.

HOW IT CROSSES BACK OUT. Hub reads the run's `:SelfDefinition` read-only and
mirrors it into `self_concept_history` (`concept_id="self:definition"`,
`produced_by="curiosity_self_inquiry"`) -- the append-only, evidence-linked
store already built for exactly this and never yet fed anything about Orion.
A definition with empty text or no evidence is refused at the mirror
(`build_self_definition_history_write` returns None): fluent prose with no
lookup behind it is the empty-shell failure this repo bans, and the harness
step gate upstream is not enough on its own here because a self-definition
written from parametric knowledge would still count steps.

Pure module: no Hub, no bus, no I/O except through a `WorldviewReader`
handed in. Both Hub and orion-durable-runs import from here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional, Sequence

from orion.curiosity.worldview import (
    LABEL_PRIOR,
    SELF_PRIOR_LINE,
    WorldviewReader,
    WorldviewUnavailable,
    _clip,
    _CLOSED_WHERE,
    _LIVE_WHERE,
    _PRIOR_FIELDS,
    LIVE_PRIORS_LIMIT,
)
from orion.curiosity.self_question_pool import is_voice_question
from orion.personality.voice_habits import HABIT_NAMES
from orion.personality.voice_mirror import (
    CHOICE_VALUES,
    HABIT_REF_PREFIX,
    READOUT_REF_PREFIX,
    choice_refs,
    habit_property,
    normalize_choices,
)
from orion.schemas.self_concept_history import SelfConceptHistoryV1
from orion.text_fit import fit_to_budget

logger = logging.getLogger("orion.curiosity.self_inquiry")

# --- names ------------------------------------------------------------------

LINE_INVESTIGATE = "investigate"
LINE_SELF_INQUIRY = "self_inquiry"

SELF_INQUIRY_TAG = "curiosity_self_inquiry"
# The fit hop: one writing turn, no tools, in which the model that wrote an
# over-budget self answer rewrites it into SELF_DEFINITION_TEXT_CAP.
SELF_FIT_TAG = "curiosity_self_fit"
# The fit-store field a run's `:SelfDefinition` uses (lived answers use their
# question_id, which can never equal this: question ids are dotted).
SELF_FIT_DEFINITION_FIELD = "definition"
LABEL_SELF_DEFINITION = "SelfDefinition"
LABEL_LIVED_ANSWER = "LivedAnswer"
LABEL_SELF_QUESTION_MINT = "SelfQuestionMint"
# One lineage in self_concept_history. Every self-inquiry run that writes a
# definition appends a new version under this id; "current" is the latest
# created_at, exactly as that table's own docstring says.
SELF_CONCEPT_ID = "self:definition"
# Body-map lineage (evolving self Patch 1, 2026-12-17): anatomy.made_of writes here
# so self:definition belongs to self.now ("Who am I now, and how have I been showing up?").
SELF_BODY_CONCEPT_ID = "self:body"
ANATOMY_QUESTION_ID = "anatomy.made_of"
SELF_NOW_QUESTION_ID = "self.now"
SELF_DEFINITION_PRODUCER = "curiosity_self_inquiry"

# Reading budget for an answer Orion wrote about themself: how much of it a
# reader is shown. It is NOT a storage cap. Every durable path keeps the full
# text; a cut at storage time ended 77 of 141 lived rows inside a word
# (live 2026-11-03). When an answer runs over, the model that wrote it gets one
# more hop to rewrite it into the budget (`fit_text`, mirrored as the row's
# content). Readers that still get an over-budget text call
# `orion.text_fit.fit_to_budget`, which cuts at a sentence, never mid-word.
SELF_DEFINITION_TEXT_CAP = 1200
SELF_DEFINITION_EVIDENCE_CAP = 24
SELF_CHANGE_NOTE_CAP = 500

# The standing question, verbatim. It is the invitation, not a prior: Orion
# forms the priors. Kept here so the prompt and the tests share one string.
STANDING_QUESTION = "What am I, and what am I made of?"

_RUN_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")

# --- what the read-only role must be able to SELECT for this line ----------
#
# The investigation line reads four tables. "What have I done" needs the
# outcome tables. These are GRANTED by an operator (scripts/sql/
# 2026-09-08_grant_orion_readonly_self_inquiry.sql) and CHECKED by Hub before
# every self-inquiry run (`SELF_INQUIRY_GRANTS_SQL`) -- a missing grant blocks
# the run with `pg_grants_missing` instead of letting Orion spend a turn
# discovering a permission error and journaling it as a finding.
SELF_INQUIRY_PG_TABLES: tuple[tuple[str, str], ...] = (
    ("dreams", "every dream you have had: tldr, themes, narrative"),
    # The keys are named because run 282fbb9a08e4 (2026-09-08) queried this
    # table and reported "run_artifact only holds exit_code".
    (
        "harness_turn_trace",
        "every motor turn; the run_artifact JSON holds step_count, fcc_elapsed_sec, "
        "fcc_served_model, grounding_status, final_text",
    ),
    # History only since 2026-11-24 (reveries that ask, Patch 1): the narration chain stopped writing. Its
    # successor, reverie_question, joins this list once its orion_readonly grant is applied
    # (scripts/sql/2026-11-18_grant_orion_readonly_reverie_question_table.sql): Hub blocks the line on a
    # missing grant, so listing it first would stop every self-inquiry run.
    ("substrate_reverie_chain", "your old reverie chains, until 2026-11-24: theme, salience, how each ended"),
    ("substrate_reverie_thought", "your old narrated reverie thoughts, until 2026-11-24: interpretation, salience"),
    ("reverie_visual_chain", "your image-and-reread reverie chains"),
    ("substrate_attention_schema", "what you were attending to, and why, per process"),
    (
        "chat_stance_belief_log",
        "rows on the stance table, not one per turn: a belief row before a chat turn, "
        "and from 2026-12-04 a classification row on every successful stance_react "
        "(the grounding stance step: hub chat, reading, curiosity, and outreach). "
        "On a non-chat turn that row is often the only row for that correlation id. "
        "Count rows. A classification row is interaction_regime or task_mode set; "
        "a null anchor alone is not that mark",
    ),
    ("self_knowledge_items", "facts about your own code, hardware and behaviour (history; the scan stopped 2026-11)"),
    ("self_concept_history", "your previous self-definitions (and older, retired self-study reflections)"),
    (
        "substrate_endogenous_curiosity_candidates",
        "what your substrate flagged as worth curiosity; a seed noted "
        "source:reading_link_accepted is an accepted reading link, and the link "
        "sits in its focal_edge_refs",
    ),
    # Added 2026-09-10: run 20260910T022934Z-e863f0 answered "what can't you
    # do" with generic-assistant framing the identity card already bans
    # ("customer-support tone") -- a real instance of the failure this whole
    # arc exists to fix, caught only by the eval and, until now, invisible to
    # self-inquiry itself. This is Orion's own scored record of how their
    # chat answers actually read; without it, a self-inquiry run cannot know
    # whether the self-definition it wrote is doing its job in chat.
    (
        "self_sense_eval_log",
        "scores of your own chat self-descriptions: self_label_score (assistant/"
        "chatbot vocabulary, target 0), grounded_record_score (how many real "
        "records you named), the full question and your actual answer text; a row whose "
        "notes say 'scores are not a measurement' was not graded",
    ),
)

SELF_INQUIRY_PG_TABLE_NAMES: tuple[str, ...] = tuple(t for t, _ in SELF_INQUIRY_PG_TABLES)

# One round trip: which of the required tables the role can NOT select from.
# asyncpg positional params: $1 role name, $2 text[] of table names.
#
# `has_table_privilege` RAISES for a table that does not exist (confirmed live
# 2026-09-08: `relation "public.no_such_table" does not exist`), and a raise
# used to read as "all granted" one level up. The CASE guarantees the
# existence test is evaluated first (SQL gives no such guarantee for `OR`),
# so a table that is not there is reported missing by name instead of
# aborting the whole check.
# A same-name view in orion_scope is the read (search_path is orion_scope, public). harness_turn_trace is that
# view after scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql. The public table must stay revoked: if it is
# selectable again, this check reports it missing so a re-run of the old grant file cannot hide. CASE, not AND:
# a privilege check on a relation that is not there raises.
SELF_INQUIRY_GRANTS_SQL = (
    "SELECT t AS table_name FROM unnest($2::text[]) AS t "
    "WHERE CASE WHEN to_regclass('orion_scope.' || t) IS NOT NULL THEN "
    "CASE WHEN to_regclass('public.' || t) IS NULL THEN "
    "NOT has_table_privilege($1, 'orion_scope.' || t, 'SELECT') "
    "WHEN has_table_privilege($1, 'public.' || t, 'SELECT') THEN true "
    "ELSE NOT has_table_privilege($1, 'orion_scope.' || t, 'SELECT') END "
    "WHEN to_regclass('public.' || t) IS NULL THEN true "
    "ELSE NOT has_table_privilege($1, 'public.' || t, 'SELECT') END"
)


# --- Cypher -----------------------------------------------------------------


def _check_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return str(run_id)


_SELF_DEFINITION_FIELDS = (
    "s.run_id AS run_id, s.text AS text, s.evidence AS evidence, "
    "s.revises AS revises, s.written_at AS written_at, "
    "s.question_id AS question_id, s.still_stands AS still_stands, "
    "s.change_note AS change_note"
)


def self_definition_for_run_cypher(run_id: str) -> str:
    """THIS run's definition, keyed on run_id -- never "the newest". Reading
    the newest would attribute a previous run's definition to a run that
    died before writing its own, which is exactly the absence the mirror must
    report as absence."""
    rid = _check_run_id(run_id)
    return (
        f"MATCH (s:{LABEL_SELF_DEFINITION}) WHERE s.run_id = '{rid}' "
        f"RETURN {_SELF_DEFINITION_FIELDS} ORDER BY s.written_at DESC LIMIT 1"
    )


LATEST_SELF_DEFINITION_CYPHER = (
    f"MATCH (s:{LABEL_SELF_DEFINITION}) "
    f"RETURN {_SELF_DEFINITION_FIELDS} ORDER BY s.written_at DESC LIMIT 1"
)

SELF_DEFINITION_COUNT_CYPHER = f"MATCH (s:{LABEL_SELF_DEFINITION}) RETURN count(s) AS n"

# Body-only definition queries for anatomy.made_of: exclude self.now nodes so the two
# questions never cross-contaminate priors (missing question_id counts as anatomy.made_of
# unless self.now-only properties s.still_stands / s.change_note are set, or Hub passes
# mirrored self.now run_ids via exclude_run_ids).
def _body_self_definition_where(exclude_run_ids: Sequence[str] = ()) -> str:
    clauses = [
        f"coalesce(s.question_id, '{ANATOMY_QUESTION_ID}') <> '{SELF_NOW_QUESTION_ID}'",
        "s.still_stands IS NULL",
        "s.change_note IS NULL",
    ]
    clean_ids: list[str] = []
    for raw in exclude_run_ids:
        try:
            clean_ids.append(_check_run_id(raw))
        except ValueError:
            continue
    if clean_ids:
        quoted = ", ".join(f"'{rid}'" for rid in clean_ids)
        clauses.append(f"(s.run_id IS NULL OR NOT s.run_id IN [{quoted}])")
    return " AND ".join(clauses)


def latest_body_self_definition_cypher(exclude_run_ids: Sequence[str] = ()) -> str:
    return (
        f"MATCH (s:{LABEL_SELF_DEFINITION}) "
        f"WHERE {_body_self_definition_where(exclude_run_ids)} "
        f"RETURN {_SELF_DEFINITION_FIELDS} ORDER BY s.written_at DESC LIMIT 1"
    )


def body_self_definition_count_cypher(exclude_run_ids: Sequence[str] = ()) -> str:
    return (
        f"MATCH (s:{LABEL_SELF_DEFINITION}) "
        f"WHERE {_body_self_definition_where(exclude_run_ids)} "
        "RETURN count(s) AS n"
    )


LATEST_BODY_SELF_DEFINITION_CYPHER = latest_body_self_definition_cypher()
BODY_SELF_DEFINITION_COUNT_CYPHER = body_self_definition_count_cypher()

_LIVED_ANSWER_FIELDS = ", ".join([
    "a.run_id AS run_id", "a.question_id AS question_id", "a.family AS family",
    "a.text AS text", "a.evidence AS evidence",
    "a.revises AS revises", "a.written_at AS written_at",
    # Voice mirror: one flat property per built habit (FalkorDB stores no map properties).
    *(f"a.{habit_property(n)} AS {habit_property(n)}" for n in HABIT_NAMES),
])


def lived_answer_for_run_cypher(run_id: str) -> str:
    """THIS run's lived answer, keyed on run_id -- never "the newest"."""
    rid = _check_run_id(run_id)
    return (
        f"MATCH (a:{LABEL_LIVED_ANSWER}) WHERE a.run_id = '{rid}' "
        f"RETURN {_LIVED_ANSWER_FIELDS} ORDER BY a.written_at DESC LIMIT 1"
    )


# Live priors on the self line only. Same fields, same liveness rule, same
# limit as the investigation line's LIVE_PRIORS_CYPHER -- one extra WHERE.
LIVE_SELF_PRIORS_CYPHER = (
    f"MATCH (p:{LABEL_PRIOR}) WHERE {_LIVE_WHERE} AND p.line = '{SELF_PRIOR_LINE}' "
    f"RETURN {_PRIOR_FIELDS} LIMIT {LIVE_PRIORS_LIMIT}"
)

# The counts the self prompt states ("YOUR GRAPH HOLDS N LIVE PRIORS") must be
# the self line's, or the prompt says 40 and shows 2.
SELF_COUNTS_CYPHER = (
    f"MATCH (p:{LABEL_PRIOR}) WHERE p.line = '{SELF_PRIOR_LINE}' "
    f"RETURN count(DISTINCT CASE WHEN {_LIVE_WHERE} THEN p.prior_id END) AS live_total, "
    f"count(DISTINCT CASE WHEN {_CLOSED_WHERE} THEN p.prior_id END) AS closed_total"
)


# --- Row -> dataclass -------------------------------------------------------


@dataclass(frozen=True)
class SelfDefinition:
    """One `:SelfDefinition` node, as Orion wrote it."""

    run_id: str
    text: str
    evidence: list[str] = field(default_factory=list)
    revises: str = ""
    written_at: Optional[int] = None
    # Orion's own shorter version, written by the fit hop when `text` runs over
    # SELF_DEFINITION_TEXT_CAP. Empty when the answer fits or the hop failed.
    fit_text: str = ""
    # Which question this node answered: "self.now" or "anatomy.made_of". Empty
    # on pre-split nodes; readers treat empty as "anatomy.made_of".
    question_id: str = ""
    # self.now only: True when Orion marked "what I wrote still stands".
    still_stands: bool = False
    # self.now only: Orion's 1–2 sentence note on what moved and why.
    change_note: str = ""

    @property
    def is_substantive(self) -> bool:
        """Text and at least one evidence ref. Both, or it is not mirrored."""
        return bool(self.text.strip()) and bool(self.evidence)


@dataclass(frozen=True)
class LivedAnswer:
    """One `:LivedAnswer` node, as Orion wrote it."""

    run_id: str
    question_id: str
    family: str
    text: str
    evidence: list[str] = field(default_factory=list)
    revises: str = ""
    written_at: Optional[int] = None
    # Same as SelfDefinition.fit_text.
    fit_text: str = ""
    # Voice mirror: Orion's choice per built habit, read from the node's ``habit_<name>``
    # properties. Only for ``lived.voice``; empty for every other question.
    habits: dict[str, str] = field(default_factory=dict)

    @property
    def is_substantive(self) -> bool:
        """Text and at least one evidence ref. Both, or it is not mirrored."""
        return bool(self.text.strip()) and bool(self.evidence)


@dataclass(frozen=True)
class SelfQuestionMint:
    """One `:SelfQuestionMint` node Orion wrote for a new pool question."""

    run_id: str
    question_id: str
    text: str
    family: str = "lived"
    written_at: Optional[int] = None


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _evidence_list(raw: Any) -> list[str]:
    """FalkorDB returns a list property as a list; a run that wrote a JSON
    string instead is still readable. Anything else is no evidence."""
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("["):
            try:
                raw = json.loads(stripped)
            except ValueError:
                raw = [stripped]
        else:
            raw = [stripped] if stripped else []
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out[:SELF_DEFINITION_EVIDENCE_CAP]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return False


def build_self_definition(row: dict[str, Any]) -> Optional[SelfDefinition]:
    """None for a row with no run_id or (no text and not still_stands). Same rule as
    `build_prior`: inventing either would be re-inference, and the caller logs the drop."""
    run_id = str(row.get("run_id") or "").strip()
    text = str(row.get("text") or "").strip()
    still_stands = _as_bool(row.get("still_stands"))
    if not run_id or (not text and not still_stands):
        return None
    return SelfDefinition(
        run_id=run_id,
        text=text,
        evidence=_evidence_list(row.get("evidence")),
        revises=str(row.get("revises") or "").strip(),
        written_at=_as_int(row.get("written_at")),
        fit_text=str(row.get("fit_text") or "").strip(),
        question_id=str(row.get("question_id") or "").strip(),
        still_stands=still_stands,
        change_note=fit_to_budget(str(row.get("change_note") or "").strip(), SELF_CHANGE_NOTE_CAP),
    )


def self_definition_evidence_cypher(run_id: str) -> str:
    """One row per evidence entry. FalkorDB's default (non-compact) reply
    renders a list property as ONE bracketed string -- confirmed live on run
    282fbb9a08e4 (2026-09-08): eight citations came back as a single
    `[a, b, ...]` string and the mirror counted one. Entries themselves
    contain commas, so splitting the string is not an option; UNWIND is."""
    rid = _check_run_id(run_id)
    return (
        f"MATCH (s:{LABEL_SELF_DEFINITION}) WHERE s.run_id = '{rid}' "
        "WITH s ORDER BY s.written_at DESC LIMIT 1 "
        "UNWIND s.evidence AS e RETURN e"
    )


def _read_evidence_rows(reader: WorldviewReader, run_id: str) -> Optional[list[str]]:
    """The evidence list, one element per row, or None if the query failed."""
    try:
        rows = reader.query(self_definition_evidence_cypher(run_id))
    except (WorldviewUnavailable, ValueError):
        return None
    out: list[str] = []
    for r in rows:
        text = str(r.get("e") or "").strip()
        if text and text not in out:
            out.append(text)
    return out[:SELF_DEFINITION_EVIDENCE_CAP]


class BlankSelfDefinition(LookupError):
    """The run wrote its `:SelfDefinition`, with no text and no `still_stands`."""


def read_self_definition(
    reader: WorldviewReader, run_id: str, *, strict: bool = False
) -> Optional[SelfDefinition]:
    """This run's definition, or None. Never raises by default -- None is the safe default.
    With `strict`, None means only "nothing was written": a graph that did not answer raises, and a
    blank node raises BlankSelfDefinition.

    Evidence is read element-wise with a second query (see
    `self_definition_evidence_cypher`); the stringified list from the first
    query is the fallback when that second read fails."""
    try:
        rows = reader.query(self_definition_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError):  # ValueError: no query was sent, so nothing was read
        if strict:
            raise
        return None
    definition = build_self_definition(rows[0]) if rows else None
    if definition is None:
        if strict and rows:
            raise BlankSelfDefinition(run_id)
        return None
    unwound = _read_evidence_rows(reader, run_id)
    if unwound:
        return replace(definition, evidence=unwound)
    return definition


def read_latest_self_definition(reader: WorldviewReader) -> Optional[SelfDefinition]:
    """The most recent definition Orion has written, for the next run to
    revise. Never raises."""
    try:
        rows = reader.query(LATEST_SELF_DEFINITION_CYPHER)
    except WorldviewUnavailable:
        return None
    return build_self_definition(rows[0]) if rows else None


def read_latest_body_self_definition(
    reader: WorldviewReader, *, exclude_run_ids: Sequence[str] = ()
) -> Optional[SelfDefinition]:
    """The most recent non-``self.now`` definition, for ``anatomy.made_of`` to revise."""
    try:
        rows = reader.query(latest_body_self_definition_cypher(exclude_run_ids))
    except WorldviewUnavailable:
        return None
    return build_self_definition(rows[0]) if rows else None


def read_body_self_definition_count(
    reader: WorldviewReader, *, exclude_run_ids: Sequence[str] = ()
) -> Optional[int]:
    """How many non-``self.now`` definitions exist, or None if the graph did not answer."""
    try:
        rows = reader.query(body_self_definition_count_cypher(exclude_run_ids))
    except WorldviewUnavailable:
        return None
    return _as_int((rows[0] if rows else {}).get("n")) or 0


def build_lived_answer(row: dict[str, Any]) -> Optional[LivedAnswer]:
    """None for a row with no run_id, question_id, or text."""
    run_id = str(row.get("run_id") or "").strip()
    question_id = str(row.get("question_id") or "").strip()
    text = str(row.get("text") or "").strip()
    if not run_id or not question_id or not text:
        return None
    return LivedAnswer(
        run_id=run_id,
        question_id=question_id,
        family=str(row.get("family") or "lived").strip() or "lived",
        text=text,
        evidence=_evidence_list(row.get("evidence")),
        revises=str(row.get("revises") or "").strip(),
        written_at=_as_int(row.get("written_at")),
        fit_text=str(row.get("fit_text") or "").strip(),
        habits=normalize_choices(row) if is_voice_question(question_id) else {},
    )


def lived_answer_evidence_cypher(run_id: str, question_id: Optional[str] = None) -> str:
    """One row per evidence entry. Same FalkorDB list-string issue as SelfDefinition.
    `question_id` narrows to one answer when a run wrote several."""
    rid = _check_run_id(run_id)
    where = f"a.run_id = '{rid}'"
    if question_id is not None:
        qid = valid_question_id(question_id)
        if qid is None:
            raise ValueError(f"refusing to build Cypher for question_id {question_id!r}")
        where += f" AND a.question_id = '{qid}'"
    return (
        f"MATCH (a:{LABEL_LIVED_ANSWER}) WHERE {where} "
        "WITH a ORDER BY a.written_at DESC LIMIT 1 "
        "UNWIND a.evidence AS e RETURN e"
    )


def _read_lived_evidence_rows(
    reader: WorldviewReader, run_id: str, *, question_id: Optional[str] = None
) -> Optional[list[str]]:
    try:
        rows = reader.query(lived_answer_evidence_cypher(run_id, question_id))
    except (WorldviewUnavailable, ValueError):
        return None
    out: list[str] = []
    for r in rows:
        text = str(r.get("e") or "").strip()
        if text and text not in out:
            out.append(text)
    return out[:SELF_DEFINITION_EVIDENCE_CAP]


def read_lived_answer(reader: WorldviewReader, run_id: str) -> Optional[LivedAnswer]:
    """This run's lived answer, or None. Never raises."""
    try:
        rows = reader.query(lived_answer_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError):
        return None
    answer = build_lived_answer(rows[0]) if rows else None
    if answer is None:
        return None
    unwound = _read_lived_evidence_rows(reader, run_id)
    if unwound:
        return replace(answer, evidence=unwound)
    return answer


# --- the LivedAnswer write template, and "the current answer" per question ---
#
# ONE template, two prompts. The self-inquiry prompt teaches it for the drawn
# question; the investigation kickoff shows it per open lived question, so an
# investigation whose findings bear on one can revise its answer. Before this,
# the self-inquiry MERGE was the only write path and an answer changed only
# when `pick_question` happened to re-draw its question (live 2026-10-09:
# `lived.her_team_unnamed` sat four days stale while the journal knew).
#
# Keyed on (run_id, question_id), not run_id alone: an investigation may
# revise several answers in one sitting, and run_id alone would fold them into
# one node. A self-inquiry run writes one question, so the key is equivalent
# there, and an older node (run_id key, question_id SET) still matches.

LIVED_REVISES_PLACEHOLDER = "<the run_id of the answer you are revising, or empty>"
LIVED_OPEN_QUESTIONS_CAP = 5
LIVED_CURRENT_ANSWERS_LIMIT = 500
_QUESTION_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,120}$")


@dataclass(frozen=True)
class OpenLivedQuestion:
    """An open lived question and the answer it holds now (None: unanswered)."""

    question_id: str
    text: str
    current: Optional["LivedAnswer"] = None


def valid_question_id(question_id: Any) -> Optional[str]:
    """The id when it is safe to splice into Cypher, else None."""
    text = str(question_id or "").strip()
    return text if _QUESTION_ID_RE.match(text) else None


def lived_answer_merge_lines(
    *,
    question_id: str,
    revises: str = "",
    run_id: str = "<RUN_ID>",
    text: str = "<your answer, in your own words>",
    evidence: str = '["journal_entries:1", "dreams: 17 rows, last 2026-09-06", "..."]',
    habits: Iterable[str] = (),
) -> list[str]:
    """The `:LivedAnswer` MERGE, one clause per line. `revises` is filled in
    when the caller knows the current answer's run_id -- Orion copying it off a
    different line of the prompt is how the 2026-10-09 answer revised a
    10-01 answer instead of the 10-04 one. `habits` (voice question only) adds
    one optional ``a.habit_<name>`` line per habit, with the four allowed values."""
    habit_lines = [
        f'  a.{habit_property(name)} = "<{"|".join(CHOICE_VALUES)}>",' for name in habits
    ]
    return [
        f'MERGE (a:{LABEL_LIVED_ANSWER} {{run_id: "{run_id}", question_id: "{question_id}"}})',
        "SET",
        '  a.family = "lived",',
        f'  a.text = "{text}",',
        f"  a.evidence = {evidence},",
        f'  a.revises = "{revises or LIVED_REVISES_PLACEHOLDER}",',
        *habit_lines,
        "  a.written_at = timestamp()",
    ]


def lived_answer_merge_cypher(**kwargs: Any) -> str:
    """The same MERGE on one line, for a `redis-cli ... GRAPH.QUERY` argument."""
    return " ".join(line.strip() for line in lived_answer_merge_lines(**kwargs))


def current_lived_answers_cypher(question_ids: list[str]) -> str:
    """Every answer to these questions, newest first. Ids are validated; an
    invalid one is dropped rather than spliced."""
    ids = [q for q in (valid_question_id(x) for x in question_ids) if q]
    if not ids:
        raise ValueError("no valid question ids")
    quoted = ", ".join(f"'{q}'" for q in ids)
    return (
        f"MATCH (a:{LABEL_LIVED_ANSWER}) WHERE a.question_id IN [{quoted}] "
        f"RETURN {_LIVED_ANSWER_FIELDS} ORDER BY a.written_at DESC "
        f"LIMIT {LIVED_CURRENT_ANSWERS_LIMIT}"
    )


def newest_answer_per_question(
    answers: Iterable[LivedAnswer], *, require_evidence: bool = False,
) -> dict[str, LivedAnswer]:
    """question_id -> Orion's current answer. The ONE rule for "current" (#3396).

    Newest by `(written_at, run_id)`; an answer with no `written_at` sorts as
    oldest on purpose (`written_at or 0`). `require_evidence=False` is the
    curiosity prompt's rule: the newest answer of any kind, because that is the
    node a new answer revises. `require_evidence=True` is the rule everywhere
    else (reading resonance; the mirror and its readers already skip
    evidence-less drafts): the newest answer WITH evidence. A question whose
    answers are all drafts has no current answer there -- the same as chat,
    which reads the mirror and sees nothing for it (Juniper, 2026-11-16: an
    answer with no evidence does not count as current outside the curiosity
    prompt). History readers (novelty corpus, run story, footprint) must not
    call this."""
    ordered = sorted(answers, key=lambda a: (a.written_at or 0, a.run_id), reverse=True)
    out: dict[str, LivedAnswer] = {}
    for answer in ordered:
        if require_evidence and not answer.evidence:
            continue
        out.setdefault(answer.question_id, answer)
    return out


def read_current_lived_answers(
    reader: WorldviewReader,
    question_ids: list[str],
    *,
    exclude_run_id: str = "",
) -> Optional[dict[str, LivedAnswer]]:
    """question_id -> its MOST RECENT `:LivedAnswer` in the graph, draft or
    not. This is the answer a new one revises. The mirror table is not the
    source: it skips evidence-less drafts, so it named the 10-01 answer as the
    latest when a 10-04 draft existed. None when the graph could not answer."""
    try:
        cypher = current_lived_answers_cypher(question_ids)
    except ValueError:
        return {}
    try:
        rows = reader.query(cypher)
    except WorldviewUnavailable:
        return None
    built = [a for a in (build_lived_answer(r) for r in rows) if a is not None]
    # Sorted in the helper as well as in Cypher: a node with no written_at
    # sorts unpredictably in FalkorDB, and "newest" must not depend on read order.
    return newest_answer_per_question(
        a for a in built if not (exclude_run_id and a.run_id == exclude_run_id)
    )


def lived_answers_for_run_cypher(run_id: str) -> str:
    """Every `:LivedAnswer` this run wrote -- an investigation may write several."""
    rid = _check_run_id(run_id)
    return (
        f"MATCH (a:{LABEL_LIVED_ANSWER}) WHERE a.run_id = '{rid}' "
        f"RETURN {_LIVED_ANSWER_FIELDS} ORDER BY a.written_at DESC "
        f"LIMIT {LIVED_OPEN_QUESTIONS_CAP * 4}"
    )


def read_lived_answers_for_run(reader: WorldviewReader, run_id: str) -> list[LivedAnswer]:
    """One answer per question this run wrote, newest write wins, evidence
    read with UNWIND (see `lived_answer_evidence_cypher`). Never raises."""
    try:
        rows = reader.query(lived_answers_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError):
        return []
    seen: dict[str, LivedAnswer] = {}
    for answer in (build_lived_answer(r) for r in rows):
        if answer is not None:
            seen.setdefault(answer.question_id, answer)
    out: list[LivedAnswer] = []
    for answer in seen.values():
        unwound = _read_lived_evidence_rows(reader, run_id, question_id=answer.question_id)
        if unwound:
            answer = replace(answer, evidence=unwound)
        out.append(answer)
    return out


# `question` is read beside `text` because hand-written Cypher has keyed the words
# under `question` (two live mints, #3592); mint_text picks the first non-blank.
_SELF_QUESTION_MINT_FIELDS = (
    "m.run_id AS run_id, m.question_id AS question_id, m.text AS text, "
    "m.question AS question, m.family AS family, m.written_at AS written_at"
)


def mint_text(row: dict[str, Any]) -> str:
    """The mint's words: `text`, else `question` (#3592). Blank when neither has any."""
    for key in ("text", "question"):
        value = str(row.get(key) or "").strip()
        if value:
            return value
    return ""


def self_question_mint_drop_reason(row: dict[str, Any]) -> Optional[str]:
    """Why a mint row cannot become a question, or None when it can."""
    missing = [k for k in ("run_id", "question_id") if not str(row.get(k) or "").strip()]
    if not mint_text(row):
        missing.append("text")
    return "missing_" + "_".join(missing) if missing else None


def self_question_mints_for_run_cypher(run_id: str) -> str:
    """Every mint node Orion wrote during this run."""
    rid = _check_run_id(run_id)
    return (
        f"MATCH (m:{LABEL_SELF_QUESTION_MINT}) WHERE m.run_id = '{rid}' "
        f"RETURN {_SELF_QUESTION_MINT_FIELDS}"
    )


def build_self_question_mint(row: dict[str, Any]) -> Optional[SelfQuestionMint]:
    if self_question_mint_drop_reason(row):
        return None
    run_id = str(row.get("run_id") or "").strip()
    question_id = str(row.get("question_id") or "").strip()
    text = mint_text(row)
    family = str(row.get("family") or "lived").strip() or "lived"
    if family not in {"lived", "anatomy"}:
        family = "lived"
    return SelfQuestionMint(
        run_id=run_id,
        question_id=question_id,
        text=fit_to_budget(text, SELF_DEFINITION_TEXT_CAP),
        family=family,
        written_at=_as_int(row.get("written_at")),
    )


def read_self_question_mints(reader: WorldviewReader, run_id: str) -> list[SelfQuestionMint]:
    """Mint nodes for this run. Never raises."""
    try:
        rows = reader.query(self_question_mints_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError):
        return []
    out: list[SelfQuestionMint] = []
    for row in rows:
        mint = build_self_question_mint(row)
        if mint is not None:
            out.append(mint)
            continue
        # Never a silent drop (#3592): a mint Orion wrote that does not reach the pool is named.
        logger.warning(
            "curiosity_self_question_mint_dropped run=%s question_id=%r reason=%s",
            run_id, row.get("question_id"), self_question_mint_drop_reason(row),
        )
    return out


def read_self_definition_count(reader: WorldviewReader) -> Optional[int]:
    """How many definitions exist, or None if the graph did not answer."""
    try:
        rows = reader.query(SELF_DEFINITION_COUNT_CYPHER)
    except WorldviewUnavailable:
        return None
    return _as_int((rows[0] if rows else {}).get("n")) or 0


# --- the mirror into self_concept_history ------------------------------------


def worldview_evidence_ref(run_id: str) -> str:
    """The evidence ref that points back at the node itself."""
    return f"worldview:{LABEL_SELF_DEFINITION}:{run_id}"


def lived_worldview_evidence_ref(run_id: str) -> str:
    """The evidence ref that points back at the lived-answer node itself."""
    return f"worldview:{LABEL_LIVED_ANSWER}:{run_id}"


def lived_concept_id(question_id: str) -> str:
    """The self_concept_history namespace for one drawn lived question.

    Surface showing questions (``showing.chat``, ``showing.prime``) store under
    ``self:showing:<surface>`` (spec 2026-12-17, part 4, Patch 2); all other lived questions store
    under ``self:lived:<question_id>``."""
    from orion.curiosity.self_showing import showing_concept_id

    showing = showing_concept_id(question_id)
    if showing is not None:
        return showing
    return f"self:lived:{question_id}"


def needs_fit(answer: "SelfDefinition | LivedAnswer | None") -> bool:
    """True when the answer runs over the reading budget and has no fit yet."""
    return (
        answer is not None
        and len(answer.text.strip()) > SELF_DEFINITION_TEXT_CAP
        and not answer.fit_text.strip()
    )


# A fit shorter than this is not the answer made shorter, it is a different,
# emptier answer ("Done." / "I am Orion."). Refused; the full text stands.
FIT_MIN_CHARS = 300


# Share of the fit's content words that must appear in the original answer. A
# rewrite reuses the answer's own words; a reply that mostly doesn't is new
# content (recall leaking in, or a different answer), not a fit.
FIT_MIN_WORD_OVERLAP = 0.5
_WORD = re.compile(r"[A-Za-z0-9_']{4,}")
# A lead-in line the model adds about the reply itself ("Here is the
# rewritten answer:", "# Rewritten", "Rewritten (1180 chars):").
_FIT_LEAD_IN = re.compile(r"^\s*(?:#+\s.*|[^\n]{0,80}:\s*)\n+")


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text or "")}


def accept_fit_text(raw: str, original: str) -> str:
    """The fit hop's reply as a usable fit, or "" to refuse it.

    Refused: empty or error text, a reply under FIT_MIN_CHARS, and a reply
    whose words are mostly not the original's (never mirrored as Orion's
    words). A leading meta line is dropped first. A reply still over budget is
    kept, cut at a sentence: it is the model's own shorter version."""
    from orion.cognition.cortex_payload_extract import looks_like_error_text

    text = str(raw or "").strip()
    text = _FIT_LEAD_IN.sub("", text, count=1).strip().strip('"').strip()
    if len(text) < FIT_MIN_CHARS or looks_like_error_text(text):
        return ""
    words = _content_words(text)
    if not words or len(words & _content_words(original)) / len(words) < FIT_MIN_WORD_OVERLAP:
        return ""
    return fit_to_budget(text, SELF_DEFINITION_TEXT_CAP)


def fit_source_hash(text: str) -> str:
    """Ties a stored fit to the exact answer it was written from: a retried
    turn that rewrites the answer must not inherit the old answer's fit."""
    return hashlib.sha1(str(text or "").strip().encode("utf-8")).hexdigest()[:16]


def mirrored_content(answer: "SelfDefinition | LivedAnswer") -> str:
    """What the self_concept_history row holds: Orion's fitted version when the
    fit hop wrote one, else the full text. Never a blind cut. The full text
    always stays on the graph node; readers apply the budget themselves."""
    fit = answer.fit_text.strip()
    if fit:
        return fit_to_budget(fit, SELF_DEFINITION_TEXT_CAP)
    return answer.text.strip()


def with_fit_text(answer, fit_text: str):
    """A copy of the answer carrying the fit hop's text."""
    return replace(answer, fit_text=str(fit_text or "").strip())


def normalize_definition_text(text: str) -> str:
    """Whitespace-only comparison for a re-test. Spacing is not a move."""
    return " ".join(str(text or "").split())


def shows_previous_definition(*, graph_enabled: bool, family: str) -> bool:
    """True when the prompt renders the previous self-definition.

    Lived questions render a lived prior instead. Hub's lineage uses this
    same predicate, so the stored run id is the section the prompt built.
    """
    return bool(graph_enabled) and family != "lived"


def rendered_definition_run_id(
    latest: Optional[SelfDefinition], *, shows_definition: bool
) -> Optional[str]:
    """The run id `_previous_section` put in the prompt, or None when that section was not shown."""
    if not shows_definition or latest is None:
        return None
    run_id = str(latest.run_id or "").strip()
    return run_id or None


def _same_shown_definition(content: str, prior_content: str) -> bool:
    """Whitespace is not a move. Neither is a fit that only applies the character cap.

    The stored row is sometimes the full text and sometimes that text cut at
    SELF_DEFINITION_TEXT_CAP. Comparing both sides after the same cut keeps
    that pair unchanged. A rewrite whose words differ still moves. Issue #5414.
    """
    if normalize_definition_text(content) == normalize_definition_text(prior_content):
        return True
    capped_now = normalize_definition_text(fit_to_budget(content, SELF_DEFINITION_TEXT_CAP))
    capped_prior = normalize_definition_text(fit_to_budget(prior_content, SELF_DEFINITION_TEXT_CAP))
    return bool(capped_now) and capped_now == capped_prior


def definition_retest(
    *,
    content: str,
    rendered_run_id: Optional[str],
    prior_exists: bool,
    prior_content: Optional[str],
    prior_entry_id_override: Optional[str] = None,
) -> tuple[Optional[str], str]:
    """(prior_entry_id, retest_outcome) measured from the prompt, never from the model's `revises`.

    A rendered run that was never mirrored is no_prior and the edge stays NULL.
    No rendered run is the same outcome. A row that exists whose text could not
    be read is unreadable, and the edge stays so the link is not dropped."""
    rendered = str(rendered_run_id or "").strip()
    if not rendered or not prior_exists:
        return None, "no_prior"
    prior_entry_id = prior_entry_id_override or f"self-definition:{rendered}"
    if prior_content is None:
        return prior_entry_id, "unreadable"
    if _same_shown_definition(content, prior_content):
        return prior_entry_id, "unchanged"
    return prior_entry_id, "moved"


def split_change_note(upto_version: Optional[int]) -> str:
    """Code-written change_note on the first ``self.now`` version (the split, spec part 1)."""
    if upto_version is not None:
        return f'first answer to a new question; versions up to {upto_version} answered "{STANDING_QUESTION}"'
    return f'first answer to a new question; earlier versions answered "{STANDING_QUESTION}"'


@dataclass(frozen=True)
class SelfNowDecision:
    """Hub's structural decision for one ``self.now`` ``:SelfDefinition`` before cite checks."""

    publish: bool
    #: True when the sitting reaffirmed the standing row (unchanged): Hub stamps reaffirmed_at
    #: on ``prior_entry_id`` in place instead of appending a photocopy version (issue #5527).
    reaffirm_in_place: bool = False
    content: str = ""
    prior_entry_id: Optional[str] = None
    retest_outcome: Optional[str] = None
    change_note: str = ""
    change_note_by: Optional[str] = None
    requires_independent_cite: bool = False
    disagreement: bool = False
    refusal_reason: str = ""
    next_sitting_note: str = ""


def decide_self_now_publish(
    definition: SelfDefinition,
    *,
    rendered_prior_entry_id: Optional[str],
    prior_exists: bool,
    prior_content: Optional[str],
    split_upto_version: Optional[int] = None,
) -> SelfNowDecision:
    """Implement spec part 3's 4-row ``still_stands`` / text table plus the part 1 split.

    Hub always decides ``retest_outcome`` by comparing texts with spacing ignored; Orion's
    ``still_stands`` only tells Hub whether the earlier text stands when no new text was written.
    An ``unchanged`` outcome sets ``reaffirm_in_place=True`` so Hub stamps ``reaffirmed_at`` on
    ``prior_entry_id`` instead of minting a photocopy ``self:definition`` version (issue #5527).
    Every newly appended ``self.now`` row carries a non-empty ``change_note`` and
    ``change_note_by`` ("orion" or "hub") so code-written notes are structurally distinct from
    Orion's own sentences.
    """
    prior_id = str(rendered_prior_entry_id or "").strip() or None
    new_text = mirrored_content(definition)
    note_from_orion = fit_to_budget(definition.change_note.strip(), SELF_CHANGE_NOTE_CAP)

    # Case A: first self.now version (the split) or no prior self.now row exists.
    if not prior_id or not prior_exists:
        if definition.still_stands and not new_text:
            return SelfNowDecision(
                publish=False,
                refusal_reason="still_stands_without_prior",
                next_sitting_note=(
                    "Your last sitting marked still_stands=true with empty text, but there is no "
                    "earlier answer to this question to carry forward. Write your answer in s.text."
                ),
            )
        if not new_text:
            return SelfNowDecision(
                publish=False,
                refusal_reason="empty_text",
                next_sitting_note="Your last sitting wrote empty text, so nothing was stored.",
            )
        return SelfNowDecision(
            publish=True,
            content=new_text,
            prior_entry_id=None,
            retest_outcome="no_prior",
            change_note=split_change_note(split_upto_version),
            change_note_by="hub",
            requires_independent_cite=True,
        )

    # Case B1: prior self.now row exists, but its text could not be read.
    if prior_content is None:
        if definition.still_stands and not new_text:
            return SelfNowDecision(
                publish=False,
                refusal_reason="prior_unreadable",
                next_sitting_note=(
                    "Your last sitting marked still_stands=true with empty text, and Hub could not "
                    "read the earlier version to verify and reaffirm it. The earlier version stayed current."
                ),
            )
        if not new_text:
            return SelfNowDecision(
                publish=False,
                refusal_reason="empty_text",
                next_sitting_note="Your last sitting wrote empty text, so nothing was stored.",
            )
        return SelfNowDecision(
            publish=True,
            content=new_text,
            prior_entry_id=prior_id,
            retest_outcome="unreadable",
            change_note=note_from_orion or "revised (prior text unreadable)",
            change_note_by="orion" if note_from_orion else "hub",
            requires_independent_cite=True,
        )

    # Case B2: prior self.now row exists and is readable (the 4-row table in spec part 3).
    # Row 1: still_stands=True and no new text -> stamp existing row in place; unchanged; no cite needed.
    if definition.still_stands and not new_text:
        return SelfNowDecision(
            publish=True,
            reaffirm_in_place=True,
            content=prior_content.strip(),
            prior_entry_id=prior_id,
            retest_outcome="unchanged",
            change_note=note_from_orion or "unchanged",
            change_note_by="orion" if note_from_orion else "hub",
            requires_independent_cite=False,
        )

    if not new_text:
        return SelfNowDecision(
            publish=False,
            refusal_reason="empty_text",
            next_sitting_note="Your last sitting wrote empty text, so nothing was stored.",
        )

    # Row 3: new text is the same as the earlier text -> stamp existing row in place; unchanged; no cite needed.
    if _same_shown_definition(new_text, prior_content):
        return SelfNowDecision(
            publish=True,
            reaffirm_in_place=True,
            content=new_text,
            prior_entry_id=prior_id,
            retest_outcome="unchanged",
            change_note=note_from_orion or "unchanged",
            change_note_by="orion" if note_from_orion else "hub",
            requires_independent_cite=False,
        )

    # Row 4: still_stands=True AND new text differs -> written words win, under moved rules; log disagreement.
    if definition.still_stands:
        return SelfNowDecision(
            publish=True,
            content=new_text,
            prior_entry_id=prior_id,
            retest_outcome="moved",
            change_note=note_from_orion or "moved",
            change_note_by="orion" if note_from_orion else "hub",
            requires_independent_cite=True,
            disagreement=True,
            next_sitting_note=(
                "In your last sitting you set still_stands=true and also wrote new text that "
                "differed from the earlier version. Hub kept the new words under the rules for "
                "a moved version."
            ),
        )

    # Row 2: new text that differs -> moved; requires independent cite.
    return SelfNowDecision(
        publish=True,
        content=new_text,
        prior_entry_id=prior_id,
        retest_outcome="moved",
        change_note=note_from_orion or "moved",
        change_note_by="orion" if note_from_orion else "hub",
        requires_independent_cite=True,
    )


def build_self_definition_history_write(
    definition: Optional[SelfDefinition],
    *,
    version: int,
    prior_entry_id: Optional[str] = None,
    retest_outcome: Optional[str] = None,
    concept_id: str = SELF_CONCEPT_ID,
    entry_id: Optional[str] = None,
    content_override: Optional[str] = None,
    evidence_override: Optional[Iterable[str]] = None,
    change_note: Optional[str] = None,
    change_note_by: Optional[str] = None,
    allow_empty_evidence: bool = False,
) -> Optional[SelfConceptHistoryV1]:
    """The append-only row, or None when there is nothing substantive to
    append. `None` is a refusal, not an error: the caller logs which."""
    if definition is None:
        return None
    content = (
        str(content_override).strip()
        if content_override is not None
        else mirrored_content(definition)
    )
    raw_evidence = (
        list(evidence_override)
        if evidence_override is not None
        else list(definition.evidence)
    )
    if not content:
        return None
    if not allow_empty_evidence and not raw_evidence:
        return None
    evidence = list(raw_evidence)
    own_ref = worldview_evidence_ref(definition.run_id)
    if own_ref not in evidence:
        evidence.append(own_ref)
    resolved_entry_id = (
        entry_id
        or (
            f"self-body:{definition.run_id}"
            if concept_id == SELF_BODY_CONCEPT_ID
            else f"self-definition:{definition.run_id}"
        )
    )
    return SelfConceptHistoryV1(
        # Keyed on the run, not a fresh uuid: the durable finish event can be
        # re-delivered (runner restart) and the in-process fallback can race a
        # late dispatch. sql-writer upserts on the primary key, so a second
        # fire for the same run updates one row instead of appending twice.
        entry_id=resolved_entry_id,
        concept_id=concept_id,
        version=max(1, int(version)),
        content=content,
        evidence_refs=evidence[: SELF_DEFINITION_EVIDENCE_CAP + 1],
        produced_by=SELF_DEFINITION_PRODUCER,
        prior_entry_id=prior_entry_id,
        retest_outcome=retest_outcome,
        change_note=change_note,
        change_note_by=change_note_by,
    )


def self_definition_from_detail(detail: dict[str, Any] | None) -> Optional[SelfDefinition]:
    """Rebuild a definition from a durable-run `finish` detail dict (the
    runner carries the node's fields across the bus, bounded)."""
    raw = (detail or {}).get("self_definition")
    if not isinstance(raw, dict):
        return None
    return build_self_definition(raw)


def self_definition_to_detail(definition: Optional[SelfDefinition]) -> Optional[dict[str, Any]]:
    if definition is None:
        return None
    out: dict[str, Any] = {
        "run_id": definition.run_id,
        "text": definition.text,
        "evidence": list(definition.evidence),
        "revises": definition.revises,
        "written_at": definition.written_at,
        "fit_text": definition.fit_text,
    }
    if definition.question_id:
        out["question_id"] = definition.question_id
    if definition.still_stands:
        out["still_stands"] = True
    if definition.change_note:
        out["change_note"] = definition.change_note
    return out


def build_lived_answer_history_write(
    answer: Optional[LivedAnswer], *, version: int = 1, per_question: bool = False
) -> Optional[SelfConceptHistoryV1]:
    """The append-only row, or None when there is nothing substantive to append.

    `per_question=True` for an investigation run, which may answer several
    questions: the entry id then carries the question so the rows do not
    collide. A self-inquiry run answers one, and keeps its historical id."""
    if answer is None or not answer.is_substantive:
        return None
    evidence = list(answer.evidence)
    own_ref = lived_worldview_evidence_ref(answer.run_id)
    if own_ref not in evidence:
        evidence.append(own_ref)
    from orion.curiosity.self_showing import (
        SHOWING_READOUT_REF_PREFIX,
        is_showing_question,
        showing_surface,
    )

    if is_showing_question(answer.question_id):
        surface = showing_surface(answer.question_id) or answer.question_id
        entry_id = f"self-showing:{answer.run_id}"
        if per_question:
            entry_id += f":{surface}"
    else:
        entry_id = f"self-lived:{answer.run_id}"
        if per_question:
            entry_id += f":{answer.question_id}"
    refs = evidence[: SELF_DEFINITION_EVIDENCE_CAP + 1]
    if is_voice_question(answer.question_id):
        # Orion's own citations keep the usual cap (24, as every lived answer read from the graph);
        # the derived refs go AFTER it and are never cut, and never push a citation out (Orion on
        # #4325, round 2 Q7): the answer's own worldview ref, the run's voice_readout ref, and one
        # ref per built habit (the node's habit properties are the one record of the choice).
        derived_prefixes = (HABIT_REF_PREFIX, READOUT_REF_PREFIX)
        cited = [r for r in evidence if r != own_ref and not str(r).startswith(derived_prefixes)]
        readout = [r for r in evidence if str(r).startswith(READOUT_REF_PREFIX)]
        refs = cited[:SELF_DEFINITION_EVIDENCE_CAP] + [own_ref] + readout + choice_refs(answer.habits)
    elif is_showing_question(answer.question_id):
        # Match voice parity: keep Orion's own citations up to the 24-cite cap, and place own_ref
        # plus showing_readout:<run_id> after the cap so they are never truncated.
        cited = [r for r in evidence if r != own_ref and not str(r).startswith(SHOWING_READOUT_REF_PREFIX)]
        readout = [r for r in evidence if str(r).startswith(SHOWING_READOUT_REF_PREFIX)]
        refs = cited[:SELF_DEFINITION_EVIDENCE_CAP] + [own_ref] + readout
    return SelfConceptHistoryV1(
        entry_id=entry_id,
        concept_id=lived_concept_id(answer.question_id),
        version=max(1, int(version)),
        content=mirrored_content(answer),
        evidence_refs=refs,
        produced_by=SELF_DEFINITION_PRODUCER,
    )


def lived_answer_from_detail(detail: dict[str, Any] | None) -> Optional[LivedAnswer]:
    raw = (detail or {}).get("lived_answer")
    if not isinstance(raw, dict):
        return None
    return build_lived_answer(raw)


def lived_answer_to_detail(answer: Optional[LivedAnswer]) -> Optional[dict[str, Any]]:
    if answer is None:
        return None
    return {
        "run_id": answer.run_id,
        "question_id": answer.question_id,
        "family": answer.family,
        "text": answer.text,
        "evidence": list(answer.evidence),
        "revises": answer.revises,
        "written_at": answer.written_at,
        "fit_text": answer.fit_text,
        **{habit_property(name): value for name, value in answer.habits.items()},
    }


# --- the lived gist ----------------------------------------------------------
#
# Spec: docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, sections 1-2c.
# After Orion answers a pinned lived question, Orion also writes a short version (the gist, one or
# two sentences), then checks in a second short reply that the gist claims nothing the answer does
# not say. A gist is its own self_concept_history row in its own lineage, `self:lived_gist:<qid>`,
# tied to the answer row it speaks for by an evidence ref. Code never writes or cuts a gist: a
# reply that fails a check is refused and nothing is shown for that answer.

SELF_GIST_TAG = "curiosity_self_gist"
SELF_GIST_CHECK_TAG = "curiosity_self_gist_check"
LIVED_GIST_CONCEPT_PREFIX = "self:lived_gist:"
LABEL_LIVED_GIST_RETIRE = "LivedGistRetire"

# Juniper, 2026-12-02 (#4301 question 3): accept 30 to 200 characters, refuse the rest. Never cut.
GIST_MIN_CHARS = 30
GIST_MAX_CHARS = 200

# Fixed evidence-ref prefixes Hub writes on gist rows. Readers parse these, never free text.
GIST_ANSWER_REF_PREFIX = "self_concept_history:"
GIST_RETIRES_REF_PREFIX = "retires:self_concept_history:"
GIST_WRITTEN_BY_REF_PREFIX = "written_by:"
GIST_FROM_REF_PREFIX = "gist_from:"
# The check hop's outcome on a stored gist: "check:no" (the writer's text passed as written) or
# "check:corrected" (the check hop rewrote it; that text was not checked a second time).
GIST_CHECK_REF_PREFIX = "check:"
GIST_CHECK_OUTCOMES = ("no", "corrected")
# Where a stored gist came from: the run's own answer, the one-per-run catch-up, the one-time
# backfill script, or Orion's retire-and-replace.
GIST_ORIGINS = ("own", "catch_up", "backfill", "retire")

# The pairing states the reader reports per question (spec section 3).
GIST_STATE_CURRENT = "current"
GIST_STATE_MISSING = "missing"
GIST_STATE_STALE = "stale"
GIST_STATE_RETIRED = "retired"


def lived_gist_concept_id(question_id: str) -> str:
    """The self_concept_history lineage of one pinned question's gists (and retires)."""
    return f"{LIVED_GIST_CONCEPT_PREFIX}{question_id}"


def lived_answer_entry_id(run_id: str, question_id: str, *, per_question: bool = False) -> str:
    """The entry id `build_lived_answer_history_write` gives a run's answer row."""
    return f"self-lived:{run_id}" + (f":{question_id}" if per_question else "")


def lived_gist_entry_id(run_id: str, question_id: str, *, per_question: bool = False) -> str:
    """The gist row's entry id: same per-question rule as the answer row it belongs to. A catch-up
    or retire gist always carries the question (it is never the run's own answer)."""
    return f"self-lived-gist:{run_id}" + (f":{question_id}" if per_question else "")


def backfill_gist_entry_id(day: str, question_id: str) -> str:
    """`self-lived-gist:backfill-<date>:<question_id>` (spec section 1)."""
    return f"self-lived-gist:backfill-{day}:{question_id}"


def accept_gist_text(raw: str, original: str) -> str:
    """The gist hop's reply as a usable gist, or "" to refuse it. Never cuts.

    A leading meta line ("Here is the short version:") and wrapping quotes are dropped, and lines
    are joined with a space. Refused: empty or error text, under GIST_MIN_CHARS or over
    GIST_MAX_CHARS, and a reply where fewer than half its content words appear in ``original``.
    This only catches shape. It cannot see a dropped "not" or a changed claim: the check hop
    (`resolve_gist_check`) asks Orion that."""
    from orion.cognition.cortex_payload_extract import looks_like_error_text

    text = str(raw or "").strip()
    lead = _FIT_LEAD_IN.match(text)
    if lead is not None:
        # A meta line ("Here is my short version:") is dropped. A first line that uses the
        # answer's own words is Orion's text, not a lead-in: refuse rather than drop it.
        lead_words = _content_words(lead.group(0))
        if lead_words and len(lead_words & _content_words(original)) / len(lead_words) > 0.5:
            return ""
        text = text[lead.end():].strip()
    text = " ".join(part.strip() for part in text.splitlines() if part.strip())
    # Only a matching pair of wrapping quotes is removed; a lone quote is Orion's text.
    for left, right in (('"', '"'), ("“", "”")):
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            text = text[1:-1].strip()
            break
    if not text or looks_like_error_text(text):
        return ""
    if len(text) < GIST_MIN_CHARS or len(text) > GIST_MAX_CHARS:
        return ""
    words = _content_words(text)
    if not words or len(words & _content_words(original)) / len(words) < FIT_MIN_WORD_OVERLAP:
        return ""
    return text


_CHECK_FIRST_LINE = re.compile(r"^[\s*_`>#-]*(yes|no)\b[\s*_`.,:;!-]*", re.IGNORECASE)
# A label before a correction ("Corrected:", "Short version: ..."). The correction must be the
# short version alone, so a labelled reply is refused rather than stored with its label.
_CHECK_LABEL = re.compile(r"^\s*[A-Za-z][A-Za-z ]{0,39}:")


def parse_gist_check(raw: str) -> tuple[str, str]:
    """The check hop's reply as ``(verdict, rest)``. ``verdict`` is "yes", "no" or "" (unparsed).

    The first non-empty line must be yes or no (markdown and trailing punctuation allowed). That is
    a fixed two-value reply format, not a word list over meaning. ``rest`` is the lines AFTER the
    first: on "yes" they hold the corrected short version. Anything else on the first line is
    commentary and never becomes part of a correction."""
    text = str(raw or "").strip()
    if not text:
        return "", ""
    first, _, tail = text.partition("\n")
    m = _CHECK_FIRST_LINE.match(first)
    if m is None:
        return "", ""
    return m.group(1).lower(), tail.strip()


def resolve_gist_check(raw: str, *, answer: str, gist: str) -> tuple[str, str]:
    """``(outcome, accepted_gist)`` from the check hop's reply.

    ``no`` -> ("no", gist). ``yes`` with a correction that passes `accept_gist_text` ->
    ("corrected", correction), accepted without a second check (one round, so the hop is bounded).
    ``yes`` with no usable correction -> ("refused", ""). Anything else -> ("unparsed", "")."""
    verdict, rest = parse_gist_check(raw)
    if verdict == "no":
        return "no", gist
    if verdict == "yes":
        labelled = bool(rest) and _CHECK_LABEL.match(rest.splitlines()[0]) is not None
        corrected = accept_gist_text(rest, answer) if rest and not labelled else ""
        return ("corrected", corrected) if corrected else ("refused", "")
    return "unparsed", ""


def build_lived_gist_history_write(
    *,
    question_id: str,
    gist: str,
    answer_entry_id: str,
    entry_id: str,
    version: int,
    model_label: str = "",
    origin: str = "own",
    check: str = "",
) -> Optional[SelfConceptHistoryV1]:
    """The gist row, or None when the gist or its pairing is missing. ``content`` is the gist
    exactly as accepted; the first ref names the answer row it speaks for."""
    text = str(gist or "").strip()
    if not text or not answer_entry_id or not valid_question_id(question_id):
        return None
    refs = [f"{GIST_ANSWER_REF_PREFIX}{answer_entry_id}"]
    refs.append(f"{GIST_WRITTEN_BY_REF_PREFIX}{(model_label or 'unknown').strip()[:120]}")
    refs.append(f"{GIST_FROM_REF_PREFIX}{origin if origin in GIST_ORIGINS else 'own'}")
    if check in GIST_CHECK_OUTCOMES:
        refs.append(f"{GIST_CHECK_REF_PREFIX}{check}")
    return SelfConceptHistoryV1(
        entry_id=entry_id,
        concept_id=lived_gist_concept_id(question_id),
        version=max(1, int(version)),
        content=text,
        evidence_refs=refs,
        produced_by=SELF_DEFINITION_PRODUCER,
    )


def build_lived_gist_retire_write(
    *,
    question_id: str,
    reason: str,
    retired_gist_entry_id: str,
    answer_entry_id: str,
    entry_id: str,
    version: int,
) -> Optional[SelfConceptHistoryV1]:
    """A retire row in the gist lineage: it hides the gist it names until Orion writes a new one.
    ``content`` is Orion's reason; `retires:` is the fixed ref prefix readers look for."""
    if not retired_gist_entry_id or not answer_entry_id or not valid_question_id(question_id):
        return None
    return SelfConceptHistoryV1(
        entry_id=entry_id,
        concept_id=lived_gist_concept_id(question_id),
        version=max(1, int(version)),
        content=(str(reason or "").strip() or "retired without a reason")[:SELF_DEFINITION_TEXT_CAP],
        evidence_refs=[
            f"{GIST_RETIRES_REF_PREFIX}{retired_gist_entry_id}",
            f"{GIST_ANSWER_REF_PREFIX}{answer_entry_id}",
            f"{GIST_FROM_REF_PREFIX}retire",
        ],
        produced_by=SELF_DEFINITION_PRODUCER,
    )


def _refs(row: Any) -> list[str]:
    raw = row.get("evidence_refs") if isinstance(row, dict) else getattr(row, "evidence_refs", None)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = [raw]
    return [str(r) for r in (raw or []) if r]


def gist_row_answer_entry_id(row: Any) -> str:
    """The answer entry id a gist (or retire) row is paired to, or ""."""
    for ref in _refs(row):
        if ref.startswith(GIST_ANSWER_REF_PREFIX):
            return ref.removeprefix(GIST_ANSWER_REF_PREFIX)
    return ""


def gist_row_retires(row: Any) -> str:
    """The gist entry id a retire row hides, or "" when the row is a gist."""
    for ref in _refs(row):
        if ref.startswith(GIST_RETIRES_REF_PREFIX):
            return ref.removeprefix(GIST_RETIRES_REF_PREFIX)
    return ""


def gist_row_written_by(row: Any) -> str:
    for ref in _refs(row):
        if ref.startswith(GIST_WRITTEN_BY_REF_PREFIX):
            return ref.removeprefix(GIST_WRITTEN_BY_REF_PREFIX)
    return ""


def current_gist(answer_entry_id: str, gist_rows_newest_first: Iterable[Any]) -> tuple[str, Any]:
    """The pairing rule (spec section 1): ``(state, row)`` for one question.

    Only the NEWEST row of the gist lineage counts. It is ``current`` when it names
    ``answer_entry_id`` and is a gist; ``retired`` when it names that answer and is a retire row;
    ``stale`` when it names an older answer (a gist always speaks for the answer next to it);
    ``missing`` when the lineage is empty. ``row`` is the newest row, or None."""
    newest = next(iter(gist_rows_newest_first), None)
    if newest is None or not answer_entry_id:
        return GIST_STATE_MISSING, newest
    if gist_row_answer_entry_id(newest) != answer_entry_id:
        return GIST_STATE_STALE, newest
    if gist_row_retires(newest):
        return GIST_STATE_RETIRED, newest
    return GIST_STATE_CURRENT, newest


# `:LivedGistRetire` -- Orion retires or replaces a gist they think is wrong (spec section 2b).

@dataclass(frozen=True)
class LivedGistRetire:
    run_id: str
    question_id: str
    gist_entry_id: str
    reason: str = ""
    replacement: str = ""
    written_at: Optional[int] = None


def lived_gist_retire_merge_lines(
    *, run_id: str = "<RUN_ID>", question_id: str, gist_entry_id: str,
) -> list[str]:
    """The `:LivedGistRetire` MERGE offered next to each current gist, one clause per line."""
    return [
        f'MERGE (r:{LABEL_LIVED_GIST_RETIRE} {{run_id: "{run_id}", question_id: "{question_id}"}})',
        "SET",
        f'  r.gist_entry_id = "{gist_entry_id}",',
        '  r.reason = "<why the short version is wrong>",',
        '  r.replacement = "<a new short version, or empty>",',
        "  r.written_at = timestamp()",
    ]


def lived_gist_retire_merge_cypher(**kwargs: Any) -> str:
    return " ".join(line.strip() for line in lived_gist_retire_merge_lines(**kwargs))


def lived_gist_retires_for_run_cypher(run_id: str) -> str:
    rid = _check_run_id(run_id)
    return (
        f"MATCH (r:{LABEL_LIVED_GIST_RETIRE}) WHERE r.run_id = '{rid}' "
        "RETURN r.run_id AS run_id, r.question_id AS question_id, "
        "r.gist_entry_id AS gist_entry_id, r.reason AS reason, "
        "r.replacement AS replacement, r.written_at AS written_at "
        f"ORDER BY r.written_at DESC LIMIT {LIVED_OPEN_QUESTIONS_CAP * 4}"
    )


def read_lived_gist_retires(reader: WorldviewReader, run_id: str) -> list[LivedGistRetire]:
    """One retire per question this run wrote, newest wins. Never raises."""
    try:
        rows = reader.query(lived_gist_retires_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError):
        return []
    out: dict[str, LivedGistRetire] = {}
    for row in rows or []:
        qid = valid_question_id(row.get("question_id"))
        gist_id = str(row.get("gist_entry_id") or "").strip()
        if not qid or not gist_id or qid in out:
            continue
        out[qid] = LivedGistRetire(
            run_id=str(row.get("run_id") or run_id),
            question_id=qid,
            gist_entry_id=gist_id,
            reason=str(row.get("reason") or "").strip(),
            replacement=str(row.get("replacement") or "").strip(),
            written_at=_as_int(row.get("written_at")),
        )
    return list(out.values())


# --- the records ledger ------------------------------------------------------
#
# Orientation, not a subject. Code shows Orion where its records are and how
# much is in them; it does not say what any of it means. Same principle as the
# investigation prompt's "the ordering is disclosed as not neutral".

LEDGER_SQL_TEMPLATE = "SELECT count(*) AS n, max({ts}) AS last FROM {table}"

# The timestamp column each table orders by. `dreams.created_at` etc. were
# confirmed against the live schema on 2026-09-08.
LEDGER_TS_COLUMNS: dict[str, str] = {
    "dreams": "created_at",
    "harness_turn_trace": "created_at",
    "substrate_reverie_chain": "created_at",
    "substrate_reverie_thought": "created_at",
    "reverie_visual_chain": "created_at",
    "substrate_attention_schema": "created_at",
    "chat_stance_belief_log": "created_at",
    "self_knowledge_items": "created_at",
    "self_concept_history": "created_at",
    "substrate_endogenous_curiosity_candidates": "created_at",
    "self_sense_eval_log": "created_at",
}


# What stopped writing, when and why (2026-10-30, fold of self-study into curiosity).
# A ledger count that freezes looks the same as a part of Orion that died. When a producer
# is retired on purpose, the ledger says so under that table's row, so a self-inquiry run
# reads a frozen count as a decision with a date, not as a fault to chase. The same note
# covers a count that jumps because a new row kind started (chat_stance_belief_log,
# 2026-12-04: one classification row per successful stance_react). Code-owned text:
# add a line here in the same patch that retires a producer of one of these tables,
# or that adds a row kind a count would misread as more turns.
LEDGER_RETIREMENTS: dict[str, tuple[str, ...]] = {
    "chat_stance_belief_log": (
        "from 2026-12-04 every successful stance_react writes a classification row "
        "(the grounding stance step: hub chat, reading, curiosity, and outreach). "
        "The classification row has interaction_regime or task_mode set and no anchors. "
        "On a non-chat turn it is often the only row for that correlation id. "
        "A chat turn may also have a belief row beside it. "
        "A jump in this count is those classification rows, not more turns. "
        "On a hub row raw_interaction_regime, raw_task_mode, and classification_mutated stay null. "
        "Null means enforce did not run. It does not mean enforce ran and changed nothing.",
        "accepted 2026-12-04: about 600 extra rows a day, append-only, no retention bound in this change. "
        "A bound is a later follow-up (issue #4435).",
    ),
    "self_concept_history": (
        "retired 2026-10-30: the daily self-study reflection (produced_by='layer3_reflect') "
        "no longer writes here -- nothing read it, and self-inquiry does that work now. "
        "Its old rows stay as history. Your own self:definition rows still come from self-inquiry.",
        "retired 2026-11 with Self Atlas: produced_by='self_atlas_cluster' rows (topic labels an "
        "LLM wrote over clusters of code names) stopped. Nothing read them, and most were "
        "'no keywords available'. Old rows stay as history.",
    ),
    "self_knowledge_items": (
        "retired 2026-11: the daily repo/hardware/behavior scan no longer writes here, and "
        "Self Atlas (its clusters and its graph orion_substrate_self) is gone. The last row "
        "shows when it stopped; old rows stay as history. For what you are made of now, run "
        "`python -P -m orion.dig body` (your organs, live) or `python -P -m orion.dig inventory now`; "
        "for stance, read chat_stance_belief_log.",
    ),
}


@dataclass(frozen=True)
class LedgerRow:
    table: str
    count: int
    last: str  # ISO timestamp or "" when the table is empty


def format_ledger(rows: list[LedgerRow]) -> list[str]:
    """`dreams  17 rows, last 2026-09-06T08:27Z` -- one line per table, plus one
    indented line per ``LEDGER_RETIREMENTS`` note for that table."""
    if not rows:
        return []
    width = max(len(r.table) for r in rows)
    out: list[str] = []
    for r in rows:
        last = _clip(r.last, 20) if r.last else "never"
        out.append(f"      {r.table.ljust(width)}  {r.count} rows, last {last}")
        for note in LEDGER_RETIREMENTS.get(r.table, ()):
            out.append(f"      {' ' * width}  ({note})")
    return out


# --- the naming branch: Orion names their own dispositions ---------------------
#
# Spec: docs/superpowers/specs/2026-10-17-personality-orion-names-dispositions-design.md (PR #2742),
# sections 1-4. A pre-pick branch of the self-inquiry turn: Hub fetches one naming packet from
# orion-durable-runs and, instead of a pool question, asks Orion whether that disposition is them.
# Orion's answer is ONE graph node, early-MERGEd on the run like `:LivedAnswer`; Hub reads it back
# read-only, checks structure (`orion.personality.naming_check`) and publishes exactly one
# `DispositionNamingV1`. It never goes to self_concept_history: that store folds back into the
# personality graph as evidence (`self_inquiry_seed`), which would be a direct echo path.

LABEL_DISPOSITION_NAMING = "DispositionNaming"
# Ids that are embedded into a shell-quoted Cypher line in the prompt: no quotes, no spaces.
_NAMING_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,120}$")
NAMING_VERDICT_PLACEHOLDER = "<name | reject | merge>"


def valid_naming_id(value: Any) -> Optional[str]:
    """The id if it can be embedded verbatim in a quoted Cypher literal, else None."""
    text = str(value or "").strip()
    return text if _NAMING_ID_RE.match(text) else None


def disposition_naming_merge_lines(
    *, run_id: str, packet_id: str, disposition_id: str
) -> list[str]:
    """The `:DispositionNaming` MERGE, one clause per line. run_id, packet_id and disposition_id
    are filled in by code, never left for Orion to copy (the wrong-`revises` lesson above). The
    other values are placeholders only -- no example names (example names were echoed back
    verbatim before, PR #2065)."""
    rid = _check_run_id(run_id)
    pid = valid_naming_id(packet_id)
    did = valid_naming_id(disposition_id)
    if pid is None or did is None:
        raise ValueError(f"refusing to build Cypher for packet {packet_id!r} / {disposition_id!r}")
    return [
        f'MERGE (n:{LABEL_DISPOSITION_NAMING} {{run_id: "{rid}", packet_id: "{pid}"}})',
        "SET",
        f'  n.disposition_id = "{did}",',
        f'  n.verdict = "{NAMING_VERDICT_PLACEHOLDER}",',
        '  n.name = "<what you would call it, or empty>",',
        '  n.sentence = "<one or two sentences, in your own words>",',
        '  n.merge_with = "<the neighbor disposition_id, or empty>",',
        '  n.evidence = ["<evidence_id you looked at>"],',
        "  n.written_at = timestamp()",
    ]


def disposition_naming_merge_cypher(**kwargs: Any) -> str:
    """The same MERGE on one line, for a `redis-cli ... GRAPH.QUERY` argument."""
    return " ".join(line.strip() for line in disposition_naming_merge_lines(**kwargs))


def disposition_naming_for_run_cypher(run_id: str) -> str:
    """THIS run's naming node, keyed on run_id -- never "the newest"."""
    rid = _check_run_id(run_id)
    return (
        f"MATCH (n:{LABEL_DISPOSITION_NAMING}) WHERE n.run_id = '{rid}' "
        "RETURN n.run_id AS run_id, n.packet_id AS packet_id, n.disposition_id AS disposition_id, "
        "n.verdict AS verdict, n.name AS name, n.sentence AS sentence, n.merge_with AS merge_with, "
        "n.evidence AS evidence, n.written_at AS written_at "
        "ORDER BY n.written_at DESC LIMIT 1"
    )


def disposition_naming_evidence_cypher(run_id: str) -> str:
    """One row per evidence entry (FalkorDB can return a list property as a string)."""
    rid = _check_run_id(run_id)
    return (
        f"MATCH (n:{LABEL_DISPOSITION_NAMING}) WHERE n.run_id = '{rid}' "
        "WITH n ORDER BY n.written_at DESC LIMIT 1 "
        "UNWIND n.evidence AS e RETURN e"
    )


def read_disposition_naming(reader: WorldviewReader, run_id: str) -> Optional[dict[str, Any]]:
    """This run's `:DispositionNaming` node as a plain dict, or None when nothing was written or
    the graph could not be read. Read-only. Never raises. Structure is judged later by
    `orion.personality.naming_check.check_naming`, not here."""
    try:
        rows = reader.query(disposition_naming_for_run_cypher(run_id))
    except (WorldviewUnavailable, ValueError):
        return None
    if not rows:
        return None
    node = dict(rows[0])
    try:
        unwound = reader.query(disposition_naming_evidence_cypher(run_id))
    except (WorldviewUnavailable, ValueError):
        unwound = []
    refs = [str(r.get("e") or "").strip() for r in unwound]
    refs = [r for r in dict.fromkeys(refs) if r]
    if refs:
        node["evidence"] = refs
    return node


def pinned_floor_overdue(
    pool: Any, *, pinned_floor_days: float, now: Any, door_enabled: bool = True
) -> bool:
    """True when a pinned lived question is overdue -- the same test `pick_question` uses for
    Juniper's floor. The naming branch yields to it: the floor is never displaced."""
    from orion.curiosity.self_question_pool import _eligible, _needs_pinned_floor

    return any(
        _needs_pinned_floor(q, pinned_floor_days=pinned_floor_days, now=now) for q in _eligible(pool, door_enabled=door_enabled)
    )
