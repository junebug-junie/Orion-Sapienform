"""Gather one day of Orion's activity from Postgres, read-only, full length.

Pure async SQL over an asyncpg-style connection (``fetch`` / ``fetchrow``), so Hub
can call it directly and tests can pass a fake. Every statement is a SELECT.

Each source is read independently: a failed query records
``sources[name] = error`` and leaves that section empty, so one broken table
names its gap in the letter instead of cancelling the letter. Table and column
names were checked against the live database on 2026-09-30.

Sources:

* curiosity -- completed ``curiosity.investigate`` / ``self_sense_eval`` finish events
  (substrate_durable_run_state), their journal entries (source_ref ``curiosity:<run>``),
  curiosity_run_outcomes, failed runs, and self_sense_eval_log answers.
* readings -- verified world_pulse_read_seed rows (orion/world_pulse_read/introspect.py,
  full text) and ``world_pulse_read_stage2:*`` journal entries. Each reading carries its
  ``findings`` (orion/world_pulse_read/findings.py): accepted links, and beliefs a curiosity run
  moved while naming the read, recorded before the window ends.
* dreams -- narrative dreams and OFFERED hypotheses only (orion/dream/introspect_sql.py,
  the blind rule).
* reveries -- the day's accepted reverie questions (``reverie_question``, reveries that ask Patch 1;
  orion/reverie/questions.py) and reverie_visual_artifact (image references; no bytes). The retired
  narration tables (substrate_reverie_thought / _chain) are no longer read.
* compactors -- the chat and GitHub compactor journal entries for the day, by their
  stable ids (or their stable source_ref), full length.
* world pulse -- the day's world_pulse_digest, if any.
* corrections -- orion_day_correction rows recorded in the window (letter claims
  recorded as wrong, in a chat with Juniper or by Orion alone; orion/orion_day/corrections.py), with their outcome so far.
* temporal_day -- the closed ``temporal_self_day`` row for the letter date (Orion's own chronology
  of arcs, Temporal Self patch 4), rendered into a short cited block
  (``orion/temporal_self/day_block.py``). Read from the table directly, like every source here
  (same connection, same "a failed source names its gap" rule); a day that is not closed yet is
  ``empty`` and renders nothing.
* juniper_chat -- Juniper's chat turns with Orion (``chat_history_log``, full prompt and response),
  and Orion's unsolicited messages to her (empty prompt, ``client_meta.unsolicited``). The table's
  ``created_at`` is UTC without a zone, so the window is compared in UTC.
* temporal_core -- from the same closed ``temporal_self_day`` row: expectations, acts and their graded
  outcomes, threads with Juniper, the body's day (``orion/orion_day/temporal_core.py``), with the
  frame's event rows read from ``temporal_self_event`` (as recorded at close).
* organ_roundup -- the daily dig roundup (``orion/dig/organs.py``, integration Part A.7): what each organ in
  ``config/integration/organs.yaml`` did on the day, every line a count, a quote or a ref. Read only when the
  caller asks (Hub: ``ORION_DAY_ORGAN_ROUNDUP_ENABLED``). Its own failed queries are ``unread`` inside it.
* dream_day -- last night's day dream for the letter's day (day-dream spec Patch 3): the ``dream_day`` row
  (orion-durable-runs' ``dream.day`` run writes it 01:00-03:00 Denver the night after the day, before the
  letter), and when there is none, the night's latest failed ``dream.day`` run (substrate_durable_run_state).
* walkway_day -- the walkway camera's deterministic day rollup line (``vision_rollup``,
  grain ``day``, written by orion-sql-writer; orion/vision/walkway_rollup.py). Counts only.
* pursuits -- what Orion went after on purpose that day (orion_pursuit, _moment, _step; orion/orion_day/pursuit_day.py).
* mind_changes -- what Orion changed their mind about (orion/orion_day/changes_day.py). Off with WAY_ROUND_IN_LETTER_ENABLED.
* ways -- what changed on Orion's map that day, from the wiki folder (orion/orion_day/ways_day.py). Off with ORION_WAYS_ENABLED.
* reviews -- written review briefs that touched the body or carried impact (``body_change_review_event``),
  the Denver day, on or after the review cutoff. A tooling-only code record is not included. Read only when
  the caller asks (Hub: ``ORION_DAY_BODY_CHANGE_REVIEWS``, default on).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, timezone
from typing import Any, Awaitable, Callable

from orion.schemas.carried import noted_reply
from orion.cognition.chat_history_compactor.digest import stable_chat_compactor_journal_entry_id
from orion.cognition.compactor.index import build_compactor_index
from orion.cognition.github_compactor.digest import stable_github_compactor_journal_entry_id
from orion.dream.introspect_sql import H_COLS, HYPOTHESIS_BLIND_WHERE, NARRATIVE_WINDOW_SQL
from orion.orion_day.juniper_chat import JUNIPER_CHAT_SOURCES, JUNIPER_CHAT_SQL
from orion.regulation.chat_asker import JUNIPER, ORION, chat_asker
from orion.orion_day.pursuit_day import gather_pursuits
from orion.orion_day.reminiscence_day import reminiscence_for_letter
from orion.orion_day.temporal_core import render_temporal_core
from orion.orion_day.ways_day import gather_ways_day
from orion.orion_day.changes_day import gather_mind_changes
from orion.orion_day.whole_self import PRIME_DAY_SQL, SELF_DESCRIPTION_SQL, build_prime_day
from orion.orion_day.window import orion_day_window
from orion.prime.readings import parse_readings
from orion.schemas.orion_day import (
    ORION_DAY_TIMEZONE,
    CuriosityFailedRunV1,
    CuriosityRunItemV1,
    BodyChangeReviewLetterV1,
    BuiltDayV1,
    PrimeDayV1,
    SelfDescriptionDayV1,
    SelfDescriptionV1,
    DreamDayNightV1,
    DreamHypothesisV1,
    DreamNarrativeV1,
    JournalTextV1,
    JuniperChatTurnV1,
    OrionDayCorrectionV1,
    OrionDayMaterialV1,
    OrionDaySourceStatusV1,
    OrganRoundupV1,
    ReadingItemV1,
    ReverieQuestionDayV1,
    SelfSenseAnswerV1,
    VisualReverieV1,
    WalkwayDayV1,
    WorldPulseDigestItemV1,
    WorldPulseDigestV1,
)
from orion.schemas.self_sense import scores_are_measurement
from orion.schemas.temporal_self import TemporalSelfDayBlockV1, TemporalSelfDayV1
from orion.temporal_self.day_block import render_closed_day_block
from orion.vision.walkway_rollup import display_line
from orion.world_pulse_read.findings import PriorLookup, ReadRefV1, findings_for_reads
from orion.world_pulse_read.introspect import reading_items_between

logger = logging.getLogger(__name__)

CURIOSITY_WORKFLOWS = ["curiosity.investigate", "self_sense_eval"]
# Workflow ids the compactor passes write under (services/orion-cortex-orch/app/workflow_runtime.py).
CHAT_COMPACTOR_WORKFLOW_ID = "chat_history_compactor_pass"
GITHUB_COMPACTOR_WORKFLOW_ID = "github_compactor_pass"
DEFAULT_GITHUB_REPO = "junebug-junie/Orion-Sapienform"
CURIOSITY_JOURNAL_PREFIX = "curiosity:"

CURIOSITY_FINISH_SQL = """
SELECT DISTINCT ON (s.run_id) s.run_id, s.workflow, s.generated_at, s.detail::jsonb AS detail
FROM substrate_durable_run_state s
WHERE s.status = 'completed' AND s.node = 'finish'
  AND s.workflow = ANY($3::text[])
  AND s.generated_at >= $1 AND s.generated_at < $2
ORDER BY s.run_id, s.generated_at DESC
"""

CURIOSITY_FAILED_SQL = """
SELECT DISTINCT ON (s.run_id) s.run_id, s.workflow, s.generated_at, s.detail::jsonb->>'error' AS error
FROM substrate_durable_run_state s
WHERE s.status = 'failed'
  AND s.workflow = ANY($3::text[])
  AND s.generated_at >= $1 AND s.generated_at < $2
ORDER BY s.run_id, s.generated_at DESC
"""

CURIOSITY_JOURNALS_SQL = """
SELECT entry_id, created_at, title, body, source_ref
FROM journal_entries
WHERE (source_ref LIKE 'curiosity:%' AND created_at >= $1 AND created_at < $2)
   OR entry_id = ANY($3::text[])
ORDER BY created_at, entry_id
"""

CURIOSITY_OUTCOMES_SQL = """
SELECT run_id, completed_at, turn_ok, realized_nats, unknown_reason,
       n_tested, n_moved, n_formed, per_prior
FROM curiosity_run_outcomes
WHERE run_id = ANY($1::text[])
"""

SELF_SENSE_SQL = """
SELECT run_id, question_key, question, answer_text, answer_source,
       self_label_score, grounded_record_score, notes, created_at
FROM self_sense_eval_log
WHERE created_at >= $1 AND created_at < $2
  AND answer_source <> 'none'
ORDER BY created_at, entry_id
"""

JOURNALS_BY_PREFIX_SQL = """
SELECT entry_id, created_at, title, body, source_ref
FROM journal_entries
WHERE source_ref LIKE $3 AND created_at >= $1 AND created_at < $2
ORDER BY created_at, entry_id
"""

# A compactor's DAY digest for day D is written after D ends (06:00 the next morning). The
# GitHub compactor's rolling mode labels a run with its own date and shares the day mode's
# stable id, so a rolling run made DURING D would otherwise stand in for D's digest.
JOURNAL_BY_ID_OR_REF_SQL = """
SELECT entry_id, created_at, title, body, source_ref
FROM journal_entries
WHERE (entry_id = $1 OR source_ref = $2) AND created_at >= $3
ORDER BY (entry_id = $1) DESC, created_at DESC
LIMIT 1
"""

# Offered hypotheses (the blind rule, orion/dream/introspect_sql.py) AND only those whose offering
# curiosity run completed: "offered" alone does not mean Orion saw one (a failed run keeps its
# offer), and the letter must not be the first time Orion sees a hypothesis.
DREAM_HYPOTHESES_SEEN_SQL = f"""
SELECT {H_COLS} FROM dream_hypothesis h
WHERE {HYPOTHESIS_BLIND_WHERE} AND h.offered_at >= $1 AND h.offered_at < $2
  AND EXISTS (SELECT 1 FROM substrate_durable_run_state s
              WHERE s.run_id = h.offered_run_id AND s.status = 'completed')
ORDER BY h.offered_at, h.hypothesis_id
"""
READINGS_LIMIT = 2000

# The day's accepted reverie questions (orion/reverie/questions.py ACCEPTED_SQL_ASYNCPG: not refused, not
# none). Bounded: a day holds at most ORION_REVERIE_MAX_PER_DAY (8) by design.
REVERIE_QUESTIONS_LIMIT = 200

VISUAL_REVERIES_SQL = """
SELECT a.sha256, a.chain_id, a.step_index, a.created_at, a.mime, a.width, a.height,
       a.bytes, a.path, a.description, c.theme_key
FROM reverie_visual_artifact a
LEFT JOIN reverie_visual_chain c ON c.chain_id = a.chain_id
WHERE a.created_at >= $1 AND a.created_at < $2
ORDER BY a.created_at, a.sha256
"""

CORRECTIONS_SQL = """
SELECT correction_id, created_at, letter_date, ref, claim, correction, evidence, prior_ids,
       offered_run_id, priors_retested, priors_moved
FROM orion_day_correction
WHERE created_at >= $1 AND created_at < $2
ORDER BY created_at, correction_id
"""

TEMPORAL_DAY_SQL = """
SELECT day_json FROM temporal_self_day WHERE day_id = $1
"""

# R4 immune sweep findings for the day, as recorded at close (rows ingested later are not shown,
# same rule as the rest of the closed day). Written by orion-durable-runs' immune node. Unbounded on
# purpose: rows are unique per (metric, kind, day), so a day holds at most channels x 4 kinds.
TEMPORAL_DAY_IMMUNE_SQL = """
SELECT payload_json FROM temporal_self_event
WHERE source_kind = 'immune_finding' AND day_id = $1 AND ingested_at <= $2
ORDER BY occurred_at, event_id
"""

# The day's frame events (expectations, acts) as recorded at close, for the temporal core.
TEMPORAL_CORE_EVENTS_SQL = """
SELECT event_id, source_kind, verdict, occurred_at, payload_json FROM temporal_self_event
WHERE day_id = $1 AND event_id = ANY($2::text[]) AND ingested_at <= $3
"""

WALKWAY_DAY_STREAM = "walkway"
WALKWAY_DAY_SQL = """
SELECT stream_id, line, rollup, complete
FROM vision_rollup
WHERE stream_id = $1 AND grain = 'day' AND period_start = $2
"""

WORLD_PULSE_DIGEST_SQL = """
SELECT run_id, date, title, executive_summary, payload_json
FROM world_pulse_digest
WHERE date = $1
ORDER BY created_at DESC
LIMIT 1
"""


def _obj(raw: Any) -> Any:
    if isinstance(raw, (str, bytes)):
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return None
    return raw


def _text_field(value: Any) -> str | None:
    """A detail field that is either plain text or ``{"text": ...}``."""
    value = _obj(value) if isinstance(value, str) and value.lstrip().startswith("{") else value
    if isinstance(value, dict):
        value = value.get("text")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    return None


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _journal(row: Any) -> JournalTextV1:
    return JournalTextV1(
        entry_id=str(row["entry_id"]),
        created_at=_aware(row["created_at"]),
        title=row["title"],
        body=row["body"] or "",
        source_ref=row["source_ref"],
    )


def _error(exc: BaseException) -> OrionDaySourceStatusV1:
    return OrionDaySourceStatusV1(status="error", error=f"{type(exc).__name__}: {exc}"[:300])


def _status(count: int) -> OrionDaySourceStatusV1:
    return OrionDaySourceStatusV1(status="ok" if count else "empty", count=count)


async def _read(sources: dict, name: str, reader: Callable[[], Awaitable[Any]], default: Any) -> Any:
    try:
        value = await reader()
    except Exception as exc:  # noqa: BLE001 -- one broken source names its gap, never cancels the letter
        logger.warning("orion_day_gather_source_failed source=%s err=%s", name, exc)
        sources[name] = _error(exc)
        return default
    count = len(value) if isinstance(value, list) else (1 if value is not None else 0)
    sources[name] = _status(count)
    return value


async def gather_curiosity(conn: Any, start: datetime, end: datetime) -> list[CuriosityRunItemV1]:
    finishes = await conn.fetch(CURIOSITY_FINISH_SQL, start, end, CURIOSITY_WORKFLOWS)
    details = {str(r["run_id"]): (r, _obj(r["detail"]) or {}) for r in finishes}
    wanted_ids = [str(d.get("journal_entry_id")) for _, d in details.values() if d.get("journal_entry_id")]
    journals = await conn.fetch(CURIOSITY_JOURNALS_SQL, start, end, wanted_ids)
    by_run: dict[str, Any] = {}
    for j in journals:
        ref = j["source_ref"] or ""
        if ref.startswith(CURIOSITY_JOURNAL_PREFIX):
            by_run[ref[len(CURIOSITY_JOURNAL_PREFIX):]] = j
    for run_id, (_, detail) in details.items():
        want = detail.get("journal_entry_id")
        if want and run_id not in by_run:
            match = next((j for j in journals if str(j["entry_id"]) == str(want)), None)
            if match is not None:
                by_run[run_id] = match
    run_ids = sorted(set(details) | set(by_run))
    outcomes = {str(r["run_id"]): r for r in await conn.fetch(CURIOSITY_OUTCOMES_SQL, run_ids)} if run_ids else {}

    items: list[CuriosityRunItemV1] = []
    for run_id in run_ids:
        row, detail = details.get(run_id, (None, {}))
        journal = by_run.get(run_id)
        workflow = row["workflow"] if row is not None else None
        if workflow == "self_sense_eval":
            continue  # its substance is the self_sense_eval_log answers, gathered separately
        outcome_row = outcomes.get(run_id)
        outcome = None
        if outcome_row is not None:
            outcome = {
                "turn_ok": outcome_row["turn_ok"],
                "realized_nats": outcome_row["realized_nats"],
                "unknown_reason": outcome_row["unknown_reason"],
                "n_tested": outcome_row["n_tested"],
                "n_moved": outcome_row["n_moved"],
                "n_formed": outcome_row["n_formed"],
                "per_prior": _obj(outcome_row["per_prior"]) or [],
            }
        items.append(CuriosityRunItemV1(
            run_id=run_id,
            workflow=workflow or "curiosity.investigate",
            line=detail.get("line"),
            self_question_family=detail.get("self_question_family"),
            completed_at=_aware(row["generated_at"]) if row is not None else _aware(journal["created_at"]),
            journal_entry_id=str(journal["entry_id"]) if journal is not None else detail.get("journal_entry_id"),
            journal_title=journal["title"] if journal is not None else None,
            journal_body=(journal["body"] or "") if journal is not None else "",
            finding_text=None if journal is not None else _text_field(detail.get("finding_text")),
            continue_line=_bool(detail.get("continue_line")),
            reach_out=_bool(detail.get("reach_out")),
            reach_out_why=_text_field(detail.get("reach_out_why")),
            self_definition_text=_text_field(detail.get("self_definition")),
            lived_answer_text=_text_field(detail.get("lived_answer")),
            outcome=outcome,
        ))
    items.sort(key=lambda i: (i.completed_at or datetime.min.replace(tzinfo=timezone.utc), i.run_id))
    return items


async def gather_curiosity_failed(conn: Any, start: datetime, end: datetime) -> list[CuriosityFailedRunV1]:
    rows = await conn.fetch(CURIOSITY_FAILED_SQL, start, end, CURIOSITY_WORKFLOWS)
    items = [CuriosityFailedRunV1(run_id=str(r["run_id"]), workflow=r["workflow"],
                                  failed_at=_aware(r["generated_at"]), error=r["error"]) for r in rows]
    return sorted(items, key=lambda i: (i.failed_at, i.run_id))


async def gather_self_sense(conn: Any, start: datetime, end: datetime) -> list[SelfSenseAnswerV1]:
    rows = await conn.fetch(SELF_SENSE_SQL, start, end)
    return [SelfSenseAnswerV1(
        run_id=r["run_id"], question_key=r["question_key"], question=r["question"] or "",
        answer_text=r["answer_text"] or "", answer_source=r["answer_source"],
        # The answer stays; scores the row marks as not a measurement do not (issue #5600).
        self_label_score=r["self_label_score"] if scores_are_measurement(r["notes"]) else None,
        grounded_record_score=r["grounded_record_score"] if scores_are_measurement(r["notes"]) else None,
        created_at=_aware(r["created_at"]),
    ) for r in rows if str(r["answer_source"] or "").lower() != "none"]


async def gather_readings(conn: Any, start: datetime, end: datetime) -> list[ReadingItemV1]:
    items = await reading_items_between(conn, since=start, until=end, text_cap=None, limit=READINGS_LIMIT)
    return [ReadingItemV1(
        seed_id=i.id, occurred_at=i.occurred_at, title=i.extra.get("title") or None,
        url=i.extra.get("url") or None, why_now=i.extra.get("why_now") or None, learned=i.text,
        reading_status=i.extra.get("reading_status"), source_read=bool(i.extra.get("source_read")),
        request_id=i.extra.get("request_id") or None,
        article_summary=i.extra.get("article_summary") or "",
    ) for i in items]


async def gather_reading_findings(
    conn: Any, readings: list[ReadingItemV1], until: datetime, sources: dict,
    prior_lookup: PriorLookup | None,
) -> list[ReadingItemV1]:
    """The day's readings with what each one changed attached (links made, beliefs moved), as of
    ``until``. A belief check the graph could not answer is a named gap, never "nothing moved"."""
    refs = [ReadRefV1(seed_id=r.seed_id, occurred_at=r.occurred_at, url=r.url or "",
                      request_id=r.request_id or "", title=r.title or "", learned=r.learned,
                      article_summary=r.article_summary) for r in readings]
    result = await findings_for_reads(conn, refs, until=until, prior_lookup=prior_lookup)
    if result.resonance_unchecked:
        sources["reading_resonance"] = OrionDaySourceStatusV1(status="error", error=result.resonance_unchecked)
    if result.beliefs_unchecked:
        sources["reading_beliefs"] = OrionDaySourceStatusV1(status="error", error=result.beliefs_unchecked)
    return [r.model_copy(update={"findings": result.by_seed.get(r.seed_id, []),
        "article_summary": next((f.resonance_article_summary for f in result.by_seed.get(r.seed_id, [])
                                  if f.resonance_article_summary), r.article_summary)}) for r in readings]


async def gather_journals_by_prefix(conn: Any, start: datetime, end: datetime, prefix: str) -> list[JournalTextV1]:
    rows = await conn.fetch(JOURNALS_BY_PREFIX_SQL, start, end, prefix + "%")
    return [_journal(r) for r in rows]


async def gather_dream_narratives(conn: Any, start: datetime, end: datetime) -> list[DreamNarrativeV1]:
    return [DreamNarrativeV1(
        id=int(r["id"]), dream_date=r["dream_date"], occurred_at=_aware(r["occurred_at"]),
        tldr=r["tldr"], themes=_obj(r["themes"]), narrative=r["narrative"],
    ) for r in await conn.fetch(NARRATIVE_WINDOW_SQL, start, end)]


async def gather_dream_hypotheses(conn: Any, start: datetime, end: datetime) -> list[DreamHypothesisV1]:
    return [DreamHypothesisV1(
        hypothesis_id=str(r["hypothesis_id"]), cycle_id=r["cycle_id"], claim=r["claim"] or "",
        why=r["why"], offered_at=_aware(r["occurred_at"]),
    ) for r in await conn.fetch(DREAM_HYPOTHESES_SEEN_SQL, start, end)]


async def gather_reverie_questions(conn: Any, start: datetime, end: datetime) -> list[ReverieQuestionDayV1]:
    from orion.reverie.questions import ACCEPTED_SQL_ASYNCPG

    rows = await conn.fetch(ACCEPTED_SQL_ASYNCPG, start, end, REVERIE_QUESTIONS_LIMIT)
    return [ReverieQuestionDayV1(
        question_id=str(r["question_id"]), thread_id=r["thread_id"], seed_kind=str(r["seed_kind"]),
        question=str(r["question"]), why=r["why"], routed_to=str(r["routed_to"] or "none"),
        offer_status=r.get("offer_status"),
        outcome=_obj(r["outcome"]) if isinstance(_obj(r["outcome"]), dict) else None,
        created_at=_aware(r["created_at"]),
    ) for r in sorted(rows, key=lambda r: (r["created_at"], str(r["question_id"])))]


async def gather_visual_reveries(conn: Any, start: datetime, end: datetime) -> list[VisualReverieV1]:
    return [VisualReverieV1(
        sha256=str(r["sha256"]), chain_id=r["chain_id"], step_index=r["step_index"],
        created_at=_aware(r["created_at"]), mime=r["mime"], width=r["width"], height=r["height"],
        bytes=r["bytes"], path=r["path"], description=r["description"], theme_key=r["theme_key"],
    ) for r in await conn.fetch(VISUAL_REVERIES_SQL, start, end)]


async def gather_chat_compactor(conn: Any, letter_date: date, written_after: datetime) -> JournalTextV1 | None:
    index = build_compactor_index(kind="chat_history_log", mode="day", calendar_date=letter_date.isoformat())
    entry_id = stable_chat_compactor_journal_entry_id(workflow_id=CHAT_COMPACTOR_WORKFLOW_ID, compactor_index=index)
    row = await conn.fetchrow(JOURNAL_BY_ID_OR_REF_SQL, entry_id, f"{CHAT_COMPACTOR_WORKFLOW_ID}:{index}", written_after)
    return _journal(row) if row is not None else None


async def gather_github_compactor(conn: Any, letter_date: date, repo: str, written_after: datetime) -> JournalTextV1 | None:
    day = letter_date.isoformat()
    entry_id = stable_github_compactor_journal_entry_id(
        workflow_id=GITHUB_COMPACTOR_WORKFLOW_ID, calendar_date=day, repo=repo)
    row = await conn.fetchrow(JOURNAL_BY_ID_OR_REF_SQL, entry_id, f"{GITHUB_COMPACTOR_WORKFLOW_ID}:{day}:{repo}",
                              written_after)
    return _journal(row) if row is not None else None


async def gather_world_pulse_digest(conn: Any, letter_date: date) -> WorldPulseDigestV1 | None:
    row = await conn.fetchrow(WORLD_PULSE_DIGEST_SQL, letter_date.isoformat())
    if row is None:
        return None
    payload = _obj(row["payload_json"]) or {}
    items = []
    for raw in payload.get("items") or []:
        if not isinstance(raw, dict) or not raw.get("title"):
            continue
        items.append(WorldPulseDigestItemV1(
            title=str(raw["title"]), category=raw.get("category"),
            summary=raw.get("summary"), why_it_matters=raw.get("why_it_matters"),
        ))
    return WorldPulseDigestV1(
        run_id=str(row["run_id"]), date=str(row["date"]), title=row["title"],
        executive_summary=row["executive_summary"], items=items,
    )


async def gather_walkway_day(conn: Any, letter_date: date, start: datetime) -> WalkwayDayV1 | None:
    row = await conn.fetchrow(WALKWAY_DAY_SQL, WALKWAY_DAY_STREAM, start)
    if row is None:
        return None
    # People as a range: a row from before rules_version 2 is re-rendered, never shown bare.
    line = display_line(row["line"], _row_get(row, "rollup"))
    if not line:
        return None
    return WalkwayDayV1(stream_id=str(row["stream_id"]), day=letter_date, line=line,
                        complete=bool(row["complete"]))


def _row_get(row: Any, key: str) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError):
        return None


async def gather_corrections(conn: Any, start: datetime, end: datetime) -> list[OrionDayCorrectionV1]:
    def _texts(value: Any) -> list[str] | None:
        return None if value is None else [str(v) for v in value]

    return [OrionDayCorrectionV1(
        correction_id=str(r["correction_id"]), created_at=_aware(r["created_at"]), letter_date=r["letter_date"],
        ref=r["ref"], claim=r["claim"] or "", correction=r["correction"] or "",
        evidence=[e for e in (_obj(r["evidence"]) or []) if isinstance(e, dict)],
        prior_ids=[str(p) for p in (r["prior_ids"] or [])], offered_run_id=r["offered_run_id"],
        priors_retested=_texts(r["priors_retested"]), priors_moved=_texts(r["priors_moved"]),
    ) for r in await conn.fetch(CORRECTIONS_SQL, start, end)]


async def _closed_day(conn: Any, letter_date: date) -> TemporalSelfDayV1 | None:
    row = await conn.fetchrow(TEMPORAL_DAY_SQL, letter_date.isoformat())
    if row is None:
        return None
    day = TemporalSelfDayV1.model_validate(_obj(row["day_json"]))
    if day.day_id != letter_date.isoformat():  # never show another day's record as this one
        return None
    return day


async def gather_temporal_day(conn: Any, letter_date: date, tz_name: str,
                              day: TemporalSelfDayV1 | None = None) -> TemporalSelfDayBlockV1 | None:
    day = day if day is not None else await _closed_day(conn, letter_date)
    if day is None:
        return None
    findings = []
    try:
        rows = await conn.fetch(TEMPORAL_DAY_IMMUNE_SQL, day.day_id, day.closed_at)
        findings = [p for p in (_obj(r["payload_json"]) for r in rows) if isinstance(p, dict)]
    except Exception:  # noqa: BLE001 - the findings are an addendum; the day block stands without them
        logger.warning("orion_day_immune_findings_read_failed day=%s", day.day_id, exc_info=True)
    return render_closed_day_block(day, tz_name=tz_name, immune_findings=findings)


async def gather_temporal_core(conn: Any, day: TemporalSelfDayV1, tz_name: str,
                               block: TemporalSelfDayBlockV1 | None = None) -> TemporalSelfDayBlockV1 | None:
    frame = day.frame
    ids = sorted({x.event_id for x in frame.expectations_resolved_today} | set(frame.self_change_event_ids))
    events: dict[str, dict[str, Any]] = {}
    if ids:
        for r in await conn.fetch(TEMPORAL_CORE_EVENTS_SQL, day.day_id, ids, day.closed_at):
            at = _aware(r["occurred_at"])
            events[str(r["event_id"])] = {"source_kind": r["source_kind"], "verdict": r["verdict"],
                                          "occurred_at": at.isoformat() if at else None,
                                          "payload": _obj(r["payload_json"]) or {}}
    shown = frozenset(r[4:] for r in (block.records if block else {}) if r.startswith("arc:"))
    return render_temporal_core(day, events, tz_name=tz_name, already_shown=shown)


async def gather_juniper_chat(conn: Any, start: datetime, end: datetime) -> list[JuniperChatTurnV1]:
    out = []
    for r in await conn.fetch(JUNIPER_CHAT_SQL, start, end, JUNIPER_CHAT_SOURCES):
        asker = JUNIPER if r["unsolicited"] else chat_asker(r)
        out.append(JuniperChatTurnV1(
            turn_id=str(r["id"]), correlation_id=r["correlation_id"], at=_aware(r["created_at"]), asker=asker,
            prompt="" if asker == ORION else (r["prompt"] or "").strip(), response=noted_reply(r).strip(),
            unsolicited=bool(r["unsolicited"])))
    return out


async def gather_organ_roundup(conn: Any, letter_date: date) -> OrganRoundupV1:
    """The daily dig roundup for ``letter_date`` (same SQL and lines as ``dig organs <date>``)."""
    from orion.dig.organs import read_async
    from orion.integration.organs import load_organs

    r = await read_async(conn, letter_date, load_organs(), read_at=datetime.now(timezone.utc))
    return OrganRoundupV1(day=letter_date, lines=r.lines, refs=r.refs, unread=r.unread, use_rate=r.use_rate,
                          closed_organs=r.closed_organs, organ_experiences=r.organ_experiences)


DREAM_DAY_ROW_SQL = """
SELECT run_id, produced, note, day_text, day_refs, memory_ids FROM dream_day WHERE day = $1
"""
# A failed night writes no dream_day row; its run state says why. run ids: dream-day-<day>[-aN].
DREAM_DAY_FAILED_SQL = """
SELECT run_id, generated_at, detail::jsonb->>'error' AS error
FROM substrate_durable_run_state
WHERE workflow = 'dream.day' AND status = 'failed' AND run_id LIKE $1
ORDER BY generated_at DESC LIMIT 1
"""


async def gather_dream_day(conn: Any, letter_date: date) -> DreamDayNightV1:
    """The night's day dream for ``letter_date``: its row, or why there is none."""
    row = await conn.fetchrow(DREAM_DAY_ROW_SQL, letter_date)
    if row is not None:
        return DreamDayNightV1(
            day=letter_date, status="produced" if row["produced"] else "not_produced", run_id=row["run_id"],
            note=row["note"] or "", day_text=row["day_text"], day_refs=list(row["day_refs"] or []),
            memory_ids=[str(x) for x in (row["memory_ids"] or [])])
    failed = await conn.fetchrow(DREAM_DAY_FAILED_SQL, f"dream-day-{letter_date.isoformat()}%")
    if failed is not None:
        return DreamDayNightV1(day=letter_date, status="failed", run_id=failed["run_id"],
                               error=(failed["error"] or "no error recorded")[:300])
    return DreamDayNightV1(day=letter_date, status="no_row")


# Same instant as the review ledger's floor. The letter does not import that module.
# The body-atlas test keeps the two strings equal.
REVIEW_LETTER_NOT_BEFORE = "2026-12-06T00:00:00+00:00"
REVIEWS_LIMIT = 60  # the latest round of each pull request first: a 26-PR day has every one
# One Denver day has been about 100 written briefs. Fetch the day, then keep the
# limit below: the latest round of each pull request first, then earlier rounds.
REVIEWS_FETCH = 200
# One map: the prompt-time body_map when it has entries, else the write-time map (the chronicle's rule).
# A tooling-only code record (no impact, no organ, no atlas gap) is not a body change and is left out.
BODY_CHANGE_REVIEWS_SQL = """
WITH passing AS (
SELECT brief_id, pr_number, written_at, round_index, m.organ_map,
  NULLIF(btrim(payload_json->>'impact'), '') AS impact,
  NULLIF(btrim(payload_json->>'refusal_reason'), '') AS refusal_reason,
  (fence_json IS NOT NULL) AS had_fence,
  payload_json->'flags' AS flags,
  (SELECT COALESCE(json_agg(DISTINCT e->>'organ_id') FILTER (WHERE COALESCE(e->>'organ_id', '') <> ''), '[]'::json)
     FROM jsonb_array_elements(m.entries) e) AS organ_ids,
  EXISTS (SELECT 1 FROM jsonb_array_elements(m.entries) g WHERE g->>'atlas_gap' = 'true') AS atlas_gap
FROM body_change_review_event
CROSS JOIN LATERAL (SELECT CASE
  WHEN jsonb_typeof(payload_json->'body_map') = 'array' AND jsonb_array_length(payload_json->'body_map') > 0
    THEN payload_json->'body_map'
  WHEN jsonb_typeof(payload_json->'write_body_map') = 'array' AND jsonb_array_length(payload_json->'write_body_map') > 0
    THEN payload_json->'write_body_map'
  ELSE '[]'::jsonb END AS entries,
  CASE
  WHEN jsonb_typeof(payload_json->'body_map') = 'array' AND jsonb_array_length(payload_json->'body_map') > 0
    THEN 'prompt'
  WHEN jsonb_typeof(payload_json->'write_body_map') = 'array' AND jsonb_array_length(payload_json->'write_body_map') > 0
    THEN 'write'
  END AS organ_map) m
WHERE status = 'written' AND brief_id IS NOT NULL
  AND written_at >= $1 AND written_at < $2 AND written_at >= $3
  AND (
    NULLIF(btrim(payload_json->>'impact'), '') IS NOT NULL
    OR EXISTS (SELECT 1 FROM jsonb_array_elements(m.entries) e
               WHERE COALESCE(e->>'organ_id', '') <> '' OR e->>'atlas_gap' = 'true')
  )
)
SELECT p.*,
  (SELECT count(*) FROM passing) AS passing_n,
  (SELECT count(DISTINCT pr_number) FROM passing) AS passing_prs
FROM passing p
ORDER BY written_at DESC, brief_id
LIMIT $4
"""


def _str_list(raw: Any) -> list[str]:
    raw = _obj(raw)
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x or "").strip()]
    return []


def _flag_names(raw: Any) -> list[str]:
    raw = _obj(raw)
    if isinstance(raw, dict):
        return [str(k) for k, v in raw.items() if v]
    return _str_list(raw)


def _review_item(row: Any, start: datetime, end: datetime, floor: datetime) -> BodyChangeReviewLetterV1 | None:
    """The SQL include rule again, so a fake that returns every row still drops a tooling-only record."""
    brief_id = str(row["brief_id"] or "")
    if not brief_id.startswith("rb:"):
        return None
    written = _aware(row["written_at"])
    if written is None or written < start or written >= end or written < floor:
        return None
    impact = " ".join(str(row["impact"] or "").split()) or None
    reason = " ".join(str(row.get("refusal_reason") or "").split()) or None
    organs = _str_list(row["organ_ids"])
    atlas_gap = _bool(row["atlas_gap"]) is True
    if not impact and not organs and not atlas_gap:
        return None
    try:
        pr_number = int(row["pr_number"])
    except (TypeError, ValueError):
        return None
    organ_map = row.get("organ_map") if row.get("organ_map") in ("prompt", "write") else None
    had_fence = row.get("had_fence")
    if isinstance(had_fence, str):
        had_fence = had_fence.strip().lower() in {"t", "true", "1"}
    else:
        had_fence = bool(had_fence)
    try:
        round_index = int(row.get("round_index") or 0)
    except (TypeError, ValueError):
        round_index = 0
    return BodyChangeReviewLetterV1(
        brief_id=brief_id, pr_number=pr_number, written_at=written, impact=impact,
        code_record=impact is None, impact_refused=impact is None and reason is not None,
        refusal_reason=reason if impact is None else None, had_fence=had_fence,
        organ_ids=organs, organ_map=organ_map, round_index=round_index,
        flags=_flag_names(row["flags"]),
    )


def _review_totals(rows: list[Any]) -> tuple[int, int]:
    """Passing briefs and distinct pull requests from the SQL window, before the 12-line cap.

    The window columns are the day's true totals. A fake that omits them falls back to the rows
    that were returned.
    """
    if not rows:
        return 0, 0
    raw_n = rows[0].get("passing_n")
    raw_prs = rows[0].get("passing_prs")
    if raw_n is not None and raw_prs is not None:
        try:
            return int(raw_n), int(raw_prs)
        except (TypeError, ValueError):
            pass
    prs = {row.get("pr_number") for row in rows if row.get("pr_number") is not None}
    return len(rows), len(prs)


async def gather_body_change_reviews(
    conn: Any, start: datetime, end: datetime,
) -> tuple[list[BodyChangeReviewLetterV1], bool, int, int]:
    """Body-touching briefs in [start, end), on or after the review cutoff.

    At most 12 are returned. The two ints are the day's passing briefs and distinct pull
    requests, from the SQL window, so the letter can say ``12 of N across M pull requests``.
    """
    floor = datetime.fromisoformat(REVIEW_LETTER_NOT_BEFORE)
    rows = await conn.fetch(BODY_CHANGE_REVIEWS_SQL, start, end, floor, REVIEWS_FETCH)
    items = [item for row in rows if (item := _review_item(row, start, end, floor)) is not None]
    ordered = _latest_round_first(items)
    passing, prs = _review_totals(rows)
    truncated = passing > REVIEWS_LIMIT or len(ordered) > REVIEWS_LIMIT or len(rows) >= REVIEWS_FETCH
    return ordered[:REVIEWS_LIMIT], truncated, passing, prs


def _latest_round_first(items: list[BodyChangeReviewLetterV1]) -> list[BodyChangeReviewLetterV1]:
    """The latest round of each pull request, newest first, then earlier rounds.

    Latest is a higher round number, then a later write time, then a greater brief id.
    That is the same order the now uses. A day with 90 briefs and a cap of 12 should
    name 12 pull requests before it repeats one. Earlier rounds still fill slots that are left.
    """
    newest: dict[int, BodyChangeReviewLetterV1] = {}
    for item in items:
        held = newest.get(item.pr_number)
        rank = (item.round_index, item.written_at, item.brief_id)
        if held is None or rank > (held.round_index, held.written_at, held.brief_id):
            newest[item.pr_number] = item
    first = list(newest.values())
    first.sort(key=lambda r: r.brief_id)
    first.sort(key=lambda r: r.written_at, reverse=True)
    rest = [item for item in items if item is not newest[item.pr_number]]
    rest.sort(key=lambda r: r.brief_id)
    rest.sort(key=lambda r: r.written_at, reverse=True)
    return first + rest


async def gather_prime_day(conn: Any, start: datetime, end: datetime,
                           prime_readings: Callable[[], Awaitable[list[Any]]] | None) -> PrimeDayV1 | None:
    rows = await conn.fetch(PRIME_DAY_SQL, start, end)
    readings, error = [], None
    if prime_readings is not None:
        try:
            raw = await prime_readings()
            readings, _ = parse_readings(raw)
            if not raw:  # not the same as a thought whose words were not kept
                error = "the list that keeps them was empty, so it had not started yet or was lost"
        except Exception as exc:  # noqa: BLE001 -- what Prime did still shows; the section says the words are missing
            error = type(exc).__name__
    return build_prime_day(rows, readings, error)


async def gather_self_description(conn: Any, start: datetime, end: datetime) -> SelfDescriptionDayV1 | None:
    """None when the self-description was not rewritten that day."""
    rows = [SelfDescriptionV1(version=r["version"], at=_aware(r["created_at"]), text=r["content"])
            for r in await conn.fetch(SELF_DESCRIPTION_SQL, end)]
    that_day = [v for v in rows if v.at >= start]
    if not that_day:
        return None
    return SelfDescriptionDayV1(after=that_day[0], before=next((v for v in rows if v.at < start), None),
                                versions_that_day=len(that_day))


async def gather_orion_day(
    conn: Any,
    letter_date: date,
    *,
    now: datetime | None = None,
    github_repo: str = DEFAULT_GITHUB_REPO,
    tz_name: str = ORION_DAY_TIMEZONE,
    temporal_day: bool = True,
    prior_lookup: PriorLookup | None = None,
    organ_roundup: bool = False,
    body_change_reviews: bool = True,
    prime_readings: Callable[[], Awaitable[list[Any]]] | None = None,
    built_reader: Callable[[datetime, datetime], Awaitable[BuiltDayV1 | None]] | None = None,
    self_dir: str | None = None,
    mind_changes: bool = False,
) -> OrionDayMaterialV1:
    """Read everything Orion did on ``letter_date`` (local ``tz_name`` day). Read-only.

    ``prior_lookup`` reads prior provenance from Orion's graph (Hub passes a GRAPH.RO_QUERY
    reader); without it a belief a read moved cannot be credited and ``reading_beliefs`` says so."""
    window = orion_day_window(letter_date, tz_name=tz_name)
    start, end = window.window_start, window.window_end
    sources: dict[str, OrionDaySourceStatusV1] = {}
    curiosity = await _read(sources, "curiosity_runs", lambda: gather_curiosity(conn, start, end), [])
    failed = await _read(sources, "curiosity_failed", lambda: gather_curiosity_failed(conn, start, end), [])
    self_sense = await _read(sources, "self_sense", lambda: gather_self_sense(conn, start, end), [])
    readings = await _read(sources, "readings", lambda: gather_readings(conn, start, end), [])
    if len(readings) >= READINGS_LIMIT:
        sources["readings"] = sources["readings"].model_copy(update={"truncated": True})
    if readings:
        readings = await _read(
            sources, "reading_findings",
            lambda: gather_reading_findings(conn, readings, end, sources, prior_lookup), readings)
    reading_journals = await _read(
        sources, "reading_journals",
        lambda: gather_journals_by_prefix(conn, start, end, "world_pulse_read_stage2:"), [])
    narratives = await _read(sources, "dream_narratives", lambda: gather_dream_narratives(conn, start, end), [])
    hypotheses = await _read(sources, "dream_hypotheses", lambda: gather_dream_hypotheses(conn, start, end), [])
    questions = await _read(sources, "reverie_questions", lambda: gather_reverie_questions(conn, start, end), [])
    visuals = await _read(sources, "visual_reveries", lambda: gather_visual_reveries(conn, start, end), [])
    chat = await _read(sources, "chat_compactor", lambda: gather_chat_compactor(conn, letter_date, end), None)
    github = await _read(sources, "github_compactor", lambda: gather_github_compactor(conn, letter_date, github_repo, end), None)
    digest = await _read(sources, "world_pulse_digest", lambda: gather_world_pulse_digest(conn, letter_date), None)
    corrections = await _read(sources, "corrections", lambda: gather_corrections(conn, start, end), [])
    walkway = await _read(sources, "walkway_day", lambda: gather_walkway_day(conn, letter_date, start), None)
    juniper_chat = await _read(sources, "juniper_chat", lambda: gather_juniper_chat(conn, start, end), [])
    # Kill switch off: not read at all, so the letter is exactly what it was before patch 4.
    day_block = core = None
    if temporal_day:
        closed = await _read(sources, "temporal_day", lambda: _closed_day(conn, letter_date), None)
        if closed is not None:
            day_block = await _read(sources, "temporal_day",
                                    lambda: gather_temporal_day(conn, letter_date, tz_name, day=closed), None)
            core = await _read(sources, "temporal_core", lambda: gather_temporal_core(conn, closed, tz_name, day_block), None)
    prime_day = await _read(sources, "prime_day", lambda: gather_prime_day(conn, start, end, prime_readings), None)
    pursuits = await _read(sources, "pursuits", lambda: gather_pursuits(conn, start, end, tz_name), None)
    ways = await _read(sources, "ways", lambda: asyncio.to_thread(gather_ways_day, None, start, end), None)
    changes = None
    if mind_changes:  # WAY_ROUND_IN_LETTER_ENABLED. Off: not read, and the letter has no such section
        changes = await _read(sources, "mind_changes", lambda: gather_mind_changes(conn, start, end), None)
    described = await _read(sources, "self_description", lambda: gather_self_description(conn, start, end), None)
    reminiscence = built = None
    if self_dir:
        reminiscence = await _read(sources, "reminiscence",
                                   lambda: asyncio.to_thread(reminiscence_for_letter, self_dir, letter_date), None)
    if built_reader is not None:
        built = await _read(sources, "built", lambda: built_reader(start, end), None)
    roundup = None
    if organ_roundup:  # off: not read at all, and the letter keeps its trimmed tail
        roundup = await _read(sources, "organ_roundup", lambda: gather_organ_roundup(conn, letter_date), None)
    dream_day = await _read(sources, "dream_day", lambda: gather_dream_day(conn, letter_date), None)
    reviews: list[BodyChangeReviewLetterV1] = []
    review_passing = 0
    review_prs = 0
    if body_change_reviews:  # off: not read at all, and the letter has no review section
        review_truncated = False

        async def _reviews() -> list[BodyChangeReviewLetterV1]:
            nonlocal review_truncated, review_passing, review_prs
            items, review_truncated, review_passing, review_prs = await gather_body_change_reviews(
                conn, start, end)
            return items

        reviews = await _read(sources, "reviews", _reviews, [])
        if review_truncated and sources.get("reviews") is not None and sources["reviews"].status != "error":
            sources["reviews"] = sources["reviews"].model_copy(update={"truncated": True})
    return OrionDayMaterialV1(
        letter_date=letter_date,
        timezone=tz_name,
        window_start=start,
        window_end=end,
        gathered_at=now or datetime.now(timezone.utc),
        curiosity_runs=curiosity,
        curiosity_failed=failed,
        self_sense=self_sense,
        readings=readings,
        reading_journals=reading_journals,
        dream_narratives=narratives,
        dream_hypotheses=hypotheses,
        reverie_questions=questions,
        visual_reveries=visuals,
        chat_compactor=chat,
        github_compactor=github,
        world_pulse_digest=digest,
        corrections=corrections,
        temporal_day=day_block,
        walkway_day=walkway,
        juniper_chat=juniper_chat,
        temporal_core=core,
        organ_roundup=roundup,
        dream_day=dream_day,
        body_change_reviews=reviews,
        body_change_review_passing=review_passing,
        body_change_review_prs=review_prs,
        prime_day=prime_day,
        pursuits=pursuits,
        ways=ways,
        mind_changes=changes,
        reminiscence=reminiscence,
        self_description=described,
        built=built,
        sources=sources,
    )
