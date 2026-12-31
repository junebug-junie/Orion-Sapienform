"""SQL for the core-page flattening guard (``guard.py``, issue #3553).

Read by orion-durable-runs' fold tick (``app/core_page_fold.py``) and by
``scripts/core_page_guard_replay.py``. Parameters are psycopg named params.

Tables (``services/orion-sql-db/manual_migration_memory_page_guard_v1.sql``):

- ``memory_page_fold_guard``: one row per page version, the guard's flags and comparison detail.
  Written by orion-durable-runs right after it publishes the version.
- ``memory_page_review``: one row each time Juniper reviews a page version (Hub page view). The
  newest review is the guard's fixed anchor.
- ``memory_page_veto`` (``manual_migration_memory_page_veto_v1.sql``): one row per vetoed claim or
  quote. Written by the Hub page view; read by the fold, which must not say a vetoed claim again.
- ``memory_page_fold_attempt``: one row per real fold attempt that tried the LLM call (folded,
  rejected, llm_failed, publish_failed, error), with error kinds and pin counts, never page text. A night
  whose attempts were all pin-rejected leaves rows here and no guard row, so "no guard row" is never
  ambiguous; the fold also reads today's count back after a restart (the attempt budget). A night the
  read of her verified words failed carries the error kind ``her_words_unreadable`` (the pin fell back
  to pinning every quote a source holds).
- ``memory_page_fold_tick``: the nightly loop's heartbeat, one row per page, Denver day and decision
  (outside_window, done_today, attempts_spent, no_new_sources, no_sources, db_unreadable, folded, ...),
  with the first and last time it was decided and how often. Zero-attempt nights are readable here.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Iterable, Mapping

from dataclasses import replace

from orion.memory.episode.validate import quote_is_junipers_sql
from orion.memory.pages.fold import (
    EPISODE_MEMORY_KIND, PERSON_FACT_KIND, PRODUCED_BY, STANCE_KIND, PageSource, juniper_words,
)
from orion.memory.pages.guard import (
    EPOCH, GUARD_VERSION, GuardReport, PageVersion, RecordState, Veto, page_refs,
)

HISTORY_SQL = (
    "SELECT version, content, created_at FROM self_concept_history "
    "WHERE concept_id = %(cid)s AND produced_by = %(by)s ORDER BY version"
)
# Juniper's active vetoes on a page (Hub page view, issue #3588). The fold must honor every one.
VETO_SQL = (
    "SELECT created_at, refs, quote, claim FROM memory_page_veto "
    "WHERE concept_id = %(cid)s AND revoked_at IS NULL ORDER BY created_at"
)
# The newest veto activity on a page (a veto set or undone): a change the fold must answer, like a new
# source. Without it a veto waits, live in the prompt, for some unrelated record to change.
VETO_NEWEST_SQL = (
    "SELECT max(greatest(created_at, coalesce(revoked_at, created_at))) AS veto_newest FROM memory_page_veto "
    "WHERE concept_id = %(cid)s"
)
# The newest real attempt on an earlier Denver day: a veto older than it has had its night of tries, so
# it stops counting as a change (a claim the model keeps saying must not spend every night's attempts).
LAST_ATTEMPT_BEFORE_SQL = (
    "SELECT max(attempted_at) AS last_attempt FROM memory_page_fold_attempt "
    "WHERE concept_id = %(cid)s AND local_date < %(day)s"
)
# The review in effect when a given version was folded (the newest one written before it).
REVIEWED_BEFORE_SQL = (
    "SELECT version FROM memory_page_review WHERE concept_id = %(cid)s AND reviewed_at <= %(at)s "
    "ORDER BY reviewed_at DESC LIMIT 1"
)
REVIEWED_SQL = (
    "SELECT version, reviewed_at FROM memory_page_review WHERE concept_id = %(cid)s ORDER BY reviewed_at DESC LIMIT 1"
)

# One query per cited kind. gone_at: when the record stopped being servable; NULL while it is.
RECORD_SQL: dict[str, str] = {
    PERSON_FACT_KIND: (
        # A card set to not_a_person keeps its facts unmarked, but no page reads them any more.
        "SELECT 'person_fact:' || f.fact_id AS ref, f.value_text AS text, f.created_at, "
        "coalesce(f.removed_at, CASE WHEN p.status = 'active' THEN NULL "
        "ELSE coalesce(p.updated_at, f.created_at) END) AS gone_at, "
        "false AS corrects "
        "FROM person_fact f LEFT JOIN person p ON p.person_id = f.person_id WHERE f.fact_id = ANY(%(ids)s)"
    ),
    EPISODE_MEMORY_KIND: (
        "SELECT 'episode_memory:' || memory_id::text AS ref, statement AS text, created_at, "
        "CASE WHEN status = 'active' AND confirmation_state <> 'rejected' THEN NULL "
        "ELSE coalesce(invalid_at, updated_at, created_at) END AS gone_at, "
        "(supersedes_memory_id IS NOT NULL) AS corrects, (invalid_reason IS NOT DISTINCT FROM 'forgotten') AS taken_back "
        "FROM episode_memory WHERE memory_id = ANY(%(ids)s::uuid[])"
    ),
    STANCE_KIND: (
        "SELECT 'stance:' || crystallization_id::text AS ref, summary AS text, created_at, "
        "CASE WHEN status = 'active' THEN NULL ELSE coalesce(updated_at, created_at) END AS gone_at, "
        "false AS corrects "
        "FROM memory_crystallizations WHERE crystallization_id = ANY(%(ids)s::uuid[])"
    ),
}

GUARD_UPSERT_SQL = """
INSERT INTO memory_page_fold_guard (concept_id, version, entry_id, flags, prev_version, fixed_anchor_version,
    fixed_anchor_kind, rolling_anchor_version, detail, guard_version, computed_at)
VALUES (%(concept_id)s, %(version)s, %(entry_id)s, %(flags)s, %(prev_version)s, %(fixed_anchor_version)s,
    %(fixed_anchor_kind)s, %(rolling_anchor_version)s, %(detail)s::jsonb, %(guard_version)s, %(computed_at)s)
ON CONFLICT (concept_id, version) DO UPDATE SET
    entry_id = EXCLUDED.entry_id, flags = EXCLUDED.flags, prev_version = EXCLUDED.prev_version,
    fixed_anchor_version = EXCLUDED.fixed_anchor_version, fixed_anchor_kind = EXCLUDED.fixed_anchor_kind,
    rolling_anchor_version = EXCLUDED.rolling_anchor_version, detail = EXCLUDED.detail,
    guard_version = EXCLUDED.guard_version, computed_at = EXCLUDED.computed_at
"""


# Juniper's own words inside an episode memory: the evidence quotes checked against her chat prompt
# (the same evidence the supersede path calls juniper_quoted). Only a quote one of these holds is pinned.
PROMPT_QUOTES_SQL = (
    "SELECT memory_id::text AS memory_id, quote FROM episode_memory_evidence "
    "WHERE memory_id = ANY(%(ids)s::uuid[]) AND source_kind IN ('chat_prompt', 'orion_ask') AND verified "      # orion_ask: her card answer (card_answer.py)
    f"AND {quote_is_junipers_sql('episode_memory_evidence')}"
)


def episode_ids(refs: Iterable[str]) -> list[str]:
    """Queryable episode_memory ids among ``refs`` (uuids only, as RECORD_SQL)."""
    return ids_by_kind(refs, queryable=True).get(EPISODE_MEMORY_KIND, [])


def prompt_quotes_from_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Rows of PROMPT_QUOTES_SQL -> ``{"episode_memory:<id>": [quote, ...]}``."""
    out: dict[str, list[str]] = {}
    for r in rows:
        quote = str(r.get("quote") or "").strip()
        if quote:
            out.setdefault(f"{EPISODE_MEMORY_KIND}:{r['memory_id']}", []).append(quote)
    return out


def with_prompt_quotes(sources: Iterable[PageSource], quotes: Mapping[str, list[str]]) -> list[PageSource]:
    """Episode sources with their verified prompt quotes as ``juniper_words``; other sources unchanged."""
    return [replace(s, juniper_words=juniper_words(s.kind, s.text, quotes.get(s.ref, ())))
            if s.kind == EPISODE_MEMORY_KIND else s for s in sources]


ATTEMPT_INSERT_SQL = """
INSERT INTO memory_page_fold_attempt (attempt_id, concept_id, attempted_at, local_date, decision, error_kinds,
    pinned_quotes, pins_dropped, version)
VALUES (%(attempt_id)s, %(concept_id)s, %(attempted_at)s, %(local_date)s, %(decision)s, %(error_kinds)s,
    %(pinned_quotes)s, %(pins_dropped)s, %(version)s)
ON CONFLICT (attempt_id) DO NOTHING
"""
TICK_UPSERT_SQL = """
INSERT INTO memory_page_fold_tick (concept_id, local_date, decision, first_at, last_at, ticks, notes)
VALUES (%(concept_id)s, %(local_date)s, %(decision)s, %(at)s, %(at)s, 1, %(notes)s)
ON CONFLICT (concept_id, local_date, decision) DO UPDATE SET
    last_at = GREATEST(memory_page_fold_tick.last_at, EXCLUDED.last_at),
    ticks = memory_page_fold_tick.ticks + 1,
    notes = EXCLUDED.notes
"""
# Real attempts today that a veto refused: the veto fallback runs only after the veto's night was refused.
VETO_REFUSED_TODAY_SQL = (
    "SELECT count(*) AS n FROM memory_page_fold_attempt WHERE concept_id = %(cid)s AND local_date = %(day)s "
    "AND error_kinds && ARRAY['vetoed_claim_returned', 'vetoed_quote_returned']::text[]"
)
# Is the veto table there? NULL until #4112's migration: the pin then runs with no per-quote valve.
VETO_VALVE_SQL = "SELECT to_regclass('public.memory_page_veto') IS NOT NULL AS ok"
# Error kind / tick note: memory_page_veto does not exist (its migration not applied), so the fold runs with
# no vetoes. One kind whichever read found it; on #4105 alone this was pinned_without_veto_valve.
VETO_TABLE_MISSING = "veto_table_missing"
ATTEMPTS_TODAY_SQL = (
    "SELECT count(*) AS n FROM memory_page_fold_attempt WHERE concept_id = %(cid)s AND local_date = %(day)s"
)


# Attempt-row error kind: tonight's read of her verified words failed and the pin fell back.
HER_WORDS_UNREADABLE = "her_words_unreadable"


def _error_kind(err: str) -> str:
    """One check error -> its kind token. Kind-first strings ("uncited: <sentence>") use the text
    before the first colon. Bare tokens ("empty", "leftover_think") stay. A colon-free string with
    a space is treated as malformed so a future non-kind-first producer cannot leak a sentence into
    kinds/counts (Orion PR #4540 r1)."""
    s = str(err).strip()
    if not s:
        return ""
    if ":" in s:
        return s.split(":", 1)[0].strip()
    if " " in s:
        return "malformed_error"
    return s


def error_kinds(errors: Iterable[str], *, her_words_unreadable: bool = False) -> list[str]:
    """Check errors -> their kinds only ("uncited: <sentence>" -> "uncited"): errors can quote page
    text, and the attempt row must hold none. ``her_words_unreadable`` adds HER_WORDS_UNREADABLE."""
    kinds = set(error_counts(errors))
    if her_words_unreadable:
        kinds.add(HER_WORDS_UNREADABLE)
    return sorted(kinds)


def error_counts(errors: Iterable[str]) -> dict[str, int]:
    """Check errors -> how many of each kind. Values can quote page text; counts do not."""
    out: dict[str, int] = {}
    for err in errors:
        kind = _error_kind(err)
        if kind:
            out[kind] = out.get(kind, 0) + 1
    return dict(sorted(out.items()))


def versions_from_rows(rows: Iterable[Mapping[str, Any]]) -> list[PageVersion]:
    out = []
    for r in rows:
        content = str(r.get("content") or "")
        created = r.get("created_at")
        if content.strip() and isinstance(created, datetime):
            out.append(PageVersion(version=int(r["version"]), content=content, created_at=created))
    return sorted(out, key=lambda v: v.version)


# Kinds whose id column is a uuid: compared as uuid so the primary-key index serves the lookup.
_UUID_KINDS = (EPISODE_MEMORY_KIND, STANCE_KIND)
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def ids_by_kind(refs: Iterable[str], *, queryable: bool = False) -> dict[str, list[str]]:
    """``["episode_memory:<id>", ...]`` -> ``{kind: [ids]}`` for the kinds RECORD_SQL can look up.
    ``queryable``: leave out ids that are not uuids for the uuid kinds (they cannot exist, and one bad
    id would make the uuid cast fail the whole query)."""
    out: dict[str, list[str]] = {}
    for ref in dict.fromkeys(refs):
        kind, _, rid = ref.partition(":")
        if kind in RECORD_SQL and rid:
            if queryable and kind in _UUID_KINDS and not _UUID.match(rid):
                continue
            out.setdefault(kind, []).append(rid)
    return out


def records_from_rows(refs: Iterable[str], rows: Iterable[Mapping[str, Any]]) -> dict[str, RecordState]:
    """Rows of RECORD_SQL -> ``{ref: RecordState}``. A looked-up ref with no row is gone since EPOCH
    (deleted). Kinds with no lookup (self_concept_history, chat_history_log) are left out: the guard
    reads a missing entry as servable."""
    found = {str(r["ref"]): RecordState(ref=str(r["ref"]), text=str(r.get("text") or ""),
                                        created_at=r.get("created_at"), gone_at=r.get("gone_at"),
                                        corrects=bool(r.get("corrects")), taken_back=bool(r.get("taken_back")))
             for r in rows}
    out: dict[str, RecordState] = {}
    for kind, ids in ids_by_kind(refs).items():
        for rid in ids:
            ref = f"{kind}:{rid}"
            out[ref] = found.get(ref) or RecordState(ref=ref, gone_at=EPOCH)
    return out


# Fold notes (memory_page_fold_attempt.error_kinds): stored sentences citing a removed person fact, or a memory Juniper took
# back, were
# left out of the prompt (issue #5328), and whether that left nothing of the stored page.
REMOVED_FACT_SENTENCES_DROPPED = "removed_fact_sentences_dropped"
REMOVED_FACT_PAGE_ALL_DROPPED = "removed_fact_page_all_dropped"


# Memories Juniper took back ("Forget this", orion/memory/episode/card_answer.py). Only these leave the stored page this way: a
# memory that was superseded or rejected goes on as before.
TAKEN_BACK_SQL = (
    "SELECT 'episode_memory:' || memory_id::text AS ref FROM episode_memory "
    "WHERE memory_id = ANY(%(ids)s::uuid[]) AND invalid_reason = 'forgotten'"
)


def facts_to_check(content: str, sources: Iterable[PageSource]) -> list[str]:
    """The person facts a stored page cites that this fold did not read: the only ones that can be
    removed. Look them up with ``RECORD_SQL[PERSON_FACT_KIND]``, then ``gone_refs``."""
    live = {src.ref for src in sources}
    return [r for r in page_refs(content) if r.startswith(f"{PERSON_FACT_KIND}:") and r not in live]


def memories_to_check(content: str, sources: Iterable[PageSource]) -> list[str]:
    """Ids of the memories a stored page cites that this fold did not read. Look them up with ``TAKEN_BACK_SQL``."""
    live = {src.ref for src in sources}
    return episode_ids(r for r in page_refs(content) if r not in live)


def gone_refs(refs: Iterable[str], rows: Iterable[Mapping[str, Any]], at: datetime) -> set[str]:
    """Which of ``refs`` are no longer servable, from their RECORD_SQL rows. A ref with no row is gone."""
    return {ref for ref, rec in records_from_rows(refs, rows).items() if not rec.servable_at(at)}


def vetoes_from_rows(rows: Iterable[Mapping[str, Any]]) -> list[Veto]:
    out = []
    for r in rows:
        created = r.get("created_at")
        if not isinstance(created, datetime):
            continue
        out.append(Veto(created_at=created, refs=tuple(r.get("refs") or ()), quote=(r.get("quote") or None),
                        claim=str(r.get("claim") or "")))
    return out


def guard_row(report: GuardReport, *, entry_id: str | None, computed_at: datetime) -> dict[str, Any]:
    return {
        "concept_id": report.concept_id, "version": report.version, "entry_id": entry_id,
        "flags": list(report.flags),
        "prev_version": report.previous.version if report.previous else None,
        "fixed_anchor_version": report.fixed_anchor.version if report.fixed_anchor else None,
        "fixed_anchor_kind": report.fixed_anchor_kind,
        "rolling_anchor_version": report.rolling_anchor.version if report.rolling_anchor else None,
        "detail": json.dumps(report.detail()), "guard_version": GUARD_VERSION, "computed_at": computed_at,
    }


def history_params(concept_id: str) -> dict[str, str]:
    return {"cid": concept_id, "by": PRODUCED_BY}
