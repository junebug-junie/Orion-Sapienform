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
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Iterable, Mapping

from orion.memory.pages.fold import EPISODE_MEMORY_KIND, PERSON_FACT_KIND, PRODUCED_BY, STANCE_KIND
from orion.memory.pages.guard import EPOCH, GUARD_VERSION, GuardReport, PageVersion, RecordState, Veto

HISTORY_SQL = (
    "SELECT version, content, created_at FROM self_concept_history "
    "WHERE concept_id = %(cid)s AND produced_by = %(by)s ORDER BY version"
)
# Juniper's active vetoes on a page (Hub page view, issue #3588). The fold must honor every one.
VETO_SQL = (
    "SELECT created_at, refs, quote, claim FROM memory_page_veto "
    "WHERE concept_id = %(cid)s AND revoked_at IS NULL ORDER BY created_at"
)
REVIEWED_SQL = (
    "SELECT version FROM memory_page_review WHERE concept_id = %(cid)s ORDER BY reviewed_at DESC LIMIT 1"
)

# One query per cited kind. gone_at: when the record stopped being servable; NULL while it is.
RECORD_SQL: dict[str, str] = {
    PERSON_FACT_KIND: (
        "SELECT 'person_fact:' || f.fact_id AS ref, f.value_text AS text, f.created_at, f.removed_at AS gone_at "
        "FROM person_fact f WHERE f.fact_id = ANY(%(ids)s)"
    ),
    EPISODE_MEMORY_KIND: (
        "SELECT 'episode_memory:' || memory_id::text AS ref, statement AS text, created_at, "
        "CASE WHEN status = 'active' AND confirmation_state <> 'rejected' THEN NULL "
        "ELSE coalesce(invalid_at, updated_at, created_at) END AS gone_at "
        "FROM episode_memory WHERE memory_id = ANY(%(ids)s::uuid[])"
    ),
    STANCE_KIND: (
        "SELECT 'stance:' || crystallization_id::text AS ref, summary AS text, created_at, "
        "CASE WHEN status = 'active' THEN NULL ELSE coalesce(updated_at, created_at) END AS gone_at "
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
                                        created_at=r.get("created_at"), gone_at=r.get("gone_at"))
             for r in rows}
    out: dict[str, RecordState] = {}
    for kind, ids in ids_by_kind(refs).items():
        for rid in ids:
            ref = f"{kind}:{rid}"
            out[ref] = found.get(ref) or RecordState(ref=ref, gone_at=EPOCH)
    return out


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
