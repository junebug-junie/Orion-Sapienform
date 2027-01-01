"""Core memory Phase 2: concept-page birth dry-run, archive rules, and read-ledger helpers (Swing 5).

Specs:
  docs/superpowers/specs/2026-12-06-core-memory-concept-growth-phase2-design.md
  docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md (Swing 5)

Pure selection + SQL templates. No LLM call here: Swing 5 ships dry-run only
(``MEMORY_PAGE_BIRTH_APPLY=false``). Birth apply is a separate later patch after Juniper
reviews the live dry-run ladder.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping, Sequence

import yaml

from orion.dig.wiki import CORE_PAGE_SLUGS
from orion.schemas.said import words_are_junipers_sql

CONCEPT_PAGE_PREFIX = "page:concept:"
CORE_PAGE_IDS: frozenset[str] = frozenset(f"page:{slug}" for slug in CORE_PAGE_SLUGS)
VALID_SOURCE_KINDS: frozenset[str] = frozenset({
    "dig.page",
    "dig.pages",
    "dig.know",
    "dig.wiki",
    "dig.wiki.list",
    "prompt_slot",
})

DEFAULT_MIN_TURNS = 3
DEFAULT_MIN_MEMORIES = 2
DEFAULT_WINDOW_DAYS = 14
DEFAULT_ARCHIVE_DAYS = 30
DEFAULT_DENYLIST_PATH = Path(__file__).resolve().with_name("birth_denylist.yaml")

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9-]+")
_SLUG_DASH_RE = re.compile(r"-{2,}")


@dataclass(frozen=True)
class BirthDenylist:
    blocked_keys: frozenset[str] = frozenset()
    blocked_prefixes: tuple[str, ...] = ()

    def matches(self, referent_key: str) -> bool:
        key = str(referent_key or "").strip().lower()
        if not key:
            return True
        if key in self.blocked_keys:
            return True
        return any(key.startswith(prefix) for prefix in self.blocked_prefixes)


def load_birth_denylist(path: Path | None = None) -> BirthDenylist:
    """Load the checked-in birth denylist YAML. Fails closed if unreadable."""
    target = path or DEFAULT_DENYLIST_PATH
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    keys = frozenset(str(k).strip().lower() for k in (data.get("blocked_keys") or []) if str(k).strip())
    prefixes = tuple(str(p).strip().lower() for p in (data.get("blocked_prefixes") or []) if str(p).strip())
    return BirthDenylist(blocked_keys=keys, blocked_prefixes=prefixes)


def is_core_page_id(concept_id: str) -> bool:
    return str(concept_id or "").strip().lower() in CORE_PAGE_IDS


def is_concept_page_id(concept_id: str) -> bool:
    cid = str(concept_id or "").strip().lower()
    return cid.startswith(CONCEPT_PAGE_PREFIX) and len(cid) > len(CONCEPT_PAGE_PREFIX)


def slug_from_referent(referent_key: str) -> str:
    """Turn a referent_key like ``concept:drag-race`` into a clean single-segment slug."""
    raw = str(referent_key or "").strip().lower()
    if ":" in raw:
        _, _, tail = raw.partition(":")
        raw = tail or raw
    slug = _SLUG_CLEAN_RE.sub("-", raw)
    slug = _SLUG_DASH_RE.sub("-", slug).strip("-")
    return slug[:63]


def concept_id_for_slug(slug: str) -> str:
    clean = str(slug or "").strip().lower()
    if clean in CORE_PAGE_SLUGS:
        return f"page:{clean}"
    if clean.startswith("page:"):
        return clean
    return f"{CONCEPT_PAGE_PREFIX}{clean}"


@dataclass(frozen=True)
class BirthCandidate:
    referent_key: str
    slug: str
    concept_id: str
    all_hub_turns: int
    juniper_spoke_turns: int
    distinct_memories: int
    denylist_hit: bool
    scratch_collision: bool
    existing_page: bool
    eligible: bool


@dataclass(frozen=True)
class BirthDryRunReport:
    run_date: date
    all_hub_total_turns: int
    juniper_spoke_total_turns: int
    raw_ge_min: int
    after_min_memories: int
    after_denylist: int
    candidates: tuple[BirthCandidate, ...] = field(default_factory=tuple)

    def summary_line(self) -> str:
        return (
            f"memory_page_birth_dry_run date={self.run_date.isoformat()} "
            f"recall_served_all_hub_turns={self.all_hub_total_turns} "
            f"juniper_spoke_turns={self.juniper_spoke_total_turns} "
            f"raw_ge_min={self.raw_ge_min} after_min_memories={self.after_min_memories} "
            f"eligible={self.after_denylist}"
        )


def evaluate_birth_candidates(
    rows: Iterable[Mapping[str, Any]],
    *,
    run_date: date,
    denylist: BirthDenylist,
    scratch_slugs: Collection[str] = (),
    existing_concept_ids: Collection[str] = (),
    all_hub_total_turns: int = 0,
    juniper_spoke_total_turns: int = 0,
    min_turns: int = DEFAULT_MIN_TURNS,
    min_memories: int = DEFAULT_MIN_MEMORIES,
) -> BirthDryRunReport:
    """Evaluate birth demand rows into the Phase 2 dry-run ladder.

    - Birth threshold (``>= min_turns``) uses **Juniper-spoke** turns only.
    - ``all_hub_turns`` is preserved side-by-side on every row so hub-grounding noise stays visible.
    - Scratch wiki slugs are excluded (``scratch_collision=True``): graduation owns that path.
    """
    scratch_set = {str(s).strip().lower() for s in scratch_slugs if str(s).strip()}
    existing_set = {str(c).strip().lower() for c in existing_concept_ids if str(c).strip()}

    out: list[BirthCandidate] = []

    for row in rows:
        key = str(row.get("referent_key") or "").strip()
        if not key:
            continue
        all_hub = int(row.get("all_hub_turns") or 0)
        spoke = int(row.get("juniper_spoke_turns") or 0)
        memories = int(row.get("distinct_memories") or 0)
        slug = slug_from_referent(key)
        cid = f"{CONCEPT_PAGE_PREFIX}{slug}" if slug else ""
        denied = denylist.matches(key) or not slug or slug in CORE_PAGE_SLUGS
        scratch_hit = slug in scratch_set
        already_exists = cid in existing_set or cid in CORE_PAGE_IDS

        meets_turns = spoke >= min_turns
        meets_memories = meets_turns and memories >= min_memories
        eligible = meets_memories and not denied and not scratch_hit and not already_exists

        out.append(BirthCandidate(
            referent_key=key,
            slug=slug,
            concept_id=cid,
            all_hub_turns=all_hub,
            juniper_spoke_turns=spoke,
            distinct_memories=memories,
            denylist_hit=denied,
            scratch_collision=scratch_hit,
            existing_page=already_exists,
            eligible=eligible,
        ))

    slug_counts: dict[str, int] = {}
    for cand in out:
        if cand.slug:
            slug_counts[cand.slug] = slug_counts.get(cand.slug, 0) + 1
    collided = {slug for slug, n in slug_counts.items() if n > 1}
    if collided:
        out = [
            BirthCandidate(
                referent_key=c.referent_key,
                slug=c.slug,
                concept_id=c.concept_id,
                all_hub_turns=c.all_hub_turns,
                juniper_spoke_turns=c.juniper_spoke_turns,
                distinct_memories=c.distinct_memories,
                denylist_hit=c.denylist_hit,
                scratch_collision=c.scratch_collision,
                existing_page=c.existing_page,
                eligible=False if c.slug in collided else c.eligible,
            )
            for c in out
        ]

    raw_ge_min = sum(1 for c in out if c.juniper_spoke_turns >= min_turns)
    after_min_memories = sum(
        1 for c in out if c.juniper_spoke_turns >= min_turns and c.distinct_memories >= min_memories
    )
    after_denylist = sum(1 for c in out if c.eligible)
    out.sort(key=lambda c: (-int(c.eligible), -c.juniper_spoke_turns, -c.distinct_memories, c.referent_key))
    return BirthDryRunReport(
        run_date=run_date,
        all_hub_total_turns=int(all_hub_total_turns),
        juniper_spoke_total_turns=int(juniper_spoke_total_turns),
        raw_ge_min=raw_ge_min,
        after_min_memories=after_min_memories,
        after_denylist=after_denylist,
        candidates=tuple(out),
    )


def check_active_sources(
    cited_ids: Sequence[str],
    active_ids: Collection[str],
    *,
    min_sources: int = DEFAULT_MIN_MEMORIES,
) -> tuple[bool, list[str]]:
    """Gate for concept-page birth/re-fold: requires >= ``min_sources`` distinct active sources,
    and every cited id must still be active (not superseded or rejected)."""
    active = {str(x).strip() for x in active_ids if str(x).strip()}
    distinct_cited = list(dict.fromkeys(str(x).strip() for x in cited_ids if str(x).strip()))
    errors: list[str] = []
    if len(distinct_cited) < min_sources:
        errors.append(f"fewer_than_{min_sources}_source_memories")
    inactive = [cid for cid in distinct_cited if cid not in active]
    if inactive:
        errors.append(f"inactive_source_cite:{len(inactive)}")
    return (not errors), errors


def deterministic_wiki_read_id(slug: str, version: int | None, turn_id: str | None, opened_at: str) -> str:
    """Stable read_id so copying .opens.jsonl into memory_page_read is idempotent."""
    raw = f"dig.wiki|{slug}|{version or ''}|{turn_id or ''}|{opened_at}"
    return "wikiopen-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def scratch_opens_to_read_rows(wiki_root: Path) -> list[dict[str, Any]]:
    """Read ``wiki/.opens.jsonl`` into ``memory_page_read`` insert dicts (source_kind='dig.wiki').

    The jsonl remains the scratch authority; this only projects lines for the Postgres ledger.
    Malformed lines are skipped rather than breaking the sync.
    """
    log_path = wiki_root / ".opens.jsonl"
    if not log_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            item = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        slug = str(item.get("slug") or "").strip()
        opened_at = str(item.get("opened_at") or "").strip()
        if not slug or not opened_at:
            continue
        version_raw = item.get("version")
        version = int(version_raw) if isinstance(version_raw, int) else None
        turn_id = str(item.get("turn_id") or "").strip() or None
        try:
            read_at = datetime.fromisoformat(opened_at.replace("Z", "+00:00"))
            if read_at.tzinfo is None:
                read_at = read_at.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        rows.append({
            "read_id": deterministic_wiki_read_id(slug, version, turn_id, opened_at),
            "concept_id": f"wiki:{slug}",
            "version": version,
            "turn_id": turn_id,
            "read_at": read_at,
            "source_kind": "dig.wiki",
            "ref_id": slug,
        })
    return rows


# --- SQL templates -----------------------------------------------------------------------------

# Juniper-spoke turn set (spec 2026-12-25 + 2026-12-06):
#   chat_history_log.source = 'hub_orion' AND non-empty prompt AND a sighting on
#   chat.correlation_id or chat.reply_turn_id, AND words_are_junipers_sql.
#   Recall and dig.page store the motor turn id, which live is often reply_turn_id.
#   AI Town (chat_quick) and hub-grounding-only corr ids never count as Juniper-spoke.
_SPOKE_SIGHTING = """
      AND EXISTS (
          SELECT 1
          FROM cockpit_turn_sighting s
          WHERE s.correlation_id::text = c.correlation_id::text
             OR (
                 c.reply_turn_id IS NOT NULL
                 AND s.correlation_id::text = c.reply_turn_id::text
             )
      )
"""
_SPOKE_IDS = """
    SELECT chat_corr AS corr_id FROM spoke_chat
    UNION
    SELECT reply_corr FROM spoke_chat WHERE reply_corr IS NOT NULL
"""
BIRTH_DEMAND_SQL = f"""
WITH window_start AS (
    SELECT now() - make_interval(days => $1::int) AS since_ts
),
sighting_turns AS (
    SELECT DISTINCT correlation_id::text AS corr_id
    FROM cockpit_turn_sighting, window_start
    WHERE created_at >= since_ts AND correlation_id IS NOT NULL
),
spoke_chat AS (
    SELECT
        c.correlation_id::text AS chat_corr,
        nullif(btrim(c.reply_turn_id::text), '') AS reply_corr
    FROM chat_history_log c
    CROSS JOIN window_start w
    WHERE c.created_at >= w.since_ts
      AND c.source = 'hub_orion'
      AND coalesce(btrim(c.prompt), '') <> ''
      AND {words_are_junipers_sql("c")}
{_SPOKE_SIGHTING}
),
juniper_spoke AS (
{_SPOKE_IDS}
),
served AS (
    SELECT
        r.corr_id::text AS corr_id,
        replace(elem, 'episode_memory:', '') AS memory_id
    FROM recall_telemetry r
    CROSS JOIN window_start w
    CROSS JOIN LATERAL jsonb_array_elements_text(
        CASE WHEN jsonb_typeof(r.selected_ids) = 'array' THEN r.selected_ids ELSE '[]'::jsonb END
    ) AS elem
    WHERE r.created_at >= w.since_ts
      AND r.lived_status = 'ok'
      AND elem LIKE 'episode_memory:%'
),
opened AS (
    SELECT
        r.turn_id::text AS corr_id,
        replace(r.concept_id, 'page:concept:', '') AS slug
    FROM memory_page_read r
    CROSS JOIN window_start w
    WHERE r.read_at >= w.since_ts
      AND r.source_kind = 'dig.page'
      AND r.concept_id LIKE 'page:concept:%'
      AND r.turn_id IS NOT NULL
),
demand_turns AS (
    SELECT
        emr.referent_key,
        sv.corr_id,
        sv.memory_id
    FROM served sv
    JOIN episode_memory_referent emr ON emr.memory_id::text = sv.memory_id
    UNION
    SELECT
        emr.referent_key,
        op.corr_id,
        NULL::text AS memory_id
    FROM opened op
    JOIN episode_memory_referent emr
      ON regexp_replace(emr.referent_key, '^[^:]+:', '') = op.slug
      OR emr.referent_key = op.slug
),
by_referent AS (
    SELECT
        dt.referent_key,
        count(DISTINCT CASE WHEN st.corr_id IS NOT NULL THEN dt.corr_id END)::int AS all_hub_turns,
        count(DISTINCT CASE WHEN js.corr_id IS NOT NULL THEN dt.corr_id END)::int AS juniper_spoke_turns,
        count(DISTINCT dt.memory_id)::int AS distinct_memories
    FROM demand_turns dt
    LEFT JOIN sighting_turns st ON st.corr_id = dt.corr_id
    LEFT JOIN juniper_spoke js ON js.corr_id = dt.corr_id
    WHERE st.corr_id IS NOT NULL OR js.corr_id IS NOT NULL
    GROUP BY dt.referent_key
)
SELECT referent_key, all_hub_turns, juniper_spoke_turns, distinct_memories
FROM by_referent
WHERE all_hub_turns >= 1
ORDER BY juniper_spoke_turns DESC, distinct_memories DESC, referent_key ASC
"""

BIRTH_WINDOW_TOTALS_SQL = f"""
WITH window_start AS (
    SELECT now() - make_interval(days => $1::int) AS since_ts
),
sighting_turns AS (
    SELECT DISTINCT correlation_id::text AS corr_id
    FROM cockpit_turn_sighting, window_start
    WHERE created_at >= since_ts AND correlation_id IS NOT NULL
),
spoke_chat AS (
    SELECT
        c.correlation_id::text AS chat_corr,
        nullif(btrim(c.reply_turn_id::text), '') AS reply_corr
    FROM chat_history_log c
    CROSS JOIN window_start w
    WHERE c.created_at >= w.since_ts
      AND c.source = 'hub_orion'
      AND coalesce(btrim(c.prompt), '') <> ''
      AND {words_are_junipers_sql("c")}
{_SPOKE_SIGHTING}
),
juniper_spoke AS (
{_SPOKE_IDS}
),
lived_ok AS (
    SELECT DISTINCT r.corr_id::text AS corr_id
    FROM recall_telemetry r
    CROSS JOIN window_start w
    CROSS JOIN LATERAL jsonb_array_elements_text(
        CASE WHEN jsonb_typeof(r.selected_ids) = 'array' THEN r.selected_ids ELSE '[]'::jsonb END
    ) AS elem
    WHERE r.created_at >= w.since_ts
      AND r.lived_status = 'ok'
      AND elem LIKE 'episode_memory:%'
)
SELECT
    count(DISTINCT CASE WHEN st.corr_id IS NOT NULL THEN l.corr_id END)::int AS all_hub_total_turns,
    count(DISTINCT CASE WHEN js.corr_id IS NOT NULL THEN l.corr_id END)::int AS juniper_spoke_total_turns
FROM lived_ok l
LEFT JOIN sighting_turns st ON st.corr_id = l.corr_id
LEFT JOIN juniper_spoke js ON js.corr_id = l.corr_id
"""

DRY_RUN_UPSERT_SQL = """
INSERT INTO memory_page_birth_dry_run (
    run_date, referent_key, all_hub_turns, juniper_spoke_turns, distinct_memories,
    denylist_hit, scratch_collision, eligible, computed_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, now())
ON CONFLICT (run_date, referent_key) DO UPDATE SET
    all_hub_turns = EXCLUDED.all_hub_turns,
    juniper_spoke_turns = EXCLUDED.juniper_spoke_turns,
    distinct_memories = EXCLUDED.distinct_memories,
    denylist_hit = EXCLUDED.denylist_hit,
    scratch_collision = EXCLUDED.scratch_collision,
    eligible = EXCLUDED.eligible,
    computed_at = EXCLUDED.computed_at
"""

READ_INSERT_SQL = """
INSERT INTO memory_page_read (read_id, concept_id, version, turn_id, read_at, source_kind, ref_id)
VALUES ($1, $2, $3, $4, $5, $6, $7)
ON CONFLICT (read_id) DO NOTHING
"""

RESTORE_STATUS_SQL = """
INSERT INTO memory_page_status (concept_id, status, archived_at, restored_at, status_reason)
VALUES ($1, 'active', NULL, now(), 'opened')
ON CONFLICT (concept_id) DO UPDATE SET
    status = 'active',
    restored_at = now(),
    status_reason = 'opened'
"""

ARCHIVE_STATUS_SQL = """
INSERT INTO memory_page_status (concept_id, status, archived_at, restored_at, status_reason)
VALUES ($1, 'archived', now(), NULL, $2)
ON CONFLICT (concept_id) DO UPDATE SET
    status = 'archived',
    archived_at = now(),
    status_reason = EXCLUDED.status_reason
"""

# Concept-page archive candidates: non-core page:concept:* with no Orion-turn dig.page open
# in the last $1 days. A rewrite does not reset the clock. Never-opened pages use the first write
# as the start. A restore starts a new window. dig.pages, dig.know, and prompt_slot never reset
# the clock. Survival matches scratch archive: a non-null turn_id, not Juniper-spoke only.
ARCHIVE_CANDIDATES_SQL = """
WITH cutoff AS (
    SELECT now() - make_interval(days => $1::int) AS ts
),
latest_page AS (
    SELECT concept_id, min(created_at) AS born_at
    FROM self_concept_history
    WHERE concept_id LIKE 'page:concept:%'
    GROUP BY concept_id
),
latest_open AS (
    SELECT r.concept_id, max(r.read_at) AS last_open
    FROM memory_page_read r
    WHERE r.source_kind = 'dig.page'
      AND r.concept_id LIKE 'page:concept:%'
      AND r.turn_id IS NOT NULL
      AND EXISTS (
          SELECT 1 FROM cockpit_turn_sighting s
          WHERE s.correlation_id::text = r.turn_id::text
      )
    GROUP BY r.concept_id
)
SELECT lp.concept_id
FROM latest_page lp
LEFT JOIN latest_open lo ON lo.concept_id = lp.concept_id
LEFT JOIN memory_page_status st ON st.concept_id = lp.concept_id
CROSS JOIN cutoff c
WHERE coalesce(st.status, 'active') <> 'archived'
  AND GREATEST(
        coalesce(lo.last_open, lp.born_at),
        coalesce(st.restored_at, lp.born_at)
      ) <= c.ts
ORDER BY lp.concept_id
"""

ACTIVE_CONCEPT_IDS_SQL = """
SELECT DISTINCT h.concept_id
FROM self_concept_history h
LEFT JOIN memory_page_status st ON st.concept_id = h.concept_id
WHERE h.concept_id LIKE 'page:concept:%'
  AND coalesce(st.status, 'active') <> 'archived'
ORDER BY h.concept_id
"""
