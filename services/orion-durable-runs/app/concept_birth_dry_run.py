"""Nightly Phase 2 birth dry-run (wiki scratch Swing 5).

Writes ``memory_page_birth_dry_run`` and copies scratch opens into ``memory_page_read``.
The archive pass writes ``memory_page_status``. Never writes ``self_concept_history``.
``MEMORY_PAGE_BIRTH_APPLY`` ships false; even if it is flipped, this patch still refuses
to birth a page.
"""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from orion.memory.pages.birth import (
    ACTIVE_CONCEPT_IDS_SQL,
    ARCHIVE_CANDIDATES_SQL,
    ARCHIVE_STATUS_SQL,
    BIRTH_DEMAND_SQL,
    BIRTH_WINDOW_TOTALS_SQL,
    DEFAULT_ARCHIVE_DAYS,
    DEFAULT_WINDOW_DAYS,
    DRY_RUN_UPSERT_SQL,
    READ_INSERT_SQL,
    BirthDryRunReport,
    evaluate_birth_candidates,
    load_birth_denylist,
    scratch_opens_to_read_rows,
)

logger = logging.getLogger("orion-durable-runs.concept-birth-dry-run")
ZONE = ZoneInfo("America/Denver")


def _psycopg_sql(sql: str) -> str:
    """birth.py templates use asyncpg ``$n`` placeholders; durable-runs uses psycopg ``%s``.

    LIKE patterns contain ``%``, which psycopg treats as a placeholder unless doubled.
    Escape first, then swap every ``$n`` for ``%s``, including ``$10`` and above.
    Call this only when passing query params.
    """
    out = sql.replace("%", "%%")
    return re.sub(r"\$(\d+)", "%s", out)


def scratch_slugs_from_wiki(wiki_root: Path) -> set[str]:
    """Scratch slugs and their leaf names, so a birth cannot steal a slug graduation may claim.

    A missing folder is unreadable, not empty: fail closed so a collision cannot hide.
    """
    if not wiki_root.is_dir():
        raise FileNotFoundError(f"wiki folder unreadable: {wiki_root}")
    slugs: set[str] = set()
    for path in wiki_root.rglob("*.md"):
        if path.name.startswith(".") or path.name.endswith(".v1.md"):
            continue
        # version files are ``slug.vN.md``; current pages are ``slug.md`` (nested ok).
        name = path.name
        if ".v" in name and name.rsplit(".v", 1)[-1][:-3].isdigit():
            continue
        rel = path.relative_to(wiki_root).with_suffix("").as_posix()
        if rel.startswith("pending/") or "/versions/" in f"/{rel}/":
            continue
        slugs.add(rel.lower())
        slugs.add(path.stem.lower())
    return slugs


class ConceptBirthDryRunner:
    def __init__(self, *, settings: Any, pool: Any, wiki_root: Path | None = None) -> None:
        self.settings = settings
        self.pool = pool
        wiki = wiki_root
        if wiki is None:
            raw = str(getattr(settings, "emergence_projector_wiki_dir", "") or "").strip()
            wiki = Path(raw) if raw else Path("/mnt/orion-fcc/wiki")
        self.wiki_root = wiki
        self._done_on: date | None = None

    async def run_once(self, now: datetime | None = None) -> BirthDryRunReport:
        at = now or datetime.now(timezone.utc)
        run_date = at.astimezone(ZONE).date()
        apply = bool(getattr(self.settings, "memory_page_birth_apply", False))
        if apply:
            logger.warning("memory_page_birth_apply_ignored reason=swing5_dry_run_only")

        demand_rows: list[dict[str, Any]] = []
        totals = {"all_hub_total_turns": 0, "juniper_spoke_total_turns": 0}
        existing: list[str] = []
        async with self.pool.connection() as conn:
            try:
                demand_rows = [
                    dict(r) for r in await (
                        await conn.execute(_psycopg_sql(BIRTH_DEMAND_SQL), (DEFAULT_WINDOW_DAYS,))
                    ).fetchall()
                ]
                tot = await (
                    await conn.execute(_psycopg_sql(BIRTH_WINDOW_TOTALS_SQL), (DEFAULT_WINDOW_DAYS,))
                ).fetchone()
                if tot:
                    totals = dict(tot)
                existing = [
                    str(dict(r).get("concept_id") or "")
                    for r in await (await conn.execute(ACTIVE_CONCEPT_IDS_SQL)).fetchall()
                ]
            except Exception as exc:
                from psycopg.errors import UndefinedTable

                if not isinstance(exc, UndefinedTable):
                    raise
                logger.warning("memory_page_birth_dry_run_unreadable err=%s", type(exc).__name__)
                try:
                    await conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                return BirthDryRunReport(
                    run_date=run_date, all_hub_total_turns=0, juniper_spoke_total_turns=0,
                    raw_ge_min=0, after_min_memories=0, after_denylist=0,
                )

            try:
                scratch = scratch_slugs_from_wiki(self.wiki_root)
            except OSError as exc:
                logger.warning("memory_page_birth_wiki_unreadable err=%s wiki=%s", type(exc).__name__, self.wiki_root)
                return BirthDryRunReport(
                    run_date=run_date, all_hub_total_turns=0, juniper_spoke_total_turns=0,
                    raw_ge_min=0, after_min_memories=0, after_denylist=0,
                )
            report = evaluate_birth_candidates(
                demand_rows,
                run_date=run_date,
                denylist=load_birth_denylist(),
                scratch_slugs=scratch,
                existing_concept_ids=existing,
                all_hub_total_turns=int(totals.get("all_hub_total_turns") or 0),
                juniper_spoke_total_turns=int(totals.get("juniper_spoke_total_turns") or 0),
            )
            upsert = _psycopg_sql(DRY_RUN_UPSERT_SQL)
            for cand in report.candidates:
                await conn.execute(upsert, (
                    run_date, cand.referent_key, cand.all_hub_turns, cand.juniper_spoke_turns,
                    cand.distinct_memories, cand.denylist_hit, cand.scratch_collision, cand.eligible,
                ))
            if self.wiki_root is not None:
                insert = _psycopg_sql(READ_INSERT_SQL)
                for row in scratch_opens_to_read_rows(self.wiki_root):
                    try:
                        await conn.execute(insert, (
                            row["read_id"], row["concept_id"], row["version"], row["turn_id"],
                            row["read_at"], row["source_kind"], row["ref_id"],
                        ))
                    except Exception as exc:
                        from psycopg.errors import UndefinedTable

                        if not isinstance(exc, UndefinedTable):
                            raise
                        logger.warning("memory_page_read_wiki_copy_failed err=%s", type(exc).__name__)
                        break
            try:
                archived = [
                    str(dict(r).get("concept_id") or "")
                    for r in await (
                        await conn.execute(_psycopg_sql(ARCHIVE_CANDIDATES_SQL), (DEFAULT_ARCHIVE_DAYS,))
                    ).fetchall()
                ]
                archive_sql = _psycopg_sql(ARCHIVE_STATUS_SQL)
                for cid in archived:
                    if cid.startswith("page:concept:"):
                        await conn.execute(archive_sql, (cid, "unused_30d"))
            except Exception as exc:
                from psycopg.errors import UndefinedTable

                if not isinstance(exc, UndefinedTable):
                    raise
                logger.warning("memory_page_archive_pass_skipped err=%s", type(exc).__name__)
            try:
                await conn.commit()
            except Exception:  # noqa: BLE001 -- autocommit pools have no commit
                pass

        logger.info(report.summary_line())
        self._done_on = run_date
        return report


async def run_birth_dry_run_forever(runner: ConceptBirthDryRunner, stop: asyncio.Event) -> None:
    """Once per Denver day, inside the core-page fold window."""
    interval = max(60.0, float(getattr(runner.settings, "core_page_fold_poll_sec", 600) or 600))
    start = int(getattr(runner.settings, "core_page_fold_hour_local", 1) or 1)
    end = int(getattr(runner.settings, "core_page_fold_end_hour_local", 3) or 3)
    while not stop.is_set():
        now = datetime.now(timezone.utc)
        local = now.astimezone(ZONE)
        if start <= local.hour < end and runner._done_on != local.date():
            try:
                await runner.run_once(now=now)
            except Exception:  # noqa: BLE001
                logger.exception("memory_page_birth_dry_run_tick_failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass
