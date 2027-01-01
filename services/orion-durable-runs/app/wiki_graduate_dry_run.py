"""Nightly scratch-wiki graduation dry-run (wiki scratch Swing 6).

Reads the wiki folder, counts Juniper-spoke opens, writes ``wiki_graduate_dry_run``,
and writes ``wiki/pending/<slug>.md`` when the wiki mount is writable.
Never writes ``self_concept_history``. ``ORION_WIKI_GRADUATE_APPLY`` ships false;
even if flipped, this patch still refuses to graduate a page.
"""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from orion.memory.pages.graduate import (
    DRY_RUN_UPSERT_SQL,
    SPOKE_JOIN_TOTALS_SQL,
    SPOKE_TURN_IDS_SQL,
    WINDOW_DAYS,
    GraduationDryRunReport,
    evaluate_graduation_candidates,
    write_pending_reviews,
)

logger = logging.getLogger("orion-durable-runs.wiki-graduate-dry-run")
ZONE = ZoneInfo("America/Denver")
DRY_RUN_TABLE = "wiki_graduate_dry_run"


def _psycopg_sql(sql: str) -> str:
    """graduate.py templates use asyncpg ``$n`` placeholders; durable-runs uses psycopg ``%s``.

    Replace every ``$n``, including ``$10`` and above. A 1..9 loop turns ``$10`` into ``%s0``.
    """
    out = sql.replace("%", "%%")
    return re.sub(r"\$(\d+)", "%s", out)


class WikiGraduateDryRunner:
    def __init__(self, *, settings: Any, pool: Any, wiki_root: Path | None = None) -> None:
        self.settings = settings
        self.pool = pool
        wiki = wiki_root
        if wiki is None:
            raw = str(getattr(settings, "emergence_projector_wiki_dir", "") or "").strip()
            wiki = Path(raw) if raw else Path("/mnt/orion-fcc/wiki")
        self.wiki_root = wiki
        self._done_on: date | None = None

    async def run_once(self, now: datetime | None = None) -> GraduationDryRunReport:
        at = now or datetime.now(timezone.utc)
        run_date = at.astimezone(ZONE).date()
        apply = bool(getattr(self.settings, "orion_wiki_graduate_apply", False))
        if apply:
            logger.warning("orion_wiki_graduate_apply_ignored reason=swing6_dry_run_only")
        if not self.wiki_root.is_dir() or self.wiki_root.is_symlink():
            logger.warning("wiki_graduate_wiki_unreadable wiki=%s", self.wiki_root)

        spoke: set[str] = set()
        joined = 0
        total = 0
        async with self.pool.connection() as conn:
            try:
                spoke = {
                    str(dict(r).get("spoke_turn_id") or "")
                    for r in await (
                        await conn.execute(_psycopg_sql(SPOKE_TURN_IDS_SQL), (WINDOW_DAYS,))
                    ).fetchall()
                    if dict(r).get("spoke_turn_id")
                }
                tot = await (
                    await conn.execute(_psycopg_sql(SPOKE_JOIN_TOTALS_SQL), (WINDOW_DAYS,))
                ).fetchone()
                if tot:
                    row = dict(tot)
                    joined = int(row.get("joined") or 0)
                    total = int(row.get("hub_orion_with_prompt") or 0)
            except Exception as exc:
                from psycopg.errors import UndefinedTable

                if not isinstance(exc, UndefinedTable):
                    raise
                logger.warning("wiki_graduate_dry_run_unreadable err=%s", type(exc).__name__)
                try:
                    await conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
                return GraduationDryRunReport()

            report = evaluate_graduation_candidates(
                self.wiki_root,
                spoke_turn_ids=spoke,
                now=at,
                joined=joined,
                hub_orion_with_prompt=total,
            )
            if report.denylist_unreadable:
                logger.warning("wiki_graduate_denylist_unreadable")
            upsert = _psycopg_sql(DRY_RUN_UPSERT_SQL)
            for cand in report.candidates:
                await conn.execute(upsert, (
                    run_date, cand.slug, cand.status, cand.spoke_opens, cand.opens,
                    ",".join(cand.turn_ids), ",".join(cand.missing_links),
                    cand.lint_ok, cand.eligible, joined, total,
                    report.wiki_opens, report.wiki_opens_not_spoke,
                ))
            try:
                await conn.commit()
            except Exception:  # noqa: BLE001 -- autocommit pools have no commit
                pass

        try:
            write_pending_reviews(self.wiki_root, report)
        except OSError as exc:
            logger.warning(
                "wiki_graduate_pending_unwritable err=%s wiki=%s",
                type(exc).__name__, self.wiki_root,
            )

        logger.info(report.summary_line())
        self._done_on = run_date
        return report


async def run_graduate_dry_run_forever(runner: WikiGraduateDryRunner, stop: asyncio.Event) -> None:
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
                logger.exception("wiki_graduate_dry_run_tick_failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass
