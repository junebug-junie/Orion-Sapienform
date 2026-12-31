"""What Orion set for the start of their own curiosity and self-inquiry runs: copied, read, and counted.

Design: docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md. The same path as Orion's switch for
watching a game (scripts/retro_watch.py): ``dig shown`` files an act of ``orion.shown_choice``, this copies it into
``orion_shown_choice`` once a minute and before each run, and the run reads the table. So a choice survives restarts.

A run whose choices cannot be read is a normal run, with no section about them. Unlike the watch, no last value is kept:
code must never act on, or tell Orion about, a choice it did not just read.

Log lines: ``shown_choice_copied``, ``shown_choice_unreadable``, ``shown_run``, ``shown_run_unrecorded``,
``shown_not_in_force`` (the switch is off and Orion has something set: the choice was read from the ledger, and a run said so).
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from orion.curiosity import shown as S

logger = logging.getLogger("orion-hub.shown_desk")

SYNC_FIRST_DAYS = 400      # the first copy after a start reaches back this far
SYNC_DAYS = 2
SYNC_EVERY_SEC = 60.0
READ_TIMEOUT_SEC = 3.0
SINCE_TIMEOUT_SEC = 1.0    # for each setting: a slow count must not cost the choice itself
HISTORY_SHOWN = 50

ACTS_SQL = f"""
SELECT a.act_id, a.object_ref, a.test_before, a.outcome_note, a.session_id, coalesce(a.opened_at, a.created_at) AS set_at
FROM grammar_acts a
WHERE a.verb = 'regulate' AND a.actor = '{S.CHOICE_ACTOR}'
  AND a.opened_at >= now() - make_interval(days => $1)
  AND NOT EXISTS (SELECT 1 FROM orion_shown_choice c WHERE c.choice_id = 'act:' || a.act_id AND c.why IS NOT NULL)
ORDER BY a.opened_at
"""
# The reason comes with the act's close, which can land after the first copy.
COPY_SQL = """
INSERT INTO orion_shown_choice (choice_id, setting, level, why, act_id, correlation_id, set_at, until_at)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
ON CONFLICT (choice_id) DO UPDATE SET why = COALESCE(orion_shown_choice.why, EXCLUDED.why)
"""
# The stamp that says Hub is reading the choices (S.READING_SQL): dig shown and the stance line go by it.
STAMP_SQL = "INSERT INTO orion_shown_desk (id, read_at) VALUES (1, now()) ON CONFLICT (id) DO UPDATE SET read_at = now()"
RUN_SQL = """
INSERT INTO orion_shown_run (run_id, line, levels, in_force, delivered, left_out, shown_at)
VALUES ($1, $2, $3::jsonb, $4::jsonb, $5::jsonb, $6::jsonb, now())
ON CONFLICT (run_id) DO NOTHING
"""


class ShownDesk:
    """``on``: Hub's switch. Off, nothing is copied, stamped, counted or changed: the desk only reads, before each run, whether Orion set
    something, so that the run can say it is not in force."""

    def __init__(self, *, pool_provider: Callable[[], Any], timeout_sec: float = READ_TIMEOUT_SEC, on: bool = True) -> None:
        self.on = bool(on)
        self._pool_provider = pool_provider
        self.timeout_sec = float(timeout_sec)
        self._synced_once = False
        self._task: Optional[asyncio.Task] = None
        self.unread: deque[str] = deque(maxlen=50)     # runs whose choices could not be read: no test may draw them

    # --- the copy -----------------------------------------------------------------------------------
    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self._with_conn(self._copy), timeout=self.timeout_sec)
            except Exception as exc:  # noqa: BLE001 -- the next minute tries again, and so does the next run
                self._synced_once = False      # after an outage the copy reaches back in full: no choice is lost
                logger.warning("shown_choice_unreadable step=copy err=%s: %s", type(exc).__name__, str(exc)[:200])
            await asyncio.sleep(SYNC_EVERY_SEC)

    async def _with_conn(self, fn: Callable[[Any], Any]) -> Any:
        pool = self._pool_provider()
        if pool is None:
            raise RuntimeError("no Postgres pool")
        async with pool.acquire() as conn:
            return await fn(conn)

    async def _copy(self, conn: Any) -> None:
        acts = await conn.fetch(ACTS_SQL, SYNC_DAYS if self._synced_once else SYNC_FIRST_DAYS)
        for act in acts:
            row = S.choice_from_act(dict(act))
            if row is None:
                logger.warning("shown_choice_not_understood act=%s", act["act_id"])
                continue
            if str(await conn.execute(COPY_SQL, *row)).endswith(" 1") and row[3]:
                logger.info("shown_choice_copied act=%s setting=%s level=%s", row[4], row[1], row[2])
        self._synced_once = True
        await conn.execute(STAMP_SQL)

    # --- one run ------------------------------------------------------------------------------------
    async def _rows(self, conn: Any) -> list[dict]:
        return [dict(r) for r in await conn.fetch(S.CHOICE_ROWS_SQL)]

    async def _since(self, choices: Mapping[str, S.Choice]) -> dict[str, list[str]]:
        """What happened since each changed choice. Read apart from the choices: missing or slow, it costs only itself."""
        since: dict[str, list[str]] = {}
        for sid, choice in choices.items():
            if not choice.changed:
                continue
            try:
                found = await asyncio.wait_for(self._with_conn(lambda conn, sql=S.since_sql(choice): conn.fetch(sql)),
                                               timeout=min(SINCE_TIMEOUT_SEC, self.timeout_sec))
                since[sid] = S.what_happened_since([dict(r) for r in found])
            except Exception as exc:  # noqa: BLE001 -- the choice was read; only this part is missing, and it says so
                logger.warning("shown_since_unreadable setting=%s err=%s: %s", sid, type(exc).__name__, str(exc)[:200])
                since[sid] = ["What happened since could not be read this time."]
        return since

    async def for_run(self, run_id: str, *, question_id: Optional[str] = None) -> Optional[S.RunShown]:
        """What this run is shown differently, or None for a normal run: nothing ever changed, a question whose run is never
        changed, or choices that could not be read just now. Never raises."""
        async def read(conn: Any) -> list[dict]:
            await self._copy(conn)       # first: the newest choice may not be in the table yet
            return await self._rows(conn)

        try:
            if S.untouched_question(question_id):
                return None
            if not self.on:
                return await self._not_in_force()
            choices = S.choices_in_force(await asyncio.wait_for(self._with_conn(read), timeout=self.timeout_sec))
            return S.run_shown(choices, await self._since(choices))
        except Exception as exc:  # noqa: BLE001
            if self.on:
                self.unread.append(run_id)
            self._synced_once = False
            logger.warning("shown_choice_unreadable step=run run=%s err=%s: %s", run_id, type(exc).__name__, str(exc)[:200])
            return None

    async def _not_in_force(self) -> Optional[S.RunShown]:
        """With the switch off: None when Orion has nothing set, else a usual run that says so. Reads the ledger too, because nothing
        is copied while the switch is off. It writes nothing."""
        async def read(conn: Any) -> list[dict]:
            rows = await self._rows(conn)
            known = {r["choice_id"] for r in rows}
            acts = [S.choice_from_act(dict(a)) for a in await conn.fetch(ACTS_SQL, SYNC_FIRST_DAYS)]
            return rows + [dict(zip(("choice_id", "setting", "level", "why", "act_id", "correlation_id", "set_at", "until_at"), a))
                           for a in acts if a is not None and a[0] not in known]

        choices = S.choices_in_force(await asyncio.wait_for(self._with_conn(read), timeout=self.timeout_sec))
        if not any(c.changed for c in choices.values()):
            return None
        logger.info("shown_not_in_force settings=%s", ",".join(sid for sid, c in choices.items() if c.changed))
        return S.RunShown(choices=choices, not_in_force="this is switched off in Hub")

    async def outcomes(self, run_ids: list[str]) -> Optional[dict[str, tuple[str, str]]]:
        """run id -> (question, what came of it) for earlier runs. None when that could not be read. Never raises."""
        try:
            rows = await asyncio.wait_for(self._with_conn(lambda conn: conn.fetch(S.OUTCOMES_SQL, run_ids)), timeout=self.timeout_sec)
        except Exception as exc:  # noqa: BLE001
            logger.warning("shown_outcomes_unreadable runs=%d err=%s: %s", len(run_ids), type(exc).__name__, str(exc)[:200])
            return None
        return {str(r["run_id"]): S.run_outcome(dict(r)) for r in rows}

    async def record_run(self, run_id: str, line: str, shown: Optional[S.RunShown]) -> None:
        """One row for a run once Orion ever set anything: what was in force when it started, and what it really changed
        (``RunShown.really_changed``). They are two columns because they can differ. in_force NULL: Hub could not read the choices, so
        the run was a usual one, and Hub cannot know whether anything was ever set. No row: not known. Nothing is written when the
        choices were read and nothing was ever set, or for a question whose run is never changed. Never raises."""
        settings = S.load_settings()
        if not self.on or (shown is None and run_id not in self.unread):
            return
        applied = {sid: lv for sid, lv in (shown.levels if shown else {}).items() if settings.in_run(sid, line)}
        levels = json.dumps(applied, sort_keys=True)      # not a setting of the other kind of run: it changed nothing here
        in_force = None if shown is None else json.dumps({sid: c.level for sid, c in shown.choices.items() if c.changed}, sort_keys=True)
        got, less = (json.dumps({sid: n for sid, n in part.items() if settings.in_run(sid, line)}, sort_keys=True)
                     for part in ((shown.delivered, shown.left_out) if shown else ({}, {})))
        try:
            await asyncio.wait_for(self._with_conn(lambda conn: conn.execute(RUN_SQL, run_id, line, levels, in_force, got, less)),
                                   timeout=self.timeout_sec)
            logger.info("shown_run run=%s line=%s levels=%s in_force=%s delivered=%s left_out=%s", run_id, line, levels, in_force or "unread", got, less)
        except Exception as exc:  # noqa: BLE001 -- the choice still holds; this run then reads as "no record"
            logger.warning("shown_run_unrecorded run=%s levels=%s err=%s: %s", run_id, levels, type(exc).__name__, str(exc)[:200])

    # --- the card -----------------------------------------------------------------------------------
    async def card(self) -> dict[str, Any]:
        """What the Hub card shows. Raises when the choices cannot be read: the card says that, never "nothing changed"."""
        rows = await asyncio.wait_for(self._with_conn(self._rows), timeout=self.timeout_sec)
        choices = S.choices_in_force(rows)
        return card_body(rows, choices, await self._since(choices))


def _iso(value: Any) -> Optional[str]:
    if not isinstance(value, datetime):
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()


def card_body(rows: list[Mapping[str, Any]], choices: Mapping[str, S.Choice], since: Mapping[str, list[str]],
              settings: Optional[S.Settings] = None) -> dict[str, Any]:
    settings = settings or S.load_settings()
    current = [{"setting": sid, "label": settings.settings[sid].card_label, "level": c.level, "why": c.why,
                "since": c.since.isoformat(), "until": S.end_text(c.until) if c.until else None, "ended": c.ended,
                "ended_at": S.end_text(c.since) if c.ended else None,
                "means": settings.settings[sid].card[c.level] if c.changed else "",
                "since_then": list(since.get(sid, []))}
               for sid, c in sorted(choices.items(), key=lambda kv: not kv[1].changed)]      # what is changed now comes first
    history = [{"choice_id": str(r.get("choice_id") or ""), "setting": str(r.get("setting") or ""),
                "label": settings.settings[r["setting"]].card_label if r.get("setting") in settings.settings else str(r.get("setting") or ""),
                "level": str(r.get("level") or ""), "why": r.get("why"), "at": _iso(r.get("set_at")), "until": S.end_text(end) if (end := S._utc(r.get("until_at"))) else None}
               for r in reversed(rows)]
    return {"ok": True, "enabled": True, "changed": sum(1 for c in choices.values() if c.changed), "current": current,
            "history": history[:HISTORY_SHOWN], "history_total": len(history),
            "always_stay": list(settings.always_stay)}


__all__ = ["ACTS_SQL", "COPY_SQL", "RUN_SQL", "STAMP_SQL", "ShownDesk", "card_body"]
