"""Orion's tests on their own mind, in Hub: the draw of a run, Orion's stop, Juniper's yes and stop, and the answer.

Design: docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md. The rules are in orion/self_tests/. There is
no desk while HUB_SELF_TESTS_ENABLED is false. With it on, nothing draws before Juniper says yes to a test.

Orion stops a test with ``dig self-test stop``. That files an act of ``orion.self_test_stop``, which is read here once a minute and before
each draw. Any failure gives a usual run. No log line here names a run together with its draw, because Orion can read the logs.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from orion.self_tests import store
from orion.self_tests.never_touch import RunFacts
from orion.self_tests.stop_act import STOPPED_BY_ORION_SQL

from .curiosity_event_wants import FINDINGS_SQL, SOURCE_HISTORY, plan_findings

logger = logging.getLogger("orion-hub.self_test_desk")

EVERY_SEC = 60.0
READ_TIMEOUT_SEC = 3.0
CARD_SQL = """
SELECT test_id, left_out, losses, expects, because, added_by, created_at, yes_at, started_at, ends_at, ended_at, stopped_by, answer->>'words' AS words
FROM orion_self_test ORDER BY created_at DESC, test_id"""


async def reached_attention(conn: Any, start: datetime, end: datetime) -> set[str]:
    """The runs whose finding was new enough to compete for attention, by the rule Hub itself uses."""
    rows = await conn.fetch(FINDINGS_SQL, start - SOURCE_HISTORY, end + timedelta(seconds=1))
    return {p["run_id"] for p in plan_findings(list(rows), now=end, lookback=end - start) if p["in_band"]}


class SelfTestDesk:
    def __init__(self, *, pool_provider: Callable[[], Any], timeout_sec: float = READ_TIMEOUT_SEC) -> None:
        self._pool_provider = pool_provider
        self.timeout_sec = float(timeout_sec)
        self._task: Optional[asyncio.Task] = None
        self._notes: set[asyncio.Task] = set()

    def _pool(self) -> Any:
        pool = self._pool_provider()
        if pool is None:
            raise RuntimeError("no Postgres pool")
        return pool

    # --- the minute loop ----------------------------------------------------------------------------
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
                await self.tick()
            except Exception as exc:  # noqa: BLE001 -- the next minute tries again
                logger.warning("self_test_tick_failed err=%s: %s", type(exc).__name__, str(exc)[:200])
            await asyncio.sleep(EVERY_SEC)

    async def tick(self) -> None:
        pool = self._pool()
        await asyncio.wait_for(store.add_first_test(pool), self.timeout_sec)
        await self._stop_where_orion_said(pool)
        for row in await asyncio.wait_for(pool.fetch("SELECT test_id FROM orion_self_test WHERE ended_at IS NULL AND ends_at < now()"),
                                          self.timeout_sec):
            if await store.answer_test(pool, row["test_id"], reached_attention):
                logger.info("self_test_answered test=%s", row["test_id"])

    async def _stop_where_orion_said(self, pool: Any) -> None:
        for row in await asyncio.wait_for(pool.fetch(STOPPED_BY_ORION_SQL), self.timeout_sec):
            if await asyncio.wait_for(store.stop_test(pool, row["test_id"], by="orion"), self.timeout_sec):
                logger.info("self_test_stopped test=%s by=orion", row["test_id"])

    # --- one run ------------------------------------------------------------------------------------
    async def draw(self, run_id: str, facts: RunFacts, *, pinned: bool) -> store.Draw:
        """What this run draws. A usual run when Orion's stop could not be read: a stop must hold from the next run on."""
        try:
            await self._stop_where_orion_said(self._pool())
        except Exception as exc:  # noqa: BLE001
            logger.warning("self_test_unreadable err=%s: %s", type(exc).__name__, str(exc)[:200])
            return store.USUAL
        return await store.draw_start(self._pool(), run_id, facts, pinned=pinned)

    def note_turn(self, run_id: str, turn_id: str) -> None:
        """In the background: which turn wrote this run's output. Nothing changes for a run outside a test."""
        pool = self._pool_provider()
        if pool is not None and turn_id:
            task = asyncio.create_task(store.note_turn(pool, run_id, str(turn_id)))
            self._notes.add(task)
            task.add_done_callback(self._notes.discard)

    async def tell(self, run_id: str) -> list[str]:
        """The section with an answer that no run was shown yet. [] when there is none, or on any failure: ``dig self-test`` always has it."""
        try:
            test_id, words = await asyncio.wait_for(store.tell_answer(self._pool(), run_id), self.timeout_sec)
        except Exception as exc:  # noqa: BLE001
            logger.warning("self_test_answer_unread err=%s: %s", type(exc).__name__, str(exc)[:200])
            return []
        if not words:
            return []
        return [f"THE TEST ON YOUR OWN MIND HAS ENDED ({test_id}). Code worked this out, and it changed none of your beliefs.", "",
                *(f"  - {w}" for w in words), "", f"  This is shown once. To read it again, run by run: python -P -m orion.dig self-test {test_id}", ""]

    # --- Juniper's card -----------------------------------------------------------------------------
    async def card(self) -> dict[str, Any]:
        """Every test. Never which run drew what, and no count before the end. Raises when it cannot be read."""
        rows = await asyncio.wait_for(self._pool().fetch(CARD_SQL), self.timeout_sec)
        return card_body([dict(r) for r in rows])

    async def say_yes(self, test_id: str) -> bool:
        return await asyncio.wait_for(store.say_yes(self._pool(), test_id), self.timeout_sec)

    async def stop_test(self, test_id: str) -> bool:
        return await asyncio.wait_for(store.stop_test(self._pool(), test_id, by="juniper"), self.timeout_sec)


def card_body(rows: list[dict]) -> dict[str, Any]:
    import json

    tests = []
    for r in rows:
        state = ("answered" if r["words"] else "stopped") if r["ended_at"] else "running" if r["started_at"] else "waiting" if r["yes_at"] else "asked"
        tests.append({"test_id": r["test_id"], "state": state, "losses": r["losses"], "of": store.BLOCK, "expects": r["expects"], "because": r["because"],
                      "added_by": r["added_by"], "stopped_by": r["stopped_by"], "words": json.loads(r["words"]) if r["words"] else [],
                      **{k: r[k].isoformat() if r[k] else None for k in ("yes_at", "started_at", "ends_at", "ended_at")}})
    return {"ok": True, "enabled": True, "open": sum(t["state"] in ("asked", "waiting", "running") for t in tests), "tests": tests}


__all__ = ["CARD_SQL", "SelfTestDesk", "card_body", "reached_attention"]
