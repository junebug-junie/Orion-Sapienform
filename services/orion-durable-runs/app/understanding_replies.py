"""What came of Orion's chat replies, next to the picture that stood when they were written (mind design step 4).

UNDERSTANDING_REPLY_OUTCOMES_ENABLED, off by default. Every POLL_SEC, one ``understanding_reply`` row for each closed ``hub.chat_reply`` act:
which version stood, whether Juniper wrote again within the act's half hour, and how often she writes in that half hour of the day anyway
(orion/grammar/reply_base_rate.py). "expired" and a void act are unknown, never a miss.

It is a record, not a score of the reply. docs/superpowers/specs on origin/docs/act-consequence-design says a general measure of whether an
act mattered is not possible yet, so none is made. The act ledger and its stated chance are left as they are: Prime's hunger reads them.

No reply is shown the picture today, so ``version_id`` says which picture stood, not what the reply was made from. A version's own time is
when its run read the world; the model's time is added, a wait for the GPU before it is not known here."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from app.understanding_store import _all
from orion.expecting.menu import act_result
from orion.grammar.reply_base_rate import BASE_RATE_DAYS, base_rate_from_turns
from orion.regulation.juniper_turns import JUNIPER_TURN_PREDICATE

logger = logging.getLogger("orion-durable-runs.understanding.replies")

POLL_SEC = 60.0
LOOK_BACK = timedelta(days=2)
BATCH = 50

DUE_SQL = """
SELECT a.act_id, a.correlation_id, a.opened_at, a.closed_at, a.horizon_sec, a.outcome_value, a.outcome_source, a.outcome_note
FROM grammar_acts a WHERE a.actor = 'hub.chat_reply' AND a.signal_id = 'juniper_replied' AND a.closed_at > %(since)s
  AND NOT EXISTS (SELECT 1 FROM understanding_reply r WHERE r.act_id = a.act_id)
ORDER BY a.closed_at LIMIT %(n)s
"""
STOOD_SQL = """
SELECT version_id, created_at FROM understanding_version
WHERE created_at + elapsed_ms * interval '1 millisecond' <= %(at)s ORDER BY created_at DESC, version_id DESC LIMIT 1
"""
_ZONE = "AT TIME ZONE current_setting('TimeZone')"  # chat_history_log.created_at is naive, on the server's clock
TURNS_SQL = f"SELECT created_at {_ZONE} AS at FROM chat_history_log WHERE {JUNIPER_TURN_PREDICATE} AND created_at > %(since)s {_ZONE} ORDER BY 1"
FIRST_TURN_SQL = f"SELECT min(created_at) {_ZONE} AS at FROM chat_history_log WHERE {JUNIPER_TURN_PREDICATE}"
COLUMNS = ("act_id", "correlation_id", "version_id", "picture_age_sec", "opened_at", "closed_at", "result", "unknown_why", "usual",
           "usual_n", "gap", "recorded_at")
INSERT_SQL = (f"INSERT INTO understanding_reply ({', '.join(COLUMNS)}) VALUES ({', '.join(f'%({c})s' for c in COLUMNS)}) "
              "ON CONFLICT (act_id) DO NOTHING")
BETWEEN_SQL = """
SELECT count(*) AS n, count(*) FILTER (WHERE result = 'wrote') AS wrote, sum(usual) AS expected FROM understanding_reply
WHERE closed_at > %(since)s AND closed_at <= %(until)s AND result <> 'unknown' AND usual IS NOT NULL
"""
REPORT_SQL = """
SELECT r.result, count(*) AS n, count(r.version_id) AS with_a_picture, avg(r.usual) AS usual, avg(r.gap) AS gap,
       count(l.outcome) AS looked_after, count(*) FILTER (WHERE l.outcome = 'version') AS changed_after
FROM understanding_reply r LEFT JOIN LATERAL (
  SELECT outcome FROM (SELECT created_at, 'version' AS outcome FROM understanding_version
                       UNION ALL SELECT created_at, outcome FROM understanding_miss
                       WHERE outcome NOT IN ('capped', 'skipped_presence_off', 'model_error')) looks
  WHERE looks.created_at > r.closed_at ORDER BY looks.created_at LIMIT 1) l ON true
WHERE r.closed_at > %(since)s GROUP BY r.result ORDER BY r.result
"""
RECENT_SQL = f"SELECT {', '.join(COLUMNS)} FROM understanding_reply WHERE closed_at > %(since)s ORDER BY closed_at DESC LIMIT 50"
_WORD = {"happened": "wrote", "did_not_happen": "silent", "unknown": "unknown"}


async def reply_lines(conn: Any, *, since: datetime, until: datetime) -> list[str]:
    """One line for the next run: context, with no handle, so no claim can cite it."""
    [row] = await _all(conn, BETWEEN_SQL, {"since": since, "until": until})
    if not row["n"]:
        return []
    return [f"Since the last picture, Juniper wrote again within half an hour after {row['wrote']} of {row['n']} of Orion's chat replies. "
            f"At those times of day she writes in such a half hour about {row['expected']:.1f} times in {row['n']} anyway."]


class UnderstandingReplies:
    def __init__(self, pool: Any, *, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.now = pool, now
        self.recorded = 0
        self.last_at: Optional[datetime] = None
        self.last_error: Optional[str] = None

    async def tick(self) -> int:
        now = self.now()
        async with self.pool.connection() as conn:
            due = await _all(conn, DUE_SQL, {"since": now - LOOK_BACK, "n": BATCH})
            if due:
                turns = [r["at"] for r in await _all(conn, TURNS_SQL, {"since": now - LOOK_BACK - timedelta(days=BASE_RATE_DAYS + 2)})]
                [first] = await _all(conn, FIRST_TURN_SQL)
            for act in due:
                result, why = act_result(act)
                stood = await _all(conn, STOOD_SQL, {"at": act["opened_at"]})
                usual = base_rate_from_turns([t for t in turns if t <= act["opened_at"]], opened_at=act["opened_at"],
                                             horizon_sec=float(act["horizon_sec"] or 0), first_turn_at=first["at"])
                known = result != "unknown" and usual is not None
                await conn.execute(INSERT_SQL, {
                    "act_id": act["act_id"], "correlation_id": act["correlation_id"],
                    "version_id": stood[0]["version_id"] if stood else None,
                    "picture_age_sec": (act["opened_at"] - stood[0]["created_at"]).total_seconds() if stood else None,
                    "opened_at": act["opened_at"], "closed_at": act["closed_at"], "result": _WORD[result], "unknown_why": why,
                    "usual": usual.rate if usual else None, "usual_n": usual.days if usual else None,
                    "gap": (result == "happened") - usual.rate if known else None, "recorded_at": now})
        self.recorded += len(due)
        self.last_at, self.last_error = now, None
        return len(due)

    async def lines(self, since: datetime, until: datetime) -> list[str]:
        """Read on a connection of its own: when it can not be read, the picture goes on without it."""
        try:
            async with self.pool.connection() as conn:
                return await reply_lines(conn, since=since, until=until)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("understanding_replies_unread err=%s", self.last_error)
            return []

    async def report(self, days: int) -> dict[str, Any]:
        since = {"since": self.now() - timedelta(days=days)}
        async with self.pool.connection() as conn:
            return {"days": days, "by_result": await _all(conn, REPORT_SQL, since), "recent": await _all(conn, RECENT_SQL, since)}

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001 -- one bad pass must not stop the loop
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("understanding_replies_failed err=%s", self.last_error)
            try:
                await asyncio.wait_for(stop.wait(), timeout=POLL_SEC)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any]:
        return {"last_at": self.last_at, "recorded_since_start": self.recorded, "last_error": self.last_error}
