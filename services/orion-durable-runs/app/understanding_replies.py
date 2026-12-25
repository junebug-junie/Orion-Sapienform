"""What came of Orion's chat replies, next to the picture that stood when they were written (mind design step 4).

UNDERSTANDING_REPLY_OUTCOMES_ENABLED, off by default. Every POLL_SEC, one ``understanding_reply`` row for each closed ``hub.chat_reply`` act:
which version stood, whether Juniper wrote again within the act's half hour, and how often she writes in that half hour of the day anyway
(orion/grammar/reply_base_rate.py). "expired" and a void act are unknown, never a miss.

It is a record, not a score of the reply. The act-consequence design (branch docs/act-consequence-design) advises against a general measure
of whether an act mattered, so none is made. The act ledger and its stated chance are left as they are: Prime's hunger reads them.

No reply is shown the picture today, so ``version_id`` says which picture stood, not what the reply was made from. A version's own time is
when its run read the world; the model's time is added, a wait for the GPU before it is not known here.

KNOWN WEAKNESS: the usual rate only knows the time of day. Juniper writes far more often when she wrote a moment ago, and a reply always
follows a message of hers. In the replay of PR #5885 this clock rate said 48% where 86% happened, so every reply looks better than usual.
``usual_rate`` is the one place to change once PR #5885 has merged its rate that knows whether she just wrote; ``usual_rule`` keeps the rows
of the two rules apart."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from app.understanding_store import _all
from orion.grammar.reply_base_rate import BASE_RATE_DAYS, ReplyBaseRate, base_rate_from_turns
from orion.regulation.juniper_turns import JUNIPER_TURN_PREDICATE

logger = logging.getLogger("orion-durable-runs.understanding.replies")

POLL_SEC = 60.0
LOOK_BACK = timedelta(days=2)
BATCH = 50
USUAL_RULE = "clock_28d"  # change it together with usual_rate

DUE_SQL = """
SELECT a.act_id, a.correlation_id, a.opened_at, a.closed_at, a.horizon_sec, a.outcome_value, a.outcome_source, a.outcome_note
FROM grammar_acts a WHERE a.actor = 'hub.chat_reply' AND a.signal_id = 'juniper_replied' AND a.closed_at > %(since)s
  AND NOT EXISTS (SELECT 1 FROM understanding_reply r WHERE r.act_id = a.act_id)
ORDER BY a.closed_at LIMIT %(n)s
"""
# claims: how many still stood by then. A later look can end claims without a new version (understanding_store.read_picture).
STOOD_SQL = """
SELECT v.version_id, v.created_at, (
  SELECT count(*) FROM understanding_claim c WHERE c.version_id = v.version_id AND NOT EXISTS (
    SELECT 1 FROM understanding_miss m, jsonb_array_elements(m.dropped_claims) d
    WHERE m.created_at >= v.created_at AND m.created_at <= %(at)s AND d->>'claim_id' = c.claim_id)) AS claims
FROM understanding_version v
WHERE v.created_at + v.elapsed_ms * interval '1 millisecond' <= %(at)s ORDER BY v.created_at DESC, v.version_id DESC LIMIT 1
"""
_ZONE = "AT TIME ZONE current_setting('TimeZone')"  # chat_history_log.created_at is naive, on the server's clock
TURNS_SQL = f"SELECT created_at {_ZONE} AS at FROM chat_history_log WHERE {JUNIPER_TURN_PREDICATE} AND created_at > %(since)s {_ZONE} ORDER BY 1"
FIRST_TURN_SQL = f"SELECT min(created_at) {_ZONE} AS at FROM chat_history_log WHERE {JUNIPER_TURN_PREDICATE}"
COLUMNS = ("act_id", "correlation_id", "version_id", "picture_age_sec", "opened_at", "closed_at", "result", "unknown_why", "usual",
           "usual_n", "usual_rule", "gap", "recorded_at")
INSERT_SQL = (f"INSERT INTO understanding_reply ({', '.join(COLUMNS)}) VALUES ({', '.join(f'%({c})s' for c in COLUMNS)}) "
              "ON CONFLICT (act_id) DO NOTHING")
# By when the row was written, or an act that closed just before a picture would be in no picture's line. The first pass after the switch is
# turned on writes two days at once: the last hour is enough.
BETWEEN_SQL = """
SELECT count(*) AS n, count(*) FILTER (WHERE result = 'wrote') AS wrote, sum(usual) AS expected FROM understanding_reply
WHERE recorded_at > %(since)s AND recorded_at <= %(until)s AND closed_at > %(since)s - interval '1 hour' AND result <> 'unknown' AND usual IS NOT NULL AND usual_rule = %(rule)s
"""
REPORT_SQL = """
SELECT usual_rule, result, count(*) AS n, count(version_id) AS with_a_picture, avg(usual) AS usual, avg(gap) AS gap
FROM understanding_reply WHERE closed_at > %(since)s GROUP BY usual_rule, result ORDER BY usual_rule, result
"""
RECENT_SQL = f"SELECT {', '.join(COLUMNS)} FROM understanding_reply WHERE closed_at > %(since)s ORDER BY closed_at DESC LIMIT 50"


def usual_rate(turns: Sequence[datetime], first_turn_at: Optional[datetime], opened_at: datetime, horizon_sec: float) -> Optional[ReplyBaseRate]:
    """How often Juniper writes in this window anyway: the same clock time on each of the last 28 days. None under 7 days of history."""
    return base_rate_from_turns([t for t in turns if t <= opened_at], opened_at=opened_at, horizon_sec=horizon_sec, first_turn_at=first_turn_at)


def read_result(act: Mapping[str, Any]) -> tuple[str, Optional[str]]:
    """(wrote | silent | unknown, why unknown) of a closed act. "expired" and "void:" are the ledger saying it could not tell: no miss."""
    if act["outcome_source"] == "expired":
        return "unknown", "the act ledger closed it as expired"
    if str(act["outcome_note"] or "").startswith("void:"):
        return "unknown", str(act["outcome_note"])[:200]
    if act["outcome_value"] is None:
        return "unknown", "the act closed without an outcome"
    return ("wrote" if float(act["outcome_value"]) >= 0.5 else "silent"), None


async def reply_lines(conn: Any, *, since: datetime, until: datetime) -> list[str]:
    """One line for the next run: context, with no handle, so no claim can cite it."""
    [row] = await _all(conn, BETWEEN_SQL, {"since": since, "until": until, "rule": USUAL_RULE})
    if not row["n"]:
        return []
    return [f"Since the last picture, Juniper wrote again within half an hour after {row['wrote']} of {row['n']} of Orion's chat replies. "
            f"Counted by the time of day alone, she writes in such a half hour about {row['expected']:.1f} times in {row['n']} anyway."]


class UnderstandingReplies:
    def __init__(self, pool: Any, *, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.now = pool, now
        self.recorded = 0
        self.last_at: Optional[datetime] = None
        self.last_error: Optional[str] = None
        self.last_line_error: Optional[str] = None  # its own: the loop's next good pass must not hide it

    async def tick(self) -> int:
        now = self.now()
        async with self.pool.connection() as conn:
            due = await _all(conn, DUE_SQL, {"since": now - LOOK_BACK, "n": BATCH})
            if due:
                turns = [r["at"] for r in await _all(conn, TURNS_SQL, {"since": now - LOOK_BACK - timedelta(days=BASE_RATE_DAYS + 2)})]
                [first] = await _all(conn, FIRST_TURN_SQL)
            for act in due:
                result, why = read_result(act)
                stood = [s for s in await _all(conn, STOOD_SQL, {"at": act["opened_at"]}) if s["claims"]]  # none left: no picture stood
                usual = usual_rate(turns, first["at"], act["opened_at"], float(act["horizon_sec"] or 0))
                known = result != "unknown" and usual is not None
                await conn.execute(INSERT_SQL, {
                    "act_id": act["act_id"], "correlation_id": act["correlation_id"],
                    "version_id": stood[0]["version_id"] if stood else None,
                    "picture_age_sec": (act["opened_at"] - stood[0]["created_at"]).total_seconds() if stood else None,
                    "opened_at": act["opened_at"], "closed_at": act["closed_at"], "result": result, "unknown_why": why,
                    "usual": usual.rate if usual else None, "usual_n": usual.days if usual else None,
                    "usual_rule": USUAL_RULE if usual else None, "gap": (result == "wrote") - usual.rate if known else None, "recorded_at": now})
        self.recorded += len(due)
        self.last_at, self.last_error = now, None
        return len(due)

    async def lines(self, since: datetime, until: datetime) -> list[str]:
        """Read on a connection of its own: when it can not be read, the picture goes on without it."""
        try:
            async with self.pool.connection() as conn:
                found = await reply_lines(conn, since=since, until=until)
        except Exception as exc:  # noqa: BLE001
            self.last_line_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("understanding_replies_unread err=%s", self.last_line_error)
            return []
        self.last_line_error = None
        return found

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
        return {"last_at": self.last_at, "recorded_since_start": self.recorded, "last_error": self.last_error,
                "last_line_error": self.last_line_error}
