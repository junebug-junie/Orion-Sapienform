"""What came of Orion's chat replies, next to the picture that stood when they were written (mind design step 4).

UNDERSTANDING_REPLY_OUTCOMES_ENABLED, off by default. Every POLL_SEC, one ``understanding_reply`` row for each closed ``hub.chat_reply`` act:
which version stood, whether Juniper wrote again within the act's half hour, and the chance the act ledger stated for that when the act opened
(``grammar_acts.predicted``). "expired" and a void act are unknown, never a miss. No such act was stored by 2026-12-25, only in tests.

It is a record, not a score of the reply. The act-consequence design (branch docs/act-consequence-design) advises against a general measure
of whether an act mattered, so none is made. The act ledger is only read.

``usual`` is the ledger's own number, so there is one expectation for one act: Prime's hunger reads the same one. It is the running rate of
Orion's earlier chat replies. Over 28 days to 2026-12-25 it said 61.2% and 61.2% happened. A rate by the time of day alone said 17.9% for the same
acts, because a reply always follows a message of hers (Orion's review of PR #5920). As a running rate it follows the replies: a gap says
that these replies differ from Orion's earlier ones, not that Orion's replies do better than no reply.

No reply is shown the picture today, so ``version_id`` says which picture stood, not what the reply was made from. A version's own time is up
to when its run read the world: WINDOW_SETTLE before the run began. That and the model's time are added. A wait for the GPU is not known here."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from app.understanding_store import WINDOW_SETTLE, _all

logger = logging.getLogger("orion-durable-runs.understanding.replies")

POLL_SEC = 60.0
LOOK_BACK = timedelta(days=2)
BATCH = 50
USUAL_RULE = "act_ledger_predicted"  # another rule needs another name: rows of two rules are never averaged together
LINE_MIN_REPLIES = 3    # one or two replies say nothing about usual. Chosen by hand

DUE_SQL = """
SELECT a.act_id, a.correlation_id, a.opened_at, a.closed_at, a.predicted, a.predicted_n, a.outcome_value, a.outcome_source, a.outcome_note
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
WHERE v.created_at + %(settle)s + v.elapsed_ms * interval '1 millisecond' <= %(at)s ORDER BY v.created_at DESC, v.version_id DESC LIMIT 1
"""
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
# Closed acts with no row: from before the switch went on, or from an outage longer than LOOK_BACK. Said, so that a hole is not read as quiet.
UNRECORDED_SQL = """
SELECT count(*) AS n FROM grammar_acts a WHERE a.actor = 'hub.chat_reply' AND a.signal_id = 'juniper_replied' AND a.closed_at > %(since)s
  AND NOT EXISTS (SELECT 1 FROM understanding_reply r WHERE r.act_id = a.act_id)
"""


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
    if row["n"] < LINE_MIN_REPLIES:
        return []
    # "Recorded": a reply that closed up to an hour before the last picture can be in this count.
    return [f"Recorded since the last picture: {row['n']} of Orion's chat replies. Juniper wrote again within half an hour after {row['wrote']} of them. "
            f"After Orion's earlier replies she did so about {row['expected']:.1f} times in {row['n']}."]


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
            for act in due:
                result, why = read_result(act)
                stood = [s for s in await _all(conn, STOOD_SQL, {"at": act["opened_at"], "settle": WINDOW_SETTLE}) if s["claims"]]  # none left: no picture stood
                usual = act["predicted"]
                known = result != "unknown" and usual is not None
                await conn.execute(INSERT_SQL, {
                    "act_id": act["act_id"], "correlation_id": act["correlation_id"],
                    "version_id": stood[0]["version_id"] if stood else None,
                    "picture_age_sec": (act["opened_at"] - stood[0]["created_at"]).total_seconds() if stood else None,
                    "opened_at": act["opened_at"], "closed_at": act["closed_at"], "result": result, "unknown_why": why,
                    "usual": usual, "usual_n": act["predicted_n"] if usual is not None else None,
                    "usual_rule": USUAL_RULE if usual is not None else None, "gap": (result == "wrote") - usual if known else None, "recorded_at": now})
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
            [unrecorded] = await _all(conn, UNRECORDED_SQL, since)
            return {"days": days, "closed_without_a_row": unrecorded["n"], "by_result": await _all(conn, REPORT_SQL, since),
                    "recent": await _all(conn, RECENT_SQL, since)}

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
