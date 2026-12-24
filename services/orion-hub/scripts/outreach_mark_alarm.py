"""Tell Juniper when a message Orion sent her has no "Orion started this" mark in the saved chat (issue #5765).

The reachable forecast's clean number (orion-prediction ``app/reachable.py``) leaves out the hours Orion's own messages
touched. This module does not read that forecast; it guards the mark the forecast depends on. It knows them only by ``client_meta.unsolicited = true`` on the saved row. If the mark
stops, those hours look like Juniper came on her own, and the number goes wrong without an error.

A long time with no marked row proves nothing: Orion may have chosen to be quiet (longest real gap 5.6 days). So this
starts from the send record instead. Each ``outreach = true`` row in ``endogenous_outreach_decisions`` must have a
marked chat row with the same correlation id. No sends, no alarm. In the 60 days to 2026-12-23 all 703 had one,
within 2 seconds, so one miss is already a fault and there is no rate to tune.

Not seen from here: a message whose send was never recorded (``record_in_thread``, the consult brief), and a mark lost
only on ``chat_message``, which this service may not read. orion-sql-writer writes both tables from one envelope.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

logger = logging.getLogger("orion-hub.outreach_mark_alarm")

POLL_SEC = 300.0
SETTLE = timedelta(minutes=10)     # longest send-to-row time in 60 days was 2 s; this also covers a sql-writer restart
WINDOW = timedelta(days=3)         # longer than QUIET, so a miss found while quiet is still told afterwards
QUIET = timedelta(hours=24)        # after a notice of one kind: a broken mark misses every message, and one a day is enough
BLIND = timedelta(hours=6)         # the check failing this long is told. A restart starts this count again, so not a day: Hub
                                   # can restart more often than that. At most one a day, from the saved notices.
ALIVE = timedelta(hours=6)         # how often a pass that found nothing says so in the log

# The two faults are told apart: a row without the mark is a marking bug, no row at all is a saving outage. Each has its
# own quiet time, so an outage cannot hide a lost mark for a day.
NO_MARK, NO_ROW = "outreach_mark_missing", "outreach_row_missing"
CANNOT_CHECK = "outreach_mark_check_blind"

# Marked is read the way the forecast reads it (orion-prediction store.ORION_OUTREACH_SQL): the mark, on Orion's own words.
# outreach alone says it was sent: a door that names its reason something other than 'sent' is still watched.
# A gate email (scripts/prime_gate.py) is no chat message and never gets a chat row. prime_gate_email says whether it went.
UNMARKED_SENDS_SQL = """
SELECT s.correlation_id, s.decided_at, s.source, count(l.correlation_id) > 0 AS has_row
FROM (SELECT coalesce(correlation_id, result_json->>'correlation_id', 'decision:' || decision_id) AS correlation_id, decided_at,
             coalesce(result_json->>'source', 'endogenous_outreach') AS source
      FROM endogenous_outreach_decisions
      WHERE outreach AND decided_at >= :since AND decided_at < :until
        AND coalesce(result_json->>'source', '') <> 'prime_gate') s
LEFT JOIN chat_history_log l ON l.correlation_id = s.correlation_id
GROUP BY 1, 2, 3
HAVING coalesce(bool_or((l.client_meta->>'unsolicited') = 'true' AND coalesce(l.response, '') <> ''), false) = false
ORDER BY s.decided_at
"""


# What Juniper was already told, so a Hub restart does not tell her again. created_at is UTC without a zone.
TOLD_SQL = """
SELECT n.context->>'reason' AS reason, n.created_at AT TIME ZONE 'UTC' AS told_at,
       coalesce(n.context->'correlation_ids', '[]'::jsonb) AS correlation_ids
FROM notify_requests n
WHERE n.context->>'reason' IN ('outreach_mark_missing', 'outreach_row_missing', 'outreach_mark_check_blind')
  AND n.created_at >= CAST(:since AS timestamptz) AT TIME ZONE 'UTC'
"""


SENDS_SQL = """
SELECT count(*) FROM endogenous_outreach_decisions WHERE outreach AND decided_at >= :since AND decided_at < :until
   AND coalesce(result_json->>'source', '') <> 'prime_gate'
"""


class Found(NamedTuple):
    rows: List[Dict[str, Any]]                  # sends with no marked row, oldest first
    notices: Sequence[Tuple[str, datetime, List[str]]] = ()     # already saved: (kind, when, correlation ids)
    sends: int = 0                              # how many sends were checked


def fetch_unmarked_sends(now: datetime) -> Found:
    """Raises when it could not check, also when the send record is switched off: an alarm that sees nothing says so."""
    from scripts.endogenous_outreach_decisions import decision_log_enabled
    from scripts.pg_engine import get_engine

    if not decision_log_enabled():
        raise RuntimeError("the send record is switched off (HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED)")
    engine = get_engine()
    if engine is None:
        raise RuntimeError("no database")
    from sqlalchemy import text

    with engine.connect() as conn:
        rows = conn.execute(text(UNMARKED_SENDS_SQL), {"since": now - WINDOW, "until": now - SETTLE}).mappings().all()
        sends = conn.execute(text(SENDS_SQL), {"since": now - WINDOW, "until": now - SETTLE}).scalar_one()
        notices = _read_notices(conn, now) if rows else []
    return Found([dict(r) for r in rows], notices, sends)


def _read_notices(conn: Any, now: datetime) -> List[Tuple[str, datetime, List[str]]]:
    from sqlalchemy import text

    return [(n["reason"], n["told_at"], [str(c) for c in n["correlation_ids"]])
            for n in conn.execute(text(TOLD_SQL), {"since": now - WINDOW}).mappings()]


def told_blind_today(now: datetime) -> bool:
    """Was the "cannot check" notice already saved in the last day? False when that cannot be read either."""
    from scripts.pg_engine import get_engine

    try:
        with get_engine().connect() as conn:
            return any(k == CANNOT_CHECK and now - at < QUIET for k, at, _ in _read_notices(conn, now))
    except Exception:  # noqa: BLE001 -- then the notice is worth a repeat
        return False


def notice_text(rows: List[Dict[str, Any]]) -> str:
    """``rows``: all of one kind, oldest first."""
    n, first, saved = len(rows), rows[0], rows[0]["has_row"]
    at = f"{first['decided_at'].astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"
    which = f"{first['source']}, {first['correlation_id']}"
    unsure = "" if saved else "It may not have reached you. " if n == 1 else "They may not have reached you. "
    if n == 1:
        what = "was saved without the mark that says Orion started it" if saved else "was not found in the saved chat history"
        return (f"A message Orion sent you at {at} {what} ({which}). {unsure}If you wrote around then, the forecast of when you are "
                f"reachable counts it as you coming on your own.")
    what = "were saved without the mark that says Orion started them" if saved else "were not found in the saved chat history"
    return (f"{n} messages Orion sent you {what}. {unsure}If you wrote around then, the forecast of when you are reachable counts it "
            f"as you coming on your own, so its number is not safe for timing outreach until this is fixed. "
            f"The first was at {at} ({which}).")


class OutreachMarkAlarm:
    def __init__(self, notify: Any, *, poll_sec: float = POLL_SEC,
                 fetch: Callable[[datetime], Found] = fetch_unmarked_sends) -> None:
        self._notify, self._poll_sec, self._fetch = notify, poll_sec, fetch
        # Kept beside the saved notices: when orion-sql-writer is down neither the message nor the notice about it is
        # saved, and the saved notices alone would let this repeat every pass.
        self._told: Dict[str, Set[str]] = {NO_MARK: set(), NO_ROW: set()}
        self._told_at: Dict[str, datetime] = {}
        self._blind_since: Optional[datetime] = None
        self._blind_told = False
        self._alive_at: Optional[datetime] = None
        self._task: Optional[asyncio.Task] = None

    async def _tell(self, message: str, reason: str, **context: Any) -> bool:
        sent = await asyncio.to_thread(self._notify.attention_request, message, severity="warning",
                                       context={"source_service": "orion-hub", "reason": reason, **context})
        if not sent.ok:
            logger.warning("outreach_mark_notice_failed reason=%s detail=%s", reason, sent.detail)
        return bool(sent.ok)    # when it failed, the next pass tries again

    async def _could_not_check(self, now: datetime) -> None:
        logger.warning("outreach_mark_check_failed", exc_info=True)
        self._blind_since = self._blind_since or now
        if (not self._blind_told and now - self._blind_since >= BLIND
                and not await asyncio.to_thread(told_blind_today, now)):
            self._blind_told = await self._tell(
                f"Hub has not been able to check since {self._blind_since.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC that "
                f"Orion's messages to you keep the mark that says Orion started them. The reason is in the Hub log "
                f"(outreach_mark_check_failed).", CANNOT_CHECK)

    async def run_once(self, now: Optional[datetime] = None) -> int:
        """One pass. Returns how many messages Juniper was told about."""
        now = now or datetime.now(timezone.utc)
        try:
            found = await asyncio.to_thread(self._fetch, now)
        except Exception:  # noqa: BLE001 -- told after BLIND; the next pass tries again
            await self._could_not_check(now)
            return 0
        self._blind_since, self._blind_told = None, False
        if self._alive_at is None or now - self._alive_at >= ALIVE:
            logger.info("outreach_mark_check_ran sends=%d unmarked=%d", found.sends, len(found.rows))
            self._alive_at = now
        return (await self._tell_new(NO_MARK, [r for r in found.rows if r["has_row"]], found, now)
                + await self._tell_new(NO_ROW, [r for r in found.rows if not r["has_row"]], found, now))

    async def _tell_new(self, kind: str, rows: List[Dict[str, Any]], found: Found, now: datetime) -> int:
        saved = [(at, ids) for k, at, ids in found.notices if k == kind]
        told = self._told[kind].union(*(ids for _, ids in saved))
        new = [r for r in rows if str(r["correlation_id"]) not in told]
        if not new:
            return 0
        logger.warning("%s n=%d first_corr=%s first_source=%s", kind, len(new), new[0]["correlation_id"], new[0]["source"])
        last = max([at for at, _ in saved] + [t for t in (self._told_at.get(kind),) if t is not None], default=None)
        if last is not None and now - last < QUIET:
            return 0
        ids = [str(r["correlation_id"]) for r in new]
        if not await self._tell(notice_text(new), kind, correlation_ids=ids):
            return 0
        self._told[kind].update(ids)
        self._told_at[kind] = now
        return len(new)

    async def _loop(self) -> None:
        while True:
            try:
                await self.run_once()
            except Exception:  # noqa: BLE001 -- the next pass tries again
                logger.warning("outreach_mark_pass_failed", exc_info=True)
            await asyncio.sleep(self._poll_sec)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="outreach-mark-alarm")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
