"""Tell Juniper when a message Orion sent her has no "Orion started this" mark in the saved chat (issue #5765).

The reachable forecast's clean number (``p_no_outreach``, orion-prediction ``app/reachable.py``) leaves out the hours
Orion's own messages touched. It knows them only by ``client_meta.unsolicited = true`` on the saved row. If the mark
stops, those hours look like Juniper came on her own, and the number goes wrong without an error.

A long time with no marked row proves nothing: Orion may have chosen to be quiet (longest real gap 5.6 days). So this
starts from the send record instead. Each ``reason = 'sent'`` row in ``endogenous_outreach_decisions`` must have a
marked chat row with the same correlation id. No sends, no alarm. In the 60 days to 2026-12-23 all 703 had one,
within 2 seconds, so one miss is already a fault and there is no rate to tune.

Not seen from here: a message whose send was never recorded (``record_in_thread``, the consult brief), and a mark lost
only on ``chat_message``, which this service may not read. orion-sql-writer writes both tables from one envelope.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger("orion-hub.outreach_mark_alarm")

POLL_SEC = 300.0
SETTLE = timedelta(minutes=10)     # longest send-to-row time in 60 days was 2 s; this also covers a sql-writer restart
WINDOW = timedelta(days=3)         # longer than QUIET, so a miss found while quiet is still told afterwards
QUIET = timedelta(hours=24)        # after a notice: a broken mark misses every message, and one a day is enough

# Marked is read the way the forecast reads it (orion-prediction store.ORION_OUTREACH_SQL).
UNMARKED_SENDS_SQL = """
SELECT s.correlation_id, s.decided_at, s.source, count(l.correlation_id) > 0 AS has_row
FROM (SELECT coalesce(correlation_id, result_json->>'correlation_id') AS correlation_id, decided_at,
             coalesce(result_json->>'source', 'endogenous_outreach') AS source
      FROM endogenous_outreach_decisions
      WHERE outreach AND reason = 'sent' AND decided_at >= :since AND decided_at < :until) s
LEFT JOIN chat_history_log l ON l.correlation_id = s.correlation_id
GROUP BY 1, 2, 3
HAVING coalesce(bool_or((l.client_meta->>'unsolicited') = 'true'), false) = false
ORDER BY s.decided_at
"""


def fetch_unmarked_sends(now: datetime) -> Optional[List[Dict[str, Any]]]:
    """Sends in the window with no marked row. None = could not check, which is never "all fine"."""
    from scripts.endogenous_outreach_decisions import decision_log_enabled
    from scripts.pg_engine import get_engine

    if not decision_log_enabled():
        return None
    engine = get_engine()
    if engine is None:
        return None
    from sqlalchemy import text

    with engine.connect() as conn:
        rows = conn.execute(text(UNMARKED_SENDS_SQL), {"since": now - WINDOW, "until": now - SETTLE}).mappings().all()
    return [dict(r) for r in rows]


def notice_text(rows: List[Dict[str, Any]]) -> str:
    n, unsaved = len(rows), sum(1 for r in rows if not r["has_row"])
    what = []
    if n - unsaved:
        what.append(f"{n - unsaved} saved without the mark that says Orion started it")
    if unsaved:
        what.append(f"{unsaved} not saved in the chat history at all")
    first = rows[0]
    return (f"Orion's messages to you are losing their mark: {' and '.join(what)}, since "
            f"{first['decided_at'].astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC. The forecast of when you are reachable now counts "
            f"those hours as you coming on your own. Do not time outreach on it until this is fixed. "
            f"First one: {first['source']}, {first['correlation_id']}.")


class OutreachMarkAlarm:
    def __init__(self, notify: Any, *, poll_sec: float = POLL_SEC,
                 fetch: Callable[[datetime], Optional[List[Dict[str, Any]]]] = fetch_unmarked_sends) -> None:
        self._notify, self._poll_sec, self._fetch = notify, poll_sec, fetch
        # In memory: a restart can tell her about the same misses once more.
        self._told: Set[str] = set()
        self._told_at: Optional[datetime] = None
        self._task: Optional[asyncio.Task] = None

    async def run_once(self, now: Optional[datetime] = None) -> int:
        """One pass. Returns how many missing marks Juniper was told about."""
        now = now or datetime.now(timezone.utc)
        rows = await asyncio.to_thread(self._fetch, now)
        if rows is None:
            logger.warning("outreach_mark_check_unavailable reason=no_decision_log_or_database")
            return 0
        new = [r for r in rows if str(r["correlation_id"]) not in self._told]
        if not new:
            return 0
        logger.warning("outreach_mark_missing n=%d first_corr=%s first_source=%s", len(new),
                       new[0]["correlation_id"], new[0]["source"])
        if self._told_at is not None and now - self._told_at < QUIET:
            return 0
        sent = await asyncio.to_thread(
            self._notify.attention_request, notice_text(new), severity="warning",
            context={"source_service": "orion-hub", "reason": "outreach_mark_missing",
                     "correlation_ids": [str(r["correlation_id"]) for r in new][:20]})
        if not sent.ok:
            logger.warning("outreach_mark_notice_failed detail=%s", sent.detail)    # the next pass tries again
            return 0
        self._told.update(str(r["correlation_id"]) for r in new)
        self._told_at = now
        return len(new)

    async def _loop(self) -> None:
        while True:
            try:
                await self.run_once()
            except Exception:  # noqa: BLE001 -- the next pass tries again
                logger.warning("outreach_mark_check_failed", exc_info=True)
            await asyncio.sleep(self._poll_sec)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="outreach-mark-alarm")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
