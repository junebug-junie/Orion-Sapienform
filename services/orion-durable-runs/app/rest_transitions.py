"""Rest mode as something Orion lives through: one temporal_self_event row per change in the rest record.

The record (Redis ``orion:mesh:rest_mode``, orion/rest_mode) keeps its last transitions, so this copies the ones not
copied yet. Insert is idempotent on the transition's own id: a restart copies nothing twice and misses nothing.
"""

from __future__ import annotations

import json
import logging
from datetime import timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

from orion.rest_mode.store import RestReader
from orion.schemas.rest_mode import RestTransitionV1

logger = logging.getLogger("orion-durable-runs.rest_transitions")

INSERT_SQL = """
INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref,
                                 correlation_id, subject_ref, label, payload_json)
VALUES (%(event_id)s, %(day_id)s, %(occurred_at)s, 'rest_transition', 'rest_mode',
        %(source_ref)s, %(correlation_id)s, %(subject_ref)s, %(label)s, %(payload)s::jsonb)
ON CONFLICT (event_id) DO NOTHING
"""


def row_of(t: RestTransitionV1, tz: ZoneInfo) -> dict:
    payload = {"host": t.host, "from": t.from_status, "to": t.to_status, "by": t.by, "reason": t.reason,
               "correlation_id": t.correlation_id}
    return {
        "event_id": f"rest_transition:{t.transition_id}", "day_id": t.at.astimezone(tz).date().isoformat(),
        "occurred_at": t.at.astimezone(timezone.utc), "source_ref": t.transition_id,
        "correlation_id": t.correlation_id, "subject_ref": f"orion:body:{t.host}", "label": f"{t.host} {t.to_status}", "payload": json.dumps(payload),
    }


class RestTransitionCopier:
    def __init__(self, pool_of: Callable[[], Any], redis_of: Callable[[], Any], tz: ZoneInfo) -> None:
        self._pool_of, self._redis_of, self._tz = pool_of, redis_of, tz
        self._reader = RestReader()
        self._copied: set[str] = set()

    async def step(self) -> int:
        """Rows sent this step. Never raises: the next tick retries what was not written."""
        await self._reader.refresh(self._redis_of)
        state = self._reader.state
        new = [t for t in (state.transitions if state else []) if t.transition_id not in self._copied]
        if not new:
            return 0
        try:
            async with self._pool_of().connection() as conn:
                for t in new:
                    await conn.execute(INSERT_SQL, row_of(t, self._tz))
        except Exception:  # noqa: BLE001
            logger.warning("rest_transition_write_failed n=%s", len(new), exc_info=True)
            return 0
        self._copied.update(t.transition_id for t in new)
        return len(new)
