"""One stored row for each press in the Embodiment panel that the Hub tried to send to the car.

Table: body_operator_request (services/orion-sql-db/manual_migration_body_operator_request_v1.sql).
Why: a STOP nobody answered, or one that never left the Hub, was only in this process's memory and log. A row
survives a Hub restart, and Orion can read it. The row also keeps the address the press came from.

- Writing never delays a press. Rows go to one background thread, in order, and each write carries the whole row.
- A write that fails, or can not even be queued, is logged and counted. The car still gets the request.
- caller_addr is what uvicorn gives as the caller. Behind `tailscale serve` on this host uvicorn takes it from
  X-Forwarded-For, so it is the device. UNVERIFIED live.
- stopped_at is kept for the newest STOP only. An older one that was still open keeps NULL.
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("orion-hub.embodiment_request_log")

TABLE = "body_operator_request"
PENDING_MAX = 200
COLUMNS = ("request_id", "route", "op", "who", "caller_addr", "asked_at", "detail", "state", "sends", "ok", "reason",
           "finished_at", "taken_at", "stopped_at")


def _engine() -> Any:
    from .pg_engine import get_engine

    return get_engine()


class RequestLog:
    def __init__(self, engine: Optional[Callable[[], Any]] = None) -> None:
        self._engine = engine or _engine
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="embodiment-request-log")
        self._lock = threading.Lock()
        self._pending = 0
        self._last: Optional[Future] = None
        self.failed_count = 0

    def begin(self, *, request_id: str, route: str, op: str, who: str, caller_addr: Optional[str],
              detail: Dict[str, Any]) -> Dict[str, Any]:
        """The row for one press, already on its way to the table as 'sending'."""
        row: Dict[str, Any] = dict.fromkeys(COLUMNS)
        row.update(request_id=request_id, route=route, op=op, who=who, caller_addr=caller_addr,
                   asked_at=datetime.now(timezone.utc), detail=detail, state="sending", sends=0)
        self.save(row)
        return row

    def finish(self, row: Dict[str, Any], *, state: str, ok: Optional[bool] = None, reason: Optional[str] = None) -> None:
        row.update(state=state, ok=ok, reason=reason, finished_at=datetime.now(timezone.utc))
        self.save(row)

    def save(self, row: Dict[str, Any]) -> None:
        copy = dict(row)
        with self._lock:
            if self._pending >= PENDING_MAX:
                self.failed_count += 1
                logger.warning("embodiment_request_log_full dropped request_id=%s state=%s", copy["request_id"], copy["state"])
                return
            self._pending += 1
        try:
            self._last = self._pool.submit(self._write, copy)
        except Exception as exc:  # noqa: BLE001 - no thread to be had: the press matters more than its record
            with self._lock:
                self._pending -= 1
                self.failed_count += 1
            logger.warning("embodiment_request_log_not_queued request_id=%s error=%s", copy["request_id"], type(exc).__name__)

    def drain(self, timeout: float = 5.0) -> None:
        """Wait for the rows sent so far. For tests."""
        if self._last is not None:
            self._last.result(timeout=timeout)

    def _write(self, row: Dict[str, Any]) -> None:
        try:
            from sqlalchemy import JSON, DateTime, bindparam, text

            engine = self._engine()
            if engine is None:
                raise RuntimeError("no database")
            sets = ", ".join(f"{c} = excluded.{c}" for c in COLUMNS if c not in ("request_id", "asked_at"))
            times = [bindparam(c, type_=DateTime(timezone=True)) for c in ("asked_at", "finished_at", "taken_at", "stopped_at")]
            sql = text(f"INSERT INTO body_operator_request ({', '.join(COLUMNS)}) "
                       f"VALUES ({', '.join(':' + c for c in COLUMNS)}) "
                       f"ON CONFLICT (request_id) DO UPDATE SET {sets}").bindparams(bindparam("detail", type_=JSON), *times)
            with engine.begin() as conn:
                conn.execute(sql, row)
        except Exception as exc:  # noqa: BLE001 - a record that fails must not touch the press
            with self._lock:
                self.failed_count += 1
            logger.warning("embodiment_request_log_write_failed request_id=%s state=%s error=%s", row["request_id"],
                           row["state"], type(exc).__name__)
        finally:
            with self._lock:
                self._pending -= 1

    def open_stop(self, *, now: datetime, max_age: timedelta) -> Optional[Dict[str, Any]]:
        """Her newest STOP, if the car never said its motors were at zero after it. None: nothing open, or the
        STOP is older than the longest window, or the table was never made. Raises when it can not be read."""
        from sqlalchemy import JSON, DateTime, bindparam, inspect, text

        engine = self._engine()
        if engine is None:
            raise RuntimeError("no database")
        if not inspect(engine).has_table(TABLE):
            return None
        sql = text(f"SELECT {', '.join(COLUMNS)} FROM body_operator_request "
                   "WHERE op = 'stop' AND route = 'operator' AND asked_at >= :since ORDER BY asked_at DESC LIMIT 1"
                   ).bindparams(bindparam("since", type_=DateTime(timezone=True))
                                ).columns(detail=JSON, asked_at=DateTime(timezone=True),
                                          finished_at=DateTime(timezone=True), taken_at=DateTime(timezone=True),
                                          stopped_at=DateTime(timezone=True))
        with engine.connect() as conn:
            row = conn.execute(sql, {"since": now - max_age}).mappings().first()
        return dict(row) if row is not None and row["stopped_at"] is None else None


request_log = RequestLog()

__all__ = ["RequestLog", "request_log", "TABLE"]
