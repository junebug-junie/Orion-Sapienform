"""Postgres for the sentinels (issue #5157): the ledger ``scout_look`` and ``scout_region_baseline``. orion-prediction is the
only writer of both. A look is inserted before its read and finished once; a finished look does not change."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from orion.schemas.scout import NOT_READ_YET, ScoutLookV1, ScoutRegionBaselineV1

TABLES = {
    "scout_look": ("look_id", "scout", "region_id", "upstream", "silence_visible_h", "changed_since", "window_start",
                   "forecast_json", "forecast_at", "read_at", "status", "surprise_nats", "raw_nats", "reach", "picked_by",
                   "opened_json", "grading_json", "independent", "reason"),
    "scout_region_baseline": ("region_id", "history_from", "ended_at", "accepted_by", "accepted_at"),
}
_JSONB = {"forecast_json", "opened_json", "grading_json"}
# What the read and the grade fill in. The forecast, its time, the pick and the region are never touched again.
_FINISH = ("changed_since", "read_at", "status", "surprise_nats", "raw_nats", "opened_json", "grading_json", "independent",
           "reason")


def _value(col: str, v: Any) -> Any:
    return json.dumps(v, default=str, allow_nan=False) if col in _JSONB and v is not None else v


def _slots(cols) -> str:
    return ", ".join("%s::jsonb" if c in _JSONB else "%s" for c in cols)


class ScoutStore:
    """``db``: the service's PostgresStore (its pool and its login role)."""

    def __init__(self, db):
        self.db = db

    def insert_forecast(self, look: ScoutLookV1) -> None:
        """Before the read. Raises when it was not stored, so no read ever happens without its forecast."""
        if look.read_at is not None or look.reason != NOT_READ_YET:
            raise ValueError("a look is stored before its read")
        cols, row = TABLES["scout_look"], look.model_dump()
        self.db._all(f"INSERT INTO scout_look ({', '.join(cols)}) VALUES ({_slots(cols)})",
                     [_value(c, row[c]) for c in cols])

    def finish(self, look: ScoutLookV1) -> bool:
        """The read and the grade, once: False when the look was already finished (or was never stored)."""
        row = look.model_dump()
        sets = ", ".join(f"{c} = {_slots([c])}" for c in _FINISH)
        return bool(self.db._all(f"UPDATE scout_look SET {sets} WHERE look_id = %s AND read_at IS NULL AND reason = %s "
                                 "RETURNING look_id",
                                 [_value(c, row[c]) for c in _FINISH] + [look.look_id, NOT_READ_YET]))

    def baselines(self) -> dict[str, ScoutRegionBaselineV1]:
        """The newest acceptance of each region."""
        rows = self.db._all("SELECT DISTINCT ON (region_id) region_id, history_from, ended_at, accepted_by, accepted_at "
                            "FROM scout_region_baseline ORDER BY region_id, accepted_at DESC")
        return {r["region_id"]: ScoutRegionBaselineV1(**r) for r in rows}

    def accept(self, b: ScoutRegionBaselineV1) -> None:
        cols = TABLES["scout_region_baseline"]
        self.db._all(f"INSERT INTO scout_region_baseline ({', '.join(cols)}) VALUES ({_slots(cols)})",
                     [getattr(b, c) for c in cols])

    def region_looks(self, since: datetime) -> list[dict[str, Any]]:
        """What picking, episodes and the census need of every look, oldest first. Not the arm, and not the big records."""
        return self.db._all(
            "SELECT look_id, region_id, forecast_at, window_start, status, reason, changed_since, surprise_nats, silence_visible_h, "
            "independent, (opened_json->>'seconds')::float8 AS seconds, (opened_json->>'back_at')::timestamptz AS back_at, "
            "(grading_json->>'acts_checked')::int AS acts_checked, nullif(forecast_json->'calibration', 'null') AS calibration "
            "FROM scout_look WHERE scout = 'organ' AND forecast_at >= %s ORDER BY forecast_at", (since,))

    def looks(self, since: datetime) -> list[ScoutLookV1]:
        rows = self.db._all(f"SELECT {', '.join(TABLES['scout_look'])} FROM scout_look WHERE forecast_at >= %s "
                            "ORDER BY forecast_at", (since,))
        return [ScoutLookV1(**r) for r in rows]
