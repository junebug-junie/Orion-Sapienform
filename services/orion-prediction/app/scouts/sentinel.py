"""One look at one kind of chronicle row: forecast, store it, read, grade, finish (issue #5157, task C2).

Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md ("How one look works"). Plain code, no model. Nothing here
leaves the ledger: orion-explorer turns a ``changed`` look into a finding, and does not while SCOUTS_SHADOW is true.
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from time import monotonic
from typing import Any, Callable, Iterable, Optional

import numpy as np

from app.scouts import forecast as fc
from app.scouts.reads import MAX_ROWS, WINDOW, History, utc_now
from orion.schemas.scout import (NOT_READ_YET, QUIET_TOO_EARLY, READ_FAILED, TOO_LITTLE_HISTORY, TRUNCATED, ScoutLookV1,
                                 ScoutRegionBaselineV1)

logger = logging.getLogger("orion-prediction.scouts")

REGION_PREFIX = "chronicle:"      # region_id = chronicle:<source_kind>
MAX_REFS = 100                    # row ids kept on a look; ``rows`` says how many were read


def region_id(kind: str) -> str:
    return f"{REGION_PREFIX}{kind}"


@dataclass(frozen=True)
class Episode:
    """A run of changed looks. It begins when the silence or the odd count began, and a stable look closes it."""

    since: datetime
    until: Optional[datetime]     # None: still open
    independent: Optional[bool]   # of the look that opened it


def episodes(looks: Iterable[dict[str, Any]]) -> list[Episode]:
    """One region's, oldest look first. A look that graded nothing neither opens nor closes one."""
    out: list[Episode] = []
    for look in looks:
        is_open = bool(out) and out[-1].until is None
        if look["status"] == "changed" and not is_open:
            out.append(Episode(look["changed_since"] or look["window_start"], None, look["independent"]))
        elif look["status"] == "stable" and is_open:
            out[-1] = Episode(out[-1].since, max(look["window_start"], out[-1].since), out[-1].independent)
    return out


def since_accepted(looks: list[dict[str, Any]], baseline: Optional[ScoutRegionBaselineV1]) -> list[dict[str, Any]]:
    """What was accepted is the new normal: looks from before that answer say nothing about the region now."""
    return [x for x in looks if baseline is None or x["forecast_at"] > baseline.accepted_at]


def hours_left_out(h: History, baseline: Optional[ScoutRegionBaselineV1], out: Iterable[Episode]) -> tuple[np.ndarray, int]:
    """Which hours are no history (before the region began, or inside an episode), and the hour the history starts from: the one
    that holds the last row, so a silence still running teaches the forecast nothing."""
    left = np.zeros(len(h.counts), bool)

    def hour(at: datetime) -> float:
        return (h.window_end - at).total_seconds() / 3600

    began = h.first
    if baseline is not None and baseline.history_from is not None and began is not None:
        began = max(began, baseline.history_from)
    if began is None:
        left[:] = True
    else:
        left[max(0, math.floor(hour(began))):] = True        # the hour it began in is only partly there
    for e in out:
        newest = 0 if e.until is None else max(0, math.floor(hour(e.until)))
        left[newest:max(0, math.floor(hour(e.since))) + 1] = True
    last = fc.WINDOW_H if h.last is None else max(fc.WINDOW_H, math.floor(hour(h.last)))
    return left, last


class OrganSentinel:
    def __init__(self, store: Any, reader: Any, *, now: Callable[[], datetime] = utc_now):
        self.store, self.reader, self.now = store, reader, now

    def look(self, kind: str, history: list[dict[str, Any]], baseline: Optional[ScoutRegionBaselineV1], *, looks_24h: int,
             reach: float, picked_by: str, coverage: bool = False) -> ScoutLookV1:
        """One look. ``history``: this region's looks, oldest first. ``looks_24h``: every sentinel look of the last 24 h with this
        one, the charge. Raises only when the ledger itself cannot be written."""
        history = since_accepted(history, baseline)
        past = episodes(history)
        was_open = past[-1] if past and past[-1].until is None else None
        base = dict(look_id=uuid.uuid4().hex, scout="organ", region_id=region_id(kind), reach=reach, picked_by=picked_by,
                    changed_since=was_open.since if was_open else None, status="unavailable", reason=NOT_READ_YET)
        started = monotonic()
        try:
            h = self.reader.history(kind, self.now())
        except Exception as exc:  # noqa: BLE001 -- a read that failed is the result of the look
            look = ScoutLookV1(**base, upstream=kind, forecast_at=self.now(),
                               forecast_json={"observable": _observable(kind), "forecast": None, "coverage": coverage})
            self.store.insert_forecast(look)
            look = look.model_copy(update={"reason": _failed(exc)})
            self.store.finish(look)
            return look
        left, start_h = hours_left_out(h, baseline, past)
        f = fc.fit(h.counts, left, start_h)
        stated = {"observable": _observable(kind), "window_end": h.window_end.isoformat(), "lag_s": round(h.lag_s, 1),
                  "looks_24h": looks_24h, "last_row": h.last.isoformat() if h.last else None, "coverage": coverage,
                  "expected_effects": {}, "forecast": f.to_json() if f else None}
        if f:
            stated["count_90"] = list(f.count_range())
        look = ScoutLookV1(**base, upstream=h.source_table or kind, window_start=h.window_start, forecast_json=stated,
                           silence_visible_h=fc.silence_visible_h(f, looks_24h) if f else None, forecast_at=self.now())
        self.store.insert_forecast(look)
        try:
            rows = self.reader.window(h)
        except Exception as exc:  # noqa: BLE001
            look = look.model_copy(update={"reason": _failed(exc)})
        else:
            look = self._grade(look, h, f, rows, was_open, looks_24h, monotonic() - started)
        self.store.finish(look)
        return look

    def _grade(self, look: ScoutLookV1, h: History, f: Optional[fc.Forecast], rows: list[dict[str, Any]],
               was_open: Optional[Episode], looks_24h: int, seconds: float) -> ScoutLookV1:
        last = rows[-1]["occurred_at"] if rows else h.last
        silent_h = max(0, math.floor((h.window_end - last).total_seconds() / 3600)) if last else 0
        seen = look.model_dump() | {
            "read_at": self.now(),
            "opened_json": {"refs": [f"temporal_self_event:{r['event_id']}" for r in rows[:MAX_REFS]], "rows": len(rows),
                            "silent_h": silent_h, "seconds": round(seconds, 3)}}
        why = TRUNCATED if len(rows) > MAX_ROWS else TOO_LITTLE_HISTORY if f is None else None
        if why:
            return ScoutLookV1(**seen | {"status": "inconclusive", "reason": why})
        g = fc.grade(f.expecting(sum(look.forecast_json["expected_effects"].values())), len(rows), silent_h, looks_24h)
        early = not rows and not g.changed
        return ScoutLookV1(**seen | {
            "status": "changed" if g.changed else "stable", "reason": QUIET_TOO_EARLY if early else None,
            "raw_nats": g.raw_nats, "surprise_nats": g.surprise_nats,
            "changed_since": was_open.since if was_open else (last if g.test == "silence" else h.window_start) if g.changed
            else None})


def _observable(kind: str) -> str:
    return f"rows of {kind} in {int(WINDOW / timedelta(hours=1))} h, and whole hours since the last one"


def _failed(exc: Exception) -> str:
    return f"{READ_FAILED}: {type(exc).__name__}: {exc}"[:300]


__all__ = ["Episode", "OrganSentinel", "REGION_PREFIX", "episodes", "hours_left_out", "region_id", "since_accepted"]
