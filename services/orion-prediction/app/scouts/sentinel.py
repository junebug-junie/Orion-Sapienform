"""One look at one kind of chronicle row: forecast, store it, read, grade, finish (issue #5157, tasks C2 and C3).

Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md ("How one look works"). Plain code, no model. Nothing here
leaves the ledger: orion-explorer turns a ``changed`` look into a finding, and does not while its SCOUTS_SHADOW is true.

Once a week a region is checked against its own forecast. The result travels in ``forecast_json.calibration``, from each look to the
next, so it needs no table. A region that failed, or was never checked, has no surprise and so no finding.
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
from app.scouts import grading as gr
from app.scouts.reads import MAX_ROWS, WINDOW, History, utc_now
from orion.schemas.scout import (CALIBRATION_NOT_RUN, FORECAST_FAILED, NOT_CALIBRATED, NOT_READ_YET, QUIET_TOO_EARLY, READ_FAILED,
                                 TOO_LITTLE_HISTORY, TRUNCATED, ScoutLookV1, ScoutRegionBaselineV1)

logger = logging.getLogger("orion-prediction.scouts")

REGION_PREFIX = "chronicle:"      # region_id = chronicle:<source_kind>
CHECK_EVERY = timedelta(days=7)
HABITS_EVERY = timedelta(days=1)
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
    """One region's, oldest look first. A look that graded nothing neither opens nor closes one. A silence ends at the row that broke it
    (``back_at``), not at the start of the window that row was seen in: the empty hours between are the outage's too."""
    out: list[Episode] = []
    for look in looks:
        is_open = bool(out) and out[-1].until is None
        if look["status"] == "changed" and not is_open:
            out.append(Episode(look["changed_since"] or look["window_start"], None, look["independent"]))
        elif look["status"] == "stable" and is_open:
            until = max(x for x in (look["window_start"], look.get("back_at"), out[-1].since) if x)
            out[-1] = Episode(out[-1].since, until, out[-1].independent)
    return out


def since_accepted(looks: list[dict[str, Any]], baseline: Optional[ScoutRegionBaselineV1]) -> list[dict[str, Any]]:
    """What was accepted is the new normal: looks from before that answer say nothing about the region now."""
    return [x for x in looks if baseline is None or x["forecast_at"] > baseline.accepted_at]


def calibration(looks: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The newest result of the weekly check that a region's looks carry: {"at", "passed", "why", "take_back"}."""
    return next((c for x in reversed(looks) if (c := x.get("calibration"))), None)


def check_region(h: History, baseline: Optional[ScoutRegionBaselineV1], looks: list[dict[str, Any]], now: datetime,
                 looks_a_day: int, rng: np.random.Generator) -> Optional[dict[str, Any]]:
    """The weekly check, or None when there are not yet 42 days. Closed episodes: their windows are left out of the test, and they
    are counted. Too many with no cause on record is a failure, and then the history takes their hours back (``take_back``)."""
    past = episodes(looks)
    why = fc.calibrate(h.counts, hours_left_out(h, baseline, past)[0], rng)
    if why is None:
        return None
    month = now - timedelta(days=28)
    graded = sum(x["status"] in ("stable", "changed") and x["forecast_at"] >= month for x in looks)
    unexplained = sum(e.independent is not False and e.since >= month for e in past)
    allowed = fc.episodes_allowed(graded, looks_a_day)
    if many := unexplained > allowed:
        why.append(f"{unexplained} episodes with no cause in 28 days; forecast at most {allowed}")
    return {"at": now.isoformat(), "passed": not why, "why": why, "take_back": many}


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
    def __init__(self, store: Any, reader: Any, who: gr.Provenance, *, now: Callable[[], datetime] = utc_now,
                 rng: Optional[np.random.Generator] = None):
        self.store, self.reader, self.now, self.rng = store, reader, now, rng or np.random.default_rng()
        self.who, self._habits, self._habits_at = who, gr.ActHabits(), None

    def look(self, kind: str, history: list[dict[str, Any]], baseline: Optional[ScoutRegionBaselineV1], *, looks_a_day: int,
             reach: float, picked_by: str, coverage: bool = False) -> ScoutLookV1:
        """One look. ``history``: this region's looks, oldest first. ``looks_a_day``: the charge. Raises only when the
        ledger itself cannot be written: a look that broke before its read is stored as one, or its region would be picked for ever."""
        history = since_accepted(history, baseline)
        past = episodes(history)
        was_open = past[-1] if past and past[-1].until is None else None
        base = dict(look_id=uuid.uuid4().hex, scout="organ", region_id=region_id(kind), reach=reach, picked_by=picked_by,
                    changed_since=was_open.since if was_open else None, status="unavailable", reason=NOT_READ_YET)
        started = monotonic()
        h = None
        try:
            h = self.reader.history(kind, self.now())
            f, stated = self._forecast(h, history, past, baseline, looks_a_day)
        except Exception as exc:  # noqa: BLE001 -- a read or a fit that failed is the result of the look
            look = ScoutLookV1(**base, upstream=kind, forecast_at=self.now(),
                               forecast_json={"observable": _observable(kind), "forecast": None, "coverage": coverage})
            self.store.insert_forecast(look)
            look = look.model_copy(update={"reason": _failed(exc, READ_FAILED if h is None else FORECAST_FAILED)})
            self.store.finish(look)
            return look
        look = ScoutLookV1(**base, upstream=h.source_table or kind, window_start=h.window_start,
                           forecast_json=stated | {"coverage": coverage},
                           silence_visible_h=fc.silence_visible_h(f, looks_a_day) if f else None, forecast_at=self.now())
        self.store.insert_forecast(look)
        try:
            rows = self.reader.window(h)
        except Exception as exc:  # noqa: BLE001
            look = look.model_copy(update={"reason": _failed(exc)})
        else:
            look = self._grade(look, h, f, rows, was_open, looks_a_day, monotonic() - started)
        self.store.finish(look)
        return look

    def _forecast(self, h: History, looks: list[dict[str, Any]], past: list[Episode], baseline: Optional[ScoutRegionBaselineV1],
                  looks_a_day: int) -> tuple[Optional[fc.Forecast], dict[str, Any]]:
        """What the region should do, and all that is stored of it. Once a week the region is checked first."""
        checked = calibration(looks)
        is_open = bool(past) and past[-1].until is None
        if not is_open and (checked is None or self.now() - datetime.fromisoformat(checked["at"]) >= CHECK_EVERY):
            checked = check_region(h, baseline, looks, self.now(), looks_a_day, self.rng) or checked
        out = [e for e in past if e.until is None or e.independent is False] if checked and checked["take_back"] else past
        left, start_h = hours_left_out(h, baseline, out)
        f = fc.fit(h.counts, left, start_h)
        stated = {"observable": _observable(h.kind), "window_end": h.window_end.isoformat(), "lag_s": round(h.lag_s, 1),
                  "looks_a_day": looks_a_day, "last_row": h.last.isoformat() if h.last else None,
                  "expected_effects": {}, "calibration": checked, "forecast": f.to_json() if f else None}
        if f:
            stated["count_90"] = list(f.count_range())
        return f, stated

    def _grade(self, look: ScoutLookV1, h: History, f: Optional[fc.Forecast], rows: list[dict[str, Any]],
               was_open: Optional[Episode], looks_a_day: int, seconds: float) -> ScoutLookV1:
        last = rows[-1]["occurred_at"] if rows else h.last
        silent_h = max(0, math.floor((h.window_end - last).total_seconds() / 3600)) if last else 0
        seen = look.model_dump() | {
            "read_at": self.now(),
            "opened_json": {"refs": [f"temporal_self_event:{r['event_id']}" for r in rows[:MAX_REFS]], "rows": len(rows),
                            "silent_h": silent_h, "seconds": round(seconds, 3)}}
        checked = look.forecast_json["calibration"]
        why = (TRUNCATED if len(rows) > MAX_ROWS else TOO_LITTLE_HISTORY if f is None else CALIBRATION_NOT_RUN if checked is None
               else None if checked["passed"] else NOT_CALIBRATED)
        if why:
            return ScoutLookV1(**seen | {"status": "inconclusive", "reason": why})
        g = fc.grade(f.expecting(sum(look.forecast_json["expected_effects"].values())), len(rows), silent_h, looks_a_day)
        # One silence is one change: until a row comes it stays changed, also when the forecast of this hour would allow it.
        changed = g.changed or (was_open is not None and last <= was_open.since)
        if was_open and not changed and h.last is not None and h.last <= was_open.since:
            seen["opened_json"]["back_at"] = next(r["occurred_at"] for r in rows if r["occurred_at"] > was_open.since).isoformat()
        early = not rows and not changed
        grading, independent = self._trace(look, h, rows, g.test, last, seen["read_at"])
        return ScoutLookV1(**seen | {
            "status": "changed" if changed else "stable", "reason": QUIET_TOO_EARLY if early else None,
            "raw_nats": g.raw_nats, "surprise_nats": g.surprise_nats,
            "grading_json": grading, "independent": independent,
            "changed_since": was_open.since if was_open else (last if g.test == "silence" else h.window_start) if changed
            else None})

    def habits(self) -> gr.ActHabits:
        """How long each kind of act goes on writing, and what: measured again once a day, over the stored 90 days at most."""
        now = self.now()
        if self._habits_at is None or now - self._habits_at >= HABITS_EVERY:
            since = now - timedelta(days=90)
            acts = self.reader.acts(since, now)
            wanted = sorted({n for a in acts for n in (a["id"], gr.run_of(a)) if n})
            self._habits = gr.habits(acts, self.reader.naming(wanted, since), self.reader.named_kinds(now - timedelta(days=28)))
            self._habits_at = now
        return self._habits

    def _trace(self, look: ScoutLookV1, h: History, rows: list[dict[str, Any]], test: str, last: datetime, read_at: datetime
               ) -> tuple[dict[str, Any], Optional[bool]]:
        stated = {"observable": look.forecast_json["observable"], "window_start": h.window_start.isoformat(),
                  "window_end": h.window_end.isoformat(), "stored_at": look.forecast_at.isoformat()}
        start, end = (last, read_at) if test == "silence" else (h.window_start, h.window_end)
        try:
            seen, acts = self.habits(), self.reader.acts(start - gr.ACTS_BACK, end)
        except Exception as exc:  # noqa: BLE001 -- the grade stands; whose doing it was is unknown
            return {"forecast": stated, "reason": f"the acts could not be read: {type(exc).__name__}: {exc}"[:300]}, None
        return gr.grading_record(kind=h.kind, source_table=h.source_table, rows=rows, test=test, forecast=stated, start=start,
                                 end=end, acts=acts, seen=seen, who=self.who, expected=look.forecast_json["expected_effects"])


def _observable(kind: str) -> str:
    return f"rows of {kind} in {int(WINDOW / timedelta(hours=1))} h, and whole hours since the last one"


def _failed(exc: Exception, what: str = READ_FAILED) -> str:
    return f"{what}: {type(exc).__name__}: {exc}"[:300]


__all__ = ["Episode", "OrganSentinel", "REGION_PREFIX", "calibration", "check_region", "episodes", "hours_left_out", "region_id", "since_accepted"]
