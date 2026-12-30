"""The walkway band forecast: state tomorrow's five parts of the day, then grade them.

Model and reasons: orion/prediction/street_bands.py. Reads vision_scene_inventory (orion-sql-writer's), writes
street_band_forecast. One pass per tick of the street rhythm loop (app/main.py):

1. grade every open row whose band ended at least SCORE_LAG ago;
2. state what is missing: today's bands that have not begun, and tomorrow's once today's last band can be graded.
   The nightly journal (orion-actions, 22:30 local) reads both.

A row is written once, before its band opens, and never restated.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from app.street_rhythm import StreetRhythmLive, StreetRhythmOutcome, outcome_terms
from orion.prediction import street_bands as sb

logger = logging.getLogger("orion-prediction.street_bands")

SCORE_LAG = timedelta(minutes=10)
RETRY_EMPTY = timedelta(hours=1)   # a day that could not be stated is tried again this much later
_NS = uuid.UUID("0f6c2b1e-6a0e-4f0b-9a53-5d1c7b7e2f10")

TABLES = {"street_band_forecast": (
    "forecast_id", "stream_id", "subject", "local_date", "band_start", "band_end", "window_start", "window_end", "p",
    "flat_p", "count_low", "count_high", "support_days", "model", "issued_at", "status", "actual_count", "coverage",
    "in_range", "scored_at")}


def forecast_id(subject: str, f: sb.BandForecast) -> str:
    return str(uuid.uuid5(_NS, f"{sb.STREAM_ID}|{subject}|{f.local_date.isoformat()}|{f.band_start}"))


class StreetBands:
    def __init__(self, store: Any, surprise: StreetRhythmLive | None = None, *, clock=None):
        self._store = store
        self._surprise = surprise
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._tz = ZoneInfo(sb.LOCAL_TZ)
        self._not_before: dict[Any, datetime] = {}
        self.last: dict[str, Any] = {}

    def tick(self) -> dict[str, int]:
        now = self._clock()
        done = {"scored": self._score_due(now), "issued": self._issue(now)}
        if any(done.values()) or not self.last:
            self.last = {"at": now.isoformat(), **done}
        return done

    def _score_due(self, now: datetime) -> int:
        due = self._store.street_bands_due(now - SCORE_LAG)
        if not due:
            return 0
        since = min(r["window_start"] for r in due)
        until = max(r["window_end"] for r in due)
        minutes = self._store.street_watch_minutes(sb.STREAM_ID, since, until)
        arrivals = {s: self._store.street_arrivals(sb.STREAM_ID, s, since, until, sb.ARRIVAL_GAP_SEC)
                    for s in {r["subject"] for r in due}}
        n = 0
        for r in due:
            count = sb.count_in(arrivals[r["subject"]], r["window_start"], r["window_end"])
            cov = sb.band_coverage(minutes, r["window_start"].astimezone(timezone.utc),
                                   r["window_end"].astimezone(timezone.utc))
            status = sb.score(count, cov)
            if not self._store.score_street_band(r["forecast_id"], status=status, actual_count=count, coverage=cov,
                                                 in_range=sb.in_range(count, cov, r["count_low"], r["count_high"]),
                                                 scored_at=now):
                continue
            n += 1
            if self._surprise is not None and status in ("met", "missed"):
                self._surprise.queue(StreetRhythmOutcome(
                    expectation_id=f"street_band_forecast:{r['forecast_id']}", subject_key=f"band:{r['subject']}",
                    subject_kind="band", window_start=r["window_start"], window_end=r["window_end"], scored_at=now,
                    stated_p=float(r["p"]), terms=outcome_terms(float(r["p"]), status == "met"), key_age_days=None))
        return n

    def _issue(self, now: datetime) -> int:
        today = now.astimezone(self._tz).date()
        days = [today]
        last_end = sb.band_window(today, sb.BANDS[-1], self._tz)[1]
        if now >= last_end + SCORE_LAG:
            days.append(today + timedelta(days=1))
        n = 0
        for day in days:
            if now < self._not_before.get(day, now):
                continue
            ahead = {b[0] for b in sb.BANDS if sb.band_window(day, b, self._tz)[0] > now}
            want = {(s, b) for s in sb.SUBJECTS for b in ahead}
            if not want - self._store.street_bands_stated(sb.STREAM_ID, day):
                continue
            since = sb.band_window(day - timedelta(days=sb.HISTORY_DAYS), sb.BANDS[0], self._tz)[0]
            until = min(now, sb.band_window(day, sb.BANDS[0], self._tz)[0])
            rows = [f for f in sb.forecast_day(
                day, {s: self._store.street_arrivals(sb.STREAM_ID, s, since, until, sb.ARRIVAL_GAP_SEC)
                      for s in sb.SUBJECTS},
                self._store.street_watch_minutes(sb.STREAM_ID, since, until), tz=self._tz) if f.band_start in ahead]
            n += self._store.put_street_bands([
                {"forecast_id": forecast_id(f.subject, f), "stream_id": sb.STREAM_ID, "subject": f.subject,
                 "local_date": f.local_date, "band_start": f.band_start, "band_end": f.band_end,
                 "window_start": f.window_start, "window_end": f.window_end, "p": f.p, "flat_p": f.flat_p,
                 "count_low": f.count_low, "count_high": f.count_high, "support_days": f.support_days,
                 "model": sb.MODEL, "issued_at": now} for f in rows])
            self._not_before[day] = now + RETRY_EMPTY
            logger.info("street_bands_issued day=%s rows=%d of %d", day, len(rows), len(want))
        return n
