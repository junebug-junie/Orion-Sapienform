"""The organ sentinel's forecast, read and grade (issue #5157, tasks C2 and C3). Design:
docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md, "Acceptance checks"."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app.scouts import forecast as fc
from app.scouts.reads import WINDOW, History
from app.scouts.sentinel import OrganSentinel, episodes
from orion.schemas.scout import NOT_READ_YET, ScoutRegionBaselineV1

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
KIND = "fixture_kind"


class Ledger:
    """The store's contract, in memory: a forecast first, then one finish."""

    def __init__(self):
        self.rows = {}

    def insert_forecast(self, look):
        assert look.read_at is None and look.reason == NOT_READ_YET
        self.rows[look.look_id] = look

    def finish(self, look):
        assert self.rows[look.look_id].reason == NOT_READ_YET
        self.rows[look.look_id] = look

    def history(self):
        return [x.model_dump() for x in sorted(self.rows.values(), key=lambda x: x.forecast_at)]


class Chronicle:
    """What ChronicleReader answers, from a list of (occurred, ingested)."""

    def __init__(self, events, *, now=NOW, table="fixture_table", broken=None, **row):
        self.events, self.now, self.table, self.broken, self.row = sorted(events), now, table, broken, row

    def history(self, kind, now):
        if self.broken == "history":
            raise TimeoutError("statement timeout")
        lags = sorted(max((i - o).total_seconds(), 0) for o, i in self.events if i < now - WINDOW)
        lag = lags[math.ceil(0.95 * len(lags)) - 1]
        end = now - timedelta(seconds=lag)
        old = [o for o, i in self.events if o < end - WINDOW and (i - o).total_seconds() <= lag]
        hours = [math.floor((end - o) / H) for o in old]
        return History(kind, self.table, lag, end - WINDOW, end, np.bincount(hours), min(old), max(old))

    def window(self, h):
        if self.broken == "window":
            raise ConnectionError("gone")
        return [{"event_id": str(n), "occurred_at": o, "source_kind": KIND, "source_table": self.table, "source_ref": str(n),
                 "correlation_id": None, "related_refs": [], "act_id": None, "run_id": None} | self.row
                for n, (o, i) in enumerate(self.events)
                if h.window_start <= o < h.window_end and (i - o).total_seconds() <= h.lag_s]


def steady(until, *, days=60, per_hour=4, start=None):
    start = start or NOW - timedelta(days=days)
    n = int((until - start) / H * per_hour)
    return [(at, at) for at in (start + H * (k + 0.5) / per_hour for k in range(n))]


def bursty(until, *, days=60, seed=3):
    """Like reading_turn: runs of busy hours, and about a third of the windows empty."""
    rng, out, busy = np.random.default_rng(seed), [], True
    for h in range(days * 24):
        busy = rng.random() < (0.9 if busy else 0.12)
        at = NOW - timedelta(days=days) + h * H
        out += [(at + H * u, at + H * u) for u in sorted(rng.random(rng.integers(1, 7))) if busy and at + H < until]
    return out


def look(events, history=(), baseline=None, *, now=NOW, looks_24h=60, store=None, **kw):
    s = OrganSentinel(store or Ledger(), Chronicle(events, now=now, **kw), now=lambda: now)
    return s.look(KIND, list(history), baseline, looks_24h=looks_24h, reach=1.0, picked_by="reach")


def test_the_forecast_is_stored_before_the_read_and_stays_when_the_read_throws():
    store = Ledger()
    got = look(steady(NOW), store=store, broken="window")
    assert got.status == "unavailable" and got.reason.startswith("read_failed: ConnectionError") and got.read_at is None
    assert got.surprise_nats is None and got.grading_json is None
    assert store.rows[got.look_id].forecast_json["forecast"]["hours"] == fc.HISTORY_H


def test_a_failed_history_read_is_unavailable_too():
    got = look(steady(NOW), broken="history")
    assert got.status == "unavailable" and got.reason.startswith("read_failed: TimeoutError") and got.surprise_nats is None


def test_a_steady_organ_that_keeps_going_is_stable_and_one_that_goes_silent_changes():
    calm = look(steady(NOW))
    assert calm.status == "stable" and calm.reason is None and calm.opened_json["rows"] == 24
    gone = NOW - 7 * H
    got = look(steady(gone))
    assert got.status == "changed" and got.surprise_nats >= math.log(10)
    assert got.raw_nats == pytest.approx(got.surprise_nats + math.log(60))
    assert abs(got.changed_since - gone) < H                       # when it began, not when it was noticed


def test_a_bursty_organ_is_too_early_to_tell_until_its_silence_is_long_enough():
    events = bursty(NOW)
    last = events[-1][0]
    early = look(events, now=last + 8 * H)
    assert early.status == "stable" and early.reason == "quiet_too_early"
    visible = early.silence_visible_h
    assert visible > 12
    before, after = (look(events, now=last + h * H) for h in (visible - 1, visible + 0.5))
    assert before.reason == "quiet_too_early" and after.status == "changed"


def test_an_organ_empty_in_a_third_of_its_windows_is_no_news_by_being_empty_once():
    events = bursty(NOW)
    totals = np.array([sum(1 for o, _ in events if NOW - (w + 1) * WINDOW <= o < NOW - w * WINDOW) for w in range(112)])
    assert 0.2 < (totals == 0).mean() < 0.45
    for w in np.flatnonzero(totals[:60] == 0):
        at = NOW - int(w) * WINDOW
        assert look([e for e in events if e[0] < at], now=at).status == "stable"


def test_rows_that_arrive_14_hours_late_do_not_read_as_silence():
    events = [(o, o + 14 * H) for o, _ in steady(NOW)]
    got = look([e for e in events if e[1] <= NOW])
    assert got.status == "stable" and got.opened_json["rows"] >= 23
    assert got.forecast_json["lag_s"] == 14 * 3600


def test_a_silence_is_graded_while_the_window_still_holds_rows():
    got = look([e for e in steady(NOW, per_hour=12) if e[0] < NOW - 5 * H])
    assert got.opened_json["rows"] > 0 and got.opened_json["silent_h"] == 5


def test_a_burst_changes_and_under_28_days_there_is_no_grade():
    burst = steady(NOW) + [(NOW - 2 * H + timedelta(seconds=n), NOW) for n in range(400)]
    got = look(sorted((o, o) for o, _ in burst))
    assert got.status == "changed" and got.changed_since == got.window_start
    young = look(steady(NOW, days=20))
    assert young.status == "inconclusive" and young.reason == "too_little_history" and young.raw_nats is None


def test_a_dead_organ_is_still_changed_after_30_days_and_not_after_it_is_accepted():
    died, store = NOW, Ledger()
    events = steady(died, days=40)
    for hours in (8, 100, 400, 30 * 24 + 8):
        got = look(events, store.history(), now=died + hours * H, store=store)
        assert got.status == "changed" and abs(got.changed_since - died) < H
    assert len(episodes(store.history())) == 1                      # one finding, however long it lasts
    at = died + 31 * 24 * H
    accepted = ScoutRegionBaselineV1(region_id="chronicle:x", history_from=got.changed_since, accepted_by="juniper",
                                     accepted_at=at)
    after = look(events, store.history(), accepted, now=at + H, store=store)
    assert after.status == "inconclusive" and after.reason == "too_little_history" and after.changed_since is None


def test_the_hours_of_an_outage_stay_out_of_the_history_after_it_ends():
    """Ten silent days that were an episode do not teach the forecast that silence is normal."""
    gap = (NOW - timedelta(days=12), NOW - timedelta(days=2))
    events = [e for e in steady(NOW, days=90) if not gap[0] <= e[0] < gap[1]]
    closed = [dict(status="changed", changed_since=gap[0], window_start=gap[0] + 2 * H, forecast_at=gap[0] + 8 * H, independent=None),
              dict(status="stable", changed_since=None, window_start=gap[1], forecast_at=gap[1] + 6 * H, independent=None)]
    blind, knows = look(events), look(events, closed)
    assert blind.forecast_json["forecast"]["empty_hours"] > 200 and knows.forecast_json["forecast"]["empty_hours"] <= 1
    assert knows.silence_visible_h < 8 < blind.silence_visible_h


def test_the_charge_is_ln_of_the_looks_in_24_hours_and_the_two_tests_double_the_p():
    f = fc.Forecast(0.1, 0.5, 60, 672, (20.0,) * 4, 5.0, 112, 112)
    g = fc.grade(f, 0, 6, 60)
    assert g.raw_nats == pytest.approx(-math.log(2 * 0.1 * 0.5 ** 5)) and g.p_count is None
    assert g.surprise_nats == pytest.approx(g.raw_nats - math.log(60))
    n = fc.silence_visible_h(f, 60)
    assert fc.grade(f, 0, n, 60).changed and not fc.grade(f, 0, n - 1, 60).changed


def test_an_effect_that_was_expected_is_no_surprise():
    """Nothing estimates such an effect yet, so a live look expects none. The grade can hold one when something does."""
    f = fc.Forecast(0.01, 0.1, 2, 672, (20.0,) * 4, 30.0, 112, 112)
    assert fc.grade(f, 90, 0, 60).changed and not fc.grade(f.expecting(70), 90, 0, 60).changed


def test_the_fit_finds_the_forecast_it_was_drawn_from():
    rng = np.random.default_rng(5)
    counts = np.where(rng.random(672 * 2) < 0.1, 0, rng.negative_binomial(2, 2 / (2 + 10.0), 672 * 2))
    f = fc.fit(counts, np.zeros(len(counts), bool), fc.WINDOW_H)
    totals = counts.reshape(-1, 6).sum(1)
    assert f.mean[0] == pytest.approx(totals.mean(), rel=0.25) and f.hours == fc.HISTORY_H
    assert fc.fit(counts[:600], np.zeros(600, bool), fc.WINDOW_H) is None
