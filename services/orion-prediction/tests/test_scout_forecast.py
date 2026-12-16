"""The organ sentinel's forecast, read and grade (issue #5157, tasks C2 and C3). Design:
docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md, "Acceptance checks"."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app.scouts import forecast as fc
from app.scouts.grading import Provenance
from app.scouts.reads import WINDOW, History
from app.scouts.sentinel import OrganSentinel, episodes
from orion.schemas.scout import NOT_READ_YET, ScoutRegionBaselineV1

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
KIND = "reading_turn"               # any kind the registries know; the rows are made up
WHO = Provenance()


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
        return [x.model_dump() | {"calibration": x.forecast_json.get("calibration"),
                                  "back_at": datetime.fromisoformat(b) if (b := x.opened_json.get("back_at")) else None}
                for x in sorted(self.rows.values(), key=lambda x: x.forecast_at)]


class Chronicle:
    """What ChronicleReader answers, from a list of (occurred, ingested)."""

    def __init__(self, events, *, now=NOW, table="grammar_acts", broken=None, acts=(), **row):
        self.events, self.now, self.table, self.broken, self.row = sorted(events), now, table, broken, row
        self._acts = list(acts)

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
                 "correlation_id": None, "related_refs": ["act:x"], "act_id": None, "run_id": None, "names_work": True} | self.row
                for n, (o, i) in enumerate(self.events)
                if h.window_start <= o < h.window_end and (i - o).total_seconds() <= h.lag_s]

    def acts(self, since, until):
        if self.broken == "acts":
            raise TimeoutError("statement timeout")
        return [a for a in self._acts if a["opened_at"] <= until and (a["closed_at"] or NOW + H * 999) >= since]

    def naming(self, wanted, since):
        return []

    def named_kinds(self, since):
        return {KIND}


def steady(until, *, days=60, per_hour=4, start=None):
    start = start or NOW - timedelta(days=days)
    n = int((until - start) / H * per_hour)
    return [(at, at) for at in (start + H * (k + 0.5) / per_hour for k in range(n))]


def lively(until, *, days=60, per_hour=5, seed=7):
    """Rows at random times: an organ its own forecast fits. A clockwork one fails the check, for the forecast is too wide."""
    rng = np.random.default_rng(seed)
    start = NOW - timedelta(days=days)
    span = (until - start) / H
    return [(at, at) for at in (start + H * u for u in sorted(rng.random(rng.poisson(span * per_hour)) * span))]


def bursty(until, *, days=60, seed=3):
    """Like reading_turn: runs of busy hours, and about a third of the windows empty."""
    rng, out, busy = np.random.default_rng(seed), [], True
    for h in range(days * 24):
        busy = rng.random() < (0.9 if busy else 0.12)
        at = NOW - timedelta(days=days) + h * H
        out += [(at + H * u, at + H * u) for u in sorted(rng.random(rng.integers(1, 7))) if busy and at + H < until]
    return out


def passed(at=NOW - timedelta(days=1)):
    """A look that says the region passed its weekly check."""
    return dict(status="inconclusive", changed_since=None, window_start=None, forecast_at=at, independent=None,
                calibration={"at": at.isoformat(), "passed": True, "why": [], "take_back": False})


def look(events, history=None, baseline=None, *, now=NOW, looks_a_day=60, store=None, **kw):
    s = OrganSentinel(store or Ledger(), Chronicle(events, now=now, **kw), WHO, now=lambda: now, rng=np.random.default_rng(1))
    return s.look(KIND, [passed(now - H)] if history is None else list(history), baseline, looks_a_day=looks_a_day, reach=1.0, picked_by="reach")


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
    events = lively(died, days=50)
    assert look(events, [], now=died + timedelta(minutes=30), store=store).status == "stable"     # its first check passes
    for hours in (8, 100, 400, 30 * 24 + 8):
        got = look(events, store.history(), now=died + hours * H, store=store)
        assert got.status == "changed" and abs(got.changed_since - died) < H
    assert len(episodes(store.history())) == 1                      # one finding, however long it lasts
    at = died + 31 * 24 * H
    accepted = ScoutRegionBaselineV1(region_id="chronicle:x", history_from=got.changed_since, accepted_by="juniper",
                                     accepted_at=at)
    after = look(events, store.history(), accepted, now=at + H, store=store)
    assert after.status == "inconclusive" and after.reason == "too_little_history" and after.changed_since is None


def test_one_silence_stays_one_change_until_a_row_comes():
    """The limit in hours moves with the window, so a look near it could call the same silence quiet again and then changed again."""
    moved = 0
    for seed in range(12):
        events, store = bursty(NOW, seed=seed), Ledger()
        last = events[-1][0]
        visible = look(events, now=last + 8 * H).silence_visible_h
        seen = []
        for step in range(40):
            at = last + (visible - 2 + step * 0.6) * H
            got = look(events, [passed(last), *store.history()], now=at, store=store)
            seen.append(got.status)
            alone = look(events, [passed(last)], now=at)
            moved += got.status == "changed" and alone.status == "stable"
        first = seen.index("changed")
        assert set(seen[first:]) == {"changed"} and len(episodes(store.history())) == 1
        assert got.changed_since == last
    assert moved                                                    # a look by itself would have closed some of them


def test_an_outage_ends_at_the_row_that_broke_it():
    died, back = NOW - 20 * H, NOW - 5 * H
    events = [e for e in steady(NOW) if not died <= e[0] < back]
    store = Ledger()
    assert look([e for e in events if e[0] < back], now=back - H, store=store).status == "changed"
    after = look(events, [passed(back - 2 * H), *store.history()], store=store)
    (e,) = episodes(store.history())
    assert after.status == "stable" and e.until == min(o for o, _ in events if o >= back) > after.window_start
    later = look([e for e in steady(NOW + 30 * H) if not died <= e[0] < back], [passed(NOW), *store.history()], now=NOW + 30 * H)
    assert later.forecast_json["forecast"]["empty_hours"] == 0


def test_a_fit_that_breaks_is_a_stored_look_and_not_a_region_picked_for_ever(monkeypatch):
    def broken(*a):
        raise ValueError("no fit")
    monkeypatch.setattr(fc, "fit", broken)
    store = Ledger()
    got = look(steady(NOW), store=store)
    assert got.status == "unavailable" and got.reason == "forecast_failed: ValueError: no fit" and store.rows[got.look_id] == got


def test_the_hours_of_an_outage_stay_out_of_the_history_after_it_ends():
    """Ten silent days that were an episode do not teach the forecast that silence is normal."""
    gap = (NOW - timedelta(days=12), NOW - timedelta(days=2))
    events = [e for e in steady(NOW, days=90) if not gap[0] <= e[0] < gap[1]]
    closed = [dict(status="changed", changed_since=gap[0], window_start=gap[0] + 2 * H, forecast_at=gap[0] + 8 * H, independent=None),
              dict(status="stable", changed_since=None, window_start=gap[1], forecast_at=gap[1] + 6 * H, independent=None)]
    blind, knows = look(events), look(events, [passed(), *closed])
    assert blind.forecast_json["forecast"]["empty_hours"] > 200 and knows.forecast_json["forecast"]["empty_hours"] <= 1
    assert knows.silence_visible_h < 8 < blind.silence_visible_h


def test_the_charge_is_ln_of_the_looks_a_day_and_the_two_tests_double_the_p():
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


REGIONS = [fc.Forecast(0.01, 0.4, 7, 672, (70.0, 60.0, 60.0, 65.0), 5.0, 112, 112),          # like vision_percept
           fc.Forecast(0.47, 0.86, 316, 672, (10.0, 16.0, 27.0, 5.0), 3.6, 112, 76),           # like reading_turn
           fc.Forecast(0.64, 0.69, 428, 672, (7.0, 4.0, 2.5, 4.5), 0.9, 112, 100),             # like attention_loop_raised
           fc.Forecast(0.48, 0.47, 323, 672, (4.4, 4.7, 4.3, 5.2), 900.0, 112, 111)]           # like faculty_status_changed
SLOTS = np.arange(fc.CHECK_WINDOWS) % fc.SLOTS


def test_regions_drawn_from_their_own_forecast_pass_the_check_and_a_wrong_silence_fails():
    rng, failed, wrong = np.random.default_rng(11), 0, 0
    for f in REGIONS:
        null = fc.null_sets(f, SLOTS, rng)
        failed += sum(bool(fc.check(f, t, SLOTS, null)) for t in fc.draw(f, 250, fc.CHECK_WINDOWS, rng))
    assert failed <= 30                                              # 3 in 100 of 1,000 regions
    reading = REGIONS[1]
    quiet = fc.null_sets(replace(reading, p_stay=0.5), SLOTS, rng)   # a rule that thinks its long silences are rare
    wrong = sum(bool(fc.check(replace(reading, p_stay=0.5), t, SLOTS, quiet))
                for t in fc.draw(reading, 100, fc.CHECK_WINDOWS, rng))
    assert wrong >= 95


def test_windows_drawn_from_the_forecast_cross_the_bar_no_more_than_the_charge_predicts():
    """1 look in 600 at 60 looks a day. 1,000 windows a region; the bound is what chance stays under 999 times in 1,000."""
    rng, crossed, n = np.random.default_rng(12), 0, 0
    for f in REGIONS:
        windows = fc.draw(f, 1, 1000, rng)[0]
        run = 0
        for w, total in enumerate(windows):
            run = 0 if total else run + fc.WINDOW_H
            crossed += fc.grade(replace(f, mean=(f.mean[w % fc.SLOTS],) * fc.SLOTS), int(total), run, 60).changed
            n += 1
    assert n == 4000 and crossed <= 16


def test_before_its_first_check_and_after_a_failed_one_a_region_has_no_surprise():
    short = look(steady(NOW, days=35), [])
    assert short.status == "inconclusive" and short.reason == "calibration_not_run" and short.raw_nats is None
    # A month of one habit, then two weeks of another: the last 56 windows do not fit the 28 days before them.
    half = [(o, o) for o, _ in steady(NOW, days=14, per_hour=1)]
    got = look(steady(NOW - timedelta(days=14), days=50) + half, [])
    assert got.status == "inconclusive" and got.reason == "not_calibrated" and got.surprise_nats is None
    assert got.forecast_json["calibration"]["why"]


def test_the_check_runs_once_a_week_and_not_while_an_episode_is_open():
    old = passed(NOW - timedelta(days=8))
    again = look(lively(NOW), [old]).forecast_json["calibration"]
    assert again["at"] == NOW.isoformat() and again["passed"]
    assert look(steady(NOW), [passed()]).forecast_json["calibration"]["at"] == passed()["calibration"]["at"]
    opened = dict(status="changed", changed_since=NOW - 9 * H, window_start=NOW - 9 * H, forecast_at=NOW - 2 * H, independent=None)
    assert look(steady(NOW), [old, opened]).forecast_json["calibration"] == old["calibration"]


def test_too_many_episodes_with_no_cause_fail_the_region_and_their_hours_come_back():
    """A rule that is too strict must not remove the evidence against itself."""
    def past(independent):
        out = [passed(NOW - timedelta(days=8))]
        for d in range(2, 22, 2):
            at = NOW - timedelta(days=d)
            out += [dict(status="changed", changed_since=at - 6 * H, window_start=at - 6 * H, forecast_at=at, independent=independent),
                    dict(status="stable", changed_since=None, window_start=at, forecast_at=at + 7 * H, independent=None)]
        return out
    got = look(lively(NOW, days=90), past(None))
    assert got.reason == "not_calibrated" and "10 episodes" in got.forecast_json["calibration"]["why"][-1]
    assert got.forecast_json["calibration"]["take_back"]
    assert look(lively(NOW, days=90), past(False)).status == "stable"          # an act explained every one


def test_the_fit_finds_the_forecast_it_was_drawn_from():
    rng = np.random.default_rng(5)
    counts = np.where(rng.random(672 * 2) < 0.1, 0, rng.negative_binomial(2, 2 / (2 + 10.0), 672 * 2))
    f = fc.fit(counts, np.zeros(len(counts), bool), fc.WINDOW_H)
    totals = counts.reshape(-1, 6).sum(1)
    assert f.mean[0] == pytest.approx(totals.mean(), rel=0.25) and f.hours == fc.HISTORY_H
    assert fc.fit(counts[:600], np.zeros(600, bool), fc.WINDOW_H) is None
