"""The walkway by parts of the day (orion/prediction/street_bands.py, app/street_bands.py): what is stated, that it is
stated before the band opens and only once, how it is graded, and that it beats the flat guess only on a street that
has hours."""
from __future__ import annotations

import importlib.util
import os
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

import app.street_rhythm as sr
from app.street_bands import TABLES, StreetBands
from orion.prediction import street_bands as sb
from orion.schemas.prediction import PredictionStreetRhythmSurpriseV1

TZ = ZoneInfo(sb.LOCAL_TZ)
SERVICE = Path(__file__).resolve().parents[1]
MIGRATION = SERVICE.parents[1] / "services" / "orion-sql-db" / "manual_migration_street_band_forecast_v1.sql"
DAY = date(2026, 12, 30)


def local(d: date, hour: int, minute: int = 0) -> datetime:
    return datetime(d.year, d.month, d.day, hour, minute, tzinfo=TZ).astimezone(timezone.utc)


def full_watch(first: date, days: int) -> dict[datetime, int]:
    t, end = local(first, 0), local(first + timedelta(days=days), 0)
    out = {}
    while t < end:
        out[t] = 60
        t += timedelta(hours=1)
    return out


def by_band(rows, subject="person"):
    return {f.band_start: f for f in rows if f.subject == subject}


# --- the model ------------------------------------------------------------------------------------------


def test_a_band_says_how_often_it_happened_and_how_many_times():
    # 28 watched days; someone at 10:00 on 21 of them, and twice more at 11 on 7 of those.
    seen = [local(DAY - timedelta(days=k), 10) for k in range(1, 22)]
    seen += [local(DAY - timedelta(days=k), 11, m) for k in range(1, 8) for m in (0, 30)]
    rows = sb.forecast_day(DAY, {"person": sorted(seen)}, full_watch(DAY - timedelta(days=28), 28), tz=TZ)
    assert len(rows) == len(sb.BANDS) * len(sb.SUBJECTS) == 15
    f = by_band(rows)[9]
    assert f.p == pytest.approx(22 / 30) and f.support_days == 28            # (21 + 1) / (28 + 2)
    # sorted counts: 7 x 0, 14 x 1, 7 x 3. index round(0.1 * 27) = 3 -> 0; round(0.9 * 27) = 24 -> 3
    assert (f.count_low, f.count_high) == (0, 3)
    assert (f.window_start, f.window_end) == (local(DAY, 9), local(DAY, 12))
    # 35 arrivals over 28 * 16 watched hours, spread evenly over a 3 hour band
    assert f.flat_p == pytest.approx(1 - 2.718281828459045 ** (-3 * 35.5 / 449))
    assert by_band(rows)[12].p == pytest.approx(1 / 30)
    assert by_band(rows, "dog")[9].count_low is None                          # only people carry a range


def test_a_dark_camera_is_not_a_quiet_street():
    minutes = full_watch(DAY - timedelta(days=28), 28)
    for k in range(1, 20):                                                    # 19 of 28 mornings unwatched
        for h in (6, 7, 8):
            minutes[local(DAY - timedelta(days=k), h)] = 10
    rows = sb.forecast_day(DAY, {}, minutes, tz=TZ)
    assert 6 not in by_band(rows) and by_band(rows)[9].support_days == 28     # 9 watched mornings < MIN_DAYS


def test_the_day_itself_never_teaches_its_own_forecast():
    minutes = full_watch(DAY - timedelta(days=28), 29)
    with_today = sb.forecast_day(DAY, {"person": [local(DAY, 10)]}, minutes, tz=TZ)
    assert with_today == sb.forecast_day(DAY, {}, minutes, tz=TZ)


@pytest.mark.parametrize("count,coverage,status", [(1, 0.1, "met"), (0, 0.8, "missed"), (0, 0.79, "unscorable")])
def test_a_miss_needs_a_camera_that_was_watching(count, coverage, status):
    assert sb.score(count, coverage) == status


def test_a_half_watched_count_says_nothing_about_the_range():
    assert sb.in_range(3, 1.0, 2, 5) is True and sb.in_range(6, 1.0, 2, 5) is False
    assert sb.in_range(3, 0.5, 2, 5) is None and sb.in_range(3, 1.0, None, None) is None


def test_bands_follow_local_time_across_the_clock_change():
    ws, we = sb.band_window(date(2026, 11, 1), (0, 3), TZ)                    # clocks go back at 2:00
    assert we - ws == timedelta(hours=4)
    assert sb.band_window(date(2026, 7, 1), (9, 12), TZ)[0].hour == 15 and sb.band_window(DAY, (9, 12), TZ)[0].hour == 16


def _eval():
    path = SERVICE / "evals" / "run_street_bands_replay_eval.py"
    spec = importlib.util.spec_from_file_location("run_street_bands_replay_eval", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("has_hours", [True, False])
def test_it_beats_the_flat_guess_only_on_a_street_that_has_hours(has_hours, capsys):
    rng = random.Random(7)
    first = DAY - timedelta(days=90)
    seen = []
    for k in range(90):
        for start, end in sb.BANDS:
            p = (0.9 if start == 9 else 0.1) if has_hours else 0.1 * (end - start)
            if rng.random() < p:
                seen.append(local(first + timedelta(days=k), start, 30))
    ev = _eval()
    res = ev.report(ev.replay([DAY - timedelta(days=k) for k in range(60, 0, -1)], {"person": sorted(seen)},
                              full_watch(first, 91), TZ))
    if has_hours:
        assert res["person"]["less_wrong"] > 0.3
    else:
        assert res["person"]["less_wrong"] < 0.03
    assert abs(res["person"]["said"] - res["person"]["came"]) < 0.06


def test_skill_waits_for_enough_rows_and_can_be_negative():
    good = {"status": "met", "p": 0.9, "flat_p": 0.5}
    assert sb.skill([good] * 59 + [{"status": "unscorable", "p": 0.9, "flat_p": 0.5}]) is None
    assert sb.skill([good] * 60) == {"n": 60, "percent_better_than_flat": 85}    # 1 - ln(.9) / ln(.5)
    assert sb.skill([{"status": "missed", "p": 0.9, "flat_p": 0.5}] * 60)["percent_better_than_flat"] < 0


# --- the live pass --------------------------------------------------------------------------------------


class _Store:
    """street_band_forecast and the camera, in memory. ORDER and conflict rules as in app/store.py."""

    def __init__(self, arrivals, minutes):
        self.arrivals, self.minutes, self.rows, self.reads = arrivals, minutes, {}, 0

    def street_arrivals(self, stream_id, label, since, until, gap_sec):
        self.reads += 1
        return [a for a in self.arrivals.get(label, []) if since <= a < until]

    def street_watch_minutes(self, stream_id, since, until):
        return {h: n for h, n in self.minutes.items() if since <= h < until}

    def street_bands_stated(self, stream_id, day):
        return {(r["subject"], r["band_start"]) for r in self.rows.values() if r["local_date"] == day}

    def put_street_bands(self, rows):
        new = [r for r in rows if r["forecast_id"] not in self.rows]
        self.rows.update({r["forecast_id"]: {**r, "status": "open"} for r in new})
        return len(new)

    def street_bands_due(self, ended_by):
        return [r for r in self.rows.values() if r["status"] == "open" and r["window_end"] <= ended_by]

    def score_street_band(self, forecast_id, **kw):
        self.rows[forecast_id].update(kw)
        return True


def _live(now, arrivals=None, watch_days=29):
    clock = {"now": now}
    store = _Store(arrivals or {}, full_watch(DAY - timedelta(days=28), watch_days))
    return StreetBands(store, clock=lambda: clock["now"]), store, clock


def test_tomorrow_is_stated_once_after_todays_last_band_can_be_graded():
    live, store, clock = _live(local(DAY, 22, 9))
    live.tick()
    assert not store.rows                                                     # today's bands have all begun
    clock["now"] = local(DAY, 22, 10)
    assert live.tick()["issued"] == 15
    rows = list(store.rows.values())
    assert {r["local_date"] for r in rows} == {DAY + timedelta(days=1)}
    assert all(r["issued_at"] < r["window_start"] for r in rows)
    first, reads = dict(store.rows), store.reads
    clock["now"] += timedelta(hours=2)
    assert live.tick()["issued"] == 0 and store.rows == first and store.reads == reads


def test_a_start_in_the_middle_of_the_day_states_only_bands_that_have_not_begun():
    live, store, _ = _live(local(DAY, 12, 0))
    live.tick()
    assert {r["band_start"] for r in store.rows.values()} == {15, 18}


def test_each_band_is_graded_ten_minutes_after_it_ends():
    came = [local(DAY, 16), local(DAY, 16, 30)]
    live, store, clock = _live(local(DAY, 12), {"person": came})
    live.tick()
    clock["now"] = local(DAY, 18, 9)
    assert live.tick()["scored"] == 0
    clock["now"] = local(DAY, 18, 10)
    assert live.tick()["scored"] == 3
    got = {r["subject"]: r for r in store.rows.values() if r["band_start"] == 15}
    assert got["person"]["status"] == "met" and got["person"]["actual_count"] == 2
    assert got["person"]["in_range"] is False                                 # it had only ever seen 0 there
    assert got["dog"]["status"] == "missed" and got["dog"]["in_range"] is None
    assert live.tick()["scored"] == 0


def test_a_band_the_camera_slept_through_is_unscorable():
    live, store, clock = _live(local(DAY, 12))
    live.tick()
    for h in (15, 16, 17):
        store.minutes.pop(local(DAY, h))
    clock["now"] = local(DAY, 18, 10)
    live.tick()
    assert {r["status"] for r in store.rows.values() if r["band_start"] == 15} == {"unscorable"}


def test_a_grade_that_cannot_be_written_does_not_cost_tomorrow_its_forecast():
    live, store, clock = _live(local(DAY, 12))
    live.tick()

    def broken(*_a, **_k):
        raise RuntimeError("no write")
    store.score_street_band = broken
    clock["now"] = local(DAY, 22, 10)
    with pytest.raises(RuntimeError):                                         # still shown in /health
        live.tick()
    assert sum(r["local_date"] == DAY + timedelta(days=1) for r in store.rows.values()) == 15


def test_bands_start_on_a_later_pass_when_the_table_arrives_late(monkeypatch):
    import asyncio

    from app import main

    class S:
        there = False

        def check_schema(self, _tables):
            if not self.there:
                raise RuntimeError("no table")
    store, rhythm = S(), sr.StreetRhythmLive(None)
    monkeypatch.setattr(main, "_store", store)
    monkeypatch.setattr(main, "street_bands", None)
    monkeypatch.setattr(main, "street_rhythm", rhythm)
    monkeypatch.setattr(main, "_last_street_bands", {"at": None, "ok": None, "error": None})
    asyncio.run(main._start_street_bands())
    assert main.street_bands is None and "no table" in main._last_street_bands["error"] and not rhythm.bands
    store.there = True
    asyncio.run(main._start_street_bands())
    assert isinstance(main.street_bands, StreetBands) and rhythm.bands


# --- the surprise, and the real table -------------------------------------------------------------------


def _band_row(**over):
    row = {"expectation_id": "street_band_forecast:x", "stream_id": "walkway", "subject_key": "band:mail truck",
           "window_start": local(DAY, 12), "window_end": local(DAY, 15), "confidence": 0.8, "status": "missed",
           "scored_at": local(DAY, 15, 10), "last_seen_before": None, "first_seen_before": None}
    return {**row, **over}


def test_a_graded_band_becomes_a_street_surprise_only_when_bands_run():
    class S:
        def street_rhythm_outcomes(self, since):
            return []

        def street_band_outcomes(self, since):
            return [_band_row(), _band_row(expectation_id="street_band_forecast:y", status="unscorable")]

    on = sr.StreetRhythmLive(S(), bands=True, clock=lambda: local(DAY, 15, 11))
    assert on.tick() == 1
    (ev,) = [PredictionStreetRhythmSurpriseV1.model_validate(e) for e in on.take_pending_events()]
    assert ev.subject_kind == "band" and ev.happened is False and ev.excess > 0 and ev.key_age_days is None
    assert on.tick() == 0
    assert sr.StreetRhythmLive(S(), clock=lambda: local(DAY, 15, 11)).tick() == 0


def test_unreadable_bands_do_not_silence_the_named_subjects():
    class S:
        def street_rhythm_outcomes(self, since):
            return [_band_row(expectation_id="named", subject_key="label:mail truck")]

        def street_band_outcomes(self, since):
            raise RuntimeError("timeout")
    live = sr.StreetRhythmLive(S(), bands=True, clock=lambda: local(DAY, 15, 11))
    assert live.tick() == 1 and live.counts["bands_read_failed"] == 1 and "timeout" in live.last["bands_error"]


DSN = os.environ.get("ORION_SCOUT_TEST_DSN")


@pytest.mark.skipif(not DSN, reason="ORION_SCOUT_TEST_DSN not set (scratch Postgres)")
def test_state_grade_and_surprise_on_a_real_table():
    import psycopg

    from app.store import PostgresStore

    schema = "street_bands_test"
    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        c.execute(f"CREATE SCHEMA {schema}")
        c.execute(f"SET search_path = {schema}")
        c.execute(MIGRATION.read_text())
        c.execute(MIGRATION.read_text())                                      # safe to run twice
        c.execute("CREATE TABLE vision_scene_inventory (stream_id text, observed_at timestamptz, counts jsonb, "
                  "frame_count int)")
        c.execute("CREATE TABLE vision_percept_expectation (expectation_id text, stream_id text, subject_key text, "
                  "window_start timestamptz, window_end timestamptz, confidence float, status text, scored_at timestamptz)")
        c.execute("CREATE TABLE vision_individual_sighting (individual_id text, started_at timestamptz, stationary bool)")
        # A frame a minute for 29 days. A person at 16:00-16:03 and 16:07 (one visit: gaps under 5 minutes),
        # again at 17:00; the 16:59 frame before a 5 minute gap is not theirs.
        c.execute("INSERT INTO vision_scene_inventory SELECT 'walkway', t, '{}', 1 FROM generate_series("
                  "%s::timestamptz, %s::timestamptz - interval '1 minute', interval '1 minute') t",
                  (local(DAY - timedelta(days=28), 0), local(DAY + timedelta(days=1), 0)))
        for m in (0, 1, 2, 3, 7, 60):
            c.execute("UPDATE vision_scene_inventory SET counts = '{\"person\": 2}' WHERE observed_at = %s",
                      (local(DAY, 16) + timedelta(minutes=m),))
        # The detector joins two names into one key; a word inside another word does not count.
        for hh, key in ((16, "vehicle mail truck"), (17, "hotdog")):
            c.execute("UPDATE vision_scene_inventory SET counts = jsonb_build_object(%s::text, 1) WHERE observed_at = %s",
                      (key, local(DAY, hh, 30)))
    clock = {"now": local(DAY, 12)}
    store = PostgresStore(f"{DSN}?options=-csearch_path%3D{schema}")
    try:
        store.check_schema(TABLES)
        live = StreetBands(store, clock=lambda: clock["now"])
        assert live.tick() == {"scored": 0, "issued": 6}
        clock["now"] = local(DAY, 18, 10)
        assert StreetBands(store, clock=lambda: clock["now"]).tick() == {"scored": 3, "issued": 0}   # after a restart
        rows = {r["subject"]: r for r in store._all("SELECT * FROM street_band_forecast WHERE band_start = 15")}
        assert rows["person"]["status"] == "met" and rows["person"]["actual_count"] == 2
        assert rows["person"]["coverage"] == pytest.approx(1.0) and rows["person"]["in_range"] is False
        assert rows["dog"]["status"] == "missed" and rows["mail truck"]["actual_count"] == 1
        surprise = sr.StreetRhythmLive(store, bands=True, clock=lambda: clock["now"])
        assert surprise.tick() == 3
        assert {e["subject_key"] for e in surprise.take_pending_events()} == {"band:person", "band:dog", "band:mail truck"}
    finally:
        store.close()
        with psycopg.connect(DSN, autocommit=True) as c:
            c.execute(f"DROP SCHEMA {schema} CASCADE")
