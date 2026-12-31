"""The parts of the day in the nightly walkway entries (docs/superpowers/specs/2026-12-30-street-bands-design.md)."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

import app.walkway_bands as wb
import app.walkway_forecast as wf
from orion.journaler.schemas import JournalEntryDraftV1
from orion.prediction import street_bands as sb
from orion.vision.walkway_rollup import bare_living_counts, unsupported_numbers

TZ = ZoneInfo("America/Denver")
TODAY, TOMORROW = date(2026, 12, 30), date(2026, 12, 31)


def _row(subject, start, p, *, day=TODAY, status="open", count=None, low=None, high=None, held=None):
    end = dict(sb.BANDS)[start]
    return {"subject": subject, "local_date": day, "band_start": start, "band_end": end, "p": p, "flat_p": 0.5,
            "count_low": low, "count_high": high, "status": status, "actual_count": count, "in_range": held}


def _day(day=TODAY, graded=True):
    rows = [
        _row("mail truck", 9, 0.30, day=day), _row("person", 9, 0.97, day=day, low=3, high=11),
        _row("dog", 9, 0.45, day=day), _row("person", 6, 0.62, day=day, low=0, high=3),
        _row("dog", 18, 0.13, day=day), _row("dog", 12, 0.70, day=day),
    ]
    if graded:
        for r, (status, count, held) in zip(rows, [
                ("met", 1, None), ("met", 14, False), ("met", 2, None), ("met", 1, True), ("missed", 0, None),
                ("unscorable", 0, None)]):
            r.update(status=status, actual_count=count, in_range=held)
    return rows


def _graded_history(n=70):
    return [{"p": 0.9, "flat_p": 0.6, "status": "met"} for _ in range(n)]


def test_a_day_is_graded_by_which_way_the_chance_leaned() -> None:
    part = wb.grade_part(_day(), [], today=TODAY, tomorrow=TOMORROW)
    verdicts = {(b["when"], b["what"]): b["verdict"] for b in part["bands"]}
    assert verdicts == {
        ("early morning", "person"): "confirmed", ("morning", "person"): "confirmed", ("morning", "dog"): "coin toss",
        ("morning", "mail truck"): "disconfirmed", ("early afternoon", "dog"): "unscored",
        ("evening", "dog"): "confirmed"}
    text = "\n".join(part["lines"])
    assert "disconfirmed: the mail truck in the morning (I gave the mail truck 30 percent)." in text
    assert "no dog in the evening (I gave a dog 13 percent)" in text
    # A dark camera is not a quiet street.
    assert "unscored: a dog in the early afternoon." in text and "no dog in the early afternoon" not in text
    assert "early morning once, I said 0 to 3 times; morning 14 times, I said 3 to 11 times, so I was outside." in text


def test_an_open_band_is_not_scored_yet_and_never_a_miss() -> None:
    part = wb.grade_part([_row("person", 18, 0.8, low=1, high=4)], [], today=TODAY, tomorrow=TOMORROW)
    assert part["lines"] == ["By part of the day, not scored yet: someone in the evening."]
    assert "came" not in part["bands"][0]


def test_what_changes_for_tomorrow_is_said_and_small_moves_are_not() -> None:
    ahead = [_row("mail truck", 9, 0.33, day=TOMORROW), _row("dog", 9, 0.47, day=TOMORROW)]
    lines = wb.grade_part(_day() + ahead, [], today=TODAY, tomorrow=TOMORROW)["lines"]
    assert "For tomorrow I change my chance of: the mail truck in the morning, from 30 to 33 percent." in lines
    still = wb.grade_part(_day() + ahead[1:], [], today=TODAY, tomorrow=TOMORROW)["lines"]
    assert "Today moves none of my chances for tomorrow by much." in still


def test_skill_against_the_flat_guess_needs_enough_grades_and_can_be_bad_news() -> None:
    def said(rows):
        return wb.grade_part(_day(), rows, today=TODAY, tomorrow=TOMORROW)
    assert "band_skill" not in said(_graded_history(sb.SKILL_MIN_N - 1))
    assert said(_graded_history())["lines"][-1].startswith("Over 70 graded forecasts, my chances were 79 percent less wrong")
    worse = said([{"p": 0.6, "flat_p": 0.9, "status": "met"} for _ in range(70)])
    assert "percent more wrong than a guess" in worse["lines"][-1]
    assert worse["band_skill"]["percent"] > 0


def test_the_forecast_says_each_part_of_the_day_in_order() -> None:
    part = wb.forecast_part(_day(TOMORROW, graded=False), tomorrow=TOMORROW)
    assert part["lines"][1] == ("Tomorrow morning (09:00 to 12:00), the chance of each: someone 97 percent "
                                "(probably 3 to 11 times), a dog 45 percent, the mail truck 30 percent.")
    assert part["lines"][-1] == "Closest to a coin toss: a dog in the morning (45 percent)."
    assert wb.forecast_part(_day(TODAY), tomorrow=TOMORROW) is None


@pytest.mark.parametrize("kind", ["walkway_grade", "walkway_forecast"])
def test_the_plain_lines_pass_the_number_guard_and_a_head_count_does_not(kind) -> None:
    rows = _day() + _day(TOMORROW, graded=False)
    if kind == "walkway_grade":
        seed = wf.build_grade_seed([], [], day=TODAY, tz=TZ, bands=wb.grade_part(
            rows, _graded_history(), today=TODAY, tomorrow=TOMORROW))
    else:
        seed = wf.build_forecast_seed([], tomorrow=TOMORROW, tz=TZ, min_support_days=5, days_watched=9,
                                      bands=wb.forecast_part(rows, tomorrow=TOMORROW))
        assert seed["enough_days"] is True
    text = "\n\n".join(seed["lines"])
    assert unsupported_numbers(text, seed) == [] and bare_living_counts(text) == []
    trigger = wf.build_walkway_trigger(kind, seed, stream_id="walkway")

    class Draft(SimpleNamespace):
        def model_copy(self, update):
            return Draft(**{**self.__dict__, **update})
    fine = Draft(title=None, body="I gave someone 97 percent in the morning.")
    assert wf.guard_walkway_draft(fine, trigger) == (fine, [])
    # 11 is a number in the seed, but it counts arrivals.
    for bad in ("I saw 11 people in the morning.", "I gave a dog 88 percent."):
        draft, found = wf.guard_walkway_draft(Draft(title=None, body=bad), trigger)
        assert found and draft.body == text


def test_a_trimmed_grade_keeps_the_band_lines_and_the_note_counts_them() -> None:
    part = wb.grade_part(_day(), [], today=TODAY, tomorrow=TOMORROW)
    named = [{"subject_label": "the " + "thing " * 300 + str(i), "peak_minute": 400, "status": "met"} for i in range(600)]
    seed = wf.build_grade_seed(named, [], day=TODAY, tz=TZ, bands=part)
    assert seed["seed_trimmed"] == "per_row_detail_dropped_prose_fitted"
    assert seed["lines"][:len(part["lines"])] == part["lines"] and len(seed["lines"]) > len(part["lines"])
    assert len(json.dumps(seed, sort_keys=True, default=str)) <= wf.GRADE_SEED_MAX_CHARS
    note = wf.grade_seed_note(wf.build_walkway_trigger("walkway_grade", seed, stream_id="walkway"))
    assert note.endswith(f" bands=6 decided={600 + sum('came' in b for b in part['bands'])}")


@pytest.mark.parametrize("bands, unread, opening", [(True, False, "The ones I know by name: "), (False, True, "The ones I know by name: "),
                                                    (False, False, "In all: ")])
def test_the_total_says_in_all_only_when_it_counts_the_whole_night(bands, unread, opening) -> None:
    # The entry for 2026-12-30 ended "In all: 2 disconfirmed" under two confirmed evening guesses.
    named = [{"subject_label": s, "peak_minute": 640, "status": "missed"} for s in ("Mail carrier", "the black dog")]
    part = wb.grade_part(_day(), [], today=TODAY, tomorrow=TOMORROW) if bands else None
    seed = wf.build_grade_seed(named, [], day=TODAY, tz=TZ, bands=part, bands_unread=unread)
    assert seed["say_last"] == opening + "2 disconfirmed."
    assert seed["say_last"] in seed["lines"]
    # As it ships: with the time of the count, and last in the entry, whether the prose passed or the plain lines replaced it.
    counted = datetime(2026, 12, 31, 5, 31, tzinfo=timezone.utc)
    seed = wf.build_grade_seed(named, [], day=TODAY, tz=TZ, bands=part, bands_unread=unread, as_of=counted)
    last = opening[:-2] + ", as counted on 2026-12-30 at 22:31: 2 disconfirmed."
    assert seed["say_last"] == last
    assert unsupported_numbers(last, seed) == [] and wf.wrong_verdict_counts(last, seed) == []
    trigger = wf.build_walkway_trigger("walkway_grade", seed, stream_id="walkway")
    for prose, refused in (("A quiet night.", False), (f"A quiet night.\n\n{last}\n\nThat is it.", False),
                           (f"A quiet night.\n{last}\nThat is it.", False),
                           ("I saw 977 dogs.", True)):
        draft, bad = wf.guard_walkway_draft(JournalEntryDraftV1(mode="digest", title="Grade", body=prose), trigger)
        assert bool(bad) is refused
        assert draft.body.endswith("\n\n" + last) and draft.body.count(last) == 1
        # A night whose parts could not be read says so first, also when the prose passed without a word about it.
        assert draft.body.startswith(wb.UNREAD_LINE) is unread and draft.body.count(wb.UNREAD_LINE) == int(unread)
    # Quoted inside a sentence, the total and the spacing of the prose stay as Orion wrote them; the line still comes last.
    said = f"A quiet night.  My line reads: {last} That is it.\n\n\nGood night."
    body = wf.guard_walkway_draft(JournalEntryDraftV1(mode="digest", title="Grade", body=said), trigger)[0].body
    assert said in body and body.endswith("Good night.\n\n" + last)
    ends = f"A quiet night. {last}"
    assert wf.guard_walkway_draft(JournalEntryDraftV1(mode="digest", title="Grade", body=ends), trigger)[0].body.endswith(ends)


def _collect(monkeypatch, tables, **kw):
    async def fetch(dsn, sql, params, *, label):
        return tables.get(label)
    monkeypatch.setattr(wf, "fetch_rows", fetch)
    return asyncio.run(wf.collect_walkway_jobs(
        dsn="x", stream_id="walkway", tz_name="America/Denver", now_utc=datetime(2026, 12, 31, 5, 30, tzinfo=timezone.utc),
        min_support_days=5, node="athena", **kw))


BASE = {"walkway_rollup_day": [], "walkway_grade": [], "walkway_calibration": [], "walkway_forecast": [],
        "walkway_watch_days": [{"days": 9}]}


def test_both_entries_are_written_from_bands_alone(monkeypatch) -> None:
    jobs, skips = _collect(monkeypatch, {**BASE, "walkway_bands": _day() + _day(TOMORROW, graded=False)})
    assert [j.trigger.trigger_kind for j in jobs] == ["walkway_grade", "walkway_forecast"]
    assert skips == ["walkway_day_no_rollup"]
    assert "do not have enough days" not in jobs[1].trigger.prompt_seed


NAMED = [{"subject_key": "individual:d1", "subject_label": "the black dog", "peak_minute": 460, "status": "met"}]


def test_unreadable_bands_hold_both_entries_until_the_last_try(monkeypatch) -> None:
    tables = {**BASE, "walkway_grade": NAMED, "walkway_bands": None}
    jobs, skips = _collect(monkeypatch, tables)
    assert jobs == [] and "bands_unreadable" in skips and wf.READ_FAILURE_SKIPS.intersection(skips)
    jobs, skips = _collect(monkeypatch, tables, last_read_try=True)
    assert [j.trigger.trigger_kind for j in jobs] == ["walkway_grade", "walkway_forecast"] and "bands_unreadable" in skips
    # Fourteen watched days and no named subject: it may not say that it knows too little of the street as a whole.
    assert "anyone or anything in particular" in jobs[1].trigger.prompt_seed
    for job in jobs:   # and it says first what is missing, so it cannot pass for the whole grade or forecast
        assert json.loads(job.trigger.prompt_seed)["lines"][0] == wb.UNREAD_LINE
        assert "bands" not in json.loads(job.trigger.prompt_seed)
        draft, _ = wf.guard_walkway_draft(JournalEntryDraftV1(mode="digest", title="Street", body="A quiet street."), job.trigger)
        assert draft.body.startswith(wb.UNREAD_LINE + "\n\nA quiet street.")


def test_the_scheduler_passes_the_last_try_after_two_failed_reads() -> None:
    from pathlib import Path
    src = (Path(wf.__file__).parent / "main.py").read_text()
    assert "last_read_try=walkway_read_attempts.get(night.isoformat(), 0) >= WALKWAY_MAX_READ_ATTEMPTS - 1" in src


def test_odd_band_rows_cost_only_the_bands(monkeypatch) -> None:
    jobs, skips = _collect(monkeypatch, {**BASE, "walkway_grade": NAMED, "walkway_bands": [{"local_date": TODAY}]})
    assert len(jobs) == 2 and "bands_unusable" in skips


def test_a_percent_is_not_a_head_count() -> None:
    assert bare_living_counts("My 97 percent person chance held.") == []
    assert bare_living_counts("I saw 7 quiet people.") == ["7 quiet people"]


def test_the_prompt_tells_orion_what_a_chance_is() -> None:
    from pathlib import Path

    from orion.cognition.prompt_render import prompt_environment

    path = Path(wf.__file__).resolve().parents[3] / "orion/cognition/prompts/journal_compose_prompt.j2"
    def render(kind):
        return prompt_environment().from_string(path.read_text()).render(
            metadata={"journal_trigger": {"trigger_kind": kind}, "journal_mode": "digest"}, raw_user_text="", memory_digest="")
    for kind in ("walkway_forecast", "walkway_grade"):
        assert "A chance is not a promise" in render(kind)
    assert "A chance is not a promise" not in render("walkway_day")
    # The prompt names both openings of the totals line (build_grade_seed), so it never calls the named ones the whole day.
    named = [{"subject_label": "the black dog", "peak_minute": 640, "status": "missed"}]
    part = wb.grade_part(_day(), [], today=TODAY, tomorrow=TOMORROW)
    for bands in (part, None):
        opening = wf.build_grade_seed(named, [], day=TODAY, tz=TZ, bands=bands)["say_last"].split(":")[0]
        assert f'"{opening}"' in render("walkway_grade")


DSN = os.environ.get("ORION_SCOUT_TEST_DSN", "")


@pytest.mark.skipif(not DSN, reason="needs a scratch Postgres (ORION_SCOUT_TEST_DSN)")
def test_the_real_queries_leave_unnamed_cars_out_and_read_the_bands() -> None:
    import psycopg2

    from app.vision_pg import fetch_rows_blocking

    root = os.path.join(os.path.dirname(__file__), "../../orion-sql-db")
    conn = psycopg2.connect(DSN)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS street_band_forecast, vision_percept_expectation")
    cur.execute(open(os.path.join(root, "manual_migration_street_band_forecast_v1.sql")).read())
    cur.execute("""CREATE TABLE vision_percept_expectation (expectation_id text, stream_id text, subject_key text,
        subject_label text, day_kind text, window_start timestamptz, window_end timestamptz, peak_minute int,
        support_days int, support_sightings int, confidence float8, status text, emitted_at timestamptz,
        scored_at timestamptz)""")
    now = datetime.now(timezone.utc)
    for key, label in (("individual:abcdef123", "vehicle #abcdef"), ("individual:123456abc", "Ana's car"),
                       ("individual:fedcba987", "person #fedcba"), ("label:vehicle", "vehicle")):
        cur.execute("INSERT INTO vision_percept_expectation VALUES (%s,'walkway',%s,%s,'any',%s,%s,460,6,12,0.7,'met',%s,%s)",
                    (key, key, label, now - timedelta(hours=1), now, now - timedelta(days=1), now))
    params = {"stream_id": "walkway", "day_kind": "weekday", "fresh_days": 14, "days": 14,
              "day_start": now - timedelta(days=1), "day_end": now + timedelta(days=1)}
    for sql in (wf.FORECAST_SQL, wf.GRADE_SQL, wf.CALIBRATION_SQL):
        assert {r["subject_label"] for r in fetch_rows_blocking(DSN, sql, params)} == {"Ana's car", "person #fedcba"}
    for day, status in ((TODAY, "met"), (TOMORROW, "open"), (TODAY - timedelta(days=14), "met")):
        cur.execute("""INSERT INTO street_band_forecast (forecast_id, stream_id, subject, local_date, band_start, band_end,
            window_start, window_end, p, flat_p, support_days, model, issued_at, status)
            VALUES (%s,'walkway','dog',%s,9,12,now(),now(),0.7,0.5,20,'m',now(),%s)""", (str(day), day, status))
    rows = fetch_rows_blocking(DSN, wb.BANDS_SQL, {"stream_id": "walkway", "today": TODAY, "tomorrow": TOMORROW})
    assert [r["local_date"] for r in rows] == [TODAY, TOMORROW]
    assert wb.grade_part(rows, [], today=TODAY, tomorrow=TOMORROW)["bands"][0]["verdict"] == "confirmed"
    assert len(fetch_rows_blocking(DSN, wb.BAND_SKILL_SQL, {"stream_id": "walkway", "today": TODAY, "days": 14})) == 1
    conn.close()
