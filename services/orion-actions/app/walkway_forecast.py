"""Tonight: grade what I expected on the walkway today, then forecast tomorrow.

Walkway spec idea 7 (docs/superpowers/specs/2026-09-22-walkway-camera-busy-
world-design.md). The rhythm reducer in orion-sql-writer writes
`vision_percept_expectation` rows ("the black dog, weekdays, 07:30-07:55") and
scores each one `met` / `missed` / `unscorable` once its window closes. This
module turns those rows into two journal triggers a night:

  Since 2026-12-30 both also carry the parts of the day (walkway_bands.py), and
  a car nobody has named is left out of the per-subject rows.

  walkway_grade     what was expected today and what happened, in the old reverie
                    vocabulary (met -> confirmed, missed -> disconfirmed,
                    unscorable -> unscored), plus a 14-day tally per subject.
  walkway_forecast  what I expect tomorrow and which of those I am least sure
                    about.
  walkway_day       what the street held today, from the deterministic day
                    rollup (vision_rollup, orion/vision/walkway_rollup.py).
  walkway_week      the same for the week, on Sunday night.
  walkway_month     the same for the month, on its last night.

FACTS ONLY FROM ROWS (2026-10-18). On 10-17 the forecast entry said "the
walkway has been empty on at least five occasions" with zero expectation rows
behind it: the LLM turned "nothing has come back on at least 5 different days"
into a claim about the street. Now every number a walkway entry may use is in
its seed (the rollup's own counts for day/week/month), and ``guard_walkway_draft``
replaces any composed entry that states a number the seed does not hold with the
seed's plain template ``lines``. "Days watched" for the forecast counts days the
camera actually delivered frames (scene-inventory minutes), not days with sightings.

WHEN NOTHING IS WRITTEN, AND WHY. The journal has no "empty entry" shape, and a
composed entry about nothing is exactly the empty-shell cognition AGENTS.md
bans. So:

  * table missing / DSN unset / query failed  -> no entry, reason logged.
  * no expectations and no bands for today     -> no grade entry.
  * bands could not be read                   -> both entries wait and the read is
    tried again (MAX_READ_ATTEMPTS); after the last try they go out without them.
  * no sightings at all in the last 14 days   -> no forecast entry. The camera
    is not producing; "I do not have enough days yet" would be a claim about a
    street nobody is watching.
  * sightings exist but no expectation has `min_support_days` of support
    -> a forecast entry that SAYS "I do not have enough days yet", with the
    real count of days watched. That sentence is backed by rows, so it is a
    finding, not filler -- and it is what the spec asks for instead of a guess.

Pure builders below take rows; the async `collect_walkway_triggers` does the
reads. Every read degrades to "nothing" on failure.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Awaitable, Callable, Iterable, Sequence
from zoneinfo import ZoneInfo

from orion.journaler import JournalTriggerV1
from orion.text_fit import fit_to_budget
from orion.vision.walkway_rollup import (
    LIVING_KINDS,
    RANGE_KINDS,
    bare_living_counts,
    display_line,
    person_count_range,
    split_note,
    strip_calendar,
    unsupported_numbers,
)

from . import walkway_bands
from .daily_retry_gate import AttemptPolicy, DailyAttemptGate, DailyAttemptResult
from .vision_pg import fetch_rows

logger = logging.getLogger("orion-actions.walkway_forecast")

# The reducer's scoring words -> the old reverie expectation-judge words
# (orion/schemas/reverie.py `expectation_verdict`; the judge was retired 2026-11-24, the words stay
# so the journal's walkway grade reads as before). `open` is deliberately NOT mapped: an ungraded window is
# not a miss.
VERDICT_BY_STATUS: dict[str, str] = {
    "met": "confirmed",
    "missed": "disconfirmed",
    "unscorable": "unscored",
}

CALIBRATION_LOOKBACK_DAYS = 14
WATCH_LOOKBACK_DAYS = 14
# Expectations older than this are stale fits; the reducer re-emits nightly.
FORECAST_FRESH_DAYS = 14
MAX_LINES = 12

# The grade seed carries one item per expectation the day made, so its size
# follows the street. The smallest seat journal.compose can land on (circe
# `fast`) holds 32,768 tokens for the prompt AND the reply, and cortex-exec asks
# for 8,000 of reply (LLM_CHAT_GENERAL_MAX_TOKENS, executor.py
# "general_max_tokens_journal_compose"). The seat does not reserve them: a longer
# prompt still runs, with less room to answer. Measured by rebuilding the nights of 2026-12-14..28 from
# their rows and dividing by the tokens the seats counted: 2.23-2.28 characters
# per token for the whole prompt, about 2.1 for the seed alone (hex names like
# "vehicle #1b9205" tokenise badly). At a cautious 2.0, the 24,768 tokens left
# for the prompt are 49,500 characters. The template's own text takes under 5,000
# of those and prints the seed once; cortex-exec holds seed plus memory digest to
# 44,000 (executor.bound_grade_digest).
# 40,000 fits, and is above every one of those nights (30,133-37,672), so a
# night like them is not trimmed at all.
GRADE_SEED_MAX_CHARS = 40_000
GRADE_SEED_MAX_ROWS = 100
GRADE_SEED_MAX_NAMES_PER_LINE = 60
GRADE_SEED_MAX_CALIBRATION = 60
# Only used by the last tier, where the surviving prose is fitted so that a day
# naming things at length cannot outgrow the budget either.
GRADE_SEED_LINE_MAX_CHARS = 400
GRADE_SEED_NAME_MAX_CHARS = 60

_EXPECTATION_COLUMNS = (
    "expectation_id, subject_key, subject_label, day_kind, window_start, "
    "window_end, peak_minute, support_days, support_sightings, confidence, "
    "status, emitted_at, scored_at"
)

# Everything but a car nobody has named. An unnamed car's label is "vehicle #" and the first six characters of its
# id (individual_display_label, orion-sql-writer); the reducer no longer states those, but rows it stated
# before 2026-12-30 are still in the table. %% because psycopg2 reads % as a parameter.
_NOT_AN_UNNAMED_CAR = """subject_key LIKE 'individual:%%'
  AND subject_label IS DISTINCT FROM 'vehicle #' || substr(subject_key, 12, 6)"""

# Latest expectation per subject that applies to tomorrow's kind of day.
FORECAST_SQL = f"""
SELECT DISTINCT ON (subject_key) {_EXPECTATION_COLUMNS}
FROM vision_percept_expectation
WHERE stream_id = %(stream_id)s
  AND day_kind IN (%(day_kind)s, 'any')
  AND emitted_at > now() - make_interval(days => %(fresh_days)s)
  AND {_NOT_AN_UNNAMED_CAR}
ORDER BY subject_key, emitted_at DESC
"""

GRADE_SQL = f"""
SELECT {_EXPECTATION_COLUMNS}
FROM vision_percept_expectation
WHERE stream_id = %(stream_id)s
  AND window_start >= %(day_start)s AND window_start < %(day_end)s
  AND {_NOT_AN_UNNAMED_CAR}
ORDER BY window_start
"""

CALIBRATION_SQL = f"""
SELECT subject_key, max(subject_label) AS subject_label,
       count(*) FILTER (WHERE status = 'met')        AS met,
       count(*) FILTER (WHERE status = 'missed')     AS missed,
       count(*) FILTER (WHERE status = 'unscorable') AS unscorable
FROM vision_percept_expectation
WHERE stream_id = %(stream_id)s
  AND status IN ('met', 'missed', 'unscorable')
  AND window_start > now() - make_interval(days => %(days)s)
  AND {_NOT_AN_UNNAMED_CAR}
GROUP BY subject_key
ORDER BY subject_key
"""

# Local days in the window on which the camera actually delivered frames for at
# least WATCHED_MIN_UP_MINUTES: minutes with a vision_scene_inventory row (the same
# frame heartbeat the rollups' camera minutes use, read directly so the count does
# not depend on how far the rollups have been backfilled). A day with the camera
# down is not a day "watched", whatever was or was not seen.
WATCHED_MIN_UP_MINUTES = 60
WATCH_DAYS_SQL = """
SELECT count(*) AS days FROM (
  SELECT (observed_at AT TIME ZONE %(tz)s)::date AS d,
         count(DISTINCT date_trunc('minute', observed_at)) AS up_minutes
  FROM vision_scene_inventory
  WHERE stream_id = %(stream_id)s
    AND observed_at > now() - make_interval(days => %(days)s)
  GROUP BY 1
) per_day
WHERE up_minutes >= %(min_up)s
"""

# One rollup row (vision_rollup, written by orion-sql-writer).
ROLLUP_SQL = """
SELECT grain, period_start, complete, covered_until, rollup, line
FROM vision_rollup
WHERE stream_id = %(stream_id)s AND grain = %(grain)s AND period_start = %(period_start)s
"""


def day_kind_for(d: date) -> str:
    return "weekend" if d.weekday() >= 5 else "weekday"


def _hhmm(minute_of_day: Any) -> str | None:
    try:
        m = int(minute_of_day)
    except (TypeError, ValueError):
        return None
    if not 0 <= m < 1440:
        return None
    return f"{m // 60:02d}:{m % 60:02d}"


def _local_hhmm(ts: Any, tz: ZoneInfo) -> str | None:
    if not isinstance(ts, datetime):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(tz).strftime("%H:%M")


def _float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _int(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------


def build_forecast_seed(
    rows: Iterable[dict[str, Any]],
    *,
    tomorrow: date,
    tz: ZoneInfo,
    min_support_days: int,
    days_watched: int,
    bands: dict[str, Any] | None = None,
    bands_unread: bool = False,
) -> dict[str, Any] | None:
    """Rows in, seed out -- or None when there is nothing honest to say.

    ``bands`` is ``walkway_bands.forecast_part``: with it there is always something to say, so
    "I do not have enough days yet" is never written next to it.
    """
    wanted_kinds = {day_kind_for(tomorrow), "any"}
    latest: dict[str, dict[str, Any]] = {}
    below_support = 0
    malformed = 0
    for row in rows:
        if not isinstance(row, dict) or str(row.get("day_kind")) not in wanted_kinds:
            continue
        key = str(row.get("subject_key") or "").strip()
        label = str(row.get("subject_label") or "").strip()
        peak = _hhmm(row.get("peak_minute"))
        if not key or not label or peak is None:
            malformed += 1
            continue
        if _int(row.get("support_days")) < min_support_days:
            below_support += 1
            continue
        prev = latest.get(key)
        emitted = row.get("emitted_at")
        if prev is None or (
            isinstance(emitted, datetime)
            and isinstance(prev.get("emitted_at"), datetime)
            and emitted > prev["emitted_at"]
        ):
            latest[key] = row

    base = {
        "kind": "walkway_forecast",
        "for_date": tomorrow.isoformat(),
        "day_kind": day_kind_for(tomorrow),
        "min_support_days": min_support_days,
        "days_watched_last_14": days_watched,
    }

    if bands:
        base = {**base, "bands": bands["bands"], "band_rule": walkway_bands.RULE}
    if not latest and bands:
        return {**base, "enough_days": True, "forecasts": [], "least_sure": None,
                "expectations_below_support": below_support, "lines": list(bands["lines"])}

    if not latest:
        if days_watched <= 0:
            return None
        # "Nothing has come back on N days" is only true when the rows that
        # exist failed on support, or there were none. Rows dropped for being
        # malformed are a producer problem, not a fact about the street.
        if below_support == 0 and malformed > 0:
            return None
        return {
            **base,
            "enough_days": False,
            "expectations_below_support": below_support,
            "lines": [
                *([walkway_bands.UNREAD_LINE] if bands_unread else []),
                f"I do not have enough days yet to expect anyone or anything in particular "
                f"on the walkway tomorrow. My camera watched the street on {days_watched} of the last "
                f"{WATCH_LOOKBACK_DAYS} days, and a prediction needs the same thing "
                f"to come back on at least {min_support_days} different days."
            ],
        }

    forecasts: list[dict[str, Any]] = []
    for key, row in latest.items():
        forecasts.append(
            {
                "subject_key": key,
                "subject": str(row["subject_label"]).strip(),
                # Only the minute-of-day: the row's window is from some past
                # date, so its local clock time can be an hour off across a
                # DST change.
                "around": _hhmm(row.get("peak_minute")),
                "confidence": _float(row.get("confidence")),
                "support_days": _int(row.get("support_days")),
                "expectation_id": str(row.get("expectation_id") or ""),
            }
        )
    forecasts.sort(key=lambda f: f["around"] or "")
    forecasts = forecasts[:MAX_LINES]

    lines = list(bands["lines"]) if bands else [walkway_bands.UNREAD_LINE] if bands_unread else []
    lines += [
        "Tomorrow on the walkway I expect: "
        + "; ".join(f"{f['subject']} around {f['around']}" for f in forecasts)
        + "."
    ]
    least_sure = None
    scored = [f for f in forecasts if f["confidence"] is not None]
    if len(scored) >= 2:
        least = min(scored, key=lambda f: f["confidence"])
        least_sure = least["subject"]
        lines.append(
            f"I am least sure about {least['subject']} "
            f"(confidence {least['confidence']:.2f}, seen on {least['support_days']} days)."
        )
    return {
        **base,
        "enough_days": True,
        "forecasts": forecasts,
        "least_sure": least_sure,
        "expectations_below_support": below_support,
        "lines": lines,
    }


# ---------------------------------------------------------------------------
# Grade
# ---------------------------------------------------------------------------


def _spread(items: list[Any], cap: int) -> list[Any]:
    """At most ``cap`` items, evenly spaced over the list, first and last kept.

    The rows are in time order, so a shortened day keeps its morning, its middle
    and its evening, instead of only one end of it.
    """
    if len(items) <= cap:
        return list(items)
    if cap <= 1:
        return list(items[:cap])
    step = (len(items) - 1) / (cap - 1)
    return [items[round(i * step)] for i in range(cap)]


# In a trimmed seed's line when it does not name everything. The compose prompt quotes these words.
_PARTIAL_NAMES = "only some named here"


def _grade_lines(
    graded: list[dict[str, Any]],
    pending: list[dict[str, Any]],
    *,
    names_cap: int | None = None,
    partial: bool = False,
) -> list[str]:
    """One line per verdict word, plus what is still open.

    ``names_cap`` is for a trimmed seed: past the cap a line starts with the
    day's true count for that word and names some of them. The count is the total,
    never "+12 more": the draft guard admits every number in a line, so a leftover
    count could be repeated as the day's. It stands first so that cutting a long
    line (``partial``: every line will be cut) cannot remove it.
    """

    def _line(word: str, names: list[str]) -> str:
        if partial or (names_cap is not None and len(names) > names_cap):
            return f"{word} ({len(names)} in all, {_PARTIAL_NAMES}): " + "; ".join(_spread(names, names_cap or len(names)))
        return f"{word}: " + "; ".join(names)

    lines: list[str] = []
    for word in ("confirmed", "disconfirmed", "unscored"):
        names = [
            g["subject"] + (f" (around {g['around']})" if g.get("around") else "")
            for g in graded
            if g["verdict"] == word
        ]
        if names:
            lines.append(_line(word, names))
    if pending:
        lines.append(_line("not scored yet", [p["subject"] for p in pending]))
    return lines


def _grade_seed_chars(seed: dict[str, Any]) -> int:
    return len(json.dumps(seed, sort_keys=True, default=str))


def _bounded_grade_seed(seed: dict[str, Any], head_lines: Sequence[str] = ()) -> dict[str, Any]:
    """Shrink the grade seed to ``GRADE_SEED_MAX_CHARS``, least-used detail first.

    Three tiers, stopped at the first that fits, so an ordinary day comes through
    whole: drop the per-row ids and windows no journal sentence quotes; keep rows
    and names spread evenly over the day, with each line's true count; drop
    the per-row detail entirely and fit the surviving prose, leaving the line
    summary and the day's totals. Every tier that drops something says so in
    ``seed_trimmed``. How many rows were KEPT is never written in the seed:
    ``guard_walkway_draft`` admits every number the seed holds, so an entry could
    repeat it as a fact about the street. ``grade_seed_note`` puts it on the act.
    """
    # GRADE_SQL orders by window_start alone, so rows sharing a window can arrive
    # in any order and each nightly retry could keep a different tied handful.
    # (window_from is the local HH:MM, and all the rows are from one local day.)
    def _in_day_order(rows: Any) -> list[dict[str, Any]]:
        return sorted(rows or [], key=lambda r: (str(r.get("window_from") or ""), str(r.get("subject") or "")))

    graded = _in_day_order(seed.get("graded"))
    pending = _in_day_order(seed.get("not_scored_yet"))
    out: dict[str, Any] = {**seed, "graded_rows": len(graded), "not_scored_yet_rows": len(pending)}
    if _grade_seed_chars(out) <= GRADE_SEED_MAX_CHARS:
        return out

    def _slim(row: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in row.items() if k not in ("expectation_id", "window_from", "window_to")}

    out["graded"] = [_slim(row) for row in graded]
    out["not_scored_yet"] = [_slim(row) for row in pending]
    out["seed_trimmed"] = "row_ids_and_windows_dropped"
    if _grade_seed_chars(out) <= GRADE_SEED_MAX_CHARS:
        return out

    out["graded"] = [_slim(row) for row in _spread(graded, GRADE_SEED_MAX_ROWS)]
    out["not_scored_yet"] = [_slim(row) for row in _spread(pending, GRADE_SEED_MAX_ROWS)]
    out["lines"] = [*head_lines, *_grade_lines(graded, pending, names_cap=GRADE_SEED_MAX_NAMES_PER_LINE)]
    # Calibration rows are one per subject and have no place in the day, so
    # "spread over the day" means nothing here: keep the best evidenced.
    out["calibration_last_14_days"] = sorted(
        seed.get("calibration_last_14_days") or [],
        key=lambda c: (
            -(int(c.get("confirmed") or 0) + int(c.get("disconfirmed") or 0)),
            str(c.get("subject") or ""),
        ),
    )[:GRADE_SEED_MAX_CALIBRATION]
    out["seed_trimmed"] = "row_ids_dropped_rows_capped_names_counted"
    if _grade_seed_chars(out) <= GRADE_SEED_MAX_CHARS:
        return out

    # Subject labels are free text of no fixed length, and both the line summary
    # and the calibration list are built out of them, so the prose is fitted too:
    # the budget is a promise about the compose prompt, not a tendency.
    del out["graded"], out["not_scored_yet"]
    out["lines"] = [*head_lines] + [
        fit_to_budget(line, GRADE_SEED_LINE_MAX_CHARS)
        for line in _grade_lines(graded, pending, names_cap=GRADE_SEED_MAX_NAMES_PER_LINE, partial=True)
    ]
    out["calibration_last_14_days"] = [
        {**row, "subject": fit_to_budget(str(row.get("subject") or ""), GRADE_SEED_NAME_MAX_CHARS)}
        for row in out["calibration_last_14_days"]
    ]
    out["seed_trimmed"] = "per_row_detail_dropped_prose_fitted"
    return out


def grade_seed_note(trigger: Any) -> str:
    """How whole the night's seed was, for the act's outcome note ("" for other kinds).

    ``seed=whole rows=92/92``, or ``seed=<seed_trimmed> rows=200/600``: rows with
    their own detail in the seed, over rows the day had. The last tier has no rows
    of its own, so it gives the day's totals: ``day_graded=600 day_not_scored_yet=0``.
    ``bands=15`` is how many parts-of-the-day forecasts it held; 0 means none were stated,
    ``bands=unread`` that they could not be read, so ``decided`` counts the named subjects only.
    ``decided=0``: nothing in this entry's data was scored, named or by part of the day. The act still closes 1 (the entry was written).
    ``written_late`` ends the note of a lost night written by hand (scripts/backfill_walkway_grade_nights.py);
    ``correction written_late`` ends the note of an entry that corrects another one.
    """
    if getattr(trigger, "trigger_kind", None) != "walkway_grade":
        return ""
    try:
        seed = json.loads(trigger.prompt_seed or "")
        tier = seed.get("seed_trimmed") or "whole"
        totals, stated = seed.get("verdict_totals") or {}, seed.get("bands") or []
        decided = totals.get("confirmed", 0) + totals.get("disconfirmed", 0) + sum("came" in b for b in stated)
        held = "unread" if walkway_bands.UNREAD_LINE in (seed.get("lines") or []) else len(stated)
        bands = f" bands={held} decided={decided}" + "".join(
            f" {mark}" for mark in ("correction", "written_late") if seed.get(mark))
        if "graded" not in seed:
            return (f"seed={tier} day_graded={seed['graded_rows']} "
                    f"day_not_scored_yet={seed['not_scored_yet_rows']}{bands}")
        kept = len(seed["graded"]) + len(seed["not_scored_yet"])
        return f"seed={tier} rows={kept}/{seed['graded_rows'] + seed['not_scored_yet_rows']}{bands}"
    except (ValueError, KeyError, TypeError, AttributeError):
        return "seed=unreadable"


def build_grade_seed(
    rows: Iterable[dict[str, Any]],
    calibration_rows: Iterable[dict[str, Any]],
    *,
    day: date,
    tz: ZoneInfo,
    bands: dict[str, Any] | None = None,
    bands_unread: bool = False,
    as_of: datetime | None = None,
) -> dict[str, Any] | None:
    """Today's expectations with their verdicts, counted at ``as_of`` (some windows are graded after the nightly
    entry, so its totals move by the next morning). None when there were none and no ``bands``
    (``walkway_bands.grade_part``) either.

    The seed is bounded to ``GRADE_SEED_MAX_CHARS``: it carries one item per
    expectation the day made, so on a busy street it grew until the compose
    prompt exceeded the smallest seat journal.compose can land on and the entry
    was never written. An ordinary day is returned whole; see ``_bounded_grade_seed``.
    """
    graded: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        label = str(row.get("subject_label") or "").strip()
        if not label:
            continue
        item = {
            "subject": label,
            "around": _hhmm(row.get("peak_minute")),
            "window_from": _local_hhmm(row.get("window_start"), tz),
            "window_to": _local_hhmm(row.get("window_end"), tz),
            "expectation_id": str(row.get("expectation_id") or ""),
        }
        verdict = VERDICT_BY_STATUS.get(str(row.get("status") or ""))
        if verdict is None:
            pending.append(item)
        else:
            graded.append({**item, "verdict": verdict})
    if not graded and not pending and not bands:
        return None

    totals = {w: n for w in ("confirmed", "disconfirmed", "unscored") if (n := sum(g["verdict"] == w for g in graded))}
    # Said first and kept by every tier. The seed used to hold only the sum, and the entry for 2026-12-29 called it
    # "90 confirmed" when 47 were.
    head_lines = list(bands["lines"]) if bands else [walkway_bands.UNREAD_LINE] if bands_unread else []
    totals_line = ""
    if graded or pending:
        counted = f", as counted on {as_of.astimezone(tz):%Y-%m-%d at %H:%M}" if as_of else ""
        # These totals never count the parts of the day, whose verdicts have their own lines. "In all" beside them made
        # the night of 2026-12-30 read as 2 disconfirmed when two evening guesses had come true.
        whose = "The ones I know by name" if bands or bands_unread else "In all"
        totals_line = f"{whose}{counted}: " + ", ".join(
            [f"{n} {w}" for w, n in totals.items()] + ([f"{len(pending)} not scored yet"] if pending else [])) + "."
        head_lines.append(totals_line)
    lines = head_lines + _grade_lines(graded, pending)
    extra: dict[str, Any] = {}
    if bands:
        extra = {k: v for k, v in bands.items() if k != "lines"}
        extra["band_rule"] = walkway_bands.RULE

    calibration: list[dict[str, Any]] = []
    for row in calibration_rows:
        if not isinstance(row, dict):
            continue
        confirmed, disconfirmed = _int(row.get("met")), _int(row.get("missed"))
        unscored = _int(row.get("unscorable"))
        if confirmed + disconfirmed + unscored == 0:
            continue
        decided = confirmed + disconfirmed
        calibration.append(
            {
                "subject": str(row.get("subject_label") or row.get("subject_key") or ""),
                "confirmed": confirmed,
                "disconfirmed": disconfirmed,
                "unscored": unscored,
                # None, not 0, when nothing was decidable: "no evidence" must
                # not read as "always wrong".
                "hit_rate": round(confirmed / decided, 2) if decided else None,
            }
        )

    return _bounded_grade_seed(
        {
            "kind": "walkway_grade",
            "for_date": day.isoformat(),
            "graded": graded,
            "not_scored_yet": pending,
            "calibration_last_14_days": calibration,
            "verdict_totals": totals,
            "say_last": totals_line,  # guard_walkway_draft puts it in the entry word for word
            "lines": lines,
            **extra,
        },
        head_lines,
    )


# ---------------------------------------------------------------------------
# Day / week / month (from the deterministic rollup)
# ---------------------------------------------------------------------------

ROLLUP_KIND_BY_GRAIN = {"day": "walkway_day", "week": "walkway_week", "month": "walkway_month"}
# Kinds whose composed prose is checked against the seed (guard_walkway_draft).
WALKWAY_GUARDED_KINDS = frozenset({"walkway_forecast", "walkway_grade", *ROLLUP_KIND_BY_GRAIN.values()})


def _point_facts(point: Any) -> dict[str, Any] | None:
    """Busiest / quietest child: its passings as an upper bound, people as a range."""
    if not isinstance(point, dict):
        return None
    out: dict[str, Any] = {"at": point.get("at"), "passings_at_most": point.get("passings", 0)}
    if point.get("usual") is not None:
        out["usual_passings_at_most"] = point["usual"]
    people = point.get("people")
    if isinstance(people, dict) and "low" in people and "high" in people:
        out["people"] = {"at_least": people["low"], "at_most": people["high"]}
    peaks = {k: v for k, v in (point.get("peak_at_once") or {}).items() if k not in RANGE_KINDS}
    if peaks:
        out["most_at_once"] = peaks
    return out


def _baseline_facts(base: Any) -> dict[str, Any] | None:
    if not isinstance(base, dict):
        return None
    return {"mean_passings_at_most": base.get("mean_passings"), "periods": base.get("periods")}


def compact_rollup_facts(rollup: dict[str, Any]) -> dict[str, Any]:
    """The rollup without per-individual maps and ids: what the entry may say."""
    from orion.situational.street_material import label_camera_caption

    cam = dict(rollup.get("camera") or {})
    named = {
        name: {k: v for k, v in (entry or {}).items() if k in ("times", "days", "sightings")}
        for name, entry in (rollup.get("named") or {}).items()
    }
    # rules_version 3: a named thing linked to its owner, keyed by the owner's name.
    belongings = {
        name: {k: v for k, v in (entry or {}).items() if k in ("times", "days", "sightings", "kinds")}
        for name, entry in (rollup.get("belongings") or {}).items()
    }
    # People and dogs are a range (2026-10-20, dogs 2026-10-29): at least the most in one frame,
    # at most the clusters. Their bare passings/distinct (cluster counts) never reach the entry.
    kinds: dict[str, Any] = {}
    for k, v in (rollup.get("kinds") or {}).items():
        if k in RANGE_KINDS:
            r = person_count_range(rollup, k)
            if r:
                kinds[k] = {"at_least": r["low"], "at_most": r["high"], "note": split_note(k)}
        else:
            kinds[k] = {"passings": v.get("passings", 0), "distinct": v.get("distinct", 0)}
    reg = rollup.get("regulars") or {}
    facts: dict[str, Any] = {
        "period": rollup.get("label"),
        "local": rollup.get("local"),
        "complete": bool(rollup.get("complete")),
        "covered_until": rollup.get("covered_until"),
        # Passings include the people clusters, so the total is only an upper bound.
        "total": {"passings_at_most": int((rollup.get("total") or {}).get("passings", 0) or 0)},
        "kinds": kinds,
        "excluded_not_counted": rollup.get("excluded"),
        "named": named,
        "belongings": belongings,
        # A regular is an unnamed cluster seen on 2+ days. Living kinds are split into several
        # clusters, so they get no number (2026-11-03): only that some were seen; things keep counts.
        "unnamed_regulars": {
            "things_by_kind": {k: v for k, v in (reg.get("by_kind") or {}).items() if k not in LIVING_KINDS},
            "living_kinds_seen_before": sorted(k for k, v in (reg.get("by_kind") or {}).items()
                                               if k in LIVING_KINDS and int(v or 0) > 0),
        },
        "busiest": _point_facts(rollup.get("busiest")),
        "quietest": _point_facts(rollup.get("quietest")),
        "usual_total": _baseline_facts(rollup.get("baseline")),
        "camera": {k: cam.get(k) for k in ("up_minutes", "expected_minutes", "up_hours", "expected_hours",
                                            "status", "down_spans", "missing_spans")},
        "captions": [label_camera_caption(str(c.get("text") or ""), c.get("detector") or [], at=c.get("at"))
                     for c in (rollup.get("captions") or [])],
    }
    stories = rollup.get("stories") or {}
    if stories.get("gate_passed"):
        facts["stories"] = {k: stories.get(k) for k in ("count", "by_kind", "sentences") if k in stories}
    return facts


def build_rollup_seed(kind: str, row: dict[str, Any]) -> dict[str, Any] | None:
    rollup = row.get("rollup")
    if isinstance(rollup, str):
        rollup = json.loads(rollup)
    if not isinstance(rollup, dict):
        return None
    # A row from before rules_version 2 stored a bare people count: re-rendered as a range.
    line = display_line(row.get("line"), rollup)
    if not line:
        return None
    return {
        "kind": kind,
        "for_date": str((rollup.get("local") or {}).get("date") or ""),
        "period": rollup.get("label"),
        "facts": compact_rollup_facts(rollup),
        "lines": [line],
        "rule": ("Every number in the entry must come from facts; hours the camera was down are not "
                 "'nobody came'. People and dogs are a range: say 'at least N, at most M people' "
                 "(or dogs), never one number of people or dogs (the camera splits one into several)."),
    }


# A number, at most two plain words for what is counted, some helper words, then the verdict: "90 confirmed",
# "90 graded rows were all confirmed", "47 of 90 were confirmed". Or the label first: "Confirmed: 47." Never across a
# line or a comma, where the number belongs to something else.
_VERDICT = r"(confirmed|disconfirmed|unscored)\b"
_NUM = r"(\d+)"
_COUNTED = r"(?!(?:confirmed|disconfirmed|unscored|and|but|or|while|with|no|none|not|never|most|some|few|only)\b)[a-z'-]+"
_HELPER = r"(?:were|was|are|is|have|has|had|been|came|back|all|that|got|marked|as)"
_VERDICT_COUNT_RE = re.compile(
    rf"(?<![\w:#.-]){_NUM}(?:[ \t]+(?:out[ \t]+)?of[ \t]+(?:(?:the|all|those)[ \t]+)*{_NUM})?"
    rf"[ \t]+(?:{_COUNTED}[ \t]+){{0,2}}(?:{_HELPER}[ \t]+){{0,3}}{_VERDICT}", re.I)
_VERDICT_LABEL_RE = re.compile(rf"\b{_VERDICT}[ \t]*:[ \t]*{_NUM}(?=[ \t]*(?:[,;)]|\.(?!\d)|and\b|$))", re.I | re.M)
# "not all 90 were confirmed", "most of the 90 were confirmed": the number is the whole, not the count.
_WHOLE_BEFORE_RE = re.compile(r"\b(?:not all|(?<!all )of)(?: (?:the|all|those))* $", re.I)


# In a correction, a sentence about the entry it corrects.
_FIRST_ENTRY_RE = re.compile(r"\b(?:entry|wrote|written|said|called|gave)\b", re.I)


def wrong_verdict_counts(prose: str, seed: dict[str, Any]) -> list[str]:
    """"90 confirmed" when the day had 47: the number is in the seed, but it counts something else. A subject's own
    14 day count is allowed."""
    totals = seed.get("verdict_totals")
    if not isinstance(totals, dict):
        return []
    text = strip_calendar(re.sub(r"[*_`]", "", prose or ""))
    said = [((m[1], m[2]), m[3], m) for m in _VERDICT_COUNT_RE.finditer(text) if not _WHOLE_BEFORE_RE.search(text[:m.start()])]
    said += [((m[2],), m[1], m) for m in _VERDICT_LABEL_RE.finditer(text)]
    bad = []
    for numbers, word, m in said:
        sentence = re.split(r"[.;!?\n]", text[:m.start()])[-1] + re.split(r"[.;!?\n]", text[m.start():])[0]
        about_first = bool(seed.get("correction")) and bool(_FIRST_ENTRY_RE.search(sentence))
        w = word.lower()
        allowed = {totals.get(w, 0)} | {c.get(w) for c in seed.get("calibration_last_14_days") or []}
        if about_first:  # a correction may quote the first entry's number and how the night stood then
            allowed |= {(seed.get(k) or {}).get(w) for k in ("misstated", "totals_when_written")}
        # "47 of 90 were confirmed" and "3 of the 47 confirmed" are both true: one of the two is the count.
        if not any(int(n) in allowed for n in numbers if n):
            bad.append(f"{numbers[0]} {w}")
    return bad


def guard_walkway_draft(draft: Any, trigger: JournalTriggerV1) -> tuple[Any, list[str]]:
    """Phrase, never invent. For walkway kinds: if the composed title/body states a number the
    seed does not hold, the body becomes the seed's template ``lines`` (and an offending title the
    trigger summary). A grade also opens with the seed's ``say_first`` (written late, a correction) or ``UNREAD_LINE`` under the seed's ``title``, and ends with its
    ``say_last`` (the totals and when they were counted), always last, so neither depends on the model repeating them.
    Returns (draft, unsupported numbers found)."""
    if trigger.trigger_kind not in WALKWAY_GUARDED_KINDS or not trigger.prompt_seed:
        return draft, []
    try:
        seed = json.loads(trigger.prompt_seed)
    except ValueError:
        return draft, []
    lines = [str(x) for x in (seed.get("lines") or []) if str(x).strip()]
    # Rollup entries: people and dogs are a range, so "79 people" / "6 dogs" is refused even though
    # the number is a fact (it is the top of the range, not a head count). The same for an entry with
    # parts of the day: its counts are arrivals, not heads.
    ranged = trigger.trigger_kind in ROLLUP_KIND_BY_GRAIN.values() or bool(seed.get("bands"))
    people = bare_living_counts if ranged else (lambda _t: [])
    body_bad, title_bad = (unsupported_numbers(t, seed) + people(t) + wrong_verdict_counts(t, seed)
                           for t in (str(draft.body or ""), str(draft.title or "")))
    update: dict[str, Any] = {}
    if body_bad and lines:
        update["body"] = "\n\n".join(lines)
    if title_bad:
        update["title"] = trigger.summary
    if seed.get("title"):  # a late entry or a correction: its title must name the night, not the writing day
        update["title"] = str(seed["title"])
    if body_bad or title_bad:
        logger.warning("walkway_journal_guard kind=%s replaced=%s unsupported=%s", trigger.trigger_kind,
                       ",".join(sorted(update)) or "none", ",".join((body_bad + title_bad)[:10]))
    body = update.get("body", str(draft.body or ""))
    first, last = (str(seed.get(k) or "") for k in ("say_first", "say_last"))
    if not first and walkway_bands.UNREAD_LINE in lines:  # prose that passed may not have said the parts are missing
        first = walkway_bands.UNREAD_LINE
    if last:  # a line that is only the total moves to the end. Quoted inside a sentence it stays: those are Orion's words
        moved = re.sub(rf"\n*^[ \t]*{re.escape(last)}[ \t]*$\n*", "\n\n", body, flags=re.M)
        body = body if moved == body else moved.strip() or last
    whole = "\n\n".join([*([first] if first and first not in body else []), body,
                         *([last] if last and not body.rstrip().endswith(last) else [])])
    if body.strip() and whole != body:  # an empty draft stays empty: main.py refuses it as a failed compose
        update["body"] = whole
    return (draft.model_copy(update=update) if update else draft), body_bad + title_bad


# ---------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WalkwayJournalJob:
    trigger: JournalTriggerV1
    audit_action: str
    dedupe_key: str


def build_walkway_trigger(kind: str, seed: dict[str, Any], *, stream_id: str) -> JournalTriggerV1:
    for_date = str(seed.get("for_date") or "")
    if kind == "walkway_forecast":
        summary = f"Walkway forecast for {for_date}: what I expect to see on the street tomorrow."
    elif kind == "walkway_grade":
        summary = f"Walkway grade for {for_date}: what I expected today and what happened."
    else:
        span = {"walkway_day": "today", "walkway_week": "this week", "walkway_month": "this month"}[kind]
        summary = f"Walkway {seed.get('period') or for_date}: what my outdoor camera counted on the street {span}."
    return JournalTriggerV1(
        trigger_kind=kind,  # type: ignore[arg-type]
        source_kind="scheduler",
        source_ref=f"{kind}:{stream_id}:{for_date}",
        summary=summary,
        prompt_seed=json.dumps(seed, sort_keys=True, default=str),
    )


def rollup_grains(night: date) -> list[str]:
    """Day always; week on Sunday night (ISO weeks end Sunday); month on its last night."""
    grains = ["day"]
    if night.weekday() == 6:
        grains.append("week")
    if (night + timedelta(days=1)).month != night.month:
        grains.append("month")
    return grains


def expected_walkway_kinds(night: date) -> list[str]:
    """Every entry kind a night may write. One landed yes/no record is kept for each."""
    return [ROLLUP_KIND_BY_GRAIN[g] for g in rollup_grains(night)] + ["walkway_grade", "walkway_forecast"]


def _dedupe_key(kind: str, stream_id: str, for_date: str, node: str) -> str:
    return f"actions:journal:{kind}:{stream_id}:{for_date}:{node}"


async def _read_bands(
    dsn: str | None, *, stream_id: str, today: date, tomorrow: date, skips: list[str]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """(tomorrow's part, today's part). A failed read is named in ``skips``."""
    rows = await fetch_rows(
        dsn, walkway_bands.BANDS_SQL, {"stream_id": stream_id, "today": today, "tomorrow": tomorrow},
        label="walkway_bands")
    if rows is None:
        skips.append("bands_unreadable")
        return None, None
    if not rows:
        return None, None
    graded = await fetch_rows(
        dsn, walkway_bands.BAND_SKILL_SQL, {"stream_id": stream_id, "today": today, "days": CALIBRATION_LOOKBACK_DAYS},
        label="walkway_band_skill") or []
    try:
        return (walkway_bands.forecast_part(rows, tomorrow=tomorrow),
                walkway_bands.grade_part(rows, graded, today=today, tomorrow=tomorrow))
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("walkway_bands_unusable err=%s: %s", type(exc).__name__, exc)
        skips.append("bands_unusable")
        return None, None


async def collect_walkway_jobs(
    *,
    dsn: str | None,
    stream_id: str,
    tz_name: str,
    now_utc: datetime,
    min_support_days: int,
    node: str,
    night: date | None = None,
    last_read_try: bool = False,
) -> tuple[list[WalkwayJournalJob], list[str]]:
    """Read, build, and return (jobs to dispatch, skip reasons). Never raises.

    ``night`` is the local date the entries are about. It defaults to the local
    date of ``now_utc``; the scheduler passes it so a night still open after
    local midnight keeps reading its own day, not the new one.

    When the parts of the day cannot be read, the grade and the forecast wait for the next
    try. On ``last_read_try`` they are built without them, and say so (``walkway_bands.UNREAD_LINE``).
    """
    skips: list[str] = []
    jobs: list[WalkwayJournalJob] = []
    try:
        tz = ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001
        return [], ["bad_timezone"]
    today = night or now_utc.astimezone(tz).date()
    tomorrow = today + timedelta(days=1)
    day_start = datetime.combine(today, time.min, tzinfo=tz)
    day_end = day_start + timedelta(days=1)

    for grain in rollup_grains(today):
        if grain == "day":
            start_local = today
        elif grain == "week":
            start_local = today - timedelta(days=today.weekday())
        else:
            start_local = today.replace(day=1)
        period_start = datetime.combine(start_local, time.min, tzinfo=tz)
        kind = ROLLUP_KIND_BY_GRAIN[grain]
        rows = await fetch_rows(
            dsn, ROLLUP_SQL,
            {"stream_id": stream_id, "grain": grain, "period_start": period_start},
            label=f"walkway_rollup_{grain}",
        )
        if rows is None:
            skips.append("rollup_unreadable")
            continue
        seed = build_rollup_seed(kind, rows[0]) if rows else None
        if seed is None:
            skips.append(f"{kind}_no_rollup")
            continue
        jobs.append(
            WalkwayJournalJob(
                trigger=build_walkway_trigger(kind, seed, stream_id=stream_id),
                audit_action=f"journal.{kind}",
                dedupe_key=_dedupe_key(kind, stream_id, f"{grain}:{period_start.date().isoformat()}", node),
            )
        )

    counted_at = datetime.now(timezone.utc)  # not now_utc: slow steps can come between the tick's start and this read
    grade_rows = await fetch_rows(
        dsn, GRADE_SQL,
        {"stream_id": stream_id, "day_start": day_start, "day_end": day_end},
        label="walkway_grade",
    )
    if grade_rows is None:
        # Table missing or unreadable. The forecast reads the same table, so
        # there is nothing more to try tonight (the rollup jobs above stand).
        return jobs, skips + ["expectations_unreadable"]
    band_forecast, band_grade = await _read_bands(dsn, stream_id=stream_id, today=today, tomorrow=tomorrow, skips=skips)
    if "bands_unreadable" in skips and not last_read_try:
        return jobs, skips
    bands_unread = bool({"bands_unreadable", "bands_unusable"} & set(skips))
    if grade_rows or band_grade:
        calibration = await fetch_rows(
            dsn, CALIBRATION_SQL,
            {"stream_id": stream_id, "days": CALIBRATION_LOOKBACK_DAYS},
            label="walkway_calibration",
        ) or []
        grade = build_grade_seed(grade_rows, calibration, day=today, tz=tz, bands=band_grade, bands_unread=bands_unread,
                                 as_of=counted_at)
        if grade is not None:
            jobs.append(
                WalkwayJournalJob(
                    trigger=build_walkway_trigger("walkway_grade", grade, stream_id=stream_id),
                    audit_action="journal.walkway_grade",
                    dedupe_key=_dedupe_key("walkway_grade", stream_id, today.isoformat(), node),
                )
            )
        else:
            skips.append("grade_no_usable_rows")
    else:
        skips.append("grade_no_expectations_today")

    forecast_rows = await fetch_rows(
        dsn, FORECAST_SQL,
        {"stream_id": stream_id, "day_kind": day_kind_for(tomorrow), "fresh_days": FORECAST_FRESH_DAYS},
        label="walkway_forecast",
    )
    watch = await fetch_rows(
        dsn, WATCH_DAYS_SQL,
        {"stream_id": stream_id, "tz": tz_name, "days": WATCH_LOOKBACK_DAYS, "min_up": WATCHED_MIN_UP_MINUTES},
        label="walkway_watch_days",
    )
    if forecast_rows is None:
        skips.append("forecast_unreadable")
    else:
        days_watched = _int(watch[0].get("days")) if watch else 0
        forecast = build_forecast_seed(
            forecast_rows,
            tomorrow=tomorrow,
            tz=tz,
            min_support_days=min_support_days,
            days_watched=days_watched,
            bands=band_forecast,
            bands_unread=bands_unread,
        )
        if forecast is None:
            skips.append("forecast_no_sightings")
        else:
            jobs.append(
                WalkwayJournalJob(
                    trigger=build_walkway_trigger("walkway_forecast", forecast, stream_id=stream_id),
                    audit_action="journal.walkway_forecast",
                    dedupe_key=_dedupe_key("walkway_forecast", stream_id, tomorrow.isoformat(), node),
                )
            )
    return jobs, skips


def jobs_summary(jobs: Sequence[WalkwayJournalJob]) -> str:
    return ",".join(j.trigger.trigger_kind for j in jobs) or "none"


# A failed read (timeout, database blip, or a table that does not exist yet)
# is retried on the next scheduler ticks this many times, then the night is
# given up -- bounded, so a missing migration costs ~3 log lines, not a
# 45-second loop until midnight.
MAX_READ_ATTEMPTS = 3
READ_FAILURE_SKIPS = frozenset({"expectations_unreadable", "forecast_unreadable", "collect_failed",
                                "rollup_unreadable", "bands_unreadable"})


# A failed compose is retried at most this many times a night, with these waits
# after failure 1, 2, 3 (#3384). Before this a failed dispatch was retried on
# every 45 s scheduler tick, each try a new graded act: 59 failed acts in 81
# minutes on 2026-11-13. The cap is 4 so a night opens at most 4 acts per job;
# the 30 minute wait only applies if the cap is ever raised.
WALKWAY_ATTEMPT_POLICY = AttemptPolicy(max_attempts=4, backoff_seconds=(60.0, 300.0, 900.0, 1800.0))

# A night that is not finished stays open this long after its scheduled time,
# across local midnight (#3385). The cap above ends a failing job in under an
# hour; this bound is for what the cap does not count (a refused or skipped
# dispatch, the service being down).
WALKWAY_NIGHT_MAX_OPEN = timedelta(hours=6)

NIGHT_RECORD_ACTION = "journal.walkway_night"
NIGHT_RECORDS_FILENAME = "walkway_night_records.jsonl"


WALKWAY_KINDS = (*ROLLUP_KIND_BY_GRAIN.values(), "walkway_grade", "walkway_forecast")


def walkway_gate_key(kind: str) -> str:
    return f"walkway:{kind}"


def walkway_night(
    *, now_utc: datetime, tz_name: str, hour_local: int, minute_local: int
) -> tuple[date, timedelta]:
    """The night the scheduler is on, and how long ago it was scheduled.

    A night is named by the local date of its scheduled time and belongs to the
    most recent scheduled time at or before now. So 00:10 on the 13th is still
    the night of the 12th: the old rule (today's date, and only once today's
    time has passed) dropped a night the moment local midnight came.
    """
    tz = ZoneInfo(tz_name)
    local_now = now_utc.astimezone(tz)
    scheduled = local_now.replace(hour=hour_local, minute=minute_local, second=0, microsecond=0)
    if local_now < scheduled:
        scheduled = datetime.combine(
            local_now.date() - timedelta(days=1), time(hour_local, minute_local), tzinfo=tz
        )
    return scheduled.date(), now_utc - scheduled.astimezone(timezone.utc)


@dataclass
class WalkwayTick:
    closed: bool  # nothing left to try tonight
    skips: list[str]
    # Jobs read this tick that have no entry: kind -> why.
    not_landed: dict[str, str]


async def run_walkway_tick(
    *,
    collect: Callable[[], Awaitable[tuple[list[WalkwayJournalJob], list[str]]]],
    dispatch: Callable[[WalkwayJournalJob], Awaitable[DailyAttemptResult]],
    job_done_on: Callable[[str], str | None],
    mark_job_done: Callable[[str, str], None],
    local_date: str,
    read_attempts: dict[str, int],
    gate: DailyAttemptGate,
    clock: Callable[[], float],
    policy: AttemptPolicy = WALKWAY_ATTEMPT_POLICY,
) -> WalkwayTick:
    """One scheduler tick for one night (``local_date``).

    Each job's completion is recorded DURABLY under its own trigger kind
    (`mark_job_done`), so a restart after a partial night (grade written,
    forecast failed) retries only the forecast -- never a second grade.

    A failed dispatch holds the night open, but only ``policy.max_attempts``
    times per job, spaced by ``policy.backoff_seconds``. The count lives in
    ``gate`` (a file), so a restart does not reset it. A dispatch that did no
    work (refused, cooling down) spends no attempt and is looked at again next
    tick. Read failures hold the night open up to MAX_READ_ATTEMPTS in a row;
    after that the night still stays open while a job that already failed has
    tries left, so a database blip during a wait cannot drop it.
    """
    try:
        jobs, skips = await collect()
    except Exception:  # noqa: BLE001
        logger.exception("walkway_journal_collect_failed")
        jobs, skips = [], ["collect_failed"]
    not_landed: dict[str, str] = {}
    still_open = False
    for job in jobs:
        kind = job.trigger.trigger_kind
        if job_done_on(kind) == local_date:
            continue
        key = walkway_gate_key(kind)
        allowed, why = gate.may_attempt(key, local_date, clock(), policy)
        if not allowed:
            if why == "gave_up":
                not_landed[kind] = _gave_up_reason(gate, key, local_date)
            else:
                not_landed[kind] = "waiting_to_retry"
                still_open = True
            continue
        result = await dispatch(job)
        if result.completed:
            gate.record_success(key)
            mark_job_done(kind, local_date)
            continue
        if not result.attempted:
            not_landed[kind] = f"not_attempted:{result.failure_reason or 'skipped'}"
            still_open = True
            continue
        # The clock is read after the dispatch: a compose can hang for minutes,
        # and the wait is counted from when it failed, not from when it began.
        if gate.record_failure(key, local_date, clock(), result.failure_reason, policy) is not None:
            not_landed[kind] = _gave_up_reason(gate, key, local_date)
            logger.warning("walkway_journal_job_gave_up date=%s kind=%s reason=%s", local_date, kind, not_landed[kind])
        else:
            not_landed[kind] = f"failed:{(result.failure_reason or 'unknown')[:200]}"
            still_open = True
    if READ_FAILURE_SKIPS.intersection(skips):
        read_attempts[local_date] = read_attempts.get(local_date, 0) + 1
        if read_attempts[local_date] < MAX_READ_ATTEMPTS:
            return WalkwayTick(False, skips, not_landed)
        # A failed read can hide a job that failed earlier and is waiting for
        # its next try. It keeps the night open; the read is tried again.
        for kind in WALKWAY_KINDS:
            key = walkway_gate_key(kind)
            if (
                kind not in not_landed
                and job_done_on(kind) != local_date
                and 0 < gate.attempts(key, local_date) < policy.max_attempts
                and not gate.is_gave_up(key, local_date)
            ):
                not_landed[kind] = "waiting_to_retry:read_failed"
                still_open = True
        if not still_open:
            logger.warning(
                "walkway_journal_giving_up date=%s attempts=%d skips=%s",
                local_date, read_attempts[local_date], ",".join(skips),
            )
    else:
        read_attempts.pop(local_date, None)
    return WalkwayTick(not still_open, skips, not_landed)


def _gave_up_reason(gate: DailyAttemptGate, key: str, local_date: str) -> str:
    reason = (gate.last_failure_reason(key, local_date) or "unknown")[:200]
    return f"gave_up_after_{gate.attempts(key, local_date)}_attempts:{reason}"


def night_records(
    *,
    night: date,
    job_done_on: Callable[[str], str | None],
    tick: WalkwayTick | None,
    gate: DailyAttemptGate,
    last_open: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One "entry landed: yes or no" record per kind the night may write (#3385).

    ``tick`` is the tick that closed the night, or None when the night ran out
    of time (WALKWAY_NIGHT_MAX_OPEN) with work still open; ``last_open`` is then
    what the last tick that ran said about each open job. A "no" always says
    why: gave up after N tries, nothing to write (the read's skip reasons), or
    out of time and what it was waiting on.
    """
    local_date = night.isoformat()
    records: list[dict[str, Any]] = []
    for kind in expected_walkway_kinds(night):
        landed = job_done_on(kind) == local_date
        attempts = gate.attempts(walkway_gate_key(kind), local_date)
        if landed:
            reason = "landed"
        elif tick is None:
            last = (last_open or {}).get(kind) or gate.last_failure_reason(walkway_gate_key(kind), local_date)
            reason = "night_expired" + (f":{last[:200]}" if last else "")
        elif kind in tick.not_landed:
            reason = tick.not_landed[kind]
        else:
            reason = "no_job:" + (",".join(tick.skips) or "none")
        records.append(
            {"night": local_date, "kind": kind, "landed": landed, "reason": reason, "failed_attempts": attempts}
        )
    return records


async def run_walkway_schedule(
    *,
    now_utc: datetime,
    tz_name: str,
    hour_local: int,
    minute_local: int,
    night_closed_on: str | None,
    collect: Callable[[date], Awaitable[tuple[list[WalkwayJournalJob], list[str]]]],
    dispatch: Callable[[WalkwayJournalJob], Awaitable[DailyAttemptResult]],
    job_done_on: Callable[[str], str | None],
    mark_job_done: Callable[[str, str], None],
    read_attempts: dict[str, int],
    gate: DailyAttemptGate,
    clock: Callable[[], float],
    record: Callable[[dict[str, Any]], Awaitable[None]],
    close_night: Callable[[str, bool], None],
    open_reasons: dict[str, dict[str, str]] | None = None,
) -> str:
    """One scheduler pass. Returns "idle", "open", "closed" or "expired".

    Works on the night from ``walkway_night`` until it is closed. A night closes
    when every job has an entry or has given up ("closed"), or when it has been
    open longer than WALKWAY_NIGHT_MAX_OPEN ("expired"). On close it hands one
    record per kind to ``record``, then calls ``close_night(date, clean)``, which
    stores the cursor that stops this night from running again. ``clean`` is
    False when a job gave up, a read failed, or the night ran out of time.

    ``open_reasons`` is the caller's in-memory note of why each job of the open
    night has no entry yet ({night: {kind: why}}), so a night that runs out of
    time can still say what it was waiting on.
    """
    try:
        night, open_for = walkway_night(
            now_utc=now_utc, tz_name=tz_name, hour_local=hour_local, minute_local=minute_local
        )
    except Exception as exc:  # noqa: BLE001 -- a bad timezone name: one line, not a traceback per tick
        logger.warning("walkway_journal_bad_schedule tz=%s error=%s", tz_name, exc)
        return "idle"
    local_date = night.isoformat()
    # ">=": a cursor ahead of this night (the schedule time was moved later, or
    # the clock stepped back) must not reopen an older night or move backwards.
    if night_closed_on is not None and night_closed_on >= local_date:
        return "idle"
    if open_reasons is None:
        open_reasons = {}
    tick: WalkwayTick | None = None
    if open_for <= WALKWAY_NIGHT_MAX_OPEN:
        tick = await run_walkway_tick(
            collect=lambda: collect(night),
            dispatch=dispatch,
            job_done_on=job_done_on,
            mark_job_done=mark_job_done,
            local_date=local_date,
            read_attempts=read_attempts,
            gate=gate,
            clock=clock,
        )
        logger.info(
            "walkway_journal_tick date=%s complete=%s skips=%s not_landed=%s",
            local_date, tick.closed, ",".join(tick.skips) or "none",
            json.dumps(tick.not_landed, sort_keys=True),
        )
        open_reasons.clear()
        if not tick.closed:
            open_reasons[local_date] = dict(tick.not_landed)
            return "open"
    elif night_closed_on is None and local_date not in open_reasons:
        # No cursor at all and nothing ran in this process (first boot, or a
        # lost cursor file): this night was never started here. Close it with
        # no records; a "no" for a night nobody tried would be a made-up fact.
        close_night(local_date, False)
        return "expired"
    records = night_records(
        night=night, job_done_on=job_done_on, tick=tick, gate=gate, last_open=open_reasons.pop(local_date, None)
    )
    for rec in records:
        try:
            await record(rec)
        except Exception:  # noqa: BLE001 -- a lost record must not hold the night open
            logger.exception("walkway_night_record_failed night=%s kind=%s", local_date, rec.get("kind"))
    clean = (
        tick is not None
        and not tick.not_landed
        and not READ_FAILURE_SKIPS.intersection(tick.skips)
        and not any(r["failed_attempts"] and not r["landed"] for r in records)
    )
    close_night(local_date, clean)
    return "closed" if tick is not None else "expired"
