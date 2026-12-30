"""The parts of the day in the nightly walkway entries: what I said, what came, what I say for tomorrow.

Rows come from ``street_band_forecast`` (written by orion-prediction, model orion/prediction/street_bands.py,
design docs/superpowers/specs/2026-12-30-street-bands-design.md). Pure functions; walkway_forecast.py does the reads.

Chances are whole percents and clock times are HH:MM strings, because ``unsupported_numbers`` compares every number
in the composed entry with the numeric values and ``lines`` of the seed. "Times" counts arrivals (in view after a
gap), never heads, so every line says "someone came by N times".
"""

from __future__ import annotations

from datetime import date
from typing import Any, Iterable, Mapping

from orion.prediction import street_bands as sb

BANDS_SQL = """
SELECT subject, local_date, band_start, band_end, p, count_low, count_high, status, actual_count, in_range
FROM street_band_forecast
WHERE stream_id = %(stream_id)s AND local_date IN (%(today)s, %(tomorrow)s)
ORDER BY local_date, band_start, subject
"""

BAND_SKILL_SQL = """
SELECT p, flat_p, status
FROM street_band_forecast
WHERE stream_id = %(stream_id)s AND status IN ('met', 'missed')
  AND local_date <= %(today)s AND local_date > %(today)s - %(days)s
"""

BAND_NAMES: dict[int, str] = {
    6: "early morning", 9: "morning", 12: "early afternoon", 15: "late afternoon", 18: "evening"}
_CAME = {"person": "someone", "dog": "a dog", "mail truck": "the mail truck"}
_NOT = {"person": "no one", "dog": "no dog", "mail truck": "no mail truck"}
_ORDER = {s: i for i, s in enumerate(sb.SUBJECTS)}

# A chance this near 50 is a coin toss: being "right" with it shows nothing.
COIN_LOW, COIN_HIGH = 40, 60
# A chance that moves less than this between two days is the same chance.
MOVED_POINTS = 3

RULE = ("Each chance is about at least one arrival in that part of the day. 'Times' counts arrivals after a gap, "
        "not heads: say 'someone came by N times', never a number of people. 'No one' means no one new arrived.")

# First line of an entry written after the bands could not be read, so it is never taken for the whole forecast or grade.
UNREAD_LINE = ("I could not read my guesses for the parts of the day tonight, so they are missing here: "
               "this entry is only about the ones I know by name.")


def _percent(p: Any) -> int:
    return int(round(100.0 * float(p)))


def _band(row: Mapping[str, Any]) -> dict[str, Any]:
    start, end = int(row["band_start"]), int(row["band_end"])
    out: dict[str, Any] = {
        "when": BAND_NAMES.get(start, f"{start:02d}:00 to {end:02d}:00"),
        "from": f"{start:02d}:00", "to": f"{end:02d}:00",
        "what": str(row["subject"]), "chance_percent": _percent(row["p"])}
    if row.get("count_low") is not None and row.get("count_high") is not None:
        out["times_low"], out["times_high"] = int(row["count_low"]), int(row["count_high"])
    return out


def _of_day(rows: Iterable[Mapping[str, Any]], day: date) -> list[Mapping[str, Any]]:
    return sorted((r for r in rows if r.get("local_date") == day),
                  key=lambda r: (int(r["band_start"]), _ORDER.get(str(r["subject"]), len(_ORDER))))


def _times(n: int) -> str:
    return "once" if n == 1 else f"{n} times"


def _span(b: Mapping[str, Any]) -> str:
    low, high = b["times_low"], b["times_high"]
    return _times(low) if low == high else f"{low} to {high} times"


def forecast_part(rows: Iterable[Mapping[str, Any]], *, tomorrow: date) -> dict[str, Any] | None:
    """``{"bands", "lines"}`` for tomorrow, or None when nothing was stated for it."""
    bands = [_band(r) for r in _of_day(rows, tomorrow)]
    if not bands:
        return None
    lines: list[str] = []
    for when in dict.fromkeys(b["when"] for b in bands):
        here = [b for b in bands if b["when"] == when]
        said = [f"{_CAME.get(b['what'], b['what'])} {b['chance_percent']} percent"
                + (f" (probably {_span(b)})" if "times_low" in b else "") for b in here]
        lines.append(f"Tomorrow {when} ({here[0]['from']} to {here[0]['to']}), the chance of each: " + ", ".join(said) + ".")
    unsure = min(bands, key=lambda b: abs(b["chance_percent"] - 50))
    if COIN_LOW <= unsure["chance_percent"] <= COIN_HIGH:
        lines.append(f"Closest to a coin toss: {_CAME.get(unsure['what'], unsure['what'])} in the {unsure['when']} "
                     f"({unsure['chance_percent']} percent).")
    return {"bands": bands, "lines": lines}


def _verdict(chance: int, status: str) -> str:
    if status not in ("met", "missed"):
        return "unscored" if status == "unscorable" else "not scored yet"
    if COIN_LOW <= chance <= COIN_HIGH:
        return "coin toss"
    return "confirmed" if (chance > 50) == (status == "met") else "disconfirmed"


def grade_part(rows: Iterable[Mapping[str, Any]], graded_rows: Iterable[Mapping[str, Any]], *, today: date,
               tomorrow: date) -> dict[str, Any] | None:
    """``{"bands", "lines", "band_skill"}`` for today, or None when nothing was stated for it."""
    rows = list(rows)
    bands: list[dict[str, Any]] = []
    for r in _of_day(rows, today):
        b = _band(r)
        status = str(r.get("status") or "")
        b["verdict"] = _verdict(b["chance_percent"], status)
        if status in ("met", "missed"):
            b["came"] = status == "met"
            # A half-watched band's count is only a lower bound; in_range is None there.
            if r.get("in_range") is not None and "times_low" in b:
                b["times"], b["in_range"] = int(r.get("actual_count") or 0), bool(r["in_range"])
        bands.append(b)
    if not bands:
        return None

    def _said(b: Mapping[str, Any]) -> str:
        what = b["what"]
        if "came" not in b:
            return f"{_CAME.get(what, what)} in the {b['when']}"
        return (f"{(_CAME if b['came'] else _NOT).get(what, what)} in the {b['when']}"
                f" (I gave {_CAME.get(what, what)} {b['chance_percent']} percent)")

    lines: list[str] = []
    for word in ("confirmed", "disconfirmed", "coin toss", "unscored", "not scored yet"):
        here = [b for b in bands if b["verdict"] == word]
        if here:
            lines.append(f"By part of the day, {word}: " + "; ".join(_said(b) for b in here) + ".")
    counted = [b for b in bands if "times" in b]
    if counted:
        lines.append("How often someone came by: " + "; ".join(
            f"{b['when']} {_times(b['times'])}, I said {_span(b)}" + ("" if b["in_range"] else ", so I was outside")
            for b in counted) + ".")
    ahead = {(b["when"], b["what"]): b["chance_percent"] for b in map(_band, _of_day(rows, tomorrow))}
    moved = [(b, ahead[(b["when"], b["what"])]) for b in bands if (b["when"], b["what"]) in ahead
             and abs(ahead[(b["when"], b["what"])] - b["chance_percent"]) >= MOVED_POINTS]
    if moved:
        lines.append("For tomorrow I change my chance of: " + "; ".join(
            f"{_CAME.get(b['what'], b['what'])} in the {b['when']}, from {b['chance_percent']} to {new} percent"
            for b, new in moved) + ".")
    elif ahead:
        lines.append("Today moves none of my chances for tomorrow by much.")
    out: dict[str, Any] = {"bands": bands, "lines": lines}
    skill = sb.skill(graded_rows)
    if skill:
        better = int(skill["percent_better_than_flat"])
        out["band_skill"] = {"forecasts": skill["n"], "percent": abs(better),
                             "than_a_guess_that_ignores_the_hour": "less wrong" if better > 0 else
                             "more wrong" if better < 0 else "no better"}
        lines.append(
            f"Over {skill['n']} graded forecasts, my chances were "
            + (f"{abs(better)} percent {'less' if better > 0 else 'more'} wrong than" if better else "no better than")
            + " a guess that knows how busy the street is but ignores the hour.")
    return out
