#!/usr/bin/env python3
"""Write one lost nightly walkway grade into Orion's journal (issue #6057).

    python3 scripts/backfill_walkway_grade_nights.py 2026-12-21 2026-12-22      # dry run: reads, sends nothing
    python3 scripts/backfill_walkway_grade_nights.py 2026-12-21 --write         # sends one night
    python3 scripts/backfill_walkway_grade_nights.py 2026-12-29 --correct       # dry run of a correction beside an entry

The scheduler never reopens a closed night. This builds the night with the real builder and sends the trigger that
orion-actions already accepts (orion:actions:trigger:journal.v1): it composes, checks the numbers and writes the entry.

- The night is graded as it was stated then: unnamed cars included, no parts of the day (neither rule existed yet).
- Hit rates count the 14 days up to that night, not up to today.
- The entry says it is written late. ``created_at`` stays the true writing time.
- Only nights up to 2026-12-29: a later one also has parts of the day, which this does not read.
- ``--correct`` writes a second entry about a night in ``CORRECTIONS``, under ``<source_ref>:correction``. It never edits
  the first one, and is refused when there is no first one or a correction already stands.
- A night that already has an entry is refused. One night per run: while this act's record is failing the
  self-monitor gate allows one new try per 6 hours, so leave the 6 hours before 05:30 UTC to the nightly run.
  A correction counts as a run too.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "services" / "orion-actions"), str(ROOT)]

from app import walkway_forecast as wf  # noqa: E402
from orion.journaler import JournalTriggerV1  # noqa: E402
from scripts.orion_sql_read import argv, check  # noqa: E402

STREAM, TZ = "walkway", ZoneInfo("America/Denver")
LAST_NIGHT = date(2026, 12, 29)
# What a stored entry got wrong. Orion asked for this one to be corrected beside it (thread 56a1805d332e, 2026-12-30).
# The quote must stand in the stored entry, or nothing is sent.
CORRECTIONS = {date(2026, 12, 29): ({"confirmed": 90}, "90 confirmed rows", "but 90 was every verdict together")}
CHANNEL, KIND = "orion:actions:trigger:journal.v1", "orion.actions.trigger.journal.v1"


def read(query: str) -> list[dict]:
    """Rows of one read-only query, through the same door and role as scripts/orion_sql_read.py."""
    out = subprocess.run(argv(check(f"SELECT coalesce(json_agg(q), '[]') FROM ({query}) q")),
                         capture_output=True, text=True, timeout=90, check=True).stdout
    return json.loads(out)


def rows_sql(night: date) -> str:
    start = datetime.combine(night, time.min, tzinfo=TZ)
    end = datetime.combine(night + timedelta(days=1), time.min, tzinfo=TZ)
    return (f"SELECT {wf._EXPECTATION_COLUMNS} FROM vision_percept_expectation WHERE stream_id = '{STREAM}' "
            f"AND window_start >= '{start.isoformat()}' AND window_start < '{end.isoformat()}' ORDER BY window_start")


def calibration_sql(night: date) -> str:
    end = datetime.combine(night + timedelta(days=1), time.min, tzinfo=TZ)
    start = end - timedelta(days=wf.CALIBRATION_LOOKBACK_DAYS)
    return ("SELECT subject_key, max(subject_label) AS subject_label, count(*) FILTER (WHERE status = 'met') AS met, "
            "count(*) FILTER (WHERE status = 'missed') AS missed, "
            "count(*) FILTER (WHERE status = 'unscorable') AS unscorable FROM vision_percept_expectation "
            f"WHERE stream_id = '{STREAM}' AND status IN ('met', 'missed', 'unscorable') "
            f"AND window_start >= '{start.isoformat()}' AND window_start < '{end.isoformat()}' "
            "GROUP BY subject_key ORDER BY subject_key")


def then_sql(night: date, written_at: str) -> str:
    """How the night stood when its first entry was written."""
    counts = ", ".join(f"count(*) FILTER (WHERE status = '{s}' AND scored_at <= '{written_at}') AS {w}"
                       for s, w in wf.VERDICT_BY_STATUS.items())
    counts += f", count(*) FILTER (WHERE scored_at IS NULL OR scored_at > '{written_at}') AS \"not scored yet\""
    return f"SELECT {counts} FROM ({rows_sql(night).replace(wf._EXPECTATION_COLUMNS, 'status, window_start, scored_at', 1)}) n"


def build_trigger(night: date, rows: list[dict], calibration: list[dict], *, counted_at: datetime,
                  corrects: tuple[str, dict[str, int]] | None = None) -> JournalTriggerV1:
    """``corrects``: when the first entry was written, and the night's verdicts at that moment."""
    written_on = counted_at.astimezone(TZ).date()
    parsed = [{**r, **{k: datetime.fromisoformat(r[k]) for k in ("window_start", "window_end") if r.get(k)}} for r in rows]
    seed = wf.build_grade_seed(parsed, calibration, day=night, tz=TZ, as_of=counted_at)
    if seed is None:
        raise SystemExit(f"{night}: no expectation was stated for this night, so there is nothing to grade")
    if corrects:
        first_at, then = datetime.fromisoformat(corrects[0]).astimezone(TZ), corrects[1]
        late = (f"This corrects the entry for {night.isoformat()}, written on {first_at:%Y-%m-%d at %H:%M}. It said '{CORRECTIONS[night][1]}', {CORRECTIONS[night][2]}. "
                "When it was written: " + ", ".join(f"{n} {w}" for w, n in then.items()) + ".")
        seed["correction"], seed["misstated"], seed["totals_when_written"] = True, CORRECTIONS[night][0], then
    else:
        late = (f"This entry is written late, on {written_on.isoformat()}. "
                f"The entry for {night.isoformat()} failed that night and was never written.")
    seed["written_late"] = True
    seed["say_first"] = late
    seed["title"] = (f"Walkway grade correction · {night.isoformat()}" if corrects
                     else f"Walkway grade · {night.isoformat()} (written late)")
    # A correction whose prose is refused falls back to its two exact lines, not to the whole list of the day.
    seed["lines"] = [late, seed["say_last"]] if corrects else [late, *seed["lines"]]
    if len(json.dumps(seed, sort_keys=True, default=str)) > wf.GRADE_SEED_MAX_CHARS:
        raise SystemExit(f"{night}: the seed is over {wf.GRADE_SEED_MAX_CHARS} characters with the late note")
    trigger = wf.build_walkway_trigger("walkway_grade", seed, stream_id=STREAM)
    if corrects:
        return trigger.model_copy(update={
            "source_ref": f"{trigger.source_ref}:correction",
            "summary": f"Correction of the walkway grade for {night.isoformat()}, written on {written_on.isoformat()}."})
    return trigger.model_copy(update={
        "summary": f"Walkway grade for {night.isoformat()}, written late on {written_on.isoformat()}: "
                   "what I expected that day and what happened."})


async def send(trigger: JournalTriggerV1, bus_url: str) -> str:
    from orion.core.bus.async_service import OrionBusAsync
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    bus = OrionBusAsync(bus_url)
    await bus.connect()
    try:
        env = BaseEnvelope(kind=KIND, source=ServiceRef(name="walkway-grade-backfill", node="athena"),
                           payload=trigger.model_dump(mode="json"))
        await bus.publish(CHANNEL, env)
        return str(env.correlation_id)
    finally:
        await bus.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nights", nargs="+", type=date.fromisoformat)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--correct", action="store_true")
    args = ap.parse_args()
    if args.write and len(args.nights) != 1:
        ap.error("--write takes exactly one night")
    if args.write and not os.environ.get("ORION_BUS_URL"):
        ap.error("--write needs ORION_BUS_URL")
    if max(args.nights) > LAST_NIGHT:
        ap.error(f"only nights up to {LAST_NIGHT}: later ones also have parts of the day")
    if args.correct and set(args.nights) - set(CORRECTIONS):
        ap.error(f"--correct knows only {', '.join(str(n) for n in CORRECTIONS)}")
    for night in args.nights:
        ref, corrects = f"walkway_grade:{STREAM}:{night.isoformat()}", None
        have = read(f"SELECT entry_id, created_at, body FROM journal_entries WHERE source_ref = '{ref}'")
        if args.correct:
            if not have:
                print(f"{night}: no entry to correct")
                continue
            if CORRECTIONS[night][1] not in (have[0]["body"] or ""):
                print(f"{night}: the entry does not say '{CORRECTIONS[night][1]}', so there is nothing to correct")
                continue
            corrects = (have[0]["created_at"], read(then_sql(night, have[0]["created_at"]))[0])
            ref += ":correction"
            have = read(f"SELECT entry_id, created_at FROM journal_entries WHERE source_ref = '{ref}'")
        if have:
            print(f"{night}: already written at {have[0]['created_at']}, nothing to do")
            continue
        rows, calibration = read(rows_sql(night)), read(calibration_sql(night))
        trigger = build_trigger(night, rows, calibration, counted_at=datetime.now(timezone.utc), corrects=corrects)
        assert trigger.source_ref == ref
        seed = json.loads(trigger.prompt_seed or "{}")
        counts = {v: sum(1 for g in seed.get("graded", []) if g["verdict"] == v)
                  for v in ("confirmed", "disconfirmed", "unscored")}
        print(f"{night}: {wf.grade_seed_note(trigger)} chars={len(trigger.prompt_seed or '')} {counts}")
        print(f"  title: {seed['title']}")
        print(f"  summary: {trigger.summary}")
        for line in seed["lines"]:
            print(f"  {line[:240]}{'...' if len(line) > 240 else ''}")
        if args.write:
            print(f"  sent, correlation {asyncio.run(send(trigger, os.environ['ORION_BUS_URL']))}")
    if not args.write:
        print("dry run: nothing was sent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
