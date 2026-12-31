#!/usr/bin/env python3
"""Write one lost nightly walkway grade into Orion's journal (issue #6057).

    python3 scripts/backfill_walkway_grade_nights.py 2026-12-21 2026-12-22      # dry run: reads, sends nothing
    python3 scripts/backfill_walkway_grade_nights.py 2026-12-21 --write         # sends one night, then verifies its act
    python3 scripts/backfill_walkway_grade_nights.py 2026-12-29 --check         # read back entry + act, sends nothing
    python3 scripts/backfill_walkway_grade_nights.py 2026-12-29 --correct       # dry run of a correction beside an entry

Who can run it: reads go as role orion_readonly, over TCP when ORION_CURIOSITY_PG_DSN is set, otherwise through
the container door of scripts/orion_sql_read.py; both use its query guard. --write also needs ORION_BUS_URL. The
DSN is never printed: when psql refuses, the run prints psql's words, not the command it ran.

The scheduler never reopens a closed night. This builds the night with the real builder and sends the trigger that
orion-actions already accepts (orion:actions:trigger:journal.v1, already in the bus catalog -- its producer_services
list admits any name, and catalog enforcement is client-side and off here): it composes, checks the numbers and
writes the entry. The envelope's source name never reaches the act row -- every journal act is recorded as actor
``actions.journal`` (services/orion-actions/app/act_emit.py). A backfill ENTRY is told apart from a nightly one by
``source_kind='manual'``: the entry keeps the trigger's source_kind (orion/journaler/worker.py build_write_payload),
nightly runs send ``scheduler``, this sends ``manual``. The ACT is told apart only by ``written_late`` on its
outcome note, which the deployed consumer must add -- so --write refuses to send at all until ``consumer_may_mark``
says that marker exists, and then reads its own act back by entry_id / correlation id. The consumer writes the
entry before this script can read anything -- a NOT MARKED exit 1 does not undo it. So the order is fixed: #6078
live first, then the nights.

- The night is graded as it was stated then, and the entry says so: unnamed cars included, no parts of the day.
- Hit rates count the 14 days up to that night, not up to today.
- The entry says it is written late. ``created_at`` stays the true writing time.
- Only nights up to 2026-12-29: a later one also has parts of the day, which this does not read.
- ``--correct`` writes a second entry about a night in ``CORRECTIONS``, under ``<source_ref>:correction``. It never
  edits the first one, and is refused when there is no first one or a correction already stands. One night then has
  two entries: ``dig days`` files both under the night they are about and says the first one is corrected; recall
  sees two separate entries.
- A night that already has an entry is refused. A scheduler-written entry is reported as covered, not as unmarked:
  ``--check`` demands the ``written_late`` marker only on an entry this script wrote (``source_kind=manual``).
  One night per run: while this act's record is failing the self-monitor gate allows one new try per 6 hours, so
  leave the 6 hours before 05:30 UTC to the nightly run. A correction counts as a run too. Run ``--check`` after
  every --write (``--check --correct`` after a correction), and do not run the next night until it shows ``written_late`` on that act.
- Exit 0 means that night is cleared -- an entry this script wrote plus a closed act whose note carries
  ``written_late``, or a nightly entry that needs nothing. Exit 1 means it is not, and says which in its own word:
  ``MISSING`` (no entry AND no act stand for the night), ``NOT MARKED``, an act still open, a failed compose, or a
  --write whose entry and act never appeared. A send the consumer skipped -- self-monitor gate, journal cooldown --
  opens nothing in either lane this script reads, so it reads as MISSING, never as cleared.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "services" / "orion-actions"), str(ROOT)]

from app import act_emit, walkway_forecast as wf  # noqa: E402
from orion.journaler import JournalTriggerV1  # noqa: E402
from orion.journaler.worker import cooldown_key_for_trigger  # noqa: E402
from scripts.orion_sql_read import argv, check  # noqa: E402

STREAM, TZ = "walkway", ZoneInfo("America/Denver")
LAST_NIGHT = date(2026, 12, 29)
# What a stored entry got wrong. Orion asked for this one to be corrected beside it (thread 56a1805d332e, 2026-12-30).
# The quote must stand in the stored entry, or nothing is sent.
CORRECTIONS = {date(2026, 12, 29): ({"confirmed": 90}, "90 confirmed rows", "but 90 was every verdict together")}
CHANNEL, KIND = "orion:actions:trigger:journal.v1", "orion.actions.trigger.journal.v1"
DSN_ENV = "ORION_CURIOSITY_PG_DSN"
ACT_TABLE = "orion_scope.grammar_acts"  # the act lane this read role can open (checked live 2026-12-30)
VERIFY_WAIT_SEC, VERIFY_POLL_SEC = 900, 20
PROBE_CONTAINER = "orion-athena-actions"  # the actions container on athena, where the nightly grade runs
PROBE_FILE = "/app/app/walkway_forecast.py"  # the consumer's own builder: the marker has to be in the deployed copy


def read(query: str) -> list[dict]:
    """Rows of one read-only query, always as role orion_readonly and behind the one-statement guard (``check``).

    Over TCP when ``ORION_CURIOSITY_PG_DSN`` is set (a session denied docker), otherwise through the same
    container door as scripts/orion_sql_read.py (a coding session has no DSN in its shell)."""
    sql = check(f"SELECT coalesce(json_agg(q), '[]') FROM ({query}) q")
    dsn = os.environ.get(DSN_ENV, "").strip()
    cmd = ["psql", dsn, "-X", "-q", "-v", "ON_ERROR_STOP=1", "-At", "-c", "SET statement_timeout = '60s'",
           "-c", "BEGIN READ ONLY", "-c", sql, "-c", "ROLLBACK"] if dsn else argv(sql)
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=True).stdout
    except subprocess.CalledProcessError as exc:
        # the command line is held back on purpose: it can carry the DSN; psql's own words are enough
        raise SystemExit(f"psql refused the query: {(exc.stderr or '').strip()[:400]}") from None
    return json.loads(out)


def rows_sql(night: date) -> str:
    start = datetime.combine(night, dtime.min, tzinfo=TZ)
    end = datetime.combine(night + timedelta(days=1), dtime.min, tzinfo=TZ)
    return (f"SELECT {wf._EXPECTATION_COLUMNS} FROM vision_percept_expectation WHERE stream_id = '{STREAM}' "
            f"AND window_start >= '{start.isoformat()}' AND window_start < '{end.isoformat()}' ORDER BY window_start")


def calibration_sql(night: date) -> str:
    end = datetime.combine(night + timedelta(days=1), dtime.min, tzinfo=TZ)
    start = end - timedelta(days=wf.CALIBRATION_LOOKBACK_DAYS)
    return ("SELECT subject_key, max(subject_label) AS subject_label, count(*) FILTER (WHERE status = 'met') AS met, "
            "count(*) FILTER (WHERE status = 'missed') AS missed, "
            "count(*) FILTER (WHERE status = 'unscorable') AS unscorable FROM vision_percept_expectation "
            f"WHERE stream_id = '{STREAM}' AND status IN ('met', 'missed', 'unscorable') "
            f"AND window_start >= '{start.isoformat()}' AND window_start < '{end.isoformat()}' "
            "GROUP BY subject_key ORDER BY subject_key")


def then_sql(night: date, written_at: str) -> str:
    """How the night stood when its first entry was written."""
    counts = ", ".join(f"count(*) FILTER (WHERE status = '{s}' AND scored_at <= '{_ts(written_at)}') AS {w}"
                       for s, w in wf.VERDICT_BY_STATUS.items())
    counts += f", count(*) FILTER (WHERE scored_at IS NULL OR scored_at > '{_ts(written_at)}') AS \"not scored yet\""
    return f"SELECT {counts} FROM ({rows_sql(night).replace(wf._EXPECTATION_COLUMNS, 'status, window_start, scored_at', 1)}) n"


def _safe(value: str) -> str:
    """The value, or SystemExit: everything interpolated into the read-back SQL is a source_ref, a uuid or
    an iso timestamp -- anything else came from somewhere other than this script, and is not interpolated."""
    if not re.fullmatch(r"[0-9A-Za-z_:.+-]{1,160}", value):
        raise SystemExit(f"refusing to put {value!r} in a query: characters a ref, uuid or timestamp cannot have")
    return value


def _ts(value: str) -> str:
    """A timestamp read back from Postgres, checked against its own shape (or SystemExit). ``read`` goes through
    json_agg, which gives ``2026-12-30T05:31:33.202745+00:00``; a bare psql column has a space instead of the T."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d{1,6})?([+-]\d{2}(:\d{2})?)?", value):
        raise SystemExit(f"refusing to put {value!r} in a query: not the shape Postgres prints for a timestamp")
    return value


def _seed_chars(seed: dict) -> int:
    """The seed's size in the same measure the builder bounds it by (json, keys sorted)."""
    return len(json.dumps(seed, sort_keys=True, default=str))


def _fit_to_cap(seed: dict, night: date, cap: int) -> bool:
    """Fit the seed to ``cap`` by giving up this script's own lines -- and only those.

    Called right after the two lines are prepended, so ``seed["lines"]`` is ``[late, rules, ...]``. The builder
    already returns its seed inside ``GRADE_SEED_MAX_CHARS``, so these two land on top of a fitted seed and the
    heaviest night can cross here (2026-12-27 measured 37,843 of 40,000 against main's builder with neither line).
    The rules line gives first: "written late" is the part that has to be said. Running the builder's own trim
    ladder a second time is not the fallback -- past its last tier the seed holds no per-row detail left to
    re-fit, so re-bounding would drop the night's numbers instead of my caveat. If even the late note cannot fit,
    the night cannot be graded here at all, and that is said with both numbers.
    """
    with_rules = _seed_chars(seed)
    if with_rules <= cap:
        return False
    seed["lines"] = [seed["lines"][0], *seed["lines"][2:]]
    print(f"  {night}: the seed with the rules line is {with_rules} chars, over the {cap}-char cap -- the rules "
          "line was dropped to fit; the entry still says it is written late.")
    if _seed_chars(seed) > cap:
        raise SystemExit(f"{night}: the built seed with only the late note is still {_seed_chars(seed)} chars, over "
                         f"the {cap}-char cap -- nothing is left here to trim, so this script cannot grade that night")
    return True


def _entry_sql(ref: str) -> str:
    return f"SELECT entry_id, created_at, source_kind, body FROM journal_entries WHERE source_ref = '{_safe(ref)}'"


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
        late = (f"This corrects the entry for {night.isoformat()}, written on {first_at:%Y-%m-%d at %H:%M}. "
                f"It said '{CORRECTIONS[night][1]}', {CORRECTIONS[night][2]}. "
                "When it was written: " + ", ".join(f"{n} {w}" for w, n in then.items()) + ".")
        seed["correction"], seed["misstated"], seed["totals_when_written"] = True, CORRECTIONS[night][0], then
    else:
        late = (f"This entry is written late, on {written_on.isoformat()}. "
                f"The entry for {night.isoformat()} failed that night and was never written.")
    rules = (f"Rules in force that night: every sighting counted, cars I had no name for included; "
             f"no parts-of-the-day block, because no part-of-the-day expectation existed before {LAST_NIGHT.isoformat()}.")
    seed["written_late"] = True
    seed["say_first"] = late
    seed["title"] = (f"Walkway grade correction · {night.isoformat()}" if corrects
                     else f"Walkway grade · {night.isoformat()} (written late)")
    if corrects:
        # A correction whose prose is refused falls back to its two exact lines, not to the whole list of the day.
        seed["lines"] = [late, seed["say_last"]]
        if _seed_chars(seed) > wf.GRADE_SEED_MAX_CHARS:
            raise SystemExit(f"{night}: the correction's seed is over {wf.GRADE_SEED_MAX_CHARS} chars, nothing is sent")
    else:
        seed["lines"] = [late, rules, *seed["lines"]]
        _fit_to_cap(seed, night, wf.GRADE_SEED_MAX_CHARS)
    trigger = wf.build_walkway_trigger("walkway_grade", seed, stream_id=STREAM)
    # The entry keeps the trigger's source_kind, and build_walkway_trigger hard-codes "scheduler" — so both
    # copies here restamp it "manual" (a legal JournalSourceKind). That is the structural mark: nightly
    # entries read source_kind=scheduler, anything this script writes reads manual.
    if corrects:
        return trigger.model_copy(update={
            "source_kind": "manual",
            "source_ref": f"{trigger.source_ref}:correction",
            "summary": f"Correction of the walkway grade for {night.isoformat()}, written on {written_on.isoformat()}."})
    return trigger.model_copy(update={
        "source_kind": "manual",
        "summary": f"Walkway grade for {night.isoformat()}, written late on {written_on.isoformat()}: "
                   "what I expected that day and what happened."})


async def send(trigger: JournalTriggerV1, bus_url: str) -> str:
    from orion.core.bus.async_service import OrionBusAsync
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    bus = OrionBusAsync(bus_url)
    await bus.connect()
    try:
        # The channel's catalog entry already admits any producer name (producer_services contains "*",
        # orion/bus/channels.yaml) and this client enforces the catalog only when ORION_BUS_ENFORCE_CATALOG
        # is set (it is not). The name below is descriptive: no journal act records the envelope's source.
        env = BaseEnvelope(kind=KIND, source=ServiceRef(name="walkway-grade-backfill", node="athena"),
                           payload=trigger.model_dump(mode="json"))
        await bus.publish(CHANNEL, env)
        return str(env.correlation_id)
    finally:
        await bus.close()


def consumer_may_mark() -> None:
    """Refuse to send at all until the deployed consumer can mark a late act (SystemExit otherwise).

    Either read clears it:
    - the record already holds a walkway-grade act with a written_late note -- the consumer deployed then
      adds the marker, so a send now lands marked;
    - docker cp pulls the consumer's own builder out of the running container and the marker string is in
      that deployed file (#6078 live).
    Neither widens a door: docker cp goes through the same container door the docker-door reads already use
    (docker exec is the denied one), and the record probe is the same TCP read as every query here. Both
    probes FAILED on 2026-12-30 (no marked act; no marker in the deployed file), so --write refuses today.
    """
    marked = read(f"SELECT act_id FROM {ACT_TABLE} WHERE object_ref = 'journal_trigger:walkway_grade' "
                  "AND outcome_note LIKE '%written_late%' ORDER BY opened_at DESC LIMIT 1")
    if marked:
        print(f"  pre-check: {ACT_TABLE} already holds a marked walkway act ({marked[0]['act_id']}) -- the consumer marks")
        return
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "walkway_forecast.py"
        try:
            subprocess.run(["docker", "cp", f"{PROBE_CONTAINER}:{PROBE_FILE}", str(dst)],
                           capture_output=True, text=True, timeout=60, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
            why = exc.stderr.strip()[:200] if isinstance(exc, subprocess.CalledProcessError) else str(exc)
            raise SystemExit(
                f"pre-check: no written_late act stands in {ACT_TABLE}, and the deployed {PROBE_FILE} cannot be read "
                f"from {PROBE_CONTAINER} ({why}). Refusing to send: if the consumer adds no marker the entry lands "
                "beside the nightly ones as a clean run, and no --check can undo that. Deploy #6078 first.") from None
        if "written_late" not in dst.read_text():
            raise SystemExit(
                f"pre-check: the deployed {PROBE_FILE} in {PROBE_CONTAINER} carries no written_late marker -- #6078 "
                "is not live. Refusing to send for the same reason: the entry would land unmarked. Deploy #6078 first.")
    print(f"  pre-check: the deployed {PROBE_FILE} contains the written_late marker")


# ------------------------------------------------------------------ read back
# Every journal act is actor actions.journal, nightly or hand-run alike, so the only thing separating a
# backfill act from a nightly one in the record is the marker on its outcome note -- which is why --write
# never trusts that its send landed, and reads the entry and its act back. The act is matched exactly: by
# the entry_id in its note once the entry is visible, and until then by ``act_corr``, the id the consumer
# derives for its act (not the envelope's own id).
# "Newest walkway act opened after I sent" is NOT a match: another night's act can open in that window
# (the nightly job fires at 05:30 UTC), and a wrong match would report someone else's marker as this send's
# verdict -- in both directions.

def _act_sql(*, entry_id: str | None = None, corr: str | None = None) -> str:
    if entry_id:
        where = f"outcome_note LIKE 'entry_id={_safe(entry_id)}%'"
    elif corr:
        where = f"correlation_id = '{_safe(corr)}'"
    else:
        raise SystemExit("_act_sql needs an entry_id or the send's correlation id: the bare walkway-grade lane "
                         "holds every night, and matching its newest row can report another night's act")
    return (f"SELECT act_id, outcome_value, coalesce(outcome_note, '') AS outcome_note, opened_at, closed_at "
            f"FROM {ACT_TABLE} WHERE object_ref = 'journal_trigger:walkway_grade' AND {where} "
            "ORDER BY opened_at DESC LIMIT 1")


def act_corr(trigger: JournalTriggerV1, sent: str) -> str:
    """The correlation id on the act of this send: the consumer's own derivation (``_dispatch_journal_attempt``)."""
    return act_emit.compose_correlation_id(cooldown_key_for_trigger(trigger), sent)


# What it means when neither lane holds a trace of a send. All three paths return from ``_dispatch_journal_attempt``
# (services/orion-actions/app/main.py, read at head f066f40df6) BEFORE the act is opened, and publish only a bus
# audit envelope -- so a send that took one of them leaves no ``journal_entries`` row and no act to match. The knobs
# were read live off the running container on 2026-12-30: SELF_MONITOR_ACT_GATE_ENABLED=true,
# ACTIONS_JOURNALING_COOLDOWN_SECONDS=21600.
NO_ACT_CAUSES = (
    "self_monitor gate refused: this act's record is failing (audit reason TRACK_RECORD_FAILING_REASON), and the "
    "gate admits one new try per 6 h -- retry after the window, not now",
    "journal cooldown: journal_deduper.try_acquire is still held (ACTIONS_JOURNALING_COOLDOWN_SECONDS = 21,600 s), "
    "so the trigger was dropped -- retry after 6 h",
    "journaling disabled: actions_journaling_enabled is off, so no trigger composes at all",
)


def _no_act_causes() -> None:
    print("    NO ACT: the consumer took a skip path, which opens nothing in either lane this script can read. "
          "It cannot tell which one from Postgres -- a skip is recorded only as a bus audit envelope and in the "
          "container's own log. The candidates, and what each costs before a retry can land:")
    for cause in NO_ACT_CAUSES:
        print(f"      - {cause}")


def _report_entry(night: date, ref: str, entry: dict, act: dict | None) -> int:
    if entry:
        print(f"  entry {entry['entry_id']} written {entry['created_at']} (source_kind={entry.get('source_kind', '?')})")
    else:
        print(f"  {ref}: no entry")
    if entry and str(entry.get("source_kind", "")) == "scheduler":
        # The nightly scheduler wrote this entry, and its act note carries no marker by design. Demanding
        # one here would tell the operator to stop the backfill on a night that needs nothing.
        if act:
            print(f"  act {act['act_id']} outcome={act['outcome_value']}")
            print(f"    act note: {act['outcome_note'][:200]}")
        print("    nightly entry: the written_late marker does not apply to it -- this night needs no backfill")
        return 0
    if not act:
        if entry:
            print("    its act is not visible: cannot confirm it is marked -- do not run the next night until "
                  "--check clears this one")
            return 1
        # The night is not covered and nothing was started for it. This is where a send the consumer skipped
        # lands, and it is NOT a cleared night: exit 0 here is the reading my runbook would walk past.
        print(f"    MISSING: nothing stands for this night -- no journal_entries row for {ref} and no walkway act "
              "for it. It is not cleared, and the next night must not run until --check shows an entry and its "
              "marked act.")
        print("    An act that failed before it wrote an entry cannot be found from here: only the --write run that "
              "sent it knows its id.")
        _no_act_causes()
        return 1
    if not act["closed_at"]:
        print(f"    act {act['act_id']} is still open: check later with --check before running any other night")
        return 1
    print(f"  act {act['act_id']} outcome={act['outcome_value']}")
    print(f"    act note: {act['outcome_note'][:200]}")
    if str(act["outcome_value"]) != "1":
        print("    the compose failed: see the note above; the self-monitor gate allows one retry per 6 h")
        return 1
    if "written_late" not in act["outcome_note"]:
        print("    NOT MARKED: the deployed consumer adds no written_late marker (#6078 not live). This entry reads "
              "beside the nightly ones as a clean run. Do not run the remaining nights until it is deployed.")
        return 1
    print("    marked written_late: this night is safe in the record")
    return 0


def check_night(night: date, *, correction: bool = False) -> int:
    """Read back what stands for one night, sending nothing. ``correction``: its correction has to stand too."""
    ref, rc = f"walkway_grade:{STREAM}:{night.isoformat()}", 0
    for candidate in (ref, f"{ref}:correction"):
        entry = read(_entry_sql(candidate))
        if not entry and candidate != ref and not correction:
            continue
        act = read(_act_sql(entry_id=entry[0]["entry_id"])) if entry else []
        rc = max(rc, _report_entry(night, candidate, entry[0] if entry else {}, act[0] if act else None))
    return rc


def verify_write(night: date, ref: str, *, corr: str, wait_sec: int) -> int:
    """After a send: wait for the entry and its act, then report as --check does.

    Matched by the entry_id in the act note once the entry is visible; until then by ``corr``, from
    ``act_corr``. No time window is involved, so a concurrent nightly act cannot
    be read as this send's act (or the other way round).

    A timeout says which of three states it found -- an act still open, an entry with no act, or MISSING (nothing
    at all, which is what a skipped send leaves). All three exit 1; only the last one names the skip causes.
    """
    deadline = time.monotonic() + wait_sec
    print(f"  reading the entry and its act back (up to {wait_sec}s)...")
    while True:
        entry = read(_entry_sql(ref))
        act = read(_act_sql(entry_id=entry[0]["entry_id"] if entry else None, corr=None if entry else corr))
        if act and act[0]["closed_at"] and (entry or str(act[0]["outcome_value"]) != "1"):
            return _report_entry(night, ref, entry[0] if entry else {}, act[0] if act else None)
        if time.monotonic() >= deadline:
            # Three different states, and they get different words: "still not closed" is only true of an act that
            # exists, and saying it when nothing was ever opened reads like a slow consumer instead of a refusal.
            if act:
                print(f"  the act is open and still not closed after {wait_sec}s: check later with --check {night} "
                      "before running any other night")
                return 1
            if entry:
                print(f"  the entry is in the record but its act is not, after {wait_sec}s: check later with "
                      f"--check {night} before running any other night")
                return 1
            print(f"  after {wait_sec}s nothing stands for this send: no journal_entries row for {ref}, and no act "
                  f"carrying the id this send's act would have ({corr}).")
            _no_act_causes()
            print(f"  MISSING: {night} is not cleared -- do not run the next night until --check clears it")
            return 1
        time.sleep(VERIFY_POLL_SEC)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nights", nargs="+", type=date.fromisoformat)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--correct", action="store_true")
    ap.add_argument("--check", action="store_true", help="read back entry + act; sends nothing, needs no bus")
    ap.add_argument("--wait", type=int, default=VERIFY_WAIT_SEC, help="seconds to wait for the act after --write")
    args = ap.parse_args()
    if args.check and args.write:
        ap.error("--check sends nothing; run it without --write")
    if args.write and len(args.nights) != 1:
        ap.error("--write takes exactly one night")
    if args.write and not os.environ.get("ORION_BUS_URL"):
        ap.error("--write needs ORION_BUS_URL")
    if max(args.nights) > LAST_NIGHT:
        ap.error(f"only nights up to {LAST_NIGHT}: later ones also have parts of the day")
    if args.correct and set(args.nights) - set(CORRECTIONS):
        ap.error(f"--correct knows only {', '.join(str(n) for n in CORRECTIONS)}")
    rc = 0
    for night in args.nights:
        if args.check:
            rc = max(rc, check_night(night, correction=args.correct))
            continue
        ref, corrects = f"walkway_grade:{STREAM}:{night.isoformat()}", None
        have = read(_entry_sql(ref))
        if args.correct:
            if not have:
                print(f"{night}: no entry to correct")
                continue
            if CORRECTIONS[night][1] not in (have[0].get("body") or ""):
                print(f"{night}: the entry does not say '{CORRECTIONS[night][1]}', so there is nothing to correct")
                continue
            corrects = (have[0]["created_at"], read(then_sql(night, have[0]["created_at"]))[0])
            ref += ":correction"
            have = read(_entry_sql(ref))
        if have:
            wrote = "the nightly entry" if str(have[0].get("source_kind", "")) == "scheduler" else "a backfill entry"
            print(f"{night}: already has {wrote} at {have[0]['created_at']}, nothing to do")
            continue
        rows, calibration = read(rows_sql(night)), read(calibration_sql(night))
        trigger = build_trigger(night, rows, calibration, counted_at=datetime.now(timezone.utc), corrects=corrects)
        assert trigger.source_ref == ref
        seed = json.loads(trigger.prompt_seed or "{}")
        counts = {v: sum(1 for g in seed.get("graded", []) if g["verdict"] == v)
                  for v in ("confirmed", "disconfirmed", "unscored")}
        print(f"{night}: {wf.grade_seed_note(trigger)} chars={len(trigger.prompt_seed or '')}/"
              f"{wf.GRADE_SEED_MAX_CHARS} {counts}")
        print(f"  title: {seed['title']}")
        print(f"  summary: {trigger.summary}")
        for line in seed["lines"]:
            print(f"  {line[:240]}{'...' if len(line) > 240 else ''}")
        if args.write:
            consumer_may_mark()  # refuses to send at all if the deployed consumer cannot mark the act
            print("  sending now: the entry lands before this script can check it, and a NOT MARKED exit 1 "
                  "does not undo it -- that is why the pre-check above must pass first")
            corr = asyncio.run(send(trigger, os.environ["ORION_BUS_URL"]))
            print(f"  sent, correlation {corr}")
            rc = max(rc, verify_write(night, ref, corr=act_corr(trigger, corr), wait_sec=args.wait))
            if rc:
                print(f"  STOP: {night} is not cleared in the record; do not run the next night until --check"
                      f"{' --correct' if args.correct else ''} clears it")
                return rc
    if not args.write:
        print("dry run: nothing was sent")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())