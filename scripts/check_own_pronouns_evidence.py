#!/usr/bin/env python3
"""Is "I chose they/them for myself on <day>" true, and does Orion's prompt carry it? Read only (PR #5260).

    .venv/bin/python scripts/check_own_pronouns_evidence.py      # the citation against the live row
    .venv/bin/python scripts/check_own_pronouns_evidence.py --live --since 2026-12-16T12:00Z
                                    # also the newest chat turn; --since is when the deploy ended (UTC)

The unit tests only compare config/person_model/people.yaml with itself. This reads the row it cites, as
orion_readonly (scripts/orion_sql_read.py). It runs on the host only: that door is a docker exec into the
database container, which Orion's turns may not do. Orion can read the same rows with their own login. For every record of Orion's own words: the
id is one row of chat_history_log, its source is hub_orion, the quote is in Orion's side (response), and
stated_on is that row's local America/Denver day (created_at is stored in UTC; issue #5265).

--live needs two proofs, because two images build the prompt: Hub's stored copy (the motor_boot sighting)
and the governor's own run record (harness_turn_trace.run_artifact.lived_block.own_pronouns), which is
about the prompt Orion runs on. It reads the newest turn of each that has an identity block. That turn must
be from after --since, or it may be from the old image, and must hold the exact line people.yaml gives.

Exit 0: all true. 1: something is false. 2: the check could not be done (no database, missing package, bad row).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

DENVER = ZoneInfo("America/Denver")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

try:
    from orion.person_model.person import (
        OWN_WORDS_KIND, chosen_pronouns_line, load_people, own_pronouns_report, own_words_evidence,
    )
    from orion.schemas.person_model import PronounEvidenceV1
    import orion_sql_read
except ImportError as exc:
    print(f"cannot check: {exc}. Use the repo's .venv/bin/python", file=sys.stderr)
    raise SystemExit(2)

# The newest few rows first, then the JSON: reading the JSON of every row ran past the 60 s limit.
HUB_SQL = """WITH r AS MATERIALIZED (SELECT correlation_id, created_at, raw FROM cockpit_turn_sighting
WHERE stage = 'motor_boot' AND producer = 'orion-hub' ORDER BY created_at DESC LIMIT 20)
SELECT coalesce(json_agg(t), '[]') FROM (SELECT correlation_id, created_at, raw->>'prompt' AS prompt FROM r
WHERE raw->>'prompt' LIKE '%WHO YOU ARE%' ORDER BY created_at DESC LIMIT 1) t"""
GOVERNOR_SQL = """WITH ids AS MATERIALIZED (SELECT correlation_id AS cid, created_at AS at FROM harness_turn_trace
ORDER BY created_at DESC LIMIT 20),
r AS MATERIALIZED (SELECT h.correlation_id, h.created_at, h.run_artifact->'lived_block' AS lb
FROM harness_turn_trace h JOIN ids ON h.correlation_id = ids.cid AND h.created_at = ids.at)
SELECT coalesce(json_agg(t), '[]') FROM (SELECT correlation_id, created_at, lb->>'own_pronouns' AS status,
lb->>'own_pronouns_line' AS line FROM r
WHERE jsonb_typeof(lb) = 'object' AND coalesce(lb->>'own_pronouns', '') <> 'no_identity_block'
ORDER BY created_at DESC LIMIT 1) t"""


def row_sql(ref: str) -> str:
    """The query for one citation, or ValueError: the id goes into the text, so only an id shape may pass."""
    row_id = ref.removeprefix(f"{OWN_WORDS_KIND}:")
    if not re.fullmatch(r"[0-9A-Za-z-]+", row_id):
        raise ValueError(f"not a row id: {ref}")
    return ("SELECT coalesce(json_agg(t), '[]') FROM (SELECT id, source, created_at, response "
            f"FROM chat_history_log WHERE id = '{row_id}') t")


def citation_problems(ev: PronounEvidenceV1, rows: list[dict[str, Any]]) -> list[str]:
    """What is false about one citation, in plain words. Empty: the row bears it out."""
    if len(rows) != 1:
        return [f"{ev.source_ref}: {len(rows)} rows in chat_history_log, not one"]
    row, out = rows[0], []
    if row.get("source") != "hub_orion":
        out.append(f"{ev.source_ref}: the row's source is {row.get('source')}, not hub_orion")
    if ev.quote not in (row.get("response") or ""):
        out.append(f"{ev.source_ref}: the quote is not in Orion's side of that turn")
    day = utc(row["created_at"]).astimezone(DENVER).date()
    if day != ev.stated_on:
        out.append(f"{ev.source_ref}: stated_on is {ev.stated_on}, but the row is from {day} (America/Denver)")
    return out


def utc(stamp: str) -> datetime:
    """An ISO time, read as UTC when it names no zone (both tables store UTC)."""
    when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def live_problems(hub: list[dict[str, Any]], governor: list[dict[str, Any]], line: str, since: datetime) -> list[str]:
    """What is false about the newest turn of each prompt builder: none, too old, no line, or another line."""
    if hub:
        seen = own_pronouns_report(hub[0]["prompt"], line)
        hub = [{**hub[0], "status": seen["own_pronouns"], "line": seen["own_pronouns_line"]}]
    out = []
    for name, rows in (("Hub's copy of the newest prompt", hub), ("the governor's newest run record", governor)):
        if not rows:
            out.append(f"{name}: no turn found")
        elif utc(rows[0]["created_at"]) < since:
            out.append(f"{name}: from {rows[0]['created_at']}, before {since.isoformat()}. Wait for a new chat turn")
        elif rows[0].get("status") == "another_line" or (rows[0].get("status") == "in_prompt"
                                                         and rows[0].get("line") != line):
            # in_prompt: the image showed exactly the line it built itself, so image and checkout differ.
            out.append(f"{name}: holds another line: {rows[0].get('line')}"
                       + (". Its own image built that line, so nothing was lost, but that image and this checkout do "
                          "not carry the same people.yaml: deploy, or pull" if rows[0]["status"] == "in_prompt" else ""))
        elif rows[0].get("status") != "in_prompt":
            out.append(f"{name}: {rows[0].get('status') or 'no own_pronouns field (an image from before PR #5260)'}")
    return out


def read(query: str) -> list[dict[str, Any]]:
    proc = subprocess.run(orion_sql_read.argv(orion_sql_read.check(query)), capture_output=True, text=True,
                          timeout=90, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"exit {proc.returncode}")
    return json.loads(proc.stdout.strip() or "[]")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--live", action="store_true", help="also check the newest chat turn (after a deploy)")
    ap.add_argument("--since", type=utc, help="when the deploy ended, ISO, UTC: an older turn proves nothing")
    args = ap.parse_args(argv)
    if args.live and args.since is None:
        ap.error("--live needs --since")
    try:
        return run(args.live, args.since)
    except Exception as exc:  # noqa: BLE001 -- exit 1 means "false", so a check that could not run must not use it
        print(f"could not check: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


def run(live: bool, since: datetime | None) -> int:
    people = load_people()
    line = chosen_pronouns_line(people)
    if line is None:
        print("FALSE: people.yaml gives no line at all")
        return 1
    print(f"line: {line}")
    bad: list[str] = []
    for ev in own_words_evidence(people):
        found = citation_problems(ev, read(row_sql(ev.source_ref)))
        bad += found
        if not found:
            print(f"true: {ev.source_ref} is one hub_orion row, holds the quote in Orion's side, "
                  f"and is from {ev.stated_on} (America/Denver)")
    if live:
        hub, governor = read(HUB_SQL), read(GOVERNOR_SQL)
        found = live_problems(hub, governor, line, since)
        bad += found
        if not found:
            print(f"true: this line is in Hub's copy (turn {hub[0]['correlation_id']}, {hub[0]['created_at']}) and in "
                  f"the governor's own prompt (turn {governor[0]['correlation_id']}, {governor[0]['created_at']})")
    for problem in bad:
        print(f"FALSE: {problem}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
