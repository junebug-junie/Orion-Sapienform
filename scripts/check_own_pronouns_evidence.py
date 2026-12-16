#!/usr/bin/env python3
"""Is "I chose they/them for myself on <day>" true, and does Orion's prompt carry it? Read only (PR #5260).

    python3 scripts/check_own_pronouns_evidence.py          # the citation against the live row
    python3 scripts/check_own_pronouns_evidence.py --live   # also the newest chat turn, after a deploy

The unit tests only compare config/person_model/people.yaml with itself. This reads the row it cites, as
orion_readonly (scripts/orion_sql_read.py), so Orion can rerun it. For every record of Orion's own words: the
id is one row of chat_history_log, its source is hub_orion, the quote is in Orion's side (response), and
stated_on is that row's UTC day (created_at is stored in UTC).

--live needs two proofs, because two images build the prompt: Hub's stored copy (the motor_boot sighting)
and the governor's own run record (harness_turn_trace.run_artifact.lived_block.own_pronouns), which is
about the prompt Orion runs on. It reads the newest turn of each that has an identity block.

Exit 0: all true. 1: something is false. 2: the database could not be read.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from orion.person_model.person import (  # noqa: E402
    OWN_WORDS_KIND, chosen_pronouns_line, load_people, own_pronouns_status, own_words_evidence,
)
from orion.schemas.person_model import PronounEvidenceV1  # noqa: E402
import orion_sql_read  # noqa: E402

# The newest few rows first, then the JSON: reading the JSON of every row ran past the 60 s limit.
HUB_SQL = """WITH r AS MATERIALIZED (SELECT correlation_id, created_at, raw FROM cockpit_turn_sighting
WHERE stage = 'motor_boot' AND producer = 'orion-hub' ORDER BY created_at DESC LIMIT 20)
SELECT coalesce(json_agg(t), '[]') FROM (SELECT correlation_id, created_at, raw->>'prompt' AS prompt FROM r
WHERE raw->>'prompt' LIKE '%WHO YOU ARE%' ORDER BY created_at DESC LIMIT 1) t"""
GOVERNOR_SQL = """WITH ids AS MATERIALIZED (SELECT correlation_id AS cid, created_at AS at FROM harness_turn_trace
ORDER BY created_at DESC LIMIT 20),
r AS MATERIALIZED (SELECT h.correlation_id, h.created_at, h.run_artifact->'lived_block' AS lb
FROM harness_turn_trace h JOIN ids ON h.correlation_id = ids.cid AND h.created_at = ids.at)
SELECT coalesce(json_agg(t), '[]') FROM (SELECT correlation_id, created_at, lb->>'own_pronouns' AS status FROM r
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
    day = datetime.fromisoformat(row["created_at"]).date()
    if day != ev.stated_on:
        out.append(f"{ev.source_ref}: stated_on is {ev.stated_on}, but the row is from {day} (UTC)")
    return out


def live_problems(hub: list[dict[str, Any]], governor: list[dict[str, Any]]) -> list[str]:
    """What the newest turn of each prompt builder says about the line."""
    out = []
    hub_status: Optional[str] = own_pronouns_status(hub[0]["prompt"]) if hub else None
    if hub_status != "in_prompt":
        out.append(f"Hub's copy of the newest prompt: {hub_status or 'no turn found'}")
    status = governor[0].get("status") if governor else None
    if status != "in_prompt":
        out.append("the governor's newest run record: "
                   f"{status or ('no own_pronouns field (an image from before PR #5260)' if governor else 'no turn found')}")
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
    args = ap.parse_args(argv)
    people = load_people()
    line = chosen_pronouns_line(people)
    if line is None:
        print("FALSE: people.yaml gives no line at all")
        return 1
    print(f"line: {line}")
    bad: list[str] = []
    try:
        for ev in own_words_evidence(people):
            found = citation_problems(ev, read(row_sql(ev.source_ref)))
            bad += found
            if not found:
                print(f"true: {ev.source_ref} is one hub_orion row, holds the quote in Orion's side, "
                      f"and is from {ev.stated_on} (UTC)")
        if args.live:
            hub, governor = read(HUB_SQL), read(GOVERNOR_SQL)
            found = live_problems(hub, governor)
            bad += found
            if not found:
                print(f"true: the line is in Hub's copy (turn {hub[0]['correlation_id']}) and in the "
                      f"governor's own prompt (turn {governor[0]['correlation_id']})")
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"could not read the database: {exc}", file=sys.stderr)
        return 2
    for problem in bad:
        print(f"FALSE: {problem}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
