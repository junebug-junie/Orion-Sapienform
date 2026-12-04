#!/usr/bin/env python3
"""Voice mirror measurement: did Orion's voice-note choice move the replies? Read-only, weekly.

Spec: docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md, section 4. Verdict logic is pure
in ``orion/personality/voice_verdicts.py``; this script only reads rows and writes numbers.

Reads, as role ``orion_readonly`` (``ORION_READONLY_PG_DSN``; no superuser fallback):

- every mirrored voice note (``self_concept_history``, ``self:lived:lived.voice``), with its
  ``voice_habit:`` refs;
- Orion's Hub replies from 28 days before the first note to now (no cap: the baseline must stay
  readable; 180 days of replies read in about 3 s), each with its served model (the
  highest-seq ``finalize`` sighting) and its ``motor_boot`` prompt. ``cockpit_turn_sighting`` is read
  only by ``correlation_id`` through its primary key, starting from the few hundred replies; no
  scan by time or text, no ``LIKE``. The voice header is matched in Python and the prompt is dropped.
- with ``--graph``: each note's ``:LivedAnswer`` node, to check the mirrored choices against it.

Writes ``~/.orion/evals/voice_mirror/verdicts/<UTC date>.json``: aggregates only (counts, shares, p,
model names, dates). A failed run writes ``status: error`` with the error class and the last good
run's date, never ``pending``. Two failed runs in a row print a bug line; ``--file-issue`` files it.

    ORION_READONLY_PG_DSN=... python scripts/analysis/measure_voice_mirror.py [--graph] [--file-issue]

Exit 0: measured. Exit 1: the run failed (error file written).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from orion.personality.voice_habits import HABIT_NAMES, cleared_habit_names  # noqa: E402
from orion.personality.voice_mirror import VOICE_NOTE_CONCEPT_ID, parse_choice_refs  # noqa: E402
from orion.personality.voice_verdicts import (  # noqa: E402
    BASELINE_DAYS,
    MirrorResult,
    NoteVersion,
    Reply,
    as_utc,
    measure,
    note_versions_in_prompt,
    reconcile_version,
)

LIVED_ANSWER_REF = "worldview:LivedAnswer:"
FROZEN_BASELINE = _REPO / "orion" / "personality" / "voice_baseline_frozen.json"


def load_frozen() -> Optional[Dict[str, Any]]:
    """The snapshot taken before any rate reached Orion (PR #4325), or None."""
    try:
        return json.loads(FROZEN_BASELINE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

VERSIONS_SQL = """
SELECT version, created_at, evidence_refs
FROM self_concept_history
WHERE concept_id = %s AND produced_by = 'curiosity_self_inquiry'
ORDER BY created_at
"""

# Starts from the replies in the window; each sighting is fetched by correlation_id (primary key).
# The CASE checks the stage before reading raw (raw holds whole motor prompts).
REPLIES_SQL = """
SELECT h.correlation_id, h.created_at, h.response, m.served_model, b.prompt
FROM chat_history_log h
LEFT JOIN LATERAL (
  SELECT s.raw->>'fcc_served_model' AS served_model
  FROM cockpit_turn_sighting s
  WHERE s.correlation_id = h.correlation_id
    AND CASE WHEN s.stage = 'finalize' THEN s.raw->>'fcc_served_model' IS NOT NULL ELSE false END
  ORDER BY s.seq DESC
  LIMIT 1
) m ON true
LEFT JOIN LATERAL (
  SELECT s.raw->>'prompt' AS prompt
  FROM cockpit_turn_sighting s
  WHERE s.correlation_id = h.correlation_id AND s.stage = 'motor_boot'
  ORDER BY s.seq DESC
  LIMIT 1
) b ON true
WHERE h.source = 'hub_orion'
  AND h.created_at >= %s AND h.created_at < %s
  AND coalesce(btrim(h.response), '') <> ''
ORDER BY h.created_at DESC
"""


def out_dir() -> Path:
    root = Path(os.environ.get("ORION_EVALS_DIR") or (Path.home() / ".orion" / "evals"))
    return root / "voice_mirror" / "verdicts"


def _refs(raw: Any) -> List[str]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    return [str(r) for r in raw] if isinstance(raw, list) else []


def run_id_from_refs(refs: Sequence[str]) -> str:
    return next((r[len(LIVED_ANSWER_REF):] for r in refs if r.startswith(LIVED_ANSWER_REF)), "")


def versions_from_rows(rows: Sequence[Mapping[str, Any]], node_habits: Mapping[str, Mapping[str, str]]) -> List[NoteVersion]:
    """Mirrored rows -> NoteVersion; the node's choices win when the graph was read. Pure."""
    out = []
    for row in rows:
        refs = _refs(row.get("evidence_refs"))
        run_id = run_id_from_refs(refs)
        out.append(reconcile_version(
            version=int(row["version"]), run_id=run_id, created_at=row["created_at"],
            ref_choices=parse_choice_refs(refs), node_choices=node_habits.get(run_id),
        ))
    return out


def replies_from_rows(rows: Sequence[Mapping[str, Any]]) -> List[Reply]:
    """SQL rows -> Reply; the prompt is reduced to its voice-note versions here and dropped. Pure."""
    return [
        Reply(str(r["correlation_id"] or ""), as_utc(r["created_at"]), str(r["response"] or ""), r.get("served_model"),
              note_versions_in_prompt(r.get("prompt")))
        for r in rows
    ]


def window_start(versions: Sequence[Mapping[str, Any]], now: datetime) -> datetime:
    """28 days before the first note, always: cutting it would drop the baseline (review S1)."""
    first = min((as_utc(v["created_at"]) for v in versions), default=as_utc(now))
    return first - timedelta(days=BASELINE_DAYS)


def last_good(directory: Path) -> Optional[str]:
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("status") == "ok":
                return path.stem
        except (OSError, ValueError):
            continue
    return None


def consecutive_failures(directory: Path) -> int:
    n = 0
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            status = json.loads(path.read_text(encoding="utf-8")).get("status")
        except (OSError, ValueError):
            status = "error"
        if status != "error":
            break
        n += 1
    return n


def ok_report(result: MirrorResult, *, now: datetime, start: datetime, cleared: Sequence[str]) -> Dict[str, Any]:
    return {
        "status": "ok",
        "generated_at": now.isoformat(),
        "window": {"start": start.isoformat(), "end": now.isoformat()},
        "habits_cleared_for_orion": list(cleared),
        "result": result.as_dict(),
    }


def summary_lines(report: Mapping[str, Any]) -> List[str]:
    """One screen for Juniper. Numbers only."""
    if report.get("status") != "ok":
        return [f"voice mirror: ERROR {report.get('error')} on {report.get('failed_at')}; "
                f"last good {report.get('last_good_at') or 'never'}"]
    res = report["result"]
    lines = [f"voice mirror {report['generated_at'][:10]}: first note {res['first_note_at'] or 'none yet'}, "
             f"current model {res['current_model']}, cleared for Orion: {report['habits_cleared_for_orion'] or 'none'}"]
    for habit, h in res["habits"].items():
        lines.append(f"  {habit}: rate_only={h['rate_only']}")
        for v in h["verdicts"]:
            b = v.get("block") or {}
            base = v.get("baseline") or {}
            flat = " FLAT" if v.get("flat") else ""
            lines.append(f"    v{v['versions']} {v['choice']} on {v['model']}: {v['verdict']}{flat} block {v['block_index']} "
                         f"{b.get('hits')}/{b.get('n')} vs baseline {base.get('hits')}/{base.get('n')} p={v.get('p')}")
    for habit, per_model in (res.get("drift_before_note") or {}).items():
        for model, d in per_model.items():
            lines.append(f"  drift before any note ({habit}, {model}): pre-note {d['pre_note']['hits']}/"
                         f"{d['pre_note']['n']} vs frozen {d['frozen']['hits']}/{d['frozen']['n']} "
                         f"p={d['p_two_sided']}{' DRIFTED' if d['drifted'] else ''}")
    lines.append(f"  left out: {res['left_out']}; version errors: {res['version_errors'] or 'none'}")
    return lines


def file_bug_issue(report: Mapping[str, Any], path: Path) -> None:
    """File one bug issue and put it on the board. Skips when an open one already exists."""
    title = "voice mirror measurement failed 2 runs in a row"
    found = subprocess.run(["gh", "issue", "list", "--state", "open", "--search", f'"{title}" in:title',
                            "--json", "number", "-q", ".[].number"], capture_output=True, text=True, check=False)
    if found.stdout.strip():
        return
    made = subprocess.run(["gh", "issue", "create", "--label", "bug", "--label", "area:self-model", "--title", title,
                           "--body", f"Latest: {report['error']} on {report['failed_at']}; last good "
                           f"{report['last_good_at'] or 'never'}. File: {path}. Fixed when a run writes "
                           "status ok."], capture_output=True, text=True, check=False)
    url = made.stdout.strip().splitlines()[-1] if made.stdout.strip() else ""
    if url.startswith("https://"):
        subprocess.run(["gh", "project", "item-add", "1", "--owner", "junebug-junie", "--url", url], check=False)


def _read(dsn: str, now: datetime) -> tuple[list, list, datetime]:
    from orion.db_readonly import open_readonly_connection

    conn = open_readonly_connection(dsn, connect_timeout=10, statement_timeout_ms=600_000)
    if conn is None:
        raise RuntimeError("readonly_session_unconfirmed")
    try:
        with conn.cursor() as cur:
            cur.execute(VERSIONS_SQL, (VOICE_NOTE_CONCEPT_ID,))
            cols = [d[0] for d in cur.description]
            versions = [dict(zip(cols, r)) for r in cur.fetchall()]
            start = window_start(versions, now)
            cur.execute(REPLIES_SQL, (start, now))
            cols = [d[0] for d in cur.description]
            replies = replies_from_rows([dict(zip(cols, r)) for r in cur.fetchall()])
    finally:
        conn.close()
    return versions, replies, start


def _node_habits(run_ids: Sequence[str], args) -> Dict[str, Dict[str, str]]:
    from orion.curiosity.self_inquiry import read_lived_answer
    from orion.curiosity.worldview import WorldviewReader

    reader = WorldviewReader(host=args.graph_host, port=args.graph_port, graph_name=args.graph_name)
    out = {}
    for rid in run_ids:
        if rid:
            answer = read_lived_answer(reader, rid)
            if answer is not None:
                out[rid] = dict(answer.habits)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--graph", action="store_true", help="check mirrored choices against the :LivedAnswer nodes")
    ap.add_argument("--graph-host", default=os.environ.get("HUB_CURIOSITY_GRAPH_HOST", "127.0.0.1"))
    ap.add_argument("--graph-port", type=int, default=int(os.environ.get("HUB_CURIOSITY_GRAPH_PORT", "6380")))
    ap.add_argument("--graph-name", default=os.environ.get("HUB_CURIOSITY_GRAPH_NAME", "orion_self"))
    ap.add_argument("--file-issue", action="store_true", help="file a bug issue after two failed runs in a row")
    args = ap.parse_args(argv)

    from orion.db_readonly import READONLY_DSN_ENV, readonly_dsn

    now = datetime.now(timezone.utc)
    directory = out_dir()
    path = directory / f"{now.date().isoformat()}.json"
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:  # nowhere to write the error file: say so on stdout, exit 1
        print(f"voice mirror: ERROR cannot create {directory}: {type(exc).__name__}")
        return 1
    try:
        dsn = readonly_dsn()
        if not dsn:
            raise RuntimeError(f"{READONLY_DSN_ENV}_unset")
        version_rows, replies, start = _read(dsn, now)
        node = {}
        if args.graph:
            node = _node_habits([run_id_from_refs(_refs(r.get("evidence_refs"))) for r in version_rows], args)
        result = measure(versions_from_rows(version_rows, node), replies, habits=HABIT_NAMES, frozen=load_frozen())
        report = ok_report(result, now=now, start=start, cleared=cleared_habit_names())
    except Exception as exc:  # noqa: BLE001 -- a failed run is written, never silent
        report = {
            "status": "error",
            "error": type(exc).__name__ if not isinstance(exc, RuntimeError) else str(exc)[:64],
            "failed_at": now.date().isoformat(),
            "last_good_at": last_good(directory),
        }
        path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        failures = consecutive_failures(directory)
        print("\n".join(summary_lines(report)))
        if failures >= 2:
            print(f"BUG: {failures} failed voice-mirror runs in a row")
            if args.file_issue and failures == 2:  # once per failure streak, not every week after
                file_bug_issue(report, path)
        return 1
    path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print("\n".join(summary_lines(report)))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
