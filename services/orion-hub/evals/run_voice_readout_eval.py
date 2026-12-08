#!/usr/bin/env python3
"""Voice mirror readout eval: what Orion is shown before writing a voice note.

Spec: docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md (section 2, acceptance 4 and 8).
Checks, for each scenario:

- every shown habit's rate appears with its n;
- the readout has no imperative toward lower numbers, no target, no "should";
- no reply text appears in the readout;
- the stored constants (what the decision row keeps) are aggregates only: no string over 64 chars.

Scenarios: fixed fixtures (default, offline, deterministic), or ``--live``: Orion's real Hub replies of
the last 28 days, read-only (orion.db_readonly), with the habits that cleared the blind label check.
Live mode prints the readout and writes the aggregates to
``~/.orion/evals/voice_mirror/readout_eval_<utc>.json`` (numbers only).

    python services/orion-hub/evals/run_voice_readout_eval.py [--live]

Exit 0: every check passed. Exit 1: a check failed. Exit 2: live mode could not read the database.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, List, Sequence

_REPO = Path(__file__).resolve().parents[3]
_HUB = Path(__file__).resolve().parents[1]
for p in (str(_REPO), str(_HUB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.curiosity.self_inquiry_prompt import _voice_readout_section  # noqa: E402
from orion.personality.voice_habits import HABITS_BY_NAME, cleared_habit_names  # noqa: E402
from orion.personality.voice_mirror import (  # noqa: E402
    READOUT_WINDOW_DAYS,
    ReplyRow,
    VoiceReadout,
    build_readout,
    failed_readout,
)

IMPERATIVE_RE = re.compile(
    r"\b(should|must|ought|reduce|lower|fewer|less often|avoid|target|goal|aim to|try to|"
    r"cut (?:down|back)|too (?:many|much|often)|better)\b",
    re.IGNORECASE,
)
MAX_TEXT = 64

_FIX_A = "That is a choice, not a rule, and it holds for now. " * 6
_FIX_B = "The cache was cold after the restart today, and it warmed up. " * 5


def fixture_scenarios() -> List[tuple[str, VoiceReadout, List[str]]]:
    rows = [ReplyRow(f"f{i}", _FIX_A if i % 4 else _FIX_B, "flash") for i in range(40)]
    rows += [ReplyRow("q1", _FIX_A, "qwen"), ReplyRow("s1", _FIX_A, "<synthetic>"), ReplyRow("n1", _FIX_A, None)]
    texts = [_FIX_A, _FIX_B]
    return [
        ("first_note", build_readout(rows, shown_habits=["contrast_not"], choices={}), texts),
        ("chose_stop", build_readout(rows, shown_habits=["contrast_not"], choices={"contrast_not": "stop"}), texts),
        ("no_cleared_habit", build_readout(rows, shown_habits=[], choices={}), texts),
        ("empty_window", build_readout([], shown_habits=["contrast_not"], choices={}), texts),
        ("failed_read", failed_readout("TimeoutError", choices={}, failed_at="2026-12-09",
                                       last_good_at="2026-12-02"), texts),
    ]


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def check(name: str, readout: VoiceReadout, reply_texts: Sequence[str]) -> List[str]:
    """Failures for one scenario (empty when it passes)."""
    text = "\n".join(_voice_readout_section(readout))
    fails: List[str] = []
    m = IMPERATIVE_RE.search(text)
    if m:
        fails.append(f"{name}: imperative or target word {m.group(0)!r}")
    for reply in reply_texts:
        probe = reply.strip()[:40]
        if probe and probe in text:
            fails.append(f"{name}: reply text appears in the readout")
            break
    rates = readout.rates or {}
    n = rates.get("n")
    for habit in readout.shown_habits:
        count = (rates.get("counts") or {}).get(habit)
        if f"in {count} of {n} replies" not in text:
            fails.append(f"{name}: {habit} rate with n missing")
        if HABITS_BY_NAME[habit].readout_label not in text:
            fails.append(f"{name}: {habit} plain-word label missing")
    if readout.error and "The measurement failed" not in text:
        fails.append(f"{name}: error not shown in plain words")
    if not text.rstrip().endswith("You may keep any of these. Write what you choose."):
        fails.append(f"{name}: closing line missing")
    for value in _strings(readout.as_constants()):
        if len(value) > MAX_TEXT:
            fails.append(f"{name}: constants hold {len(value)} chars of text")
    return fails


def _live_readout() -> tuple[VoiceReadout, List[str]]:
    from orion.db_readonly import open_readonly_connection, readonly_dsn
    from scripts.voice_readout import READOUT_SQL

    dsn = readonly_dsn()  # orion_readonly only (ORION_READONLY_PG_DSN); no superuser fallback
    if not dsn:
        raise SystemExit(2)
    conn = open_readonly_connection(dsn, connect_timeout=10, statement_timeout_ms=120_000)
    if conn is None:
        raise SystemExit(2)
    # Match voice_readout.py: chat_history_log.created_at is timestamp without
    # time zone; bind naive UTC wall times (psycopg under a non-UTC session
    # TimeZone would otherwise shift the window silently).
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    try:
        with conn.cursor() as cur:
            cur.execute(READOUT_SQL.replace("$1", "%s").replace("$2", "%s"),
                        (now - timedelta(days=READOUT_WINDOW_DAYS), now))
            rows = cur.fetchall()
    finally:
        conn.close()
    replies = [ReplyRow(str(r[0] or ""), str(r[1] or ""), r[2], r[3]) for r in rows]
    readout = build_readout(replies, shown_habits=cleared_habit_names(), choices={})
    return readout, [r.response for r in replies]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live", action="store_true", help="read Orion's real replies (read-only)")
    args = ap.parse_args(argv)
    if args.live:
        try:
            readout, texts = _live_readout()
        except SystemExit:
            print("UNKNOWN: could not open a confirmed read-only DB session", file=sys.stderr)
            return 2
        scenarios = [("live", readout, texts)]
    else:
        scenarios = fixture_scenarios()
    failures: List[str] = []
    for name, readout, texts in scenarios:
        failures += check(name, readout, texts)
        if args.live:
            print("\n".join(_voice_readout_section(readout)))
    print(f"voice readout eval: {len(scenarios)} scenarios, {len(failures)} failures")
    for f in failures:
        print("  FAIL", f)
    if args.live:
        out_dir = Path.home() / ".orion" / "evals" / "voice_mirror"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = out_dir / f"readout_eval_{stamp}.json"
        out.write_text(json.dumps({"constants": scenarios[0][1].as_constants(), "failures": failures}, indent=1))
        print(f"wrote {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
