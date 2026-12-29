#!/usr/bin/env python3
"""How the thread keeper does, from its own tables (Patch 2). Reads the database read only, asks no model.

    page        10 messages of the last 14 days where the keeper kept nothing, on a private page. Prints where it is, and nothing from it
    figures     counts: rows by outcome, saved turns that have no row at all, refusals, why moves were refused, seconds, prompts that can not be made again, and with
                --since the median time to a reply for 7 days before and after it

The page goes to ~/.orion/chat-threads/ (0700, file 0600). Run it from the repo: PYTHONPATH=. python scripts/chat_threads_report.py figures
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.memory.threads.checks import Turn
from orion.memory.threads.fold import counting
from orion.memory.threads.keeper import prompt_again, sha
from orion.memory.threads.page import nothing_page
from orion.memory.threads.private import write_private
from orion.memory.threads.source import _META, Fetch, host_fetch, is_juniper_chat, turn_from_row
from orion.schemas.chat_thread import ChatThreadV1, ThreadKeepV1, ThreadMoveV1

FOLDER = Path.home() / ".orion" / "chat-threads"
DAYS = 14
SHOW = 10
CLOCK = timedelta(days=7)

# The order is the hash of the id: the same ten each time it is asked, and nobody chose them.
NOTHING_SQL = f"""
SELECT c.correlation_id, coalesce(c.prompt, '') AS prompt, coalesce(c.response, '') AS response, c.created_at
FROM chat_thread_keep k JOIN chat_history_log c ON c.correlation_id = k.turn_id
WHERE k.outcome = 'nothing' AND k.finished_at > now() - interval '{DAYS} days'
ORDER BY md5(k.turn_id), k.turn_id LIMIT {SHOW}
"""
KEEPS_SQL = f"SELECT * FROM chat_thread_keep WHERE coalesce(finished_at, asked_at) > now() - interval '{DAYS} days' ORDER BY turn_id, read_no"
MOVES_SQL = "SELECT * FROM chat_thread_move ORDER BY seq"
THREADS_SQL = "SELECT * FROM chat_thread"
# Every prompt also holds the six turns before its own, so a few days more.
TURNS_SQL = f"""
SELECT correlation_id, coalesce(prompt, '') AS prompt, coalesce(response, '') AS response, created_at FROM chat_history_log
WHERE correlation_id IN (SELECT turn_id FROM chat_thread_keep UNION SELECT jsonb_array_elements_text(shown -> 'recent_turns') FROM chat_thread_keep WHERE shown IS NOT NULL)
UNION ALL
SELECT p.chat_correlation_id, p.message, '', p.claimed_at AT TIME ZONE 'UTC' FROM chat_turn_path p
WHERE p.chat_correlation_id IN (SELECT turn_id FROM chat_thread_keep) AND p.message IS NOT NULL
  AND NOT EXISTS (SELECT 1 FROM chat_history_log h WHERE h.id = p.chat_correlation_id)
"""
# "Nothing to keep" is a row, written after a model read the turn. A turn the keeper never came to has none. The two are told apart here, from the saved
# chat and not from the keeper's own rows. The keeper's first look goes 72 hours back, and a turn can
# take over an hour to get its row: 30 minutes for a reply, 15 to the next look, 15 for a seat.
ROWS_SQL = "SELECT min(coalesce(asked_at, finished_at)) AS first, max(coalesce(finished_at, asked_at)) AS newest FROM chat_thread_keep"
SAVED_SQL = f"""
SELECT {_META}, coalesce(btrim(prompt), '') <> '' AS has_prompt, EXISTS (SELECT 1 FROM chat_thread_keep k WHERE k.turn_id = c.correlation_id) AS has_row
FROM chat_history_log c WHERE correlation_id IS NOT NULL AND coalesce(btrim(prompt), '') || coalesce(btrim(response), '') <> ''
  AND created_at >= '{{start}}' AND created_at < (now() AT TIME ZONE 'UTC') - interval '75 minutes'
"""
# From when the Hub took her message to when the reply reached her page.
REPLIES_SQL = """
SELECT claimed_at, extract(epoch FROM shown_at - claimed_at) AS seconds FROM chat_turn_path
WHERE shown_at IS NOT NULL AND claimed_at >= '{start}' AND claimed_at < '{end}'
"""


def page(fetch: Fetch, folder: Path = FOLDER) -> dict[str, Any]:
    turns = [turn_from_row(r) for r in fetch(NOTHING_SQL)]
    if not turns:
        return {"page": None, "messages": 0, "why": f"no message of the last {DAYS} days was read and gave nothing"}
    return {"page": str(write_private(folder / "nothing.html", nothing_page(turns), folder)), "messages": len(turns)}


def can_be_made_again(keep: ThreadKeepV1, turns: Mapping[str, Turn], moves: Iterable[ThreadMoveV1], threads: Iterable[ChatThreadV1]) -> bool:
    try:
        return sha(prompt_again(keep, turns, moves, threads)) == keep.input_sha256
    except (KeyError, ValueError):      # a turn or a thread is gone
        return False


def saved_turns(fetch: Fetch) -> dict[str, Any]:
    """How many of her saved turns the keeper never came to. With no row anywhere it never ran, and then that is all of them."""
    [rows] = fetch(ROWS_SQL)
    start = datetime.now(timezone.utc) - timedelta(days=DAYS)
    if rows["first"]:
        start = max(start, _at(rows["first"]) - timedelta(hours=72))
    hers = [r for r in fetch(SAVED_SQL.format(start=start.astimezone(timezone.utc).replace(tzinfo=None).isoformat())) if is_juniper_chat(r)]
    return {"counted_from": start.isoformat(timespec="minutes"), "turns": len(hers), "with_no_row": sum(not r["has_row"] for r in hers),
            "newest_row": _at(rows["newest"]).isoformat(timespec="minutes") if rows["newest"] else None}


def figures(fetch: Fetch, since: datetime | None = None) -> dict[str, Any]:
    keeps = [ThreadKeepV1.model_validate(r) for r in fetch(KEEPS_SQL)]
    asked = [k for k in keeps if k.finished_at and k.outcome != "missed"]
    moves, threads = [ThreadMoveV1.model_validate(r) for r in fetch(MOVES_SQL)], [ChatThreadV1.model_validate(r) for r in fetch(THREADS_SQL)]
    # What Orion made of the keeper's work. A mistake that nobody noticed is not in here, so few corrections is not the same as right.
    mine = {m.move_id for m in moves if m.made_by == "keeper"}
    taken_out, stood_by = ({m.responds_to for m in counting(moves) if m.made_by == "orion" and m.kind in kinds} for kinds in (("cut", "split"), ("stands",)))
    turns = {t.turn_id: t for t in map(turn_from_row, fetch(TURNS_SQL))}
    again = Counter(can_be_made_again(k, turns, moves, threads) for k in asked)
    seconds = sorted(k.latency_ms / 1000 for k in asked)
    out: dict[str, Any] = {
        "days": DAYS, "rows": len(keeps), "by_outcome": dict(Counter(k.outcome for k in keeps)), "saved_turns": saved_turns(fetch), "read_twice": sum(k.read_no == 2 for k in asked),
        "turns_that_waited_for_a_seat": sum(k.refused > 0 for k in keeps), "last_refusals": dict(Counter(k.last_refusal for k in keeps if k.last_refusal)),
        "since_the_start": {"threads": len(threads), "moves": len(moves), "keeper_moves": len(mine), "of_them_orion_took_out": len(mine & taken_out),
                            "of_them_orion_stood_by": len(mine & stood_by)},
        "moves_refused": dict(Counter(_code(d.reason) for k in keeps for d in k.dropped)),
        "answered_by": dict(Counter(str(k.model) for k in asked)), "prompt_versions": dict(Counter(str(k.prompt_version) for k in asked)),
        "seconds_a_call": {"median": round(statistics.median(seconds), 1), "slowest": round(seconds[-1], 1)} if seconds else None,
        "prompts_made_again": again[True], "prompts_that_no_longer_match": again[False]}
    if since:
        found = fetch(REPLIES_SQL.format(start=(since - CLOCK).isoformat(), end=(since + CLOCK).isoformat()))
        before = [float(r["seconds"]) for r in found if _at(r["claimed_at"]) < since]
        after = [float(r["seconds"]) for r in found if _at(r["claimed_at"]) >= since]
        out["reply_seconds"] = {"since": since.isoformat(), "before": _half(before), "after": _half(after),
                                "slower_by_percent": round(100 * (statistics.median(after) / statistics.median(before) - 1), 1) if before and after else None,
                                "full_week_after": datetime.now(timezone.utc) >= since + CLOCK}
    return out


def _half(seconds: list[float]) -> dict[str, Any]:
    return {"replies": len(seconds), "median": round(statistics.median(seconds), 1) if seconds else None}


def _at(value: Any) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


def _code(reason: str) -> str:
    return reason.split(":")[0]      # after the colon there can be a parser's words


def _when(text: str) -> datetime:
    at = datetime.fromisoformat(text)
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="verb", required=True)
    sub.add_parser("page")
    sub.add_parser("figures").add_argument("--since", type=_when, help="when the keeper went live, such as 2027-01-04T18:00. UTC when it names no zone")
    args = parser.parse_args(argv)
    try:
        result = page(host_fetch()) if args.verb == "page" else figures(host_fetch(), args.since)
    except Exception as exc:      # its message can quote a row
        print(f"failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
