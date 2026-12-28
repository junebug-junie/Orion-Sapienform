#!/usr/bin/env python3
"""Live canary for the chore turn (issue #5450 said "no automated canary exists today").

It asks what #5450 asked a person to verify, and nothing more:

1. orion-mind logs: at least one `chore_now_read` and one `prime_chore_offered`, and zero
   `prime_chore_offer_failed` or `No module named 'requests'` (the ModuleNotFoundError that
   blocked PR #5425 live, fixed in PR #5603).
2. Postgres (orion_readonly, as orion_scope.temporal_self_event): every `offered` and `refused`
   row's own Denver date matches the day in its event_id; every `taken` row ever carries an
   `act_id`; and at least one (day, issue) has the full chain offered -> taken -> review|blocked|done
   with the chain's act_id naming a `grammar_acts` row with actor='prime'. A `done` row's
   occurred_at is the merge time, which may fall on a later day by design -- only the
   event_id day is checked against the chain.
3. The board: the three Redis strings under orion:chores:board:* parse; GET /api/chores answers
   200; every card column named by the progress string shows that same column on the board.
   With --board-write (touches live board state for a few seconds, then restores): PUT
   /api/chores/order returns 200 for a swap round-trip, the juniper key updates, and the
   progress and orion keys stay byte-identical -- non-Open cards keep their positions.

Read-only unless --board-write. Run on the hub host (psql, docker, redis-cli all need to reach
the live services).

Exit 0: every check passed. Exit 1: a check failed. Exit 2: a lane could not be read at all
(the check did not run, so it proves nothing).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

DENVER = ZoneInfo("America/Denver")
MARKERS = ("chore_now_read", "prime_chore_offered", "prime_chore_offer_failed")
OLD_BUG = "No module named 'requests'"
EVENT_RE = re.compile(r"^chore:(\d{4}-\d{2}-\d{2}):(\d+):(\w+)$")
ACT_RE = re.compile(r"^act_[0-9a-f]{24}$")
VERDICTS = ("offered", "refused", "taken", "review", "blocked", "done")


def parse_event_id(event_id: str) -> Optional[tuple[str, int, str]]:
    """``chore:<day>:<issue>:<verdict>`` -> (day, issue, verdict), or None."""
    m = EVENT_RE.match(str(event_id or ""))
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3)


def log_counts(text: str) -> dict[str, int]:
    """Lines naming each marker. The old bug counts lines, not words."""
    out = {m: 0 for m in MARKERS}
    out[OLD_BUG] = 0
    for line in text.splitlines():
        for marker in MARKERS:
            if marker in line:
                out[marker] += 1
        if OLD_BUG in line:
            out[OLD_BUG] += 1
    return out


def day_mismatches(rows: list[dict[str, Any]]) -> list[str]:
    """offered/refused rows whose own Denver date is not the day in their event_id.

    Prime stamps those two on the Denver day it chose them (turn.py decide(today=denver_day(now))).
    taken/review/blocked/done are exempt: a merge or a carry may land on the next day by design.
    """
    bad: list[str] = []
    for row in rows:
        parsed = parse_event_id(row.get("event_id", ""))
        if not parsed or parsed[2] not in ("offered", "refused"):
            continue
        day, _, _ = parsed
        denver = row.get("denver_ts")
        if not denver:
            bad.append(f"{row['event_id']}: no occurred_at")
            continue
        try:
            stamp = datetime.fromisoformat(str(denver))
        except ValueError:
            bad.append(f"{row['event_id']}: unreadable occurred_at {denver!r}")
            continue
        if stamp.date().isoformat() != day:
            bad.append(f"{row['event_id']}: stamped {stamp.date().isoformat()} in Denver")
    return bad


def chains(rows: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    """Group chore rows by (day, issue) as their event_ids key them."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        parsed = parse_event_id(row.get("event_id", ""))
        if not parsed:
            continue
        day, issue, verdict = parsed
        chain = out.setdefault((day, issue), {"verdicts": set(), "acts_by_verdict": {}, "bad_act": []})
        chain["verdicts"].add(verdict)
        act = row.get("act_id")
        if act:
            if ACT_RE.match(str(act)):
                chain["acts_by_verdict"].setdefault(verdict, []).append(str(act))
            else:
                chain["bad_act"].append(str(act))
    return out


def complete_chains(ch: dict[tuple[str, int], dict[str, Any]]) -> list[tuple[str, int]]:
    """(day, issue) with offered and taken and a review, blocked, or done, in that day."""
    out = []
    for key, chain in sorted(ch.items()):
        v = chain["verdicts"]
        if "offered" in v and "taken" in v and (v & {"review", "blocked", "done"}):
            out.append(key)
    return out


def rows_sql() -> str:
    return ("select event_id, verdict, payload_json->>'act_id' as act_id, "
            "occurred_at at time zone 'America/Denver' as denver_ts "
            "from orion_scope.temporal_self_event where source_kind='chore' order by occurred_at")


def actor_sql(act_id: str) -> str:
    return f"select actor from grammar_acts where act_id = '{act_id}'"


def _run(argv: list[str], timeout: int = 60) -> tuple[int, str, str]:
    got = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return got.returncode, got.stdout, got.stderr


def read_rows(dsn: str) -> list[dict[str, Any]]:
    code, out, err = _run(["psql", dsn, "-At", "-q", "-v", "ON_ERROR_STOP=1", "-c", rows_sql()], timeout=120)
    if code:
        raise RuntimeError((err.strip() or "psql failed").splitlines()[0])
    cols = ("event_id", "verdict", "act_id", "denver_ts")
    rows = []
    for line in out.splitlines():
        if not line:
            continue
        parts = line.split("|")
        if len(parts) != 4:
            raise RuntimeError(f"unreadable row: {line[:120]!r}")
        rows.append(dict(zip(cols, (p if p else None for p in parts))))
    return rows


def read_actor(dsn: str, act_id: str) -> Optional[str]:
    code, out, err = _run(["psql", dsn, "-At", "-q", "-v", "ON_ERROR_STOP=1", "-c", actor_sql(act_id)], timeout=60)
    if code:
        raise RuntimeError((err.strip() or "psql failed").splitlines()[0])
    got = out.strip()
    return got or None


def board_columns_match(progress_cards: dict[str, Any], get_cards: list[dict[str, Any]]) -> list[str]:
    """Every column the progress string names must be the column the board paints."""
    painted = {str(c.get("number")): str(c.get("column")) for c in get_cards}
    bad = []
    for number, card in (progress_cards or {}).items():
        want = str((card or {}).get("column") or "")
        if not want:
            continue
        if painted.get(str(number)) != want:
            bad.append(f"#{number}: progress says {want!r}, board shows {painted.get(str(number))!r}")
    return bad


def board_write_roundtrip(hub: str, redis_url: str) -> tuple[bool, str]:
    """Swap the first two of her order, check the write, restore it byte-for-byte.

    Returns (ok, what happened). progress and orion keys must not move; the juniper key must
    come back identical to its snapshot.
    """
    def rget(key: str) -> str:
        code, out, err = _run(["redis-cli", "-u", redis_url, "--no-auth-warning", "GET", key])
        if code:
            raise RuntimeError(err.strip() or f"redis GET {key} failed")
        return out.rstrip("\n")

    hk, ok_key, pk = ("orion:chores:board:juniper", "orion:chores:board:orion", "orion:chores:board:progress")
    snap_j, snap_o, snap_p = rget(hk), rget(ok_key), rget(pk)
    order = json.loads(snap_j or "[]")
    if len(order) < 2:
        return True, "juniper's order has fewer than two issues; nothing to drag"
    moved = list(order)
    moved[0], moved[1] = moved[1], moved[0]

    def put(body: dict[str, Any]) -> int:
        req = urllib.request.Request(f"{hub}/api/chores/order", data=json.dumps(body).encode(),
                                     method="PUT", headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            return int(exc.code)

    if put({"actor": "juniper", "issue_numbers": moved}) != 200:
        put({"actor": "juniper", "issue_numbers": order})
        return False, "PUT with the swap did not return 200"
    after_j, after_o, after_p = rget(hk), rget(ok_key), rget(pk)
    wrote = after_j == json.dumps(moved, separators=(",", ":"))
    if put({"actor": "juniper", "issue_numbers": order}) != 200 or rget(hk) != snap_j:
        return False, "the restore PUT did not put her order back byte-for-byte"
    if not wrote:
        return False, "PUT 200 but the juniper key did not hold the swapped order"
    if after_o != snap_o or after_p != snap_p:
        return False, "the swap moved orion's order or the progress string"
    return True, "swap wrote through, non-Open state stayed put, her order restored byte-for-byte"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--container", default="orion-mind")
    ap.add_argument("--log-hours", type=int, default=24)
    ap.add_argument("--hub", default=os.environ.get("ORION_HUB_URL", "http://127.0.0.1:8080").rstrip("/"))
    ap.add_argument("--bus", default=os.environ.get("ORION_BUS_URL", "redis://127.0.0.1:6379/0"))
    ap.add_argument("--board-write", action="store_true",
                    help="also test PUT /api/chores/order (touches live board state for seconds, then restores)")
    args = ap.parse_args(argv)
    fails, unreadable = [], []

    # 1. mind logs
    code, started, _err = _run(["docker", "inspect", "-f", "{{.State.StartedAt}}", args.container])
    window_note = ""
    if code == 0 and started.strip():
        try:
            up = datetime.fromisoformat(started.strip().replace("Z", "+00:00"))
            hours = (datetime.now(timezone.utc) - up).total_seconds() / 3600.0
            window_note = f" (container up {hours:.1f}h of {args.log_hours}h asked)"
            if hours < args.log_hours:
                args.log_hours = max(1, int(hours))
        except ValueError:
            pass
    code, out, err = _run(["docker", "logs", "--since", f"{args.log_hours}h", args.container], timeout=120)
    if code:
        unreadable.append(f"logs: {err.strip()[:160] or 'docker logs failed'}")
    else:
        counts = log_counts(out + "\n" + err)
        if counts["chore_now_read"] < 1:
            fails.append(f"logs: no chore_now_read{window_note}")
        if counts["prime_chore_offered"] < 1:
            fails.append(f"logs: no prime_chore_offered{window_note}")
        if counts["prime_chore_offer_failed"]:
            fails.append(f"logs: prime_chore_offer_failed x{counts['prime_chore_offer_failed']}")
        if counts[OLD_BUG]:
            fails.append(f"logs: the #5425 ModuleNotFoundError x{counts[OLD_BUG]}")
        print(f"logs ok: chore_now_read={counts['chore_now_read']} prime_chore_offered={counts['prime_chore_offered']} "
              f"offer_failed={counts['prime_chore_offer_failed']} requests_bug={counts[OLD_BUG]}{window_note}")

    # 2. Postgres chain
    dsn = os.environ.get("ORION_CURIOSITY_PG_DSN", "").strip()
    rows: list[dict[str, Any]] = []
    if not dsn:
        unreadable.append("pg: ORION_CURIOSITY_PG_DSN is not set")
    else:
        try:
            rows = read_rows(dsn)
        except Exception as exc:  # noqa: BLE001
            unreadable.append(f"pg: {exc}")
    if rows:
        bad_days = day_mismatches(rows)
        fails += [f"day: {m}" for m in bad_days]
        ch = chains(rows)
        unkeyed = [r["event_id"] for r in rows if not parse_event_id(r["event_id"])]
        if unkeyed:
            fails.append(f"pg: {len(unkeyed)} chore rows with an unreadable event_id, e.g. {unkeyed[0]}")
        no_act = [f"{d}#{i}" for (d, i), c in ch.items()
                  if "taken" in c["verdicts"] and not c["acts_by_verdict"].get("taken")]
        if no_act:
            fails.append(f"pg: taken without an act_id: {', '.join(no_act[:6])}")
        bad_act = [f"{d}#{i}: {a}" for (d, i), c in ch.items() for a in c["bad_act"]]
        if bad_act:
            fails.append(f"pg: act_id that is not an act id: {', '.join(bad_act[:6])}")
        done = complete_chains(ch)
        if not done:
            fails.append("pg: no (day, issue) yet shows offered -> taken -> review|blocked|done")
        else:
            day, issue = done[-1]
            chain = ch[(day, issue)]
            print(f"chain ok: {len(done)} full chain(s); latest {day} #{issue} verdicts="
                  f"{'/'.join(sorted(chain['verdicts'], key=VERDICTS.index))}")
            actors = {}
            chain_acts = [a for acts in chain["acts_by_verdict"].values() for a in acts]
            try:
                for act in dict.fromkeys(chain_acts):
                    actors[act] = read_actor(dsn, act)
            except Exception as exc:  # noqa: BLE001
                unreadable.append(f"pg grammar_acts: {exc}")
            if actors:
                not_prime = [a for a, who in actors.items() if who != "prime"]
                missing = [a for a, who in actors.items() if who is None]
                if missing:
                    fails.append(f"pg: chain act_id with no grammar_acts row: {', '.join(missing)}")
                if not_prime:
                    fails.append(f"pg: chain act_id not actor=prime: {', '.join(not_prime)}")
                if not missing and not not_prime:
                    print(f"acts ok: {len(actors)} act(s) from actor=prime")

    # 3. board read
    try:
        req = urllib.request.Request(f"{args.hub}/api/chores")
        with urllib.request.urlopen(req, timeout=15) as resp:
            board = json.load(resp) if resp.status == 200 else None
        if board is None:
            fails.append("board: GET /api/chores did not return 200")
    except Exception as exc:  # noqa: BLE001
        board = None
        unreadable.append(f"board: GET {args.hub}/api/chores ({type(exc).__name__})")
    keys: dict[str, str] = {}
    for key in ("orion:chores:board:juniper", "orion:chores:board:orion", "orion:chores:board:progress"):
        code, out, err = _run(["redis-cli", "-u", args.bus, "--no-auth-warning", "GET", key])
        if code:
            unreadable.append(f"redis: {err.strip()[:160] or key + ' unreadable'}")
            keys = {}
            break
        keys[key] = out.rstrip("\n")
    if keys and board is not None:
        try:
            json.loads(keys["orion:chores:board:juniper"] or "[]")
            json.loads(keys["orion:chores:board:orion"] or "[]")
            progress = json.loads(keys["orion:chores:board:progress"] or "{}")
        except json.JSONDecodeError as exc:
            fails.append(f"board: a Redis string is not parseable ({exc})")
            progress = {}
        mismatches = board_columns_match(progress.get("cards") or {}, board.get("cards") or [])
        fails += [f"board: {m}" for m in mismatches]
        if not mismatches:
            cols = {n: c.get("column") for n, c in (progress.get("cards") or {}).items() if c.get("column")}
            print(f"board ok: columns from progress match GET: {cols}")
    if args.board_write:
        if fails:
            print("board-write skipped: other checks already failed, not touching the board")
        else:
            try:
                ok, what = board_write_roundtrip(args.hub, args.bus)
                if ok:
                    print(f"board-write ok: {what}")
                else:
                    fails.append(f"board-write: {what}")
            except Exception as exc:  # noqa: BLE001
                unreadable.append(f"board-write: {exc}")

    for line in fails:
        print("FAIL " + line)
    for line in unreadable:
        print("UNREADABLE " + line)
    if fails:
        return 1
    if unreadable:
        return 2
    print("chore turn is live end to end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
