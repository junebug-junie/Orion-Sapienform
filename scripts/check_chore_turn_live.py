#!/usr/bin/env python3
"""Live canary for the chore turn (issue #5450 said "no automated canary exists today").

It asks what issue #5450 asked a person to verify, and nothing more:

1. orion-mind logs: at least one `chore_now_read` and one `prime_chore_offered` (unless the
   container restarted after today's 00:05 America/Denver offer tick), and zero
   `prime_chore_offer_failed` or `No module named 'requests'` (the ModuleNotFoundError that
   blocked PR #5425 live, fixed in PR #5603).
2. Postgres (`orion_readonly`, querying `orion_scope.temporal_self_event` and
   `orion_scope.grammar_acts`): at least one chore row exists; every `offered` and `refused`
   row's own Denver date matches the day in its `event_id`; every `taken` row ever carries an
   `act_id`; at least one (day, issue) has the full chain offered -> taken -> review|blocked|done;
   and every `act_id` on every complete chain names an `orion_scope.grammar_acts` row with
   `actor='prime'`. Note: `chore_routes.py` stamps `done` rows with `denver_day_of_merge(merged_at)`
   in their `event_id`, so a merge on a later Denver day produces a separate `done` row for that
   issue; `done` rows are therefore matched by issue number across days as well as same-day.
3. The board: the three Redis strings under `orion:chores:board:*` parse with expected types;
   `GET /api/chores` answers 200 with no `issues_error` or `order_error`; `progress.cards` is
   non-empty; and every card column named by the progress string shows that same column on the
   board. With `--board-write` (touches live board state for a few seconds, then restores via
   `try/finally`): refuses to run before today's offer is settled (unless `--force-board-write`),
   sends a `PUT /api/chores/order` swap round-trip, verifies the juniper key updated while
   `progress` and `orion` stayed byte-identical, and restores Juniper's order.

Read-only unless `--board-write`. Run on the hub host (athena), where `psql`, `docker`, and
`redis-cli` can reach the live services.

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
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
DENVER = ZoneInfo("America/Denver")
OFFER_TICK_TIME = time(0, 5)
STORED_ORDER_LIMIT = 200
MARKERS = ("chore_now_read", "prime_chore_offered", "prime_chore_offer_failed")
OLD_BUG = "No module named 'requests'"
VERDICTS = ("offered", "refused", "taken", "review", "blocked", "done")
VERDICT_SET = set(VERDICTS)
EVENT_RE = re.compile(r"^chore:(\d{4}-\d{2}-\d{2}):(\d+):(\w+)$")
ACT_RE = re.compile(r"^act_[0-9a-f]{24}$")


class LaneUnreadable(RuntimeError):
    """Raised when an infra lane (binary, network, DB, Redis, Docker) cannot be read."""


def _dotenv_candidates() -> list[Path]:
    paths = [REPO_ROOT / ".env"]
    try:
        got = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=5,
        )
        if got.returncode == 0 and got.stdout.strip():
            common = Path(got.stdout.strip())
            if not common.is_absolute():
                common = (REPO_ROOT / common).resolve()
            primary_env = common.parent / ".env"
            if primary_env not in paths:
                paths.append(primary_env)
    except (OSError, subprocess.SubprocessError):
        pass
    return paths


def read_dotenv_key(key: str) -> str:
    """Read a single KEY=VALUE from root .env (worktree or primary checkout)."""
    prefix = f"{key}="
    for path in _dotenv_candidates():
        if not path.is_file():
            continue
        try:
            for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if line.startswith(prefix):
                    val = line[len(prefix):].strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1]
                    if val:
                        return val
        except OSError:
            continue
    return ""


def resolve_pg_dsn() -> str:
    """Host-first DSN resolution: ORION_READONLY_PG_DSN, then ORION_CURIOSITY_PG_DSN, then .env."""
    for key in ("ORION_READONLY_PG_DSN", "ORION_CURIOSITY_PG_DSN"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    for key in ("ORION_READONLY_PG_DSN", "ORION_CURIOSITY_PG_DSN"):
        val = read_dotenv_key(key).strip()
        if val:
            return val
    return ""


def parse_event_id(event_id: str) -> Optional[tuple[str, int, str]]:
    """``chore:<day>:<issue>:<verdict>`` -> (day, issue, verdict), or None."""
    m = EVENT_RE.match(str(event_id or ""))
    if not m:
        return None
    verdict = m.group(3)
    if verdict not in VERDICT_SET:
        return None
    return m.group(1), int(m.group(2)), verdict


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


def restarted_after_offer_tick(started_at: datetime, now: Optional[datetime] = None) -> bool:
    """True when the container started after today's 00:05 America/Denver offer tick."""
    ref = (now or datetime.now(timezone.utc)).astimezone(DENVER)
    started_denver = started_at.astimezone(DENVER)
    today_tick = datetime.combine(ref.date(), OFFER_TICK_TIME, tzinfo=DENVER)
    return ref >= today_tick and started_denver > today_tick


def day_mismatches(rows: list[dict[str, Any]]) -> list[str]:
    """offered/refused rows whose own Denver date is not the day in their event_id.

    Prime stamps those two on the Denver day it chose them (turn.py decide(today=denver_day(now))).
    taken/review/blocked/done are exempt: a carry or merge may land on a later day by design.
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
            if ACT_RE.fullmatch(str(act)):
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


def issues_with_done(ch: dict[tuple[str, int], dict[str, Any]]) -> set[int]:
    """Issues that have a `done` row on any Denver day (merges can land on a later day)."""
    return {issue for (_day, issue), chain in ch.items() if "done" in chain["verdicts"]}


def rows_sql() -> str:
    return (
        "select json_build_object("
        "'event_id', event_id, "
        "'verdict', verdict, "
        "'act_id', payload_json->>'act_id', "
        "'denver_ts', to_char(occurred_at at time zone 'America/Denver', 'YYYY-MM-DD\"T\"HH24:MI:SS')"
        ")::text "
        "from orion_scope.temporal_self_event "
        "where source_kind='chore' order by occurred_at"
    )


def actor_sql(act_id: str) -> str:
    if not ACT_RE.fullmatch(str(act_id or "")):
        raise ValueError(f"invalid act_id: {act_id!r}")
    return f"select actor from orion_scope.grammar_acts where act_id = '{act_id}'"


def _run(argv: list[str], timeout: int = 60) -> tuple[int, str, str]:
    try:
        got = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise LaneUnreadable(f"binary not found: {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise LaneUnreadable(f"command timed out after {timeout}s: {argv[0]}") from exc
    return got.returncode, got.stdout, got.stderr


def read_rows(dsn: str) -> list[dict[str, Any]]:
    code, out, err = _run(["psql", dsn, "-At", "-q", "-v", "ON_ERROR_STOP=1", "-c", rows_sql()], timeout=120)
    if code:
        raise LaneUnreadable((err.strip() or "psql failed").splitlines()[0])
    rows = []
    for line in out.splitlines():
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LaneUnreadable(f"unreadable row JSON: {line[:120]!r}") from exc
        if not isinstance(obj, dict):
            raise LaneUnreadable(f"row is not a JSON object: {line[:120]!r}")
        rows.append(obj)
    return rows


def read_actor(dsn: str, act_id: str) -> Optional[str]:
    sql = actor_sql(act_id)
    code, out, err = _run(["psql", dsn, "-At", "-q", "-v", "ON_ERROR_STOP=1", "-c", sql], timeout=60)
    if code:
        raise LaneUnreadable((err.strip() or "psql failed").splitlines()[0])
    got = out.strip()
    return got or None


def board_columns_match(progress_cards: dict[str, Any], get_cards: list[dict[str, Any]]) -> list[str]:
    """Every column the progress string names must be the column the board paints."""
    painted = {str(c.get("number")): str(c.get("column")) for c in get_cards if isinstance(c, dict)}
    bad = []
    for number, card in (progress_cards or {}).items():
        if not isinstance(card, dict):
            bad.append(f"#{number}: progress card is not an object")
            continue
        want = str(card.get("column") or "")
        if not want:
            continue
        if painted.get(str(number)) != want:
            bad.append(f"#{number}: progress says {want!r}, board shows {painted.get(str(number))!r}")
    return bad


def _canonical_order(raw: Any) -> list[int]:
    """Positive deduplicated issue numbers, mirroring orion.chores.board.clean_order."""
    if isinstance(raw, bool) or not isinstance(raw, list):
        return []
    seen: set[int] = set()
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            continue
        try:
            num = int(item)
        except (TypeError, ValueError):
            continue
        if num <= 0 or num in seen:
            continue
        seen.add(num)
        out.append(num)
    return out


def today_offer_settled(board: dict[str, Any], progress: dict[str, Any], now: Optional[datetime] = None) -> bool:
    """True when today's Denver offer/refusal/take has already been recorded.

    Matches `orion/chores/turn.py:progress_from_raw` top-level keys (`offered_day`, `refused_day`,
    `taken_day`) and `GET /api/chores`'s `taken_today`. A card's `done_day` is a merge date and
    does not settle today's offer.
    """
    if board.get("taken_today"):
        return True
    today = (now or datetime.now(timezone.utc)).astimezone(DENVER).date().isoformat()
    for field in ("offered_day", "refused_day", "taken_day"):
        if str(progress.get(field) or "") == today:
            return True
    return False


def board_write_roundtrip(hub: str, redis_url: str) -> tuple[Optional[bool], str]:
    """Swap the first two of Juniper's order, check the write, and restore via try/finally.

    Returns (True, msg) on pass, (False, msg) on check failure, or (None, msg) when the
    round-trip cannot run safely (e.g., fewer than 2 issues or >200 cap).
    """
    def rget(key: str) -> str:
        code, out, err = _run(["redis-cli", "-u", redis_url, "--no-auth-warning", "GET", key])
        if code:
            raise LaneUnreadable(err.strip() or f"redis GET {key} failed")
        return out.rstrip("\n")

    hk, ok_key, pk = ("orion:chores:board:juniper", "orion:chores:board:orion", "orion:chores:board:progress")
    snap_j, snap_o, snap_p = rget(hk), rget(ok_key), rget(pk)
    try:
        parsed_order = json.loads(snap_j or "[]")
    except json.JSONDecodeError as exc:
        return False, f"juniper order in Redis is not valid JSON ({exc})"
    order = _canonical_order(parsed_order)
    if len(order) < 2:
        return None, "juniper's order has fewer than two issues; cannot run PUT swap round-trip"
    if len(order) > STORED_ORDER_LIMIT:
        return None, f"juniper's order has {len(order)} issues (>{STORED_ORDER_LIMIT} cap); refusing destructive PUT"
    moved = list(order)
    moved[0], moved[1] = moved[1], moved[0]

    def put(body: dict[str, Any]) -> tuple[Optional[int], Optional[str]]:
        req = urllib.request.Request(
            f"{hub}/api/chores/order",
            data=json.dumps(body).encode(),
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return int(resp.status), None
        except urllib.error.HTTPError as exc:
            return int(exc.code), f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return None, f"{type(exc).__name__}: {exc}"

    swap_status: Optional[int] = None
    swap_err: Optional[str] = None
    after_j = after_o = after_p = ""
    read_err: Optional[str] = None
    restore_status: Optional[int] = None
    restore_err: Optional[str] = None
    restored_raw = ""

    try:
        swap_status, swap_err = put({"actor": "juniper", "issue_numbers": moved})
        if swap_status == 200:
            after_j, after_o, after_p = rget(hk), rget(ok_key), rget(pk)
    except Exception as exc:  # noqa: BLE001
        read_err = str(exc)
    finally:
        restore_status, restore_err = put({"actor": "juniper", "issue_numbers": order})
        try:
            restored_raw = rget(hk)
        except Exception:  # noqa: BLE001
            restored_raw = ""

    expected_restored = json.dumps(order, separators=(",", ":"))
    if restore_status != 200 or restored_raw != expected_restored:
        detail = restore_err or f"status={restore_status} stored={restored_raw[:80]!r}"
        return False, f"the restore PUT did not put her order back cleanly ({detail})"
    if swap_status is None:
        raise LaneUnreadable(f"PUT /api/chores/order unreadable ({swap_err})")
    if swap_status != 200:
        return False, f"PUT with the swap returned {swap_status}"
    if read_err is not None:
        raise LaneUnreadable(f"post-swap read failed (order restored): {read_err}")
    expected_moved = json.dumps(moved, separators=(",", ":"))
    if after_j != expected_moved:
        return False, "PUT 200 but the juniper key did not hold the swapped order"
    if after_o != snap_o or after_p != snap_p:
        return False, "the swap moved orion's order or the progress string"
    return True, "swap wrote through, non-Open state stayed put, her order restored"


def _verdict_sort_key(verdict: str) -> int:
    return VERDICTS.index(verdict) if verdict in VERDICTS else len(VERDICTS)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--container", default="orion-mind")
    ap.add_argument("--log-hours", type=int, default=24)
    ap.add_argument("--hub", default=(os.environ.get("ORION_HUB_URL") or "http://127.0.0.1:8080").rstrip("/"))
    ap.add_argument(
        "--bus",
        default=os.environ.get("ORION_BUS_URL") or read_dotenv_key("ORION_BUS_URL") or "redis://127.0.0.1:6379/0",
    )
    ap.add_argument(
        "--require-done",
        action="store_true",
        help="require at least one complete chain to have reached merged `done`",
    )
    ap.add_argument(
        "--board-write",
        action="store_true",
        help="also test PUT /api/chores/order (touches live board state for seconds, then restores)",
    )
    ap.add_argument(
        "--force-board-write",
        action="store_true",
        help="allow --board-write even before today's Denver offer is settled (races Prime's 15-min poll)",
    )
    args = ap.parse_args(argv)
    fails: list[str] = []
    unreadable: list[str] = []

    # 1. mind logs
    window_note = ""
    restarted_post_tick = False
    inspect_ok = False
    try:
        code, inspect_out, inspect_err = _run(
            ["docker", "inspect", "-f", "{{.State.Running}}|{{.State.StartedAt}}", args.container],
            timeout=30,
        )
        if code != 0 or not inspect_out.strip():
            unreadable.append(f"logs: docker inspect failed ({inspect_err.strip()[:160] or 'no output'})")
        else:
            inspect_ok = True
            parts = inspect_out.strip().split("|", 1)
            running = parts[0].strip().lower() == "true"
            started_raw = parts[1].strip() if len(parts) > 1 else ""
            if not running:
                fails.append(f"logs: container {args.container} is not running")
            if started_raw and not started_raw.startswith("0001-01-01"):
                try:
                    up = datetime.fromisoformat(started_raw.replace("Z", "+00:00"))
                    now_utc = datetime.now(timezone.utc)
                    hours = max(0.0, (now_utc - up).total_seconds() / 3600.0)
                    window_note = f" (container up {hours:.1f}h of {args.log_hours}h window)"
                    restarted_post_tick = restarted_after_offer_tick(up, now_utc)
                except ValueError:
                    pass
    except LaneUnreadable as exc:
        unreadable.append(f"logs: {exc}")

    if inspect_ok:
        try:
            code, out, err = _run(["docker", "logs", "--since", f"{args.log_hours}h", args.container], timeout=120)
            if code:
                unreadable.append(f"logs: {err.strip()[:160] or 'docker logs failed'}")
            else:
                counts = log_counts(out + "\n" + err)
                log_fails_before = len(fails)
                if counts["prime_chore_offer_failed"]:
                    fails.append(f"logs: prime_chore_offer_failed x{counts['prime_chore_offer_failed']}")
                if counts[OLD_BUG]:
                    fails.append(f"logs: the #5425 ModuleNotFoundError x{counts[OLD_BUG]}")
                if not restarted_post_tick:
                    if counts["chore_now_read"] < 1:
                        fails.append(f"logs: no chore_now_read{window_note}")
                    if counts["prime_chore_offered"] < 1:
                        fails.append(f"logs: no prime_chore_offered{window_note}")
                if len(fails) == log_fails_before:
                    tick_note = " (restarted after today's 00:05 Denver tick; 0 offers expected)" if (
                        restarted_post_tick and counts["prime_chore_offered"] == 0
                    ) else ""
                    print(
                        f"logs ok: chore_now_read={counts['chore_now_read']} "
                        f"prime_chore_offered={counts['prime_chore_offered']} "
                        f"offer_failed={counts['prime_chore_offer_failed']} "
                        f"requests_bug={counts[OLD_BUG]}{window_note}{tick_note}"
                    )
        except LaneUnreadable as exc:
            unreadable.append(f"logs: {exc}")

    # 2. Postgres chain
    dsn = resolve_pg_dsn()
    rows: Optional[list[dict[str, Any]]] = None
    has_done_chain = False
    if not dsn:
        unreadable.append("pg: neither ORION_READONLY_PG_DSN nor ORION_CURIOSITY_PG_DSN is set")
    else:
        try:
            rows = read_rows(dsn)
        except Exception as exc:  # noqa: BLE001
            unreadable.append(f"pg: {exc}")

    if rows is not None:
        if not rows:
            fails.append("pg: 0 chore rows in orion_scope.temporal_self_event")
        else:
            bad_days = day_mismatches(rows)
            fails += [f"day: {m}" for m in bad_days]
            unkeyed = []
            verdict_mismatch = []
            for r in rows:
                parsed = parse_event_id(r.get("event_id", ""))
                if not parsed:
                    unkeyed.append(str(r.get("event_id")))
                elif r.get("verdict") and str(r.get("verdict")) != parsed[2]:
                    verdict_mismatch.append(f"{r.get('event_id')} has verdict={r.get('verdict')!r}")
            if unkeyed:
                fails.append(f"pg: {len(unkeyed)} chore rows with an unreadable/unknown event_id, e.g. {unkeyed[0]}")
            if verdict_mismatch:
                fails.append(f"pg: verdict column mismatch: {', '.join(verdict_mismatch[:6])}")
            ch = chains(rows)
            no_act = [
                f"{d}#{i}" for (d, i), c in ch.items()
                if "taken" in c["verdicts"] and not c["acts_by_verdict"].get("taken")
            ]
            if no_act:
                fails.append(f"pg: taken without an act_id: {', '.join(no_act[:6])}")
            bad_act = [f"{d}#{i}: {a}" for (d, i), c in ch.items() for a in c["bad_act"]]
            if bad_act:
                fails.append(f"pg: act_id that is not an act id: {', '.join(bad_act[:6])}")
            done_chains = complete_chains(ch)
            done_issues = issues_with_done(ch)
            merged_complete = [key for key in done_chains if key[1] in done_issues]
            has_done_chain = bool(merged_complete)
            if not done_chains:
                fails.append("pg: no (day, issue) yet shows offered -> taken -> review|blocked|done")
            else:
                if args.require_done and not has_done_chain:
                    fails.append("pg: --require-done set, but no complete chain has a merged `done` row yet")
                day, issue = done_chains[-1]
                chain = ch[(day, issue)]
                print(
                    f"chain ok: {len(done_chains)} full chain(s) ({len(merged_complete)} reached done); "
                    f"latest {day} #{issue} verdicts="
                    f"{'/'.join(sorted(chain['verdicts'], key=_verdict_sort_key))}"
                )
                all_chain_acts: list[str] = []
                for key in done_chains:
                    for acts in ch[key]["acts_by_verdict"].values():
                        all_chain_acts.extend(acts)
                actors: dict[str, Optional[str]] = {}
                acts_unreadable = False
                try:
                    for act in dict.fromkeys(all_chain_acts):
                        actors[act] = read_actor(dsn, act)
                except Exception as exc:  # noqa: BLE001
                    acts_unreadable = True
                    unreadable.append(f"pg grammar_acts: {exc}")
                if actors:
                    missing = [a for a, who in actors.items() if who is None]
                    not_prime = [a for a, who in actors.items() if who is not None and who != "prime"]
                    if missing:
                        fails.append(f"pg: chain act_id with no orion_scope.grammar_acts row: {', '.join(missing)}")
                    if not_prime:
                        fails.append(f"pg: chain act_id not actor=prime: {', '.join(not_prime)}")
                    if not acts_unreadable and not missing and not not_prime:
                        print(f"acts ok: {len(actors)} act(s) across {len(done_chains)} chain(s) from actor=prime")

    # 3. board read
    board: Optional[dict[str, Any]] = None
    try:
        req = urllib.request.Request(f"{args.hub}/api/chores")
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = int(resp.status)
            if status != 200:
                fails.append(f"board: GET /api/chores returned HTTP {status}")
            else:
                loaded = json.load(resp)
                if not isinstance(loaded, dict):
                    fails.append("board: GET /api/chores did not return a JSON object")
                else:
                    board = loaded
    except urllib.error.HTTPError as exc:
        fails.append(f"board: GET /api/chores returned HTTP {exc.code}")
    except Exception as exc:  # noqa: BLE001
        unreadable.append(f"board: GET {args.hub}/api/chores ({type(exc).__name__})")

    keys: dict[str, str] = {}
    for key in ("orion:chores:board:juniper", "orion:chores:board:orion", "orion:chores:board:progress"):
        try:
            code, out, err = _run(["redis-cli", "-u", args.bus, "--no-auth-warning", "GET", key])
        except LaneUnreadable as exc:
            unreadable.append(f"redis: {exc}")
            keys = {}
            break
        if code:
            unreadable.append(f"redis: {err.strip()[:160] or key + ' unreadable'}")
            keys = {}
            break
        keys[key] = out.rstrip("\n")

    progress: dict[str, Any] = {}
    if keys and board is not None:
        board_fails_before = len(fails)
        if board.get("issues_error"):
            fails.append(f"board: GET /api/chores reported issues_error={board['issues_error']!r}")
        if board.get("order_error"):
            fails.append(f"board: GET /api/chores reported order_error={board['order_error']!r}")
        parsed_ok = True
        try:
            j_val = json.loads(keys["orion:chores:board:juniper"] or "[]")
            o_val = json.loads(keys["orion:chores:board:orion"] or "[]")
            p_val = json.loads(keys["orion:chores:board:progress"] or "{}")
            if not isinstance(j_val, list) or not isinstance(o_val, list) or not isinstance(p_val, dict):
                fails.append("board: a Redis board key has an unexpected JSON type")
                parsed_ok = False
            else:
                progress = p_val
        except json.JSONDecodeError as exc:
            fails.append(f"board: a Redis string is not parseable ({exc})")
            parsed_ok = False
        if parsed_ok:
            progress_cards = progress.get("cards")
            if not isinstance(progress_cards, dict) or not progress_cards:
                fails.append("board: orion:chores:board:progress has no cards")
            else:
                mismatches = board_columns_match(progress_cards, board.get("cards") or [])
                fails += [f"board: {m}" for m in mismatches]
                if len(fails) == board_fails_before:
                    cols = {
                        n: c.get("column")
                        for n, c in progress_cards.items()
                        if isinstance(c, dict) and c.get("column")
                    }
                    print(f"board ok: columns from progress match GET: {cols}")

    if args.board_write:
        if fails or unreadable:
            print("board-write skipped: other checks failed or were unreadable, not touching the board")
        elif board is None:
            unreadable.append("board-write: board state unavailable")
        elif not args.force_board_write and not today_offer_settled(board, progress):
            unreadable.append(
                "board-write: refused before today's Denver offer is settled (races Prime's 15-min poll; "
                "pass --force-board-write to override)"
            )
        else:
            try:
                ok, what = board_write_roundtrip(args.hub, args.bus)
                if ok is True:
                    print(f"board-write ok: {what}")
                elif ok is None:
                    unreadable.append(f"board-write: {what}")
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
    if has_done_chain:
        print("chore turn is live end to end (verified through done)")
    else:
        print("chore turn is live through review/blocked (no merged done chain yet)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
