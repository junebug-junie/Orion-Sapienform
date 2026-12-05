"""Shadow tripwires over the door record (safe-sandbox A4).

Minute loop outside Orion's reach. First 7 days: count only (no per-hit notices).
Juniper then enables rules via DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES.
"""
from __future__ import annotations

import json
import logging
import os
import re
import signal
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

logger = logging.getLogger("orion.docker_door.tripwires")

RULES = (
    "refused",
    "dangerous_exec",
    "env_leak_exec",
    "unknown_turn",
    "no_header_while_turn",
    "dead_man_quiet",
    "dead_man_failed_writes",
    "dead_man_bus_down",
    # D3: read .census_status.json (same record volume). Shadow by default like the rest.
    "census_failed",
    "census_stale",
    "census_missing_rose",
)
# Convenience: DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES=dead_man enables all three branches.
DEAD_MAN_RULES = frozenset({"dead_man_quiet", "dead_man_failed_writes", "dead_man_bus_down"})
CENSUS_RULES = frozenset({"census_failed", "census_stale", "census_missing_rose"})
CENSUS_STALE_SEC = 2 * 3600.0
# Claimed docker traffic within this window means "a turn is still talking to Docker".
DOCKER_LIVE_SEC = 300.0
DANGEROUS_RE = re.compile(
    r"(?:-U\s*postgres|\bDROP\b|\bTRUNCATE\b|DELETE\s+FROM|\bALTER\b|rm\s+-rf)",
    re.I,
)
ENV_RE = re.compile(r"(?:^|/)(?:env|printenv)(?:\s|$)|/proc/[^/\s]+/environ", re.I)
SHADOW_DAYS = 7
# A claimed turn is "known" only when a step for it landed recently (not all of today).
KNOWN_TURN_SEC = 30 * 60.0
# "Turn running" for no_header: recent step or recent claimed docker call.
TURN_RUNNING_SEC = 120.0
DEAD_MAN_QUIET_SEC = 900.0


def _today_utc() -> date:
    return datetime.now(timezone.utc).date()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _cmd_text(row: dict[str, Any]) -> str:
    cmd = row.get("exec_cmd")
    if isinstance(cmd, list):
        return " ".join(str(c) for c in cmd)
    return str(cmd or "")


def _argv0(cmd: Any) -> str:
    if isinstance(cmd, list) and cmd:
        first = str(cmd[0])
        if first in ("sh", "bash", "-c") and len(cmd) >= 3 and str(cmd[1]) == "-c":
            body = str(cmd[2]).strip().split()
            return body[0] if body else first
        return first.split("/")[-1]
    return ""


def step_corrs_recent(steps: Iterable[dict[str, Any]], *, within_sec: float,
                      now: Optional[datetime] = None) -> set[str]:
    now = now or datetime.now(timezone.utc)
    out: set[str] = set()
    for row in steps:
        ts = _parse_ts(row.get("ts") or row.get("at"))
        if ts is None or (now - ts).total_seconds() > within_sec:
            continue
        corr = str(row.get("claimed_turn") or row.get("correlation_id") or "")
        if corr:
            out.add(corr)
    return out


def docker_claimed_recent(rows: Iterable[dict[str, Any]], *, within_sec: float,
                          now: Optional[datetime] = None) -> set[str]:
    now = now or datetime.now(timezone.utc)
    out: set[str] = set()
    for row in rows:
        claimed = str(row.get("claimed_turn") or "").strip()
        if not claimed:
            continue
        ts = _parse_ts(row.get("ts") or row.get("at"))
        if ts is None or (now - ts).total_seconds() > within_sec:
            continue
        out.add(claimed)
    return out


def _parse_ts(raw: Any) -> Optional[datetime]:
    if not raw:
        return None
    text = str(raw).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def classify_docker_row(row: dict[str, Any], *, known_turns: set[str],
                        turn_running: bool) -> list[str]:
    """Return rule names that fire for this docker record row."""
    hits: list[str] = []
    if row.get("decision") == "refuse":
        hits.append("refused")
    cmd = _cmd_text(row)
    if cmd and DANGEROUS_RE.search(cmd):
        hits.append("dangerous_exec")
    if row.get("exec_cmd") is not None:
        argv0 = _argv0(row.get("exec_cmd"))
        if argv0 in ("env", "printenv") or ENV_RE.search(cmd):
            hits.append("env_leak_exec")
    claimed = str(row.get("claimed_turn") or "").strip()
    if claimed:
        if claimed not in known_turns:
            hits.append("unknown_turn")
    elif turn_running:
        hits.append("no_header_while_turn")
    return hits


def shadow_active(started_on: date, today: Optional[date] = None,
                  shadow_days: int = SHADOW_DAYS) -> bool:
    today = today or _today_utc()
    return (today - started_on).days < shadow_days


def load_or_init_started(path: Path, today: Optional[date] = None) -> date:
    today = today or _today_utc()
    if path.is_file():
        try:
            return date.fromisoformat(path.read_text(encoding="utf-8").strip()[:10])
        except ValueError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(today.isoformat() + "\n", encoding="utf-8")
    return today


def notify_rules_from_env(raw: str) -> set[str]:
    out: set[str] = set()
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        if name == "dead_man":
            out |= set(DEAD_MAN_RULES)
            continue
        if name == "census":
            out |= set(CENSUS_RULES)
            continue
        if name not in RULES:
            logger.error("DOCKER_DOOR tripwire_unknown_rule name=%r known=%s", name, list(RULES))
            continue
        out.add(name)
    return out


def read_census_status(record_dir: Path) -> dict[str, Any]:
    path = record_dir / ".census_status.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def census_alarms(
    status: Mapping[str, Any],
    *,
    now: Optional[datetime] = None,
    prev_missing: Optional[int] = None,
    stale_sec: float = CENSUS_STALE_SEC,
) -> list[str]:
    """Return census tripwire rule names that are currently true."""
    now = now or datetime.now(timezone.utc)
    if not status:
        # No status file yet: treat as stale so a dead census child is not calm.
        return ["census_stale"]
    out: list[str] = []
    if str(status.get("last_status") or "") == "census_failed":
        out.append("census_failed")
    last = _parse_ts(status.get("last_run_at"))
    if last is None or (now - last).total_seconds() > stale_sec:
        out.append("census_stale")
    try:
        missing = int(status.get("missing") or 0)
    except (TypeError, ValueError):
        missing = 0
    if prev_missing is not None and missing > prev_missing:
        out.append("census_missing_rose")
    return out


def send_notice(url: str, token: str, message: str, rule: str) -> bool:
    if not url:
        return False
    body = json.dumps({
        "channel": "in_app",
        "severity": "warning",
        "title": f"Docker door tripwire: {rule}",
        "message": message,
        "source_service": "orion-docker-door",
        "context": {"rule": rule},
    }).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/notify",
        data=body,
        headers={"Content-Type": "application/json",
                 **({"X-Orion-Notify-Token": token} if token else {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("DOCKER_DOOR tripwire_notify_failed rule=%s error=%r", rule, exc)
        return False


def scan(*, record_dir: Path, day: date, seen: set[str], known_turns: set[str],
         turn_running: bool) -> list[tuple[str, dict[str, Any]]]:
    """New hits since ``seen`` (keys are f\"{path}:{line_no}\")."""
    docker_path = record_dir / f"docker-{day.isoformat()}.jsonl"
    hits: list[tuple[str, dict[str, Any]]] = []
    if not docker_path.is_file():
        return hits
    with docker_path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            key = f"{docker_path.name}:{i}"
            if key in seen:
                continue
            seen.add(key)
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            for rule in classify_docker_row(row, known_turns=known_turns, turn_running=turn_running):
                hits.append((rule, row))
    return hits


def dead_man(*, docker_live: bool, last_step_write_at: Optional[float],
             failed_writes: int, bus_down: bool, now_mono: Optional[float] = None,
             quiet_sec: float = DEAD_MAN_QUIET_SEC) -> list[str]:
    """Dead-man branch names currently true (not yet incident-counted).

    Quiet = claimed docker traffic still arriving (``docker_live``) while steps have
    been quiet for ``quiet_sec``. That is "a turn is talking to Docker and the step
    pipe is stuck" — not "the lab is idle overnight".
    """
    now_mono = time.monotonic() if now_mono is None else now_mono
    hits: list[str] = []
    steps_quiet = last_step_write_at is not None and (now_mono - last_step_write_at) > quiet_sec
    if docker_live and steps_quiet:
        hits.append("dead_man_quiet")
    if failed_writes > 0:
        hits.append("dead_man_failed_writes")
    if bus_down and docker_live:
        hits.append("dead_man_bus_down")
    return hits


def fetch_health(port: int = 2375) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/_door/health"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        # Unhealthy door answers 503 with the same JSON body.
        try:
            return json.loads(exc.read().decode())
        except (OSError, ValueError):
            return {"ok": False, "bus": "unknown", "failed_writes": 0}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return {}


def seed_seen_for_day(record_dir: Path, day: date) -> tuple[set[str], int]:
    """Mark every existing docker line as already counted (restart-safe).

    Returns ``(seen, skipped_count)`` so a restart records how many rows were
    never classified while tripwires was down.
    """
    seen: set[str] = set()
    skipped = 0
    path = record_dir / f"docker-{day.isoformat()}.jsonl"
    if not path.is_file():
        return seen, 0
    with path.open(encoding="utf-8") as fh:
        for i, _line in enumerate(fh):
            seen.add(f"{path.name}:{i}")
            skipped += 1
    return seen, skipped


def load_counts(path: Path) -> dict[str, int]:
    if not path.is_file():
        return defaultdict(int)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defaultdict(int)
    raw = data.get("counts") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return defaultdict(int)
    out: dict[str, int] = defaultdict(int)
    for key, val in raw.items():
        try:
            out[str(key)] = int(val)
        except (TypeError, ValueError):
            continue
    return out


def tick(
    *,
    record_dir: Path,
    seen: set[str],
    counts: dict[str, int],
    started_on: date,
    notify_rules: set[str],
    notify_url: str,
    notify_token: str,
    health: Optional[dict[str, Any]] = None,
    now: Optional[datetime] = None,
    notice_fn: Callable[[str, str, str, str], bool] = send_notice,
    now_mono: Optional[float] = None,
    active_dead: Optional[set[str]] = None,
    active_census: Optional[set[str]] = None,
    last_census_missing: Optional[list[int]] = None,
) -> list[str]:
    """One minute tick. Returns rule names that notified (not merely counted).

    Dead-man / census branches are incident-counted: ``counts`` increments when a
    branch newly becomes true, not once per minute while it stays true. Pass
    durable ``active_dead`` / ``active_census`` sets across ticks to track edges.
    """
    now = now or datetime.now(timezone.utc)
    mono = time.monotonic() if now_mono is None else now_mono
    day = now.date()
    yesterday = day - timedelta(days=1)
    steps = read_jsonl(record_dir / f"steps-{day.isoformat()}.jsonl")
    steps += read_jsonl(record_dir / f"steps-{yesterday.isoformat()}.jsonl")
    docker_rows = read_jsonl(record_dir / f"docker-{day.isoformat()}.jsonl")
    docker_rows += read_jsonl(record_dir / f"docker-{yesterday.isoformat()}.jsonl")

    # Steps OR recent claimed docker calls: a long tool call with no new step events
    # still counts as a known turn while its docker traffic carries the header.
    known_turns = step_corrs_recent(steps, within_sec=KNOWN_TURN_SEC, now=now)
    known_turns |= docker_claimed_recent(docker_rows, within_sec=KNOWN_TURN_SEC, now=now)
    turn_running = bool(
        step_corrs_recent(steps, within_sec=TURN_RUNNING_SEC, now=now)
        or docker_claimed_recent(docker_rows, within_sec=TURN_RUNNING_SEC, now=now)
    )
    docker_live = bool(docker_claimed_recent(docker_rows, within_sec=DOCKER_LIVE_SEC, now=now))

    health = health if health is not None else fetch_health(int(os.environ.get("DOCKER_DOOR_PORT", "2375")))
    notified: list[str] = []
    in_shadow = shadow_active(started_on, today=day)

    for rule, row in scan(record_dir=record_dir, day=day, seen=seen, known_turns=known_turns,
                          turn_running=turn_running):
        counts[rule] = int(counts.get(rule) or 0) + 1
        if in_shadow or rule not in notify_rules:
            continue
        msg = (f"{row.get('decision')} {row.get('method')} {row.get('path')} "
               f"turn={row.get('claimed_turn') or '-'} reason={row.get('reason')}")
        if notice_fn(notify_url, notify_token, msg, rule):
            notified.append(rule)

    last_step_write_at: Optional[float] = None
    step_path = record_dir / f"steps-{day.isoformat()}.jsonl"
    if step_path.is_file():
        age = max(0.0, now.timestamp() - step_path.stat().st_mtime)
        last_step_write_at = mono - age
    elif steps:
        # Yesterday-only steps near midnight: use newest step ts.
        newest = None
        for row in steps:
            ts = _parse_ts(row.get("ts") or row.get("at"))
            if ts is not None and (newest is None or ts > newest):
                newest = ts
        if newest is not None:
            age = max(0.0, (now - newest).total_seconds())
            last_step_write_at = mono - age

    current_dead = set(dead_man(
        docker_live=docker_live,
        last_step_write_at=last_step_write_at,
        failed_writes=int(health.get("failed_writes") or 0),
        bus_down=str(health.get("bus") or "") == "down",
        now_mono=mono,
    ))
    prev = active_dead if active_dead is not None else set()
    for rule in sorted(current_dead - prev):
        counts[rule] = int(counts.get(rule) or 0) + 1
        if in_shadow or rule not in notify_rules:
            continue
        if notice_fn(notify_url, notify_token, f"{rule} health={health}", rule):
            notified.append(rule)
    if active_dead is not None:
        active_dead.clear()
        active_dead |= current_dead

    census_status = read_census_status(record_dir)
    prev_missing = None
    if last_census_missing is not None and last_census_missing:
        prev_missing = last_census_missing[0]
    try:
        cur_missing = int(census_status.get("missing") or 0) if census_status else 0
    except (TypeError, ValueError):
        cur_missing = 0
    current_census = set(census_alarms(
        census_status, now=now, prev_missing=prev_missing,
    ))
    # census_missing_rose is edge-only; drop it from the sticky active set next tick.
    sticky_census = current_census - {"census_missing_rose"}
    prev_c = active_census if active_census is not None else set()
    for rule in sorted(current_census - prev_c):
        counts[rule] = int(counts.get(rule) or 0) + 1
        if in_shadow or rule not in notify_rules:
            continue
        if notice_fn(
            notify_url, notify_token,
            f"{rule} census={census_status}", rule,
        ):
            notified.append(rule)
    if active_census is not None:
        active_census.clear()
        active_census |= sticky_census
    if last_census_missing is not None:
        last_census_missing.clear()
        last_census_missing.append(cur_missing)

    # Daily count line (always). Durable across restarts when loaded on boot.
    count_path = record_dir / f"tripwire-counts-{day.isoformat()}.json"
    count_path.write_text(json.dumps({"day": day.isoformat(), "shadow": in_shadow,
                                      "counts": dict(counts),
                                      "active_dead": sorted(current_dead),
                                      "active_census": sorted(sticky_census),
                                      "census_missing": cur_missing}, sort_keys=True) + "\n",
                          encoding="utf-8")
    return notified


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    folder = Path(os.environ.get("DOCKER_DOOR_RECORD_DIR", "/record"))
    started = load_or_init_started(folder / ".tripwire_started_on")
    # Optional absolute end date wins over day-count (operator override).
    until = os.environ.get("DOCKER_DOOR_TRIPWIRE_SHADOW_UNTIL", "").strip()
    if until:
        try:
            # Treat as "shadow while today < until".
            until_d = date.fromisoformat(until[:10])
            started = until_d - timedelta(days=SHADOW_DAYS)
        except ValueError:
            logger.warning("DOCKER_DOOR bad SHADOW_UNTIL=%r", until)
    notify_rules = notify_rules_from_env(os.environ.get("DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES", ""))
    notify_url = os.environ.get("ORION_NOTIFY_URL", "").strip()
    notify_token = os.environ.get("ORION_NOTIFY_TOKEN", "").strip()
    today = _today_utc()
    seen, skipped = seed_seen_for_day(folder, today)
    count_path = folder / f"tripwire-counts-{today.isoformat()}.json"
    counts = load_counts(count_path)
    active_dead: set[str] = set()
    active_census: set[str] = set()
    last_census_missing: list[int] = []
    if count_path.is_file():
        try:
            raw = json.loads(count_path.read_text(encoding="utf-8"))
            active_dead = {str(x) for x in (raw.get("active_dead") or []) if str(x) in DEAD_MAN_RULES}
            active_census = {
                str(x) for x in (raw.get("active_census") or []) if str(x) in CENSUS_RULES
            }
            if raw.get("census_missing") is not None:
                last_census_missing = [int(raw["census_missing"])]
        except (OSError, ValueError, TypeError):
            active_dead = set()
            active_census = set()
            last_census_missing = []
    if skipped:
        counts["skipped_while_down"] = int(counts.get("skipped_while_down") or 0) + skipped
        logger.warning("DOCKER_DOOR tripwire_seed_skipped rows=%s (not classified while down)", skipped)
    stop = {"flag": False}

    def _stop(*_a: object) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    logger.info("DOCKER_DOOR tripwires_start started_on=%s notify_rules=%s counts=%s",
                started, sorted(notify_rules), dict(counts))
    while not stop["flag"]:
        try:
            # Roll seen/counts at UTC day boundary.
            day = _today_utc()
            if day != today:
                today = day
                seen, skipped = seed_seen_for_day(folder, today)
                counts = load_counts(folder / f"tripwire-counts-{today.isoformat()}.json")
                active_dead = set()
                active_census = set()
                if skipped:
                    counts["skipped_while_down"] = int(counts.get("skipped_while_down") or 0) + skipped
            notified = tick(
                record_dir=folder, seen=seen, counts=counts, started_on=started,
                notify_rules=notify_rules, notify_url=notify_url, notify_token=notify_token,
                active_dead=active_dead, active_census=active_census,
                last_census_missing=last_census_missing,
            )
            if notified:
                logger.info("DOCKER_DOOR tripwire_notices rules=%s", notified)
        except Exception:  # noqa: BLE001
            logger.exception("DOCKER_DOOR tripwire_tick_failed")
        for _ in range(60):
            if stop["flag"]:
                break
            time.sleep(1)


if __name__ == "__main__":
    main()
