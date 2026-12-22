"""Tripwires over the door record (safe-sandbox A4).

Minute loop outside Orion's reach. The first 7 days only counted. Since 2026-12-15
(Juniper: "put all the alarms into the pending attention panel") every rule is on and
each alarm is a card in Hub's Pending Attention panel. DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES
picks the rules. Nothing here blocks a call.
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
import uuid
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
# What each alarm means, for the card. Plain words: Juniper reads these.
PLAIN = {
    "refused": "The Docker door refused a call from Orion's shell",
    "dangerous_exec": "Orion's shell ran a risky command in a container (delete, drop, or database admin login)",
    "env_leak_exec": "Orion's shell printed a container's settings, which can include passwords",
    "unknown_turn": "A Docker call named a turn that has no recorded steps",
    "no_header_while_turn": "A Docker call carried no turn id while a turn was running",
    "dead_man_quiet": "Orion's turn is using Docker but its steps stopped being recorded",
    "dead_man_failed_writes": "The Docker door could not write part of its record",
    "dead_man_bus_down": "The Docker door lost the message bus, so steps are not being recorded",
    "census_failed": "The hourly check of risky container settings failed",
    "census_stale": "The hourly check of risky container settings has not run for over 2 hours",
    "census_missing_rose": "More running containers reach the host without an approved entry",
}
# After a card for a rule, further hits for that rule wait this long and share one card.
# Hub's panel loads the newest 50 cards, so the rules that fire every day wait longer.
GROUP_SEC = 3600.0
GROUP_SEC_BY_RULE = {"refused": 6 * 3600.0, "env_leak_exec": 6 * 3600.0,
                     "unknown_turn": 24 * 3600.0, "no_header_while_turn": 24 * 3600.0}
CARDS_FILE = ".tripwire_cards.json"
CURSOR_FILE = ".tripwire_cursor.json"
EXAMPLES_PER_CARD = 5
# Claimed docker traffic within this window means "a turn is still talking to Docker".
DOCKER_LIVE_SEC = 300.0
DANGEROUS_RE = re.compile(
    r"(?:-U\s*postgres|\bDROP\b|\bTRUNCATE\b|DELETE\s+FROM|\bALTER\b|rm\s+-rf)",
    re.I,
)
ENV_RE = re.compile(r"(?:^|/)(?:env|printenv)(?:\s|$)|/proc/[^/\s]+/environ", re.I)
UUID_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
HIT_TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC")
# Rules a late read can still judge. The turn-id rules need to know which turns ran at the time.
RECOUNTABLE_RULES = frozenset({"refused", "dangerous_exec", "env_leak_exec"})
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


def _is_census_audit_row(row: Mapping[str, Any]) -> bool:
    """True for the door's own hourly census audit row (never part of a turn).

    door.py sets caller_ip from the TCP peer address, so a network caller cannot forge
    caller_ip='census'.
    """
    return row.get("caller_ip") == "census" and row.get("method") == "CENSUS"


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
    elif turn_running and not _is_census_audit_row(row):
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
        if name == "all":
            out |= set(RULES)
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


def _hit_time(when: datetime) -> str:
    return when.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _masked(text: str) -> str:
    """Text a caller can write (a path, a container name) with token-shaped runs hidden."""
    return re.sub(r"[A-Za-z0-9_]{20,}", "[long value hidden]", text)


def hit_line(row: dict[str, Any]) -> str:
    """One line about a hit for a card. Never the command itself: the host record keeps it
    unredacted, and a card goes to the bus, Postgres and Hub. call_id finds it in the record."""
    reason = str(row.get("reason") or "")
    if reason.startswith("bad_request"):
        reason = "bad_request"
    target = row.get("container") or str(row.get("path") or "").split("?", 1)[0][:120]
    ts = _parse_ts(row.get("ts") or row.get("at"))
    line = f"{_hit_time(ts)} " if ts is not None else ""
    line += f"{row.get('decision')} {row.get('method')} {_masked(str(target))}"
    word = DANGEROUS_RE.search(_cmd_text(row))
    if word:
        line += f" matched={word.group(0)}"
    if reason:
        line += f" reason={_masked(reason[:120])}"
    # The caller writes this header too. Every real turn id is a UUID.
    turn = str(row.get("claimed_turn") or "-")
    if turn != "-" and not UUID_RE.fullmatch(turn):
        turn = "[not a turn id]"
    return f"{line} turn={turn} call={row.get('call_id') or '-'}"


def send_notice(url: str, token: str, message: str, rule: str, attention_id: str = "") -> bool:
    if not url:
        return False
    # /attention/request makes a Pending Attention card. "warning" keeps it out of email.
    body = json.dumps({
        "source_service": "orion-docker-door",
        "reason": f"docker_door_{rule}",
        "severity": "warning",
        "message": message,
        "require_ack": True,
        "context": {"rule": rule},
        **({"attention_id": attention_id} if attention_id else {}),
    }).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/attention/request",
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


class Cards:
    """Queues alarms and sends them as cards: the first at once, repeats grouped.

    Called like send_notice, so tick() can hand it every hit. The queue is kept in a file,
    so a restart or a notify outage delays alarms and does not lose them. A retry reuses
    the card's id, so a send that timed out after it landed does not make a second card.
    A new hit is written to the file by save(), which the caller runs before it moves the
    cursor: a crash in between reads the rows again instead of losing or doubling them.
    """

    def __init__(self, path: Optional[Path] = None, *,
                 send: Callable[..., bool] = send_notice) -> None:
        self.path = path
        self.send = send
        self.queue: dict[str, dict[str, Any]] = {}
        self.sent_at: dict[str, float] = {}
        if path is not None and path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self.queue, self.sent_at = dict(raw["queue"]), dict(raw["sent_at"])
            except (OSError, ValueError, KeyError, TypeError):
                logger.exception("DOCKER_DOOR tripwire_cards_unreadable path=%s", path)

    def save(self) -> None:
        if self.path is not None:
            _write_json(self.path, {"queue": self.queue, "sent_at": self.sent_at})

    def __call__(self, _url: str, _token: str, message: str, rule: str) -> bool:
        card = self.queue.setdefault(rule, {"id": str(uuid.uuid4()), "count": 0, "examples": []})
        card["count"] += 1
        if len(card["examples"]) < EXAMPLES_PER_CARD and message not in card["examples"]:
            card["examples"].append(message)
        found = HIT_TIME_RE.match(message)
        at = found.group(0) if found else _hit_time(datetime.now(timezone.utc))
        card["first"] = min(card.get("first") or at, at)
        card["last"] = max(card.get("last") or at, at)
        return True

    def flush(self, url: str, token: str, *, now: Optional[float] = None) -> list[str]:
        now = time.time() if now is None else now
        sent: list[str] = []
        self.save()
        for rule in sorted(self.queue):
            last = self.sent_at.get(rule)
            if last is not None and now - last < GROUP_SEC_BY_RULE.get(rule, GROUP_SEC):
                continue
            card = self.queue[rule]
            when = card.get("first") or ""
            if card.get("last") != card.get("first"):
                when = f"{when} to {card['last']}"
            text = "\n".join([f"{PLAIN.get(rule, rule)}: {card['count']} time{'' if card['count'] == 1 else 's'}"
                              f"{f', {when}' if when else ''}.", *card["examples"]])
            if self.send(url, token, text, rule, card["id"]):
                # The id is what finds the saved row: one row in notify_requests has it.
                logger.info("DOCKER_DOOR tripwire_card_sent rule=%s attention_id=%s count=%s when=%s",
                            rule, card["id"], card["count"], when)
                self.sent_at[rule] = now
                del self.queue[rule]
                sent.append(rule)
                self.save()
        return sent


def _write_json(path: Path, data: Any) -> None:
    """Whole file or old file: a crash mid-write must not leave half a queue."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_cursor(record_dir: Path, day: date, seen: set[str]) -> None:
    _write_json(record_dir / CURSOR_FILE, {"day": day.isoformat(), "lines": len(seen)})


def resume_seen(record_dir: Path, day: date) -> Optional[set[str]]:
    """Lines of ``day`` already classified before a restart, or None with no cursor for it."""
    try:
        raw = json.loads((record_dir / CURSOR_FILE).read_text(encoding="utf-8"))
        if raw["day"] != day.isoformat():
            return None
        return {f"docker-{day.isoformat()}.jsonl:{i}" for i in range(int(raw["lines"]))}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def catch_up(folder: Path, today: date, started: date, notify_rules: set[str], url: str, token: str,
             cards: Cards) -> tuple[set[str], bool]:
    """At start: ``(today's lines already classified, whether today is being read again)``.

    Down since an earlier day: finish that day and every day up to today, then read today from its
    first line. With no usable cursor (first run with this code) today is read from its first line
    too; the code before this one sent no cards, but it did count, so those counts must restart.
    """
    resumed = resume_seen(folder, today)
    if resumed is not None:
        return resumed, False
    try:
        raw = json.loads((folder / CURSOR_FILE).read_text(encoding="utf-8"))
        day = date.fromisoformat(raw["day"])
    except (OSError, ValueError, KeyError, TypeError):
        return set(), True
    if day > today:
        return set(), True
    while day < today:
        if (folder / f"docker-{day.isoformat()}.jsonl").is_file():
            counts = load_counts(folder / f"tripwire-counts-{day.isoformat()}.json")
            _tick_day(folder, day, resume_seen(folder, day) or set(), counts, started, notify_rules,
                      url, token, cards)
            cards.save()
        day += timedelta(days=1)
        save_cursor(folder, day, set())
    return set(), False


def scan(*, record_dir: Path, day: date, seen: set[str], known_turns: set[str],
         turn_running: bool, now: Optional[datetime] = None) -> list[tuple[str, dict[str, Any]]]:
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
            rules = classify_docker_row(row, known_turns=known_turns, turn_running=turn_running)
            # A row read late (after a restart) cannot be judged by which turns run now.
            ts = _parse_ts(row.get("ts") or row.get("at"))
            if ts is not None and ((now or datetime.now(timezone.utc)) - ts).total_seconds() > TURN_RUNNING_SEC:
                rules = [r for r in rules if r not in ("unknown_turn", "no_header_while_turn")]
                if not str(row.get("claimed_turn") or "").strip() and not _is_census_audit_row(row):
                    # Counted, never a card: how many rows the turn-id rule could not judge.
                    rules.append("late_no_turn_id")
            if _is_census_audit_row(row):
                # Counted, never a card: makes census suppression visible in tripwire-counts-*.json.
                rules.append("census_rows_skipped")
            for rule in rules:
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


def _turns_now(record_dir: Path, now: datetime) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], bool]:
    """(steps, docker rows) of today and yesterday, the known turns, and whether a turn runs now."""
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
    return steps, docker_rows, known_turns, turn_running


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
    steps, docker_rows, known_turns, turn_running = _turns_now(record_dir, now)
    docker_live = bool(docker_claimed_recent(docker_rows, within_sec=DOCKER_LIVE_SEC, now=now))

    health = health if health is not None else fetch_health(int(os.environ.get("DOCKER_DOOR_PORT", "2375")))
    notified: list[str] = []
    in_shadow = shadow_active(started_on, today=day)

    for rule, row in scan(record_dir=record_dir, day=day, seen=seen, known_turns=known_turns,
                          turn_running=turn_running, now=now):
        counts[rule] = int(counts.get(rule) or 0) + 1
        if in_shadow or rule not in notify_rules:
            continue
        msg = hit_line(row)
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


def _tick_day(folder: Path, day: date, seen: set[str], counts: dict[str, int], started: date,
              notify_rules: set[str], url: str, token: str, cards: Cards,
              now: Optional[datetime] = None) -> None:
    """Classify the rows of a finished day that no tick has read, and update that day's counts.

    A row older than two minutes is judged as late by scan(); the last rows before midnight are not.
    """
    now = now or datetime.now(timezone.utc)
    _steps, _rows, known_turns, turn_running = _turns_now(folder, now)
    for rule, row in scan(record_dir=folder, day=day, seen=seen, known_turns=known_turns,
                          turn_running=turn_running, now=now):
        counts[rule] = int(counts.get(rule) or 0) + 1
        if rule in notify_rules and not shadow_active(started, today=day):
            cards(url, token, hit_line(row), rule)
    path = folder / f"tripwire-counts-{day.isoformat()}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {"day": day.isoformat()}
    path.write_text(json.dumps({**data, "counts": dict(counts)}, sort_keys=True) + "\n", encoding="utf-8")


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
    cards = Cards(folder / CARDS_FILE)
    seen, recount = catch_up(folder, today, started, notify_rules, notify_url, notify_token, cards)
    count_path = folder / f"tripwire-counts-{today.isoformat()}.json"
    counts = load_counts(count_path)
    if recount:
        for rule in RECOUNTABLE_RULES:
            counts.pop(rule, None)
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
                # Finish the old day first: its last minute has rows no tick has read.
                _tick_day(folder, today, seen, counts, started, notify_rules, notify_url, notify_token, cards)
                today = day
                seen = set()
                counts = load_counts(folder / f"tripwire-counts-{today.isoformat()}.json")
                active_dead = set()
                active_census = set()
            notified = tick(
                record_dir=folder, seen=seen, counts=counts, started_on=started,
                notify_rules=notify_rules, notify_url=notify_url, notify_token=notify_token,
                active_dead=active_dead, active_census=active_census,
                last_census_missing=last_census_missing, notice_fn=cards,
            )
            if notified:
                logger.info("DOCKER_DOOR tripwire_hits rules=%s", notified)
            cards.save()
            save_cursor(folder, today, seen)
            cards.flush(notify_url, notify_token)
        except Exception:  # noqa: BLE001
            logger.exception("DOCKER_DOOR tripwire_tick_failed")
        for _ in range(60):
            if stop["flag"]:
                break
            time.sleep(1)


if __name__ == "__main__":
    main()
