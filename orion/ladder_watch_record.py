"""Turn one ladder watch run into a row Orion can read, and publish it.

Used only by ``scripts/check_substrate_ladder_liveness.py --record`` (the cron path,
``make substrate-ladder-watch``). The watch's own Postgres session stays read-only: the row goes
out on the bus and orion-sql-writer stores it (``orion_ladder_watch_run``).

The channel is pub/sub. A run published while orion-sql-writer is down is lost; the next run is
10 minutes later. A gap in the table never means that all was well. ``run_seq`` says which it was: a
skipped number is a run whose row was lost, and no skipped number means no run got as far as being
counted. The number is taken after the checks and before the send.
"""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import itertools
import os
import socket
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from orion import substrate_ladder_liveness as ll
from orion.schemas.ladder_watch import (
    LADDER_WATCH_RUN_CHANNEL,
    LADDER_WATCH_RUN_KIND,
    MAX_ITEM_CHARS,
    MAX_ITEMS,
    MAX_LINE_CHARS,
    LadderWatchRunV1,
)

PRODUCER_NAME = "check_substrate_ladder_liveness"
PRODUCER_VERSION = "ladder-watch-record/1"
PUBLISH_TIMEOUT_SEC = 10.0
BUS_URL_KEY = "ORION_BUS_URL"
RUN_SEQ_FILE = "run_seq"
MAX_RUN_SEQ = 2**31 - 1  # the column is an integer; a bigger number would lose every row


def next_run_seq(state_dir: str) -> tuple[str, int]:
    """Count this run on the host: (counter name, number). Raises when the counter cannot be used, and then
    leaves it as it was.

    A missing file makes a new counter, named after the host and the time, at 1. A file that does not hold a
    name and a number raises: starting over would hide the loss. The new number replaces the file in one
    step, so a full disk or a kill cannot empty it.
    """
    os.makedirs(state_dir, exist_ok=True)
    path = Path(state_dir) / RUN_SEQ_FILE
    with open(f"{path}.lock", "a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
        else:
            text = f"{socket.gethostname()}:{datetime.now(timezone.utc).isoformat()} 0"
        name, _, number = text.partition(" ")
        if not 1 <= len(name) <= 200 or not number.isdecimal() or not 1 <= int(number) + 1 <= MAX_RUN_SEQ:
            raise ValueError(f"run counter holds {text[:80]!r}")
        seq = int(number) + 1
        fresh = Path(f"{path}.new")
        with open(fresh, "w", encoding="utf-8") as fh:
            fh.write(f"{name} {seq}\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(fresh, path)
        with contextlib.suppress(OSError):  # the rename too, or a power cut could give a number out twice
            folder = os.open(state_dir, os.O_RDONLY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)
    return name, seq


def _clip(text: str, limit: int = MAX_ITEM_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _items(values) -> list[str]:
    out = [_clip(v) for v in values if str(v).strip()]
    if len(out) > MAX_ITEMS:
        dropped = len(out) - (MAX_ITEMS - 1)
        out = out[: MAX_ITEMS - 1] + [f"and {dropped} more"]
    return out


def _kind(key: str) -> str:
    return "rung:detection_rate" if key.startswith("rung:detection_rate:") else key.partition(":")[0]


def _name_red_checks(keys: list[str]) -> list[str]:
    """At most MAX_ITEMS names. Each kind gives one in turn, so a storm of one kind never hides another."""
    kinds: dict[str, list[str]] = {}
    for key in sorted(keys):
        kinds.setdefault(_kind(key), []).append(key)
    in_turn = [k for turn in itertools.zip_longest(*kinds.values()) for k in turn if k is not None]
    return sorted(in_turn[:MAX_ITEMS])


def build_watch_run(
    report: ll.LadderReport, checked_at: datetime, run_seq: Optional[int] = None, run_counter: Optional[str] = None
) -> LadderWatchRunV1:
    """Pure. A check that did not run is cannot_check, and then the watch is never green."""
    could_not = _items(report.cannot_check)
    red_keys = [_clip(k) for k in report.red_keys()]
    common = dict(
        run_seq=run_seq, run_counter=run_counter, checked_at=checked_at,
        red_checks=_name_red_checks(red_keys), red_checks_total=len(red_keys),
    )
    result = "red" if report.red else ("cannot_check" if report.cannot_check else "green")
    acts = report.organ_acts
    if acts is None:
        why = next(
            (c for c in report.cannot_check if c.startswith((f"{ll.ORGAN_ACTS_KEY}:", "postgres:"))),
            f"{ll.ORGAN_ACTS_KEY}: the check did not run",
        )
        return LadderWatchRunV1(
            **common,
            watch_result="cannot_check" if result == "green" else result,
            organ_acts_verdict="cannot_check",
            organ_acts_line=_clip(why, MAX_LINE_CHARS),
            could_not_check=could_not or [_clip(why)],
        )
    return LadderWatchRunV1(
        **common,
        watch_result=result,
        organ_acts_verdict="problem" if acts.red else "ok",
        organ_acts_line=_clip(acts.summary(), MAX_LINE_CHARS),
        live_actors=acts.live,
        problems=_items(p.text for p in acts.problems),
        waiting=_items(f"{actor} (until {until})" for actor, until in acts.waiting),
        first_seen=_items(acts.arrived),
        owing=_items(acts.owing),
        could_not_check=could_not,
    )


def read_bus_url(repo: str) -> Optional[str]:
    """ORION_BUS_URL from the environment, else that one key from the checkout's root .env.

    The watch does not source the whole .env: POSTGRES_URI there would change which database
    login the watch uses.
    """
    value = (os.environ.get(BUS_URL_KEY) or "").strip()
    if value:
        return value
    try:
        lines = (Path(repo) / ".env").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        key, sep, raw = line.strip().partition("=")
        if sep and key.strip() == BUS_URL_KEY:
            return raw.strip().strip("'\"") or None
    return None


def build_envelope(row: LadderWatchRunV1):
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    return BaseEnvelope(
        kind=LADDER_WATCH_RUN_KIND,
        source=ServiceRef(name=PRODUCER_NAME, version=PRODUCER_VERSION, node=socket.gethostname()),
        correlation_id=uuid.UUID(row.run_id),
        payload=row.model_dump(mode="json"),
    )


def publish_watch_run(row: LadderWatchRunV1, bus_url: str, timeout: float = PUBLISH_TIMEOUT_SEC) -> None:
    """One short-lived bus connection. Raises on any failure, including a slow bus."""
    from orion.core.bus.async_service import OrionBusAsync

    async def _run() -> None:
        bus = OrionBusAsync(bus_url)
        await bus.connect()
        try:
            await bus.publish(LADDER_WATCH_RUN_CHANNEL, build_envelope(row))
        finally:
            await bus.close()

    async def _bounded() -> None:
        await asyncio.wait_for(_run(), timeout=timeout)

    asyncio.run(_bounded())


def _say(text: str) -> None:
    """One whole line in the cron log. A log that cannot be written never costs the row."""
    try:
        sys.stdout.flush()  # the report is buffered: without this the line lands in the middle of it
        print(text, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def record(
    report: ll.LadderReport,
    checked_at: datetime,
    repo: str,
    state_dir: str,
    *,
    publish: Callable[[LadderWatchRunV1, str], None] = publish_watch_run,
) -> tuple[bool, str]:
    """Count, build and publish one row. Never raises: (published, what to print)."""
    # Counted first, so a run that fails below still leaves its number missing from the table.
    try:
        counter, seq = next_run_seq(state_dir)
        said = f"run_seq={seq}"
        # Before the send: a run killed after this line leaves it as the only trace.
        _say(f"watch run counted {said} run_counter={counter}")
    except Exception as exc:  # noqa: BLE001 - an uncounted row is better than no row
        counter, seq, said = None, None, f"run_seq=none (counter failed: {exc.__class__.__name__}: {exc})"
        _say(f"LADDER WATCH COUNTER FAILED: {exc.__class__.__name__}: {exc}. "
             "Rows have no run_seq until it is fixed, so a lost row cannot be seen.")
    try:
        row = build_watch_run(report, checked_at, seq, counter)
        bus_url = read_bus_url(repo)
        if not bus_url:
            return False, f"{said} {BUS_URL_KEY} is not set and {Path(repo) / '.env'} does not hold it"
        publish(row, bus_url)
    except Exception as exc:  # noqa: BLE001 - recording must never mask the watch's result
        return False, f"{said} {exc.__class__.__name__}: {str(exc).strip() or 'no detail'}"
    return True, f"{said} run_id={row.run_id} organ_acts={row.organ_acts_verdict} watch={row.watch_result}"
