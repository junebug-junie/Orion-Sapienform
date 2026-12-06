#!/usr/bin/env python3
"""Live smoke for issue #4418: trip H6 on a system-priority hold.

Acquires a non-operator ``priority=system`` hold, heartbeats until the pool
answers ``recall``, and **fails** unless ``reason == 'background_max_hold'``
and the hold age is near ``--cap-hint-sec``. Evidence is the run's own
``lease_id`` (and its ``recalled`` / ``released`` event pair), not a generic
census join. ``SMOKE_OK`` prints ``measured_cap_sec`` from that age — the
lease's own held time is the proven cap.

This script does **not** change pool config. A short-cap live proof needs a
separate, announced operator procedure (see PROCEDURE below). Do not run a
short-cap window during Orion's sitting/round-up holds. After this PR deploys,
the pool itself refuses new non-smoke system holds while a short cap is armed
(``GPU_POOL_SHORT_SYSTEM_CAP_ARMED``); a below-floor cap without arming refuses
every new system hold and sets ``hold_caps.short_system_cap_unarmed_alarm``.

    ORION_BUS_URL=redis://... PYTHONPATH=. .venv/bin/python \
      scripts/smoke_system_h6_hold.py --cap-hint-sec 90 --pool-url http://127.0.0.1:8127

PROCEDURE (short-cap smoke; operator only, outside sitting windows):
  1. Announce the window (issue comment / Hub note) before touching the pool.
     Name that the pool will restart twice and that clawback ``recall_by`` is
     wall-clock (grace keeps elapsing while the pool is down).
  2. Confirm no live ``priority=system`` durable sitting holds you care about
     (this script refuses when ``--refuse-if-system-holds`` and /v1/pool shows any).
     Prefer draining holders first so a restart does not abort mid-grace.
  3. Set ``GPU_POOL_SHORT_SYSTEM_CAP_ARMED=true`` in the gpu-pool env, temporarily
     set ``Defaults.system_max_hold_sec`` to the smoke value (today: edit the Field
     default inside the running container's ``/app/orion/gpu_pool/config.py``), then
     ``docker restart orion-athena-gpu-pool``. Do **not** put the key in
     ``config/gpu_pool.yaml`` until every reader of that file is on a build that
     knows the field. Background cap stays 9000.
  4. Capture ``GET {pool}/health`` — require ``hold_caps.short_system_cap_armed``
     and matching ``system_max_hold_sec`` (no ``unarmed_alarm``).
  5. Run this script with ``--cap-hint-sec`` equal to the temporary cap.
  6. Restore the Field default to 9000, set ``GPU_POOL_SHORT_SYSTEM_CAP_ARMED=false``,
     restart, capture ``/health`` again.
  7. For issue #4491 durable-run proof: after durable-runs mid-node H6 release
     is deployed, open the armed window only with no live system durable
     sittings; capture that sitting's lease_id ``recalled``/``released`` pair
     (release inside clawback), then restore. Close #4491 only with those rows.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.core.bus.async_service import OrionBusAsync  # noqa: E402
from orion.gpu_pool.client import (  # noqa: E402
    acquire_hold,
    heartbeat_lease,
    release_lease,
)


HOLDER = "verify-live:4418"
SOURCE = "smoke_system_h6_hold"
EXPECTED_REASON = "background_max_hold"
# Age may drift by a tick or two past the cap.
AGE_TOLERANCE_SEC = 15.0


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode())


def capture_pool(pool_url: str, label: str) -> dict:
    """Print checkable pool facts. Caps come from /health once exposed; digest always."""
    out: dict = {"label": label}
    try:
        health = _get_json(f"{pool_url.rstrip('/')}/health")
        out["health"] = {
            "config_digest": health.get("config_digest"),
            "mode": health.get("mode"),
            "hold_caps": health.get("hold_caps"),
        }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        out["health_error"] = str(exc)
    try:
        pool = _get_json(f"{pool_url.rstrip('/')}/v1/pool")
        out["pool"] = {
            "config_digest": pool.get("config_digest"),
            "mode": pool.get("mode"),
            "system_holds": [
                {
                    "lease_id": row.get("lease_id"),
                    "holder": row.get("holder"),
                    "status": row.get("status"),
                    "role": row.get("role"),
                }
                for row in (pool.get("leases") or [])
                if row.get("priority") == "system"
                and row.get("status") in ("granted", "recalling")
            ],
        }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        out["pool_error"] = str(exc)
    print(f"POOL_CAPTURE {json.dumps(out, default=str)}")
    return out


async def run(
    *,
    cap_hint_sec: float,
    timeout_sec: float,
    pool_url: str | None,
    refuse_if_system_holds: bool,
) -> int:
    bus_url = os.environ.get("ORION_BUS_URL")
    if not bus_url:
        print("ORION_BUS_URL required", file=sys.stderr)
        return 2

    if pool_url:
        before = capture_pool(pool_url, "before")
        if refuse_if_system_holds:
            holds = (before.get("pool") or {}).get("system_holds") or []
            if holds:
                print(
                    f"REFUSE: {len(holds)} live system hold(s); "
                    "do not short-cap during sittings. "
                    f"sample={holds[0]}",
                    file=sys.stderr,
                )
                return 3
        caps = (before.get("health") or {}).get("hold_caps") or {}
        if caps:
            if caps.get("short_system_cap_unarmed_alarm") or (
                    caps.get("short_system_cap_below_floor")
                    and not caps.get("short_system_cap_armed")
            ):
                print(
                    "REFUSE: /health short-cap below floor without "
                    "GPU_POOL_SHORT_SYSTEM_CAP_ARMED (unarmed_alarm)",
                    file=sys.stderr,
                )
                return 3
            live_cap = caps.get("system_max_hold_sec")
            if live_cap is not None and abs(float(live_cap) - cap_hint_sec) > 1e-6:
                print(
                    f"REFUSE: /health hold_caps.system_max_hold_sec={live_cap!r} "
                    f"!= --cap-hint-sec {cap_hint_sec}",
                    file=sys.stderr,
                )
                return 3
            floor = float(caps.get("system_max_hold_floor_sec") or 600)
            if float(cap_hint_sec) < floor and not caps.get("short_system_cap_armed"):
                print(
                    "REFUSE: --cap-hint-sec is a short-cap window but "
                    "hold_caps.short_system_cap_armed is false",
                    file=sys.stderr,
                )
                return 3

    request_id = f"4418-smoke:{uuid.uuid4().hex[:12]}"
    bus = OrionBusAsync(url=bus_url)
    await bus.connect()
    lease_id: str | None = None
    released = False
    try:
        reply = await acquire_hold(
            bus,
            holder=HOLDER,
            work_class="agent",
            request_id=request_id,
            priority="system",
            source=SOURCE,
        )
        print(f"acquire status={reply.status} reason={reply.reason!r} lease_id={reply.lease_id}")
        if reply.status not in ("granted", "queued"):
            return 1
        lease_id = reply.lease_id
        deadline = time.monotonic() + timeout_sec

        while reply.status == "queued" and time.monotonic() < deadline:
            await asyncio.sleep(2.0)
            reply = await heartbeat_lease(bus, lease_id, source=SOURCE)
            print(f"queue-wait status={reply.status} reason={reply.reason!r}")
            if reply.status == "unavailable":
                return 1

        if reply.status == "queued":
            print(f"TIMEOUT still queued lease_id={lease_id}", file=sys.stderr)
            return 1
        if reply.status not in ("granted", "recall"):
            print(f"unexpected post-queue status {reply.status!r}", file=sys.stderr)
            return 1

        print(f"holding; expect {EXPECTED_REASON} near {cap_hint_sec}s (timeout {timeout_sec}s)")
        t0 = time.monotonic()
        while time.monotonic() < deadline:
            beat = await heartbeat_lease(bus, lease_id, source=SOURCE)
            age = time.monotonic() - t0
            print(
                f"t+{age:.1f}s heartbeat status={beat.status} "
                f"reason={beat.reason!r} recall_by={beat.recall_by}"
            )
            if beat.status == "recall":
                if beat.reason != EXPECTED_REASON:
                    print(
                        f"SMOKE_FAIL lease_id={lease_id}: recall reason "
                        f"{beat.reason!r} != {EXPECTED_REASON!r} (false pass guard)",
                        file=sys.stderr,
                    )
                    return 1
                measured_cap_sec = age
                if abs(measured_cap_sec - cap_hint_sec) > AGE_TOLERANCE_SEC:
                    print(
                        f"SMOKE_FAIL lease_id={lease_id}: measured_cap_sec "
                        f"{measured_cap_sec:.1f}s not within {AGE_TOLERANCE_SEC}s "
                        f"of cap-hint {cap_hint_sec}",
                        file=sys.stderr,
                    )
                    return 1
                print(f"RECALL lease_id={lease_id} after {measured_cap_sec:.1f}s reason={beat.reason}")
                rel = await release_lease(
                    bus, lease_id, source=SOURCE, outcome="ok",
                    detail="4418_smoke_after_recall",
                )
                released = True
                print(f"release status={rel.status} reason={rel.reason!r}")
                print(
                    f"SMOKE_OK lease_id={lease_id} reason={EXPECTED_REASON} "
                    f"measured_cap_sec={measured_cap_sec:.1f} "
                    f"cap_hint_sec={cap_hint_sec}"
                )
                print(
                    "EVIDENCE: join gpu_pool_events on this lease_id "
                    "(recalled + released pair; released.held_ms ≈ measured_cap_sec), "
                    "not a priority/reason census alone."
                )
                return 0
            if beat.status != "granted":
                print(f"unexpected status {beat.status!r}; stopping", file=sys.stderr)
                return 1
            await asyncio.sleep(2.0)
        print(f"TIMEOUT lease_id={lease_id} no recall within {timeout_sec}s", file=sys.stderr)
        return 1
    finally:
        if lease_id and not released:
            try:
                await release_lease(
                    bus, lease_id, source=SOURCE, outcome="ok", detail="4418_smoke_cleanup",
                )
            except Exception as exc:  # noqa: BLE001
                print(f"cleanup release: {exc}", file=sys.stderr)
        await bus.close()
        if pool_url:
            capture_pool(pool_url, "after_script")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cap-hint-sec", type=float, default=90.0,
                   help="Expected system_max_hold_sec for this run; measured age must match within tolerance")
    p.add_argument("--timeout-sec", type=float, default=300.0)
    p.add_argument("--pool-url", default=os.environ.get("GPU_POOL_URL", "http://127.0.0.1:8127"),
                   help="Pool HTTP base for /health and /v1/pool captures (empty to skip)")
    p.add_argument("--refuse-if-system-holds", action="store_true", default=True,
                   help="Exit 3 if /v1/pool shows a live system hold (default on)")
    p.add_argument("--allow-system-holds", action="store_true",
                   help="Override --refuse-if-system-holds")
    args = p.parse_args()
    pool_url = (args.pool_url or "").strip() or None
    refuse = args.refuse_if_system_holds and not args.allow_system_holds
    return asyncio.run(
        run(
            cap_hint_sec=args.cap_hint_sec,
            timeout_sec=args.timeout_sec,
            pool_url=pool_url,
            refuse_if_system_holds=refuse,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
