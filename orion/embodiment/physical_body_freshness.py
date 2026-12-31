"""Athena-side freshness rule for PhysicalBodyStateV1 (issue #4606).

The Pi publishes state on every mode/fault/owner change and as a heartbeat
(about 1 s while driving, at most every 5 s while idle). Readers must never
invent calm from silence, so the last received state is classified by its
age, not trusted forever:

- ``never_published``: nothing received since this reader started. Unknown,
  not idle.
- ``live``: last state is younger than ``LIVE_MAX_AGE_S`` (two idle
  heartbeats plus slack).
- ``stale``: older than that but younger than ``UNREACHABLE_AGE_S``.
  The last values are kept and every leaf is shown as ``stale``.
- ``unreachable``: older than ``UNREACHABLE_AGE_S``. Hermes (or its
  bus path) went quiet after being seen. Last values are kept, not zeroed.

Pure functions only; Hub and Cortex readers share them.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from orion.schemas.physical_body import PhysicalBodyStateV1

# Pi idle heartbeat is 5 s (services/orion-body-runtime/app/runtime.py
# IDLE_HEARTBEAT_S). Two missed beats plus 2 s of transport slack.
LIVE_MAX_AGE_S = 12.0
UNREACHABLE_AGE_S = 60.0
# How far the Pi clock may run behind the reader before an old observed_at
# counts against liveness. Covers normal NTP skew; a late outbox replay of an
# hour-old state is far past it and reads stale, not live.
CLOCK_SKEW_TOLERANCE_S = 30.0

FreshnessStatus = Literal["never_published", "live", "stale", "unreachable"]

_LEAVES = ("pi", "uno", "serial", "motor_driver", "battery", "e_stop", "camera", "audio")
# Leaves whose availability describes absent hardware, not a live reading.
# Age cannot make them stale.
_AGELESS = frozenset({"not_fitted", "expected_offline"})


def _utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def ages(
    state: PhysicalBodyStateV1,
    *,
    now: datetime,
    last_received_at: Optional[datetime] = None,
) -> tuple[float, Optional[float]]:
    """(observed_age_s by the Pi's observed_at, received_age_s by the reader clock).

    Their difference right after arrival is transit time plus Pi-vs-reader
    clock offset; a reader can show it so "clocks disagree" is visible."""

    now_utc = _utc(now)
    obs_age = (now_utc - _utc(state.observed_at)).total_seconds()
    rx_age = None if last_received_at is None else (now_utc - _utc(last_received_at)).total_seconds()
    return obs_age, rx_age


def classify(
    state: Optional[PhysicalBodyStateV1],
    *,
    now: Optional[datetime] = None,
    last_received_at: Optional[datetime] = None,
) -> tuple[FreshnessStatus, Optional[float]]:
    """Return (status, age_seconds) for the newest received state.

    Pass last_received_at (the reader's own clock when it last accepted any
    valid state) whenever the reader has it. Age is then measured on one
    clock, so a Pi clock running ahead cannot keep a silent body "live".
    Without it, age falls back to the Pi's observed_at.
    """

    if state is None:
        return "never_published", None
    now_utc = _utc(now or datetime.now(timezone.utc))
    obs_age = (now_utc - _utc(state.observed_at)).total_seconds()
    if last_received_at is None:
        age = max(0.0, obs_age)
    else:
        rx_age = (now_utc - _utc(last_received_at)).total_seconds()
        # Silence is measured on the reader clock (a fast Pi clock cannot keep
        # a silent body live); an old observation (backlog replay) cannot read
        # live either, beyond the skew tolerance.
        age = max(0.0, rx_age, obs_age - CLOCK_SKEW_TOLERANCE_S)
    if age <= LIVE_MAX_AGE_S:
        return "live", age
    if age <= UNREACHABLE_AGE_S:
        return "stale", age
    return "unreachable", age


def newer(a: Optional[PhysicalBodyStateV1], b: PhysicalBodyStateV1) -> bool:
    """True when ``b`` should replace ``a``. Outbox replay can deliver old
    states late; ordering is by the Pi's observed_at, never arrival order.

    Known limit: if the Pi clock steps backwards, newer states are held back
    until it catches up. Liveness does not depend on this (it uses the
    reader's receive clock), so the reader still shows the body as live."""

    if a is None:
        return True
    return _utc(b.observed_at) > _utc(a.observed_at)


def project(
    state: Optional[PhysicalBodyStateV1],
    *,
    now: Optional[datetime] = None,
    last_received_at: Optional[datetime] = None,
) -> dict[str, Any]:
    """Reader view: status + age + the last state with leaves aged honestly.

    When the state is not live, every measured leaf reads ``stale`` (or
    ``unreachable`` past the unreachable age) with its last value kept.
    ``not_fitted`` / ``expected_offline`` leaves keep their availability.
    """

    status, age = classify(state, now=now, last_received_at=last_received_at)
    if state is None:
        return {
            "status": status,
            "age_s": None,
            "observed_age_s": None,
            "received_age_s": None,
            "live_max_age_s": LIVE_MAX_AGE_S,
            "unreachable_age_s": UNREACHABLE_AGE_S,
            "state": None,
        }
    body = state.model_dump(mode="json")
    if status != "live":
        aged = "stale" if status == "stale" else "unreachable"
        for name in _LEAVES:
            leaf = body.get(name)
            if not isinstance(leaf, dict):
                continue
            if leaf.get("availability") in _AGELESS:
                continue
            if leaf.get("observed_at") is None:
                leaf["availability"] = "unknown"
                leaf["reason"] = f"reader: body state {status}, leaf never observed"
                continue
            leaf["availability"] = aged
            leaf["reason"] = f"reader: last body state {age:.0f}s old"
    obs_age, rx_age = ages(state, now=_utc(now or datetime.now(timezone.utc)), last_received_at=last_received_at)
    return {
        "status": status,
        "age_s": age,
        # Shown separately so a Pi clock offset (observed_age_s far from
        # received_age_s) reads differently from silence (both growing).
        "observed_age_s": obs_age,
        "received_age_s": rx_age,
        "live_max_age_s": LIVE_MAX_AGE_S,
        "unreachable_age_s": UNREACHABLE_AGE_S,
        "state": body,
    }
