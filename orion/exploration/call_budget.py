"""Shared model-call budget counter for replicants, explorers, and investigations (Step 7a/7b, issue #5159).

Design: ``docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md``, section "Model calls"
and "Missing questions".

Rules enforced here:
- Shared rolling 24-hour ceiling of 600 calls across ``replicant``, ``explorer``, and ``investigation``.
  Prime, curiosity runs, today's curiosity replica, and Juniper's chat turns are NOT in this count.
- Exploration share (``explorer`` + ``investigation`` combined): configurable via
  ``MODEL_CALL_EXPLORATION_SHARE``, capped at 120/24h, defaulting to 0 until live proof of cortex
  GPU-hold/seat-wait pass-through and Juniper enables it. Exploration stops at its share even while
  replicant calls remain; unused exploration capacity stays available to replicants; unused
  replicant capacity never expands exploration past its share.
- Rolling 24-hour band limits: bands 0-1 = 100, band 2 = 250, band 3 = 150, bands 4-5 = 100.
- Daytime hourly limit: at most 15 calls per rolling 1-hour window between 06:00 and 19:00
  ``America/Denver`` (uncapped hourly at night, 19:00 to 06:00 Denver).
- Reserve, consume, refund, and orphan-sweeper semantics (issue #5570):
  - A GPU hold is not a call: ten calls inside one GPU hold create ten rows and count as ten.
  - A reserved call that never reaches a model (pre-model refusal/cancellation/hold expiry, or a
    gateway early error such as ``gpu_pool_unavailable`` / ``resource_lease_rejected`` with
    ``served_by is None``) is refunded (``status = 'refunded'``) and immediately stops consuming
    24h, share, band, and hourly quota.
  - A held (``reserved``) call counts against the day, its band and the share however old it is. A
    ``consumed`` call counts for 24 hours from the later of its reservation and its settlement, so a call
    planned yesterday and sent today counts today (issue #5676).
  - A call that reaches a model (a normal reply, an upstream model error, or a post-grant gateway
    timeout/recall such as ``caller_budget_exhausted`` / ``gpu_pool_recalled`` with ``served_by``
    set) is marked ``consumed`` and stays counted even if the model call fails.
  - Callers wrap ``reserve -> dispatch`` with ``reserved_model_call(...)`` (or
    ``guard_reserved_call(...)`` for an already-reserved planned call), whose ``finally`` path
    settles via ``mark_consumed`` if the call reached a model (classified by
    ``gateway_outcome_reached_model(...)`` or explicit confirmation), else ``refund_call``.
  - One reservation covers one single model attempt, never a retry loop: callers must settle via
    ``mark_consumed`` or ``refund_call`` before retrying and take a fresh reservation for any retry.
  - ``sweep_orphaned_reservations(...)`` refunds stale ``reserved`` rows with reason ``'orphaned'``
    on both ``InMemoryCallBudget`` and ``PostgresCallBudget``: hourly-claimed rows (including all
    one-shot ``reserve_call`` / ``reserved_model_call`` rows, which stamp ``hourly_claimed_at`` at
    reserve time) after ``hourly_stale_after_sec`` (default 1860s = 31 min: 900s seat wait + 600s
    read timeout + margins for one single model attempt), and planned unclaimed rows
    (``plan_batch_id is not None`` and ``hourly_claimed_at is None``) when their plan batch is no
    longer live (``live_plan_ids`` / ``is_batch_live``). A confirmed-live planned batch is NOT
    swept at the 4h fallback ceiling so long daytime investigations waiting on the 15/h Denver cap
    survive. It goes back as ``'held_too_long'`` once held for ``max_hold_sec`` (default 24h): a paused run, or
    one with no deadline that waits for a card, may never close, and held calls always count. ``unclaimed_stale_after_sec`` applies only when no liveness signal is supplied, when
    ``is_batch_live`` answers ``None`` (unknown), or to an unclaimed row without a ``plan_batch_id``.
    So ``plan_batch_id`` should be the durable run id: an id the run registry does not know reads as
    unknown, not dead.
  - A swept row is a guess that the caller died. If that caller was only slow and its call reached a
    model, ``mark_consumed`` takes the row back from ``refunded/orphaned`` to ``consumed``, so the call
    is counted. If the freed slot was reused meanwhile, the count shows both calls and may pass a limit.
    The row keeps ``refund_reason = 'orphaned'`` and ``refunded_at`` (the sweep time), so
    ``consumed`` + ``orphaned`` reads as "swept, then reached a model".
  - ``guard_reserved_call(...)`` claims the hour on enter. When the hour is full, ``allowed`` is False and
    the row stays reserved: the call is waiting, not dead. Try again later with a new guard.
  - Call ``guard.mark_dispatched()`` right before sending. After it, an exception, a timeout or an
    unclear reply is counted, because the model may have run. Only a gateway error in
    ``PRE_MODEL_GATEWAY_ERRORS`` (or the caller's own ``mark_refund``) still refunds.
  - ``mark_dispatched`` also stamps ``dispatched_at`` in the row, so a crash does not lose it. It raises, and the
    call must not be sent, when the row was already sent, was swept, or has no hour. A new guard on a row that was
    already sent is refused (``call_not_reserved``): a resumed run takes a fresh reservation. A sent row that
    nobody settles is counted by the sweeper (``consumed``), not given back. That row reads ``refund_reason =
    'swept_sent'``: counted because the model may have run, with no receipt. If its caller answers late, a
    receipt clears the marker and a pre-model error gives the call back.
  - Only the guard that sent a call can refund it (``sent_but_no_model_ran``). A plain ``refund_call`` or
    ``refund_calls`` leaves a sent call counted, so a resumed run can pass every id of its old plan.
  - Planned call ids are unique, so one run can plan more than once under the same ``plan_batch_id``. Calls an
    earlier plan did not use stay reserved while that run is live: refund them before planning again.
  - A planned call that reaches a model without ``claim_hourly_slot`` is still counted in the hour it was
    consumed, so an hour can read above 15. That is a caller that skipped the gate, not a free call:
    refusing to count it would hide a real model call.
- Effective share & counted-not-carded refusals (issue #5571):
  - Each reservation stamps ``exploration_share_at_reserve``. Each refusal is recorded in
    ``model_call_budget_refusal`` with ``exploration_share_at_refusal``.
  - Refused work, not retries (issue #5620): a call that keeps asking adds to ``attempts`` on one row
    per piece of work, op, reason, share and UTC clock hour. ``work_key`` is ``caller_ref``, else
    ``plan_batch_id``, else ``call_id``, else the row's own id. So ``caller_ref`` must name the piece of work (a run id), never
    the service: two jobs that share a ``caller_ref`` count as one. The reserve functions raise unless it reads
    ``<kind>:<id>``; only a planned batch that gives its ``plan_batch_id`` may leave it out.
  - ``prune_refusals(...)`` deletes rows older than ``REFUSAL_RETENTION`` and always keeps the newest.
  - ``BudgetSnapshot`` and ``orion_scope.model_call_budget_status`` expose
    ``exploration_share_effective`` (latest stamped share; ``None``/``NULL`` before any caller
    runs), ``exploration_share_min_24h`` / ``exploration_share_max_24h`` (24h stamp spread, so
    disagreement between callers or a mid-day change is visible), ``refused_work_24h`` (pieces of work
    refused), ``refused_24h`` (the largest single ask of each piece of work, summed: a plan of 4 refused is 4,
    ten one-call asks from one run are 1),
    ``refused_by_reason_24h`` (the same per reason; work refused for two reasons is in both), and
    ``refused_events_24h`` (attempts) without polluting active call counts. A row counts by its last
    attempt, so ``refused_events_24h`` can include attempts up to one hour older than the window.
  - ``REFUSAL_REASONS`` is the whole vocabulary of refusal reasons, and v2's CHECK holds the same list.
    ``refused_work_24h``, ``refused_24h`` and ``refused_events_24h`` leave out ``CALLER_MISTAKE_REASONS`` (a claim on a call
    that is gone, already sent or already settled); ``refused_by_reason_24h`` keeps them, so its sum can be larger. A
    claim on a call the sweeper took back is ``call_swept`` and does count: the budget said no, not the
    caller.
  - ``refund_reason`` on an event is a different field and stays free text: ``orphaned``,
    ``not_reached_model``, ``pre_model_no_response``, ``pre_model:<gateway error>``,
    ``caller_exception:<class>``, or a caller's own words.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence
from uuid import uuid4
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

TABLE_NAME = "model_call_budget_event"
REFUSAL_TABLE_NAME = "model_call_budget_refusal"
# Advisory transaction lock key so concurrent writers serialize budget checks + inserts cleanly.
CALL_BUDGET_LOCK_KEY = 6001201501

DAILY_TOTAL_LIMIT = 600
EXPLORATION_SHARE_MAX = 120
DEFAULT_EXPLORATION_SHARE = 0
EXPLORATION_SHARE_ENV = "MODEL_CALL_EXPLORATION_SHARE"

DAYTIME_HOURLY_LIMIT = 15
DAYTIME_START_HOUR = 6
DAYTIME_END_HOUR = 19
DAYTIME_TZ_NAME = "America/Denver"
DAYTIME_TZ = ZoneInfo(DAYTIME_TZ_NAME)

ROLLING_DAY_WINDOW = timedelta(hours=24)
ROLLING_HOUR_WINDOW = timedelta(hours=1)

# Stale-reservation sweeper defaults (issue #5570):
# - Hourly-claimed rows: 31 min = 900s seat wait + model read + margins.
# - Planned unclaimed rows: 4h fallback ceiling when no liveness signal is supplied (or plan_batch_id is None).
DEFAULT_HOURLY_STALE_AFTER_SEC = 1860.0
DEFAULT_UNCLAIMED_STALE_AFTER_SEC = 14400.0
# A planned call that was never sent goes back after this, even when its run is live (issue #5676).
DEFAULT_MAX_HOLD_SEC = 86400.0
REASON_ORPHANED = "orphaned"
REASON_HELD_TOO_LONG = "held_too_long"  # the run is live, but it held an unsent planned call for the maximum time
REASON_SWEPT_SENT = "swept_sent"  # counted by the sweeper without a receipt: sent, and its caller never came back
# Refusal rows older than this are deleted, except the newest one: it carries the latest share stamp (issue #5620).
REFUSAL_RETENTION = timedelta(days=7)

UseKind = Literal["replicant", "explorer", "investigation"]
BandGroup = Literal["bands_0_1", "band_2", "band_3", "bands_4_5"]
CallStatus = Literal["reserved", "consumed", "refunded"]
RefusalOp = Literal["reserve_call", "reserve_planned_calls", "claim_hourly_slot"]

COUNTED_USES: tuple[UseKind, ...] = ("replicant", "explorer", "investigation")
EXPLORATION_USES: frozenset[str] = frozenset({"explorer", "investigation"})
NON_COUNTED_USES: tuple[str, ...] = ("prime", "curiosity", "curiosity_replica", "juniper_turn")

BAND_GROUPS: tuple[BandGroup, ...] = ("bands_0_1", "band_2", "band_3", "bands_4_5")
DEFAULT_BAND_LIMITS: Mapping[str, int] = {
    "bands_0_1": 100,
    "band_2": 250,
    "band_3": 150,
    "bands_4_5": 100,
}

REASON_EXPLORATION_SHARE_ZERO = "exploration_share_zero"
REASON_EXPLORATION_SHARE_EXHAUSTED = "exploration_share_exhausted"
REASON_BAND_LIMIT_EXHAUSTED = "band_limit_exhausted"
REASON_DAILY_TOTAL_EXHAUSTED = "daily_total_exhausted"
REASON_DAYTIME_HOURLY_EXHAUSTED = "daytime_hourly_exhausted"
REASON_CALL_NOT_FOUND = "call_not_found"
REASON_CALL_NOT_RESERVED = "call_not_reserved"
REASON_CALL_SWEPT = "call_swept"  # the sweeper took the slot back before the caller claimed its hour

# Not the budget saying no: the caller claimed a call that does not exist, or is already sent or settled.
CALLER_MISTAKE_REASONS: frozenset[str] = frozenset({REASON_CALL_NOT_FOUND, REASON_CALL_NOT_RESERVED})
# Every value model_call_budget_refusal.reason may hold. A new one needs a migration for the CHECK in
# manual_migration_model_call_budget_v2.sql.
REFUSAL_REASONS: frozenset[str] = CALLER_MISTAKE_REASONS | {
    REASON_EXPLORATION_SHARE_ZERO,
    REASON_EXPLORATION_SHARE_EXHAUSTED,
    REASON_BAND_LIMIT_EXHAUSTED,
    REASON_DAILY_TOTAL_EXHAUSTED,
    REASON_DAYTIME_HOURLY_EXHAUSTED,
    REASON_CALL_SWEPT,
}

# States only the sweeper writes. A caller that was slow, not dead, may still settle these rows.
SWEPT_STATES = frozenset(
    {("refunded", REASON_ORPHANED), ("refunded", REASON_HELD_TOO_LONG), ("consumed", REASON_SWEPT_SENT)}
)


def _unclaimable_reason(status: str, refund_reason: Optional[str]) -> str:
    """Why a call that is no longer reserved cannot claim an hour: swept (ours) or settled (the caller's)."""
    if status == "refunded" and (status, refund_reason) in SWEPT_STATES:
        return REASON_CALL_SWEPT
    return REASON_CALL_NOT_RESERVED


# Gateway raw.error codes that fail BEFORE a model ever receives the request (served_by is None).
# These MUST trigger refund_call(); post-grant errors like "timeout" (caller_budget_exhausted) and
# "gpu_pool_recalled" ran on a granted model (served_by set) and MUST stay consumed.
PRE_MODEL_GATEWAY_ERRORS: frozenset[str] = frozenset(
    {
        "gpu_pool_unavailable",
        "resource_lease_rejected",
        "no_pool_grant",
    }
)


def gateway_outcome_reached_model(
    raw: Optional[Mapping[str, Any]],
    *,
    served_by: Optional[str] = None,
) -> bool:
    """Return True iff a gateway response reached a model (consume), False if pre-model (refund).

    Authoritative boundary (matching ``manual_migration_model_call_budget_v1.sql``):
      * ``raw.error`` in ``PRE_MODEL_GATEWAY_ERRORS`` (``gpu_pool_unavailable`` including
        ``details.reason="deadline"`` / ``"shed"``, or ``resource_lease_rejected``) -> False (refund).
      * Any response with ``served_by`` set (including ``raw.error="timeout"`` with
        ``details.reason="caller_budget_exhausted"``, ``raw.error="gpu_pool_recalled"``, upstream
        model errors, or a normal completion) -> True (consume).
      * Missing/empty ``raw`` with ``served_by is None`` (transport/dispatch error before reaching
        a model) -> False (refund).
    """
    err = str((raw or {}).get("error") or "").strip() if isinstance(raw, Mapping) else ""
    if err in PRE_MODEL_GATEWAY_ERRORS:
        return False
    if served_by is not None and str(served_by).strip():
        return True
    if err:
        # Post-grant error codes (timeout / gpu_pool_recalled / upstream_error) count as reached
        # even if a wrapper omitted served_by; unknown transport failures pass raw=None.
        return err in {"timeout", "gpu_pool_recalled", "upstream_error"}
    return isinstance(raw, Mapping) and len(raw) > 0


def is_counted_use(use_kind: str) -> bool:
    """Return True iff ``use_kind`` counts against the shared 600/24h ceiling."""
    return use_kind in COUNTED_USES


def validate_use_kind(use_kind: str) -> UseKind:
    if use_kind not in COUNTED_USES:
        raise ValueError(
            f"use_kind must be one of {COUNTED_USES} (non-counted uses like {NON_COUNTED_USES} "
            f"are excluded from the 600/24h counter); got {use_kind!r}"
        )
    return use_kind  # type: ignore[return-value]


def validate_caller_ref(caller_ref: Optional[str]) -> str:
    """The piece of work a call is for, as ``<kind>:<id>`` (``explorer:<pick id>``). Raises on anything else.

    A bare service name would merge the refusals of unrelated work into one row, and no name at all would
    count every retry of one piece of work as new work (issue #5619). A constant id still passes: the live
    rows of ``model_call_budget_refusal`` show that, not this check.
    """
    kind, sep, ident = caller_ref.partition(":") if isinstance(caller_ref, str) else ("", "", "")
    if not sep or not kind.strip() or not ident.strip():
        raise ValueError(f"caller_ref must read '<kind>:<id>' and name one piece of work; got {caller_ref!r}")
    return caller_ref


def band_group_for(band: int) -> BandGroup:
    """Map an integer rhythm band (0..5) to its spec band group."""
    if isinstance(band, bool) or not isinstance(band, int) or band < 0 or band > 5:
        raise ValueError(f"band must be an integer in 0..5; got {band!r}")
    if band <= 1:
        return "bands_0_1"
    if band == 2:
        return "band_2"
    if band == 3:
        return "band_3"
    return "bands_4_5"


def _require_aware_utc(dt: datetime, name: str = "now") -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware; got naive datetime {dt!r}")
    return dt.astimezone(timezone.utc)


def _validate_positive_seconds(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number of seconds; got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a positive finite number of seconds; got {value!r}")
    return fval


@dataclass(frozen=True)
class CallBudgetConfig:
    """Immutable configuration for the shared model-call counter."""

    daily_total_limit: int = DAILY_TOTAL_LIMIT
    exploration_share: int = DEFAULT_EXPLORATION_SHARE
    band_limits: Mapping[str, int] = field(default_factory=lambda: dict(DEFAULT_BAND_LIMITS))
    daytime_hourly_limit: int = DAYTIME_HOURLY_LIMIT
    daytime_start_hour: int = DAYTIME_START_HOUR
    daytime_end_hour: int = DAYTIME_END_HOUR
    timezone_name: str = DAYTIME_TZ_NAME

    def __post_init__(self) -> None:
        if isinstance(self.daily_total_limit, bool) or self.daily_total_limit <= 0:
            raise ValueError(f"daily_total_limit must be > 0; got {self.daily_total_limit!r}")
        if (
            isinstance(self.exploration_share, bool)
            or not isinstance(self.exploration_share, int)
            or self.exploration_share < 0
            or self.exploration_share > EXPLORATION_SHARE_MAX
        ):
            raise ValueError(
                f"exploration_share must be an integer in 0..{EXPLORATION_SHARE_MAX}; "
                f"got {self.exploration_share!r}"
            )
        if self.exploration_share > self.daily_total_limit:
            raise ValueError(
                f"exploration_share ({self.exploration_share}) cannot exceed "
                f"daily_total_limit ({self.daily_total_limit})"
            )
        if isinstance(self.daytime_hourly_limit, bool) or self.daytime_hourly_limit <= 0:
            raise ValueError(f"daytime_hourly_limit must be > 0; got {self.daytime_hourly_limit!r}")
        if not (0 <= self.daytime_start_hour < self.daytime_end_hour <= 24):
            raise ValueError(
                f"daytime hours must satisfy 0 <= start < end <= 24; "
                f"got {self.daytime_start_hour}..{self.daytime_end_hour}"
            )
        ZoneInfo(self.timezone_name)
        normalized_bands: dict[str, int] = {}
        for group in BAND_GROUPS:
            if group not in self.band_limits:
                raise ValueError(f"band_limits missing required group {group!r}")
            val = self.band_limits[group]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"band_limits[{group!r}] must be a non-negative int; got {val!r}")
            normalized_bands[group] = val
        extra = set(self.band_limits) - set(BAND_GROUPS)
        if extra:
            raise ValueError(f"band_limits contains unknown groups: {sorted(extra)}")
        object.__setattr__(self, "band_limits", normalized_bands)

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "CallBudgetConfig":
        """Build config from environment variables.

        ``MODEL_CALL_EXPLORATION_SHARE`` defaults to ``0`` (exploration off until live proof and
        explicit Juniper enablement) and may not exceed 120.
        """
        source = os.environ if env is None else env
        raw_share = source.get(EXPLORATION_SHARE_ENV)
        if raw_share is None or str(raw_share).strip() == "":
            share = DEFAULT_EXPLORATION_SHARE
        else:
            try:
                share = int(str(raw_share).strip())
            except ValueError as exc:
                raise ValueError(
                    f"{EXPLORATION_SHARE_ENV} must be an integer in 0..{EXPLORATION_SHARE_MAX}; "
                    f"got {raw_share!r}"
                ) from exc
        return cls(exploration_share=share)


@dataclass(frozen=True)
class CallBudgetEvent:
    """One model-call reservation row in ``model_call_budget_event``."""

    call_id: str
    use_kind: UseKind
    band: int
    band_group: BandGroup
    status: CallStatus
    reserved_at: datetime
    hourly_claimed_at: Optional[datetime] = None
    consumed_at: Optional[datetime] = None
    refunded_at: Optional[datetime] = None
    refund_reason: Optional[str] = None
    caller_ref: Optional[str] = None
    gpu_lease_id: Optional[str] = None
    plan_batch_id: Optional[str] = None
    exploration_share_at_reserve: Optional[int] = None
    dispatched_at: Optional[datetime] = None


@dataclass(frozen=True)
class CallBudgetRefusal:
    """One counted-not-carded refusal row in ``model_call_budget_refusal``."""

    refusal_id: str
    refused_at: datetime
    op: RefusalOp
    reason: str
    exploration_share_at_refusal: int
    use_kind: Optional[UseKind] = None
    band: Optional[int] = None
    band_group: Optional[BandGroup] = None
    requested_count: int = 1
    caller_ref: Optional[str] = None
    call_id: Optional[str] = None
    work_key: Optional[str] = None
    attempts: int = 1
    last_refused_at: Optional[datetime] = None


def _refusal_identity(
    *,
    utc_now: datetime,
    op: str,
    reason: str,
    share: int,
    use_kind: Optional[str],
    band: Optional[int],
    caller_ref: Optional[str],
    plan_batch_id: Optional[str],
    call_id: Optional[str],
) -> tuple[str, str]:
    """``(refusal_id, work_key)``: the same work refused the same way in one clock hour gets the same id.

    The share is part of the id, so a share changed within the hour keeps both stamps.
    """
    work_key = caller_ref or plan_batch_id or call_id
    if not work_key:
        fresh = f"mcr-{uuid4().hex}"
        return fresh, fresh
    hour = utc_now.replace(minute=0, second=0, microsecond=0).isoformat()
    raw = json.dumps([work_key, use_kind, band, op, reason, share, hour])
    return f"mcr-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:32]}", work_key


@dataclass(frozen=True)
class BudgetSnapshot:
    """Current rolling usage, remaining capacity, effective share, and 24h refusals at ``as_of``."""

    as_of: datetime
    total_used_24h: int
    total_remaining_24h: int
    exploration_used_24h: int
    exploration_remaining_24h: int
    replicant_used_24h: int
    explorer_used_24h: int
    investigation_used_24h: int
    band_used_24h: Mapping[str, int]
    band_remaining_24h: Mapping[str, int]
    hourly_used_1h: int
    hourly_remaining_1h: Optional[int]
    is_daytime_denver: bool
    config: CallBudgetConfig
    exploration_share_effective: Optional[int] = None
    refused_24h: int = 0
    refused_by_reason_24h: Mapping[str, int] = field(default_factory=dict)
    refused_events_24h: int = 0
    exploration_share_min_24h: Optional[int] = None
    exploration_share_max_24h: Optional[int] = None
    refused_work_24h: int = 0


@dataclass(frozen=True)
class ReservationResult:
    """Outcome of a single-call or planned-batch reservation attempt."""

    allowed: bool
    call_ids: tuple[str, ...]
    reason: Optional[str]
    snapshot: BudgetSnapshot

    @property
    def call_id(self) -> Optional[str]:
        return self.call_ids[0] if len(self.call_ids) == 1 else None


@dataclass(frozen=True)
class HourlyClaimResult:
    """Outcome of claiming a daytime/night hourly slot for an already-reserved call."""

    allowed: bool
    call_id: str
    reason: Optional[str]
    snapshot: BudgetSnapshot


@dataclass(frozen=True)
class SweepResult:
    """Outcome of sweeping stale ``reserved`` rows: unsent calls go back, sent ones are counted."""

    refunded_call_ids: tuple[str, ...]
    hourly_refunded: int
    unclaimed_refunded: int
    checked_at: datetime
    counted_call_ids: tuple[str, ...] = ()
    held_too_long_refunded: int = 0

    @property
    def total_refunded(self) -> int:
        return len(self.refunded_call_ids)


# --- Pure budget evaluation & staleness classification (zero I/O) -----------------------------------------------------


def is_denver_daytime(now: datetime, *, config: Optional[CallBudgetConfig] = None) -> bool:
    """Return True when ``now`` falls in ``[06:00, 19:00)`` in ``America/Denver``."""
    cfg = config or CallBudgetConfig()
    utc_now = _require_aware_utc(now, "now")
    local = utc_now.astimezone(cfg.tz)
    return cfg.daytime_start_hour <= local.hour < cfg.daytime_end_hour


def _counts_today(ev: CallBudgetEvent, utc_now: datetime, day_cutoff: datetime) -> bool:
    """A held call always counts. A consumed one counts for 24 h from the later of reserve and settle (issue #5676).

    Same rule as ``ACTIVE_COUNTS_SQL`` and ``orion_scope.model_call_budget_status``: change all three together.
    """
    reserved_utc = _require_aware_utc(ev.reserved_at, "reserved_at")
    if ev.status == "refunded" or reserved_utc > utc_now:
        return False
    if ev.status == "reserved" or ev.consumed_at is None:
        return True
    return max(reserved_utc, _require_aware_utc(ev.consumed_at, "consumed_at")) > day_cutoff


def evaluate_snapshot(
    events: Iterable[CallBudgetEvent],
    now: datetime,
    *,
    config: Optional[CallBudgetConfig] = None,
    refusals: Iterable[CallBudgetRefusal] = (),
) -> BudgetSnapshot:
    """Compute rolling 24h/1h counts, effective exploration share, and 24h refusals at ``now``."""
    cfg = config or CallBudgetConfig()
    utc_now = _require_aware_utc(now, "now")
    day_cutoff = utc_now - ROLLING_DAY_WINDOW
    hour_cutoff = utc_now - ROLLING_HOUR_WINDOW

    total_used = 0
    replicant_used = 0
    explorer_used = 0
    investigation_used = 0
    band_used: dict[str, int] = {group: 0 for group in BAND_GROUPS}
    hourly_used = 0

    latest_share_ts: Optional[datetime] = None
    latest_share_priority = 2
    latest_share_val: Optional[int] = None
    share_min_24h: Optional[int] = None
    share_max_24h: Optional[int] = None

    def _observe_share(ts: datetime, priority: int, share: int) -> None:
        nonlocal latest_share_ts, latest_share_priority, latest_share_val
        nonlocal share_min_24h, share_max_24h
        if ts > utc_now:
            return
        if (
            latest_share_ts is None
            or ts > latest_share_ts
            or (ts == latest_share_ts and priority < latest_share_priority)
        ):
            latest_share_ts = ts
            latest_share_priority = priority
            latest_share_val = share
        if day_cutoff < ts <= utc_now:
            share_min_24h = share if share_min_24h is None else min(share_min_24h, share)
            share_max_24h = share if share_max_24h is None else max(share_max_24h, share)

    for ev in events:
        reserved_utc = _require_aware_utc(ev.reserved_at, "reserved_at")
        if ev.exploration_share_at_reserve is not None:
            _observe_share(reserved_utc, 0, ev.exploration_share_at_reserve)
        if ev.status == "refunded":
            continue
        if _counts_today(ev, utc_now, day_cutoff):
            total_used += 1
            if ev.use_kind == "replicant":
                replicant_used += 1
            elif ev.use_kind == "explorer":
                explorer_used += 1
            elif ev.use_kind == "investigation":
                investigation_used += 1
            band_used[ev.band_group] = band_used.get(ev.band_group, 0) + 1
        if ev.hourly_claimed_at is not None:
            claimed_utc = _require_aware_utc(ev.hourly_claimed_at, "hourly_claimed_at")
            if hour_cutoff < claimed_utc <= utc_now:
                hourly_used += 1

    refused_events_24h = 0
    largest_ask: dict[str, int] = {}
    largest_ask_by_reason: dict[tuple[str, str], int] = {}
    for ref in refusals:
        refused_utc = _require_aware_utc(ref.last_refused_at or ref.refused_at, "last_refused_at")
        _observe_share(refused_utc, 1, ref.exploration_share_at_refusal)
        if day_cutoff < refused_utc <= utc_now:
            work = ref.work_key or ref.refusal_id
            if ref.reason not in CALLER_MISTAKE_REASONS:
                largest_ask[work] = max(largest_ask.get(work, 0), ref.requested_count)
                refused_events_24h += ref.attempts
            by_reason_key = (ref.reason, work)
            largest_ask_by_reason[by_reason_key] = max(
                largest_ask_by_reason.get(by_reason_key, 0), ref.requested_count
            )
    refused_by_reason: dict[str, int] = {}
    for (reason, _work), calls in largest_ask_by_reason.items():
        refused_by_reason[reason] = refused_by_reason.get(reason, 0) + calls

    exploration_used = explorer_used + investigation_used
    daytime = is_denver_daytime(utc_now, config=cfg)
    band_remaining = {
        group: max(0, cfg.band_limits[group] - band_used[group])
        for group in BAND_GROUPS
    }
    hourly_remaining = max(0, cfg.daytime_hourly_limit - hourly_used) if daytime else None

    return BudgetSnapshot(
        as_of=utc_now,
        total_used_24h=total_used,
        total_remaining_24h=max(0, cfg.daily_total_limit - total_used),
        exploration_used_24h=exploration_used,
        exploration_remaining_24h=max(0, cfg.exploration_share - exploration_used),
        replicant_used_24h=replicant_used,
        explorer_used_24h=explorer_used,
        investigation_used_24h=investigation_used,
        band_used_24h=band_used,
        band_remaining_24h=band_remaining,
        hourly_used_1h=hourly_used,
        hourly_remaining_1h=hourly_remaining,
        is_daytime_denver=daytime,
        config=cfg,
        exploration_share_effective=latest_share_val,
        refused_24h=sum(largest_ask.values()),
        refused_by_reason_24h=refused_by_reason,
        refused_events_24h=refused_events_24h,
        exploration_share_min_24h=share_min_24h,
        exploration_share_max_24h=share_max_24h,
        refused_work_24h=len(largest_ask),
    )


def check_reservation_refusal(
    snapshot: BudgetSnapshot,
    use_kind: UseKind,
    band_group: BandGroup,
    *,
    count: int = 1,
    claim_hourly: bool = True,
) -> Optional[str]:
    """Return a refusal reason if ``count`` calls cannot be admitted, else ``None``.

    Check order matches the spec (section "Model calls", steps 2 and 3):
    1. Exploration share (for ``explorer`` / ``investigation``).
    2. Band rolling-24h limit.
    3. Daily rolling-24h total ceiling (600).
    4. Daytime hourly ceiling (15/h during 06:00-19:00 America/Denver) when ``claim_hourly`` is True.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError(f"count must be a positive integer; got {count!r}")
    cfg = snapshot.config
    if use_kind in EXPLORATION_USES:
        if cfg.exploration_share == 0:
            return REASON_EXPLORATION_SHARE_ZERO
        if snapshot.exploration_used_24h + count > cfg.exploration_share:
            return REASON_EXPLORATION_SHARE_EXHAUSTED
    if snapshot.band_used_24h[band_group] + count > cfg.band_limits[band_group]:
        return REASON_BAND_LIMIT_EXHAUSTED
    if snapshot.total_used_24h + count > cfg.daily_total_limit:
        return REASON_DAILY_TOTAL_EXHAUSTED
    if claim_hourly and snapshot.is_daytime_denver:
        if snapshot.hourly_used_1h + count > cfg.daytime_hourly_limit:
            return REASON_DAYTIME_HOURLY_EXHAUSTED
    return None


def _classify_stale_reserved(
    reserved_rows: Iterable[tuple[str, datetime, Optional[datetime], Optional[str]]],
    now: datetime,
    *,
    hourly_stale_after_sec: float = DEFAULT_HOURLY_STALE_AFTER_SEC,
    unclaimed_stale_after_sec: float = DEFAULT_UNCLAIMED_STALE_AFTER_SEC,
    max_hold_sec: float = DEFAULT_MAX_HOLD_SEC,
    live_plan_ids: Optional[Iterable[str]] = None,
    is_batch_live: Optional[Callable[[str], Optional[bool]]] = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Partition ``status='reserved'`` rows into ``(hourly_stale_ids, unclaimed_stale_ids, held_too_long_ids)``.

    Rules (issue #5570):
    - Hourly-claimed rows (``hourly_claimed_at is not None`` — includes all one-shot ``reserve_call``
      / ``reserved_model_call`` rows, which stamp ``hourly_claimed_at`` at reserve time, plus planned
      rows that have claimed an hourly slot): stale once
      ``hourly_claimed_at <= now - hourly_stale_after_sec`` (default 1860s = 31 min). Never swept by
      plan-batch liveness.
    - Planned unclaimed rows (``hourly_claimed_at is None`` and ``plan_batch_id is not None``):
      - When a liveness signal (``live_plan_ids`` and/or ``is_batch_live``) is supplied: stale
        immediately if the plan batch is reported not live; if confirmed live, NOT swept by the
        ``unclaimed_stale_after_sec`` fallback ceiling so long daytime investigations waiting on the
        15/h Denver limit survive. It is held too long once ``reserved_at <= now - max_hold_sec``.
      - When no liveness signal is supplied, or ``is_batch_live`` returns ``None`` (it does not know this
        batch): stale once
        ``reserved_at <= now - unclaimed_stale_after_sec`` (fallback ceiling).
    - Non-batch unclaimed rows (``hourly_claimed_at is None`` and ``plan_batch_id is None``):
      never swept by batch liveness; stale only once ``reserved_at <= now - unclaimed_stale_after_sec``.
    """
    utc_now = _require_aware_utc(now, "now")
    hourly_sec = _validate_positive_seconds(hourly_stale_after_sec, "hourly_stale_after_sec")
    unclaimed_sec = _validate_positive_seconds(unclaimed_stale_after_sec, "unclaimed_stale_after_sec")
    hourly_cutoff = utc_now - timedelta(seconds=hourly_sec)
    unclaimed_cutoff = utc_now - timedelta(seconds=unclaimed_sec)
    hold_cutoff = utc_now - timedelta(seconds=_validate_positive_seconds(max_hold_sec, "max_hold_sec"))

    if isinstance(live_plan_ids, (str, bytes)):
        raise TypeError("live_plan_ids must be an iterable of batch IDs, not str/bytes")
    has_liveness = live_plan_ids is not None or is_batch_live is not None
    live_set = frozenset(live_plan_ids) if live_plan_ids is not None else None
    batch_live_cache: dict[str, Optional[bool]] = {}

    hourly_stale: list[str] = []
    unclaimed_stale: list[str] = []
    held_too_long: list[str] = []
    for call_id, reserved_at, hourly_claimed_at, plan_batch_id in reserved_rows:
        reserved_utc = _require_aware_utc(reserved_at, "reserved_at")
        if hourly_claimed_at is not None:
            claimed_utc = _require_aware_utc(hourly_claimed_at, "hourly_claimed_at")
            if claimed_utc <= hourly_cutoff:
                hourly_stale.append(call_id)
            continue

        batch_live: Optional[bool] = None
        if has_liveness and plan_batch_id is not None:
            batch_live = True
            if live_set is not None:
                batch_live = plan_batch_id in live_set
            if batch_live and is_batch_live is not None:
                if plan_batch_id not in batch_live_cache:
                    batch_live_cache[plan_batch_id] = is_batch_live(plan_batch_id)
                batch_live = batch_live_cache[plan_batch_id]
        if batch_live is None:
            if reserved_utc <= unclaimed_cutoff:
                unclaimed_stale.append(call_id)
        elif not batch_live:
            unclaimed_stale.append(call_id)
        elif reserved_utc <= hold_cutoff:
            held_too_long.append(call_id)

    return tuple(hourly_stale), tuple(unclaimed_stale), tuple(held_too_long)


def _log_refusal(
    *,
    op: str,
    reason: str,
    snap: BudgetSnapshot,
    use_kind: Optional[str] = None,
    band: Optional[int] = None,
    count: int = 1,
    caller_ref: Optional[str] = None,
    call_id: Optional[str] = None,
) -> None:
    """Emit a structured log line on every budget refusal so refusals never vanish in silence."""
    logger.info(
        "model_call_budget_refused op=%s reason=%s use_kind=%s band=%s count=%d "
        "total_used_24h=%d exploration_used_24h=%d exploration_share=%d hourly_used_1h=%d "
        "is_daytime_denver=%s caller_ref=%s call_id=%s",
        op,
        reason,
        use_kind,
        band,
        count,
        snap.total_used_24h,
        snap.exploration_used_24h,
        snap.config.exploration_share,
        snap.hourly_used_1h,
        snap.is_daytime_denver,
        caller_ref,
        call_id,
    )


def _last_touched(claimed_at: Optional[datetime], dispatched_at: Optional[datetime]) -> Optional[datetime]:
    """The 31 minutes run from the send, when there was one: a claim can be older than the call it covers."""
    if claimed_at is None or dispatched_at is None:
        return claimed_at
    return max(claimed_at, dispatched_at)


def _log_sweep(result: SweepResult) -> None:
    """Emit a structured INFO log line whenever orphaned reservations are swept."""
    if result.counted_call_ids:
        logger.warning(
            "model_call_budget_swept_sent_calls_counted total=%d checked_at=%s call_ids=%s",
            len(result.counted_call_ids),
            result.checked_at.isoformat(),
            ",".join(result.counted_call_ids[:20]),
        )
    if result.total_refunded <= 0:
        return
    sample = ",".join(result.refunded_call_ids[:20])
    logger.info(
        "model_call_budget_swept_orphans total_refunded=%d hourly_refunded=%d "
        "unclaimed_refunded=%d held_too_long_refunded=%d checked_at=%s call_ids=%s",
        result.total_refunded,
        result.hourly_refunded,
        result.unclaimed_refunded,
        result.held_too_long_refunded,
        result.checked_at.isoformat(),
        sample,
    )


def _refusal_cutoff(now: datetime, retention: timedelta) -> datetime:
    """The status view needs 24 hours of refusals, so a shorter retention is an error."""
    if retention < ROLLING_DAY_WINDOW:
        raise ValueError(f"retention must be at least {ROLLING_DAY_WINDOW}; got {retention!r}")
    return _require_aware_utc(now, "now") - retention


# --- Pure in-memory counter (tests, local simulation) -----------------------------------------------------------------


class InMemoryCallBudget:
    """Zero-I/O reference implementation of the shared model-call counter."""

    def __init__(self, config: Optional[CallBudgetConfig] = None) -> None:
        self.config = config or CallBudgetConfig()
        self._events: dict[str, CallBudgetEvent] = {}
        self._refusals: dict[str, CallBudgetRefusal] = {}

    @property
    def events(self) -> tuple[CallBudgetEvent, ...]:
        return tuple(self._events.values())

    @property
    def refusals(self) -> tuple[CallBudgetRefusal, ...]:
        return tuple(self._refusals.values())

    def get_event(self, call_id: str) -> Optional[CallBudgetEvent]:
        return self._events.get(call_id)

    def snapshot(self, now: datetime) -> BudgetSnapshot:
        return evaluate_snapshot(
            self._events.values(),
            now,
            config=self.config,
            refusals=self._refusals.values(),
        )

    def _record_refusal(
        self,
        *,
        utc_now: datetime,
        op: RefusalOp,
        reason: str,
        use_kind: Optional[UseKind] = None,
        band: Optional[int] = None,
        band_group: Optional[BandGroup] = None,
        requested_count: int = 1,
        caller_ref: Optional[str] = None,
        plan_batch_id: Optional[str] = None,
        call_id: Optional[str] = None,
    ) -> BudgetSnapshot:
        refusal_id, work_key = _refusal_identity(
            utc_now=utc_now,
            op=op,
            reason=reason,
            share=self.config.exploration_share,
            use_kind=use_kind,
            band=band,
            caller_ref=caller_ref,
            plan_batch_id=plan_batch_id,
            call_id=call_id,
        )
        seen = self._refusals.get(refusal_id)
        if seen is None:
            self._refusals[refusal_id] = CallBudgetRefusal(
                refusal_id=refusal_id,
                refused_at=utc_now,
                op=op,
                reason=reason,
                exploration_share_at_refusal=self.config.exploration_share,
                use_kind=use_kind,
                band=band,
                band_group=band_group,
                requested_count=requested_count,
                caller_ref=caller_ref,
                call_id=call_id,
                work_key=work_key,
                last_refused_at=utc_now,
            )
        else:
            self._refusals[refusal_id] = replace(
                seen,
                attempts=seen.attempts + 1,
                last_refused_at=max(seen.last_refused_at or seen.refused_at, utc_now),
                requested_count=max(seen.requested_count, requested_count),
                call_id=call_id or seen.call_id,
            )
        snap = self.snapshot(utc_now)
        _log_refusal(
            op=op,
            reason=reason,
            snap=snap,
            use_kind=use_kind,
            band=band,
            count=requested_count,
            caller_ref=caller_ref,
            call_id=call_id,
        )
        return snap

    def reserve_call(
        self,
        use_kind: str,
        band: int,
        now: datetime,
        *,
        caller_ref: Optional[str] = None,
        gpu_lease_id: Optional[str] = None,
        call_id: Optional[str] = None,
    ) -> ReservationResult:
        """Reserve one model call and claim its hourly slot atomically."""
        validated_use = validate_use_kind(use_kind)
        validate_caller_ref(caller_ref)
        group = band_group_for(band)
        utc_now = _require_aware_utc(now, "now")
        snap = self.snapshot(utc_now)
        refusal = check_reservation_refusal(snap, validated_use, group, count=1, claim_hourly=True)
        if refusal is not None:
            after = self._record_refusal(
                utc_now=utc_now,
                op="reserve_call",
                reason=refusal,
                use_kind=validated_use,
                band=band,
                band_group=group,
                requested_count=1,
                caller_ref=caller_ref,
                call_id=call_id,
            )
            return ReservationResult(allowed=False, call_ids=(), reason=refusal, snapshot=after)
        cid = call_id or f"mc-{uuid4().hex}"
        if cid in self._events:
            raise ValueError(f"call_id {cid!r} already exists")
        self._events[cid] = CallBudgetEvent(
            call_id=cid,
            use_kind=validated_use,
            band=band,
            band_group=group,
            status="reserved",
            reserved_at=utc_now,
            hourly_claimed_at=utc_now,
            caller_ref=caller_ref,
            gpu_lease_id=gpu_lease_id,
            exploration_share_at_reserve=self.config.exploration_share,
        )
        return ReservationResult(
            allowed=True,
            call_ids=(cid,),
            reason=None,
            snapshot=self.snapshot(utc_now),
        )

    def reserve_planned_calls(
        self,
        use_kind: str,
        band: int,
        count: int,
        now: datetime,
        *,
        caller_ref: Optional[str] = None,
        gpu_lease_id: Optional[str] = None,
        plan_batch_id: Optional[str] = None,
    ) -> ReservationResult:
        """Reserve ``count`` planned calls up front against 24h total, band, and share.

        Hourly slots are NOT claimed here; call ``claim_hourly_slot(call_id, now)`` before each
        model call so daytime work waits cleanly when the 15/hour cap is full.
        """
        validated_use = validate_use_kind(use_kind)
        if caller_ref is not None or plan_batch_id is None:  # a run id already names the work
            validate_caller_ref(caller_ref)
        group = band_group_for(band)
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"count must be a positive integer; got {count!r}")
        utc_now = _require_aware_utc(now, "now")
        snap = self.snapshot(utc_now)
        refusal = check_reservation_refusal(snap, validated_use, group, count=count, claim_hourly=False)
        if refusal is not None:
            after = self._record_refusal(
                utc_now=utc_now,
                op="reserve_planned_calls",
                reason=refusal,
                use_kind=validated_use,
                band=band,
                band_group=group,
                requested_count=count,
                caller_ref=caller_ref,
                plan_batch_id=plan_batch_id,
            )
            return ReservationResult(allowed=False, call_ids=(), reason=refusal, snapshot=after)
        batch_id = plan_batch_id or f"mcb-{uuid4().hex}"
        plan_id = f"{batch_id}-{uuid4().hex[:12]}"  # a run may plan again
        ids: list[str] = []
        for idx in range(count):
            cid = f"{plan_id}-{idx + 1}"
            if cid in self._events:
                raise ValueError(f"call_id {cid!r} already exists")
            self._events[cid] = CallBudgetEvent(
                call_id=cid,
                use_kind=validated_use,
                band=band,
                band_group=group,
                status="reserved",
                reserved_at=utc_now,
                hourly_claimed_at=None,
                caller_ref=caller_ref,
                gpu_lease_id=gpu_lease_id,
                plan_batch_id=batch_id,
                exploration_share_at_reserve=self.config.exploration_share,
            )
            ids.append(cid)
        return ReservationResult(
            allowed=True,
            call_ids=tuple(ids),
            reason=None,
            snapshot=self.snapshot(utc_now),
        )

    def claim_hourly_slot(self, call_id: str, now: datetime) -> HourlyClaimResult:
        """Claim a daytime/night hourly slot for a previously reserved planned call."""
        utc_now = _require_aware_utc(now, "now")
        ev = self._events.get(call_id)
        snap = self.snapshot(utc_now)
        if ev is None:
            after = self._record_refusal(
                utc_now=utc_now,
                op="claim_hourly_slot",
                reason=REASON_CALL_NOT_FOUND,
                call_id=call_id,
            )
            return HourlyClaimResult(allowed=False, call_id=call_id, reason=REASON_CALL_NOT_FOUND, snapshot=after)
        if ev.status != "reserved" or ev.dispatched_at is not None:
            reason = _unclaimable_reason(ev.status, ev.refund_reason)
            after = self._record_refusal(
                utc_now=utc_now,
                op="claim_hourly_slot",
                reason=reason,
                use_kind=ev.use_kind,
                band=ev.band,
                band_group=ev.band_group,
                caller_ref=ev.caller_ref,
                plan_batch_id=ev.plan_batch_id,
                call_id=call_id,
            )
            return HourlyClaimResult(allowed=False, call_id=call_id, reason=reason, snapshot=after)
        if ev.hourly_claimed_at is not None:
            return HourlyClaimResult(allowed=True, call_id=call_id, reason=None, snapshot=snap)
        if snap.is_daytime_denver and snap.hourly_used_1h >= self.config.daytime_hourly_limit:
            after = self._record_refusal(
                utc_now=utc_now,
                op="claim_hourly_slot",
                reason=REASON_DAYTIME_HOURLY_EXHAUSTED,
                use_kind=ev.use_kind,
                band=ev.band,
                band_group=ev.band_group,
                caller_ref=ev.caller_ref,
                plan_batch_id=ev.plan_batch_id,
                call_id=call_id,
            )
            return HourlyClaimResult(
                allowed=False,
                call_id=call_id,
                reason=REASON_DAYTIME_HOURLY_EXHAUSTED,
                snapshot=after,
            )
        self._events[call_id] = replace(ev, hourly_claimed_at=utc_now)
        return HourlyClaimResult(allowed=True, call_id=call_id, reason=None, snapshot=self.snapshot(utc_now))

    def mark_dispatched(self, call_id: str, now: datetime) -> bool:
        """Record that a claimed call is being sent. False means it must not be sent: already sent, swept or settled."""
        utc_now = _require_aware_utc(now, "now")
        ev = self._events.get(call_id)
        if ev is None or ev.status != "reserved" or ev.hourly_claimed_at is None or ev.dispatched_at is not None:
            return False
        self._events[call_id] = replace(ev, dispatched_at=utc_now)
        return True

    def mark_consumed(self, call_id: str, now: datetime) -> bool:
        """Mark a call as having reached a model (stays counted even if the call fails).

        Accepts a ``reserved`` row, or one the sweeper refunded as ``orphaned`` while its caller was slow.
        A swept row keeps its sweep time and ``orphaned`` reason.
        """
        utc_now = _require_aware_utc(now, "now")
        ev = self._events.get(call_id)
        if ev is None:
            return False
        if ev.status != "reserved" and (ev.status, ev.refund_reason) not in SWEPT_STATES:
            return False
        self._events[call_id] = replace(
            ev,
            status="consumed",
            hourly_claimed_at=ev.hourly_claimed_at or utc_now,
            consumed_at=utc_now,
            refund_reason=None if ev.refund_reason == REASON_SWEPT_SENT else ev.refund_reason,
        )
        return True

    def refund_call(
        self,
        call_id: str,
        now: datetime,
        *,
        reason: str = "not_reached_model",
        sent_but_no_model_ran: bool = False,
    ) -> bool:
        """Refund a call that never reached a model.

        A sent call is refused unless its sender says ``sent_but_no_model_ran``, also after the sweeper counted it.
        """
        utc_now = _require_aware_utc(now, "now")
        ev = self._events.get(call_id)
        if ev is None or (ev.status != "reserved" and (ev.status, ev.refund_reason) != ("consumed", REASON_SWEPT_SENT)):
            return False
        if ev.dispatched_at is not None and not sent_but_no_model_ran:
            return False
        self._events[call_id] = replace(
            ev, status="refunded", consumed_at=None, refunded_at=utc_now, refund_reason=reason
        )
        return True

    def planned_calls(self, plan_batch_id: str) -> tuple[bool, list[str]]:
        """Whether this batch was ever planned, and which of its calls are held and not sent yet."""
        rows = sorted((ev for ev in self._events.values() if ev.plan_batch_id == plan_batch_id), key=lambda ev: (ev.reserved_at, ev.call_id))
        return bool(rows), [ev.call_id for ev in rows if ev.status == "reserved" and ev.dispatched_at is None]

    def refund_calls(
        self,
        call_ids: Sequence[str],
        now: datetime,
        *,
        reason: str = "not_reached_model",
    ) -> int:
        return sum(1 for cid in call_ids if self.refund_call(cid, now, reason=reason))

    def sweep_orphaned_reservations(
        self,
        now: datetime,
        *,
        hourly_stale_after_sec: float = DEFAULT_HOURLY_STALE_AFTER_SEC,
        unclaimed_stale_after_sec: float = DEFAULT_UNCLAIMED_STALE_AFTER_SEC,
        max_hold_sec: float = DEFAULT_MAX_HOLD_SEC,
        live_plan_ids: Optional[Iterable[str]] = None,
        is_batch_live: Optional[Callable[[str], Optional[bool]]] = None,
    ) -> SweepResult:
        """Refund stale unsent rows (``orphaned`` or ``held_too_long``); count stale rows that were sent."""
        utc_now = _require_aware_utc(now, "now")
        candidates = sorted(
            (
                (ev.call_id, ev.reserved_at, _last_touched(ev.hourly_claimed_at, ev.dispatched_at), ev.plan_batch_id)
                for ev in self._events.values()
                if ev.status == "reserved"
            ),
            key=lambda item: (item[1], item[0]),
        )
        hourly_stale, unclaimed_stale, held_too_long = _classify_stale_reserved(
            candidates,
            utc_now,
            hourly_stale_after_sec=hourly_stale_after_sec,
            unclaimed_stale_after_sec=unclaimed_stale_after_sec,
            max_hold_sec=max_hold_sec,
            live_plan_ids=live_plan_ids,
            is_batch_live=is_batch_live,
        )
        sent = {cid for cid in hourly_stale if self._events[cid].dispatched_at is not None}
        counted = tuple(cid for cid in hourly_stale if cid in sent and self.mark_consumed(cid, utc_now))
        for cid in counted:
            self._events[cid] = replace(self._events[cid], refund_reason=REASON_SWEPT_SENT)
        hourly_done = tuple(
            cid for cid in hourly_stale
            if cid not in sent and self.refund_call(cid, utc_now, reason=REASON_ORPHANED)
        )
        unclaimed_done = tuple(
            cid for cid in unclaimed_stale if self.refund_call(cid, utc_now, reason=REASON_ORPHANED)
        )
        held_done = tuple(
            cid for cid in held_too_long if self.refund_call(cid, utc_now, reason=REASON_HELD_TOO_LONG)
        )
        result = SweepResult(
            refunded_call_ids=hourly_done + unclaimed_done + held_done,
            hourly_refunded=len(hourly_done),
            unclaimed_refunded=len(unclaimed_done),
            checked_at=utc_now,
            counted_call_ids=counted,
            held_too_long_refunded=len(held_done),
        )
        _log_sweep(result)
        return result

    def prune_refusals(self, now: datetime, *, retention: timedelta = REFUSAL_RETENTION) -> int:
        """Delete refusals last seen before ``now - retention``, always keeping the newest one."""
        cutoff = _refusal_cutoff(now, retention)
        if not self._refusals:
            return 0

        def last_seen(r: CallBudgetRefusal) -> datetime:
            return r.last_refused_at or r.refused_at

        newest = max(self._refusals.values(), key=lambda r: (last_seen(r), r.refusal_id)).refusal_id
        old = [rid for rid, r in self._refusals.items() if rid != newest and last_seen(r) <= cutoff]
        for rid in old:
            del self._refusals[rid]
        return len(old)


# --- Caller try/finally guard helpers (issue #5570) -------------------------------------------------------------------


class CallReservationGuard:
    """Context manager ensuring a reserved model call is always consumed or refunded in ``finally``.

    Construct via :func:`reserved_model_call` (reserves a new single call on ``__enter__``) or
    :func:`guard_reserved_call` (wraps an already-reserved planned ``call_id``).
    """

    def __init__(
        self,
        budget: Any,
        *,
        call_id: Optional[str] = None,
        reservation: Optional[ReservationResult] = None,
        reserve_fn: Optional[Callable[[datetime], ReservationResult]] = None,
        default_now: Optional[datetime] = None,
        clock: Optional[Callable[[], datetime]] = None,
        claim_hour: bool = False,
    ) -> None:
        self.budget = budget
        self._claim_hour = claim_hour
        self._claim: Optional[HourlyClaimResult] = None
        self._dispatched: bool = False
        self._call_id: Optional[str] = call_id
        self._reservation: Optional[ReservationResult] = reservation
        self._reserve_fn = reserve_fn
        self._default_now = _require_aware_utc(default_now, "now") if default_now is not None else None
        self._clock = clock
        self._reached_model: Optional[bool] = None
        self._refund_reason: Optional[str] = None
        self._settled: bool = False
        self._outcome: Optional[Literal["consumed", "refunded", "already_settled"]] = None

    def _resolve_now(self) -> datetime:
        if self._clock is not None:
            return _require_aware_utc(self._clock(), "clock()")
        if self._default_now is not None:
            return self._default_now
        return datetime.now(timezone.utc)

    @property
    def call_id(self) -> Optional[str]:
        return self._call_id

    @property
    def reservation(self) -> Optional[ReservationResult]:
        return self._reservation

    @property
    def allowed(self) -> bool:
        """May the caller send this call? For a planned call: only once its hour is claimed."""
        if self._claim_hour:
            return self._claim is not None and self._claim.allowed
        return self._call_id is not None

    @property
    def refusal_reason(self) -> Optional[str]:
        """Why ``allowed`` is False after enter (a ``REFUSAL_REASONS`` value), else ``None``."""
        result = self._claim if self._claim_hour else self._reservation
        return None if result is None or result.allowed else result.reason

    @property
    def dispatched(self) -> bool:
        return self._dispatched

    def mark_dispatched(self) -> None:
        """Store that the call is being sent now. From here an unclear outcome is counted, not refunded.

        Raises when the call must not be sent. One reservation is one send, so a second send raises too.
        """
        if not self.allowed:
            raise RuntimeError(f"call {self._call_id!r} may not be sent: {self.refusal_reason or 'not entered'}")
        if self._dispatched:
            raise RuntimeError(f"call {self._call_id!r} was already sent: take a fresh reservation")
        if not self.budget.mark_dispatched(self._call_id, self._resolve_now()):
            # Another guard sent it, or the sweeper took it back. The row is not this guard's to settle.
            self._settled, self._outcome = True, "already_settled"
            raise RuntimeError(f"call {self._call_id!r} may not be sent: already sent, swept or settled")
        self._dispatched = True

    @property
    def reached_model(self) -> Optional[bool]:
        return self._reached_model

    @property
    def settled(self) -> bool:
        return self._settled

    @property
    def outcome(self) -> Optional[Literal["consumed", "refunded", "already_settled"]]:
        return self._outcome

    @property
    def refund_reason(self) -> Optional[str]:
        return self._refund_reason

    def confirm_reached_model(self) -> None:
        """Confirm that the call reached a model (will settle via ``mark_consumed``)."""
        self._reached_model = True
        self._refund_reason = None

    def mark_refund(self, reason: str = "not_reached_model") -> None:
        """Mark the call as not having reached a model (will settle via ``refund_call``)."""
        self._reached_model = False
        self._refund_reason = reason

    def record_gateway_outcome(
        self,
        raw: Optional[Mapping[str, Any]],
        *,
        served_by: Optional[str] = None,
    ) -> bool:
        """Classify a gateway response and record settlement intent. True means the call will be counted."""
        reached = gateway_outcome_reached_model(raw, served_by=served_by)
        if reached:
            self.confirm_reached_model()
            return True
        err = str((raw or {}).get("error") or "").strip() if isinstance(raw, Mapping) else ""
        if self._dispatched and err not in PRE_MODEL_GATEWAY_ERRORS:
            # Sent, and the gateway did not say that no model was reached: the model may have run.
            logger.warning(
                "model_call_budget_unknown_outcome_counted call_id=%s error=%s", self._call_id, err or "no_response"
            )
            self.confirm_reached_model()
            return True
        reason = f"pre_model:{err}" if err else "pre_model_no_response"
        self.mark_refund(reason)
        return False

    def settle(
        self,
        now: Optional[datetime] = None,
        *,
        default_refund_reason: str = "not_reached_model",
    ) -> Optional[Literal["consumed", "refunded", "already_settled"]]:
        """Settle the reservation idempotently (``mark_consumed`` or ``refund_call``).

        A planned call whose hour was not claimed is left reserved: it is still waiting. If the caller
        sent it anyway and confirms that, it is counted.
        """
        if self._settled or self._call_id is None:
            return self._outcome
        if self._reached_model is None and self._dispatched:
            self._reached_model = True
        if not self.allowed and self._reached_model is not True:
            return self._outcome
        settle_at = _require_aware_utc(now, "now") if now is not None else self._resolve_now()
        if self._reached_model is True:
            changed = bool(self.budget.mark_consumed(self._call_id, settle_at))
            if changed:
                self._outcome = "consumed"
            else:
                logger.warning(
                    "model_call_budget_guard_already_settled call_id=%s intended=consumed",
                    self._call_id,
                )
                self._outcome = "already_settled"
        else:
            reason = self._refund_reason or default_refund_reason
            self._refund_reason = reason
            changed = bool(
                self.budget.refund_call(
                    self._call_id, settle_at, reason=reason, sent_but_no_model_ran=self._dispatched
                )
            )
            if changed:
                self._outcome = "refunded"
            else:
                logger.warning(
                    "model_call_budget_guard_already_settled call_id=%s intended=refunded reason=%s",
                    self._call_id,
                    reason,
                )
                self._outcome = "already_settled"
        self._settled = True
        return self._outcome

    def __enter__(self) -> "CallReservationGuard":
        if self._reserve_fn is not None and self._reservation is None:
            res = self._reserve_fn(self._resolve_now())
            self._reservation = res
            self._call_id = res.call_id if res.allowed else None
        if self._claim_hour and self._claim is None and self._call_id is not None:
            self._claim = self.budget.claim_hourly_slot(self._call_id, self._resolve_now())
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        if not self._settled and self._call_id is not None:
            default_reason = (
                f"caller_exception:{exc_type.__name__}" if exc_type is not None else "not_reached_model"
            )
            try:
                self.settle(default_refund_reason=default_reason)
            except Exception:
                if exc_type is not None:
                    logger.exception(
                        "model_call_budget_guard_settle_failed call_id=%s during_exc=%s",
                        self._call_id,
                        exc_type.__name__,
                    )
                else:
                    raise
        return False


def reserved_model_call(
    budget: Any,
    use_kind: str,
    band: int,
    now: Optional[datetime] = None,
    *,
    caller_ref: Optional[str] = None,
    gpu_lease_id: Optional[str] = None,
    call_id: Optional[str] = None,
    clock: Optional[Callable[[], datetime]] = None,
) -> CallReservationGuard:
    """Reserve one call on ``__enter__`` and guarantee ``mark_consumed`` or ``refund_call`` on ``__exit__``."""
    return CallReservationGuard(
        budget,
        reserve_fn=lambda reserve_at: budget.reserve_call(
            use_kind,
            band,
            reserve_at,
            caller_ref=caller_ref,
            gpu_lease_id=gpu_lease_id,
            call_id=call_id,
        ),
        default_now=now,
        clock=clock,
    )


def guard_reserved_call(
    budget: Any,
    call_id: str,
    *,
    now: Optional[datetime] = None,
    clock: Optional[Callable[[], datetime]] = None,
) -> CallReservationGuard:
    """Claim the hour for an already-reserved planned ``call_id`` on enter, then settle it in ``finally``.

    When the hour is full, ``allowed`` is False and the row stays reserved, so the caller can wait and
    retry. A claim made earlier with ``claim_hourly_slot`` is reused, unless the call was already sent.
    """
    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError(f"call_id must be a non-empty string; got {call_id!r}")
    return CallReservationGuard(
        budget,
        call_id=call_id,
        default_now=now,
        clock=clock,
        claim_hour=True,
    )


# --- Postgres-backed counter ------------------------------------------------------------------------------------------

LOCK_SQL = "SELECT pg_advisory_xact_lock(%(lock_key)s)"

# counts_today is _counts_today in SQL. The view orion_scope.model_call_budget_status repeats it.
ACTIVE_COUNTS_SQL = """
SELECT
    COUNT(*) FILTER (WHERE counts_today) AS total_used_24h,
    COUNT(*) FILTER (WHERE counts_today AND use_kind = 'replicant') AS replicant_used_24h,
    COUNT(*) FILTER (WHERE counts_today AND use_kind = 'explorer') AS explorer_used_24h,
    COUNT(*) FILTER (WHERE counts_today AND use_kind = 'investigation') AS investigation_used_24h,
    COUNT(*) FILTER (WHERE counts_today AND band_group = 'bands_0_1') AS bands_0_1_used_24h,
    COUNT(*) FILTER (WHERE counts_today AND band_group = 'band_2') AS band_2_used_24h,
    COUNT(*) FILTER (WHERE counts_today AND band_group = 'band_3') AS band_3_used_24h,
    COUNT(*) FILTER (WHERE counts_today AND band_group = 'bands_4_5') AS bands_4_5_used_24h,
    COUNT(*) FILTER (
        WHERE hourly_claimed_at > %(hour_cutoff)s AND hourly_claimed_at <= %(now)s
    ) AS hourly_used_1h
FROM (
    SELECT use_kind, band_group, hourly_claimed_at,
           reserved_at <= %(now)s
           AND (status = 'reserved' OR reserved_at > %(day_cutoff)s OR consumed_at > %(day_cutoff)s) AS counts_today
    FROM model_call_budget_event
    WHERE status = 'reserved'
       OR (status = 'consumed' AND (reserved_at > %(day_cutoff)s OR consumed_at > %(day_cutoff)s))
       OR (status <> 'refunded' AND hourly_claimed_at > %(hour_cutoff)s AND hourly_claimed_at <= %(now)s)
) held
"""

BUDGET_STATUS_META_SQL = """
WITH effective_share AS (
    SELECT latest.share::integer AS exploration_share_effective
    FROM (
        (
            SELECT exploration_share_at_reserve AS share,
                   reserved_at AS observed_at,
                   0 AS source_priority
            FROM model_call_budget_event
            WHERE exploration_share_at_reserve IS NOT NULL
              AND reserved_at <= %(now)s
            ORDER BY reserved_at DESC
            LIMIT 1
        )
        UNION ALL
        (
            SELECT exploration_share_at_refusal AS share,
                   COALESCE(last_refused_at, refused_at) AS observed_at,
                   1 AS source_priority
            FROM model_call_budget_refusal
            WHERE COALESCE(last_refused_at, refused_at) <= %(now)s
            ORDER BY COALESCE(last_refused_at, refused_at) DESC
            LIMIT 1
        )
    ) latest
    ORDER BY latest.observed_at DESC, latest.source_priority ASC
    LIMIT 1
),
refusals_24h AS (
    SELECT COALESCE(work_key, refusal_id) AS work,
           reason,
           requested_count,
           attempts,
           exploration_share_at_refusal
    FROM model_call_budget_refusal
    WHERE COALESCE(last_refused_at, refused_at) > %(day_cutoff)s
      AND COALESCE(last_refused_at, refused_at) <= %(now)s
),
refusal_counts AS (
    SELECT
        COALESCE(SUM(w.calls), 0)::integer AS refused_24h,
        COALESCE(SUM(w.attempts), 0)::integer AS refused_events_24h,
        COUNT(*)::integer AS refused_work_24h
    FROM (
        SELECT work, MAX(requested_count) AS calls, SUM(attempts) AS attempts
        FROM refusals_24h
        WHERE reason NOT IN ('call_not_found', 'call_not_reserved')
        GROUP BY work
    ) w
),
refusal_by_reason AS (
    SELECT COALESCE(jsonb_object_agg(grouped.reason, grouped.cnt), '{}'::jsonb) AS refused_by_reason_24h
    FROM (
        SELECT per_work.reason, SUM(per_work.calls)::integer AS cnt
        FROM (
            SELECT reason, work, MAX(requested_count) AS calls
            FROM refusals_24h
            GROUP BY reason, work
        ) per_work
        GROUP BY per_work.reason
    ) grouped
),
share_spread_24h AS (
    SELECT
        MIN(s.share)::integer AS exploration_share_min_24h,
        MAX(s.share)::integer AS exploration_share_max_24h
    FROM (
        SELECT exploration_share_at_reserve AS share
        FROM model_call_budget_event
        WHERE exploration_share_at_reserve IS NOT NULL
          AND reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
        UNION ALL
        SELECT exploration_share_at_refusal AS share
        FROM refusals_24h
    ) s
)
SELECT
    es.exploration_share_effective,
    rc.refused_24h,
    rbr.refused_by_reason_24h,
    rc.refused_events_24h,
    ss.exploration_share_min_24h,
    ss.exploration_share_max_24h,
    rc.refused_work_24h
FROM refusal_counts rc
CROSS JOIN refusal_by_reason rbr
CROSS JOIN share_spread_24h ss
LEFT JOIN effective_share es ON TRUE
"""

INSERT_EVENT_SQL = """
INSERT INTO model_call_budget_event (
    call_id,
    use_kind,
    band,
    band_group,
    status,
    reserved_at,
    hourly_claimed_at,
    caller_ref,
    gpu_lease_id,
    plan_batch_id,
    exploration_share_at_reserve
) VALUES (
    %(call_id)s,
    %(use_kind)s,
    %(band)s,
    %(band_group)s,
    'reserved',
    %(reserved_at)s,
    %(hourly_claimed_at)s,
    %(caller_ref)s,
    %(gpu_lease_id)s,
    %(plan_batch_id)s,
    %(exploration_share_at_reserve)s
)
"""

INSERT_REFUSAL_SQL = """
INSERT INTO model_call_budget_refusal (
    refusal_id,
    refused_at,
    op,
    use_kind,
    band,
    band_group,
    requested_count,
    reason,
    exploration_share_at_refusal,
    caller_ref,
    call_id,
    work_key,
    attempts,
    last_refused_at
) VALUES (
    %(refusal_id)s,
    %(refused_at)s,
    %(op)s,
    %(use_kind)s,
    %(band)s,
    %(band_group)s,
    %(requested_count)s,
    %(reason)s,
    %(exploration_share_at_refusal)s,
    %(caller_ref)s,
    %(call_id)s,
    %(work_key)s,
    1,
    %(refused_at)s
)
ON CONFLICT (refusal_id) DO UPDATE
SET attempts = model_call_budget_refusal.attempts + 1,
    last_refused_at = GREATEST(model_call_budget_refusal.last_refused_at, EXCLUDED.last_refused_at),
    requested_count = GREATEST(model_call_budget_refusal.requested_count, EXCLUDED.requested_count),
    call_id = COALESCE(EXCLUDED.call_id, model_call_budget_refusal.call_id)
"""

PRUNE_REFUSALS_SQL = """
DELETE FROM model_call_budget_refusal
WHERE COALESCE(last_refused_at, refused_at) <= %(cutoff)s
  AND refusal_id <> (
      SELECT refusal_id
      FROM model_call_budget_refusal
      ORDER BY COALESCE(last_refused_at, refused_at) DESC, refusal_id DESC
      LIMIT 1
  )
RETURNING refusal_id
"""

SELECT_EVENT_FOR_CLAIM_SQL = """
SELECT call_id, status, hourly_claimed_at, use_kind, band, band_group, caller_ref, refund_reason,
       plan_batch_id, dispatched_at
FROM model_call_budget_event
WHERE call_id = %(call_id)s
"""

STAMP_HOURLY_CLAIM_SQL = """
UPDATE model_call_budget_event
SET hourly_claimed_at = %(now)s
WHERE call_id = %(call_id)s
  AND status = 'reserved'
  AND hourly_claimed_at IS NULL
"""

MARK_DISPATCHED_SQL = """
UPDATE model_call_budget_event
SET dispatched_at = %(now)s
WHERE call_id = %(call_id)s
  AND status = 'reserved'
  AND hourly_claimed_at IS NOT NULL
  AND dispatched_at IS NULL
RETURNING call_id
"""

MARK_CONSUMED_SQL = """
UPDATE model_call_budget_event
SET status = 'consumed',
    consumed_at = %(now)s,
    hourly_claimed_at = COALESCE(hourly_claimed_at, %(now)s),
    refund_reason = NULLIF(refund_reason, 'swept_sent')
WHERE call_id = %(call_id)s
  AND (status = 'reserved' OR (status = 'refunded' AND refund_reason IN ('orphaned', 'held_too_long'))
       OR (status = 'consumed' AND refund_reason = 'swept_sent'))
RETURNING call_id
"""

REFUND_CALL_SQL = """
UPDATE model_call_budget_event
SET status = 'refunded',
    consumed_at = NULL,
    refunded_at = %(now)s,
    refund_reason = %(reason)s
WHERE call_id = %(call_id)s
  AND (status = 'reserved' OR (status = 'consumed' AND refund_reason = 'swept_sent'))
  AND (dispatched_at IS NULL OR %(sent_but_no_model_ran)s)
RETURNING call_id
"""

# The planned calls of one run, first planned first. ``waiting``: held, and not sent yet.
PLANNED_CALLS_SQL = """
SELECT call_id, (status = 'reserved' AND dispatched_at IS NULL) AS waiting
FROM model_call_budget_event
WHERE plan_batch_id = %(plan_batch_id)s
ORDER BY reserved_at, call_id
"""

SELECT_RESERVED_FOR_SWEEP_SQL = """
SELECT call_id, reserved_at, hourly_claimed_at, plan_batch_id, dispatched_at
FROM model_call_budget_event
WHERE status = 'reserved'
ORDER BY reserved_at ASC, call_id ASC
"""

SWEEP_REFUND_CALLS_SQL = """
UPDATE model_call_budget_event
SET status = 'refunded',
    refunded_at = %(now)s,
    refund_reason = %(reason)s
WHERE call_id = ANY(%(call_ids)s)
  AND status = 'reserved'
  AND dispatched_at IS NULL
RETURNING call_id
"""

# A sent call nobody settled: the model may have run, so it stays in the count.
SWEEP_COUNT_SENT_CALLS_SQL = """
UPDATE model_call_budget_event
SET status = 'consumed',
    consumed_at = %(now)s,
    refund_reason = 'swept_sent'
WHERE call_id = ANY(%(call_ids)s)
  AND status = 'reserved'
  AND dispatched_at IS NOT NULL
RETURNING call_id
"""


def _row_value(row: Any, key: str, index: int) -> Any:
    if isinstance(row, Mapping):
        return row[key]
    return row[index]


def _normalize_refused_by_reason(raw: Any) -> dict[str, int]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        parsed = json.loads(raw)
    elif isinstance(raw, Mapping):
        parsed = raw
    else:
        return {}
    return {str(k): int(v) for k, v in parsed.items()}


def snapshot_from_counts_row(
    row: Any,
    now: datetime,
    *,
    config: CallBudgetConfig,
    meta_row: Any = None,
) -> BudgetSnapshot:
    """Build a ``BudgetSnapshot`` from rows returned by ``ACTIVE_COUNTS_SQL`` and ``BUDGET_STATUS_META_SQL``."""
    utc_now = _require_aware_utc(now, "now")
    total_used = int(_row_value(row, "total_used_24h", 0) or 0)
    replicant_used = int(_row_value(row, "replicant_used_24h", 1) or 0)
    explorer_used = int(_row_value(row, "explorer_used_24h", 2) or 0)
    investigation_used = int(_row_value(row, "investigation_used_24h", 3) or 0)
    band_used = {
        "bands_0_1": int(_row_value(row, "bands_0_1_used_24h", 4) or 0),
        "band_2": int(_row_value(row, "band_2_used_24h", 5) or 0),
        "band_3": int(_row_value(row, "band_3_used_24h", 6) or 0),
        "bands_4_5": int(_row_value(row, "bands_4_5_used_24h", 7) or 0),
    }
    hourly_used = int(_row_value(row, "hourly_used_1h", 8) or 0)
    exploration_used = explorer_used + investigation_used
    daytime = is_denver_daytime(utc_now, config=config)
    band_remaining = {
        group: max(0, config.band_limits[group] - band_used[group])
        for group in BAND_GROUPS
    }
    hourly_remaining = max(0, config.daytime_hourly_limit - hourly_used) if daytime else None

    exploration_share_effective: Optional[int] = None
    refused_24h = 0
    refused_by_reason_24h: dict[str, int] = {}
    refused_events_24h = 0
    exploration_share_min_24h: Optional[int] = None
    exploration_share_max_24h: Optional[int] = None
    refused_work_24h = 0
    if meta_row is not None:
        raw_share = _row_value(meta_row, "exploration_share_effective", 0)
        exploration_share_effective = int(raw_share) if raw_share is not None else None
        refused_24h = int(_row_value(meta_row, "refused_24h", 1) or 0)
        refused_by_reason_24h = _normalize_refused_by_reason(
            _row_value(meta_row, "refused_by_reason_24h", 2)
        )
        if isinstance(meta_row, Mapping):
            refused_events_24h = int(meta_row.get("refused_events_24h") or 0)
            raw_min = meta_row.get("exploration_share_min_24h")
            raw_max = meta_row.get("exploration_share_max_24h")
            refused_work_24h = int(meta_row.get("refused_work_24h") or 0)
        else:
            refused_events_24h = int(meta_row[3] or 0) if len(meta_row) > 3 else 0
            raw_min = meta_row[4] if len(meta_row) > 4 else None
            raw_max = meta_row[5] if len(meta_row) > 5 else None
            refused_work_24h = int(meta_row[6] or 0) if len(meta_row) > 6 else 0
        exploration_share_min_24h = int(raw_min) if raw_min is not None else None
        exploration_share_max_24h = int(raw_max) if raw_max is not None else None

    return BudgetSnapshot(
        as_of=utc_now,
        total_used_24h=total_used,
        total_remaining_24h=max(0, config.daily_total_limit - total_used),
        exploration_used_24h=exploration_used,
        exploration_remaining_24h=max(0, config.exploration_share - exploration_used),
        replicant_used_24h=replicant_used,
        explorer_used_24h=explorer_used,
        investigation_used_24h=investigation_used,
        band_used_24h=band_used,
        band_remaining_24h=band_remaining,
        hourly_used_1h=hourly_used,
        hourly_remaining_1h=hourly_remaining,
        is_daytime_denver=daytime,
        config=config,
        exploration_share_effective=exploration_share_effective,
        refused_24h=refused_24h,
        refused_by_reason_24h=refused_by_reason_24h,
        refused_events_24h=refused_events_24h,
        exploration_share_min_24h=exploration_share_min_24h,
        exploration_share_max_24h=exploration_share_max_24h,
        refused_work_24h=refused_work_24h,
    )


class PostgresCallBudget:
    """Postgres-backed shared model-call counter with transactional advisory locking.

    Accepts any psycopg3-compatible connection supporting ``conn.transaction()`` and
    ``conn.execute(sql, params)``.
    """

    def __init__(self, conn: Any, config: Optional[CallBudgetConfig] = None) -> None:
        self.conn = conn
        self.config = config or CallBudgetConfig()

    def _read_snapshot(self, now: datetime) -> BudgetSnapshot:
        utc_now = _require_aware_utc(now, "now")
        day_cutoff = utc_now - ROLLING_DAY_WINDOW
        hour_cutoff = utc_now - ROLLING_HOUR_WINDOW
        row = self.conn.execute(
            ACTIVE_COUNTS_SQL,
            {
                "now": utc_now,
                "day_cutoff": day_cutoff,
                "hour_cutoff": hour_cutoff,
            },
        ).fetchone()
        meta_row = self.conn.execute(
            BUDGET_STATUS_META_SQL,
            {
                "now": utc_now,
                "day_cutoff": day_cutoff,
            },
        ).fetchone()
        return snapshot_from_counts_row(row, utc_now, config=self.config, meta_row=meta_row)

    def _record_refusal_in_tx(
        self,
        *,
        utc_now: datetime,
        op: RefusalOp,
        reason: str,
        use_kind: Optional[str] = None,
        band: Optional[int] = None,
        band_group: Optional[str] = None,
        requested_count: int = 1,
        caller_ref: Optional[str] = None,
        plan_batch_id: Optional[str] = None,
        call_id: Optional[str] = None,
    ) -> BudgetSnapshot:
        refusal_id, work_key = _refusal_identity(
            utc_now=utc_now,
            op=op,
            reason=reason,
            share=self.config.exploration_share,
            use_kind=use_kind,
            band=band,
            caller_ref=caller_ref,
            plan_batch_id=plan_batch_id,
            call_id=call_id,
        )
        self.conn.execute(
            INSERT_REFUSAL_SQL,
            {
                "refusal_id": refusal_id,
                "work_key": work_key,
                "refused_at": utc_now,
                "op": op,
                "use_kind": use_kind,
                "band": band,
                "band_group": band_group,
                "requested_count": requested_count,
                "reason": reason,
                "exploration_share_at_refusal": self.config.exploration_share,
                "caller_ref": caller_ref,
                "call_id": call_id,
            },
        )
        after = self._read_snapshot(utc_now)
        _log_refusal(
            op=op,
            reason=reason,
            snap=after,
            use_kind=use_kind,
            band=band,
            count=requested_count,
            caller_ref=caller_ref,
            call_id=call_id,
        )
        return after

    def snapshot(self, now: datetime) -> BudgetSnapshot:
        return self._read_snapshot(now)

    def reserve_call(
        self,
        use_kind: str,
        band: int,
        now: datetime,
        *,
        caller_ref: Optional[str] = None,
        gpu_lease_id: Optional[str] = None,
        call_id: Optional[str] = None,
    ) -> ReservationResult:
        validated_use = validate_use_kind(use_kind)
        validate_caller_ref(caller_ref)
        group = band_group_for(band)
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            self.conn.execute(LOCK_SQL, {"lock_key": CALL_BUDGET_LOCK_KEY})
            snap = self._read_snapshot(utc_now)
            refusal = check_reservation_refusal(snap, validated_use, group, count=1, claim_hourly=True)
            if refusal is not None:
                after = self._record_refusal_in_tx(
                    utc_now=utc_now,
                    op="reserve_call",
                    reason=refusal,
                    use_kind=validated_use,
                    band=band,
                    band_group=group,
                    requested_count=1,
                    caller_ref=caller_ref,
                    call_id=call_id,
                )
                return ReservationResult(allowed=False, call_ids=(), reason=refusal, snapshot=after)
            cid = call_id or f"mc-{uuid4().hex}"
            self.conn.execute(
                INSERT_EVENT_SQL,
                {
                    "call_id": cid,
                    "use_kind": validated_use,
                    "band": band,
                    "band_group": group,
                    "reserved_at": utc_now,
                    "hourly_claimed_at": utc_now,
                    "caller_ref": caller_ref,
                    "gpu_lease_id": gpu_lease_id,
                    "plan_batch_id": None,
                    "exploration_share_at_reserve": self.config.exploration_share,
                },
            )
            after = self._read_snapshot(utc_now)
            return ReservationResult(allowed=True, call_ids=(cid,), reason=None, snapshot=after)

    def reserve_planned_calls(
        self,
        use_kind: str,
        band: int,
        count: int,
        now: datetime,
        *,
        caller_ref: Optional[str] = None,
        gpu_lease_id: Optional[str] = None,
        plan_batch_id: Optional[str] = None,
    ) -> ReservationResult:
        validated_use = validate_use_kind(use_kind)
        if caller_ref is not None or plan_batch_id is None:  # a run id already names the work
            validate_caller_ref(caller_ref)
        group = band_group_for(band)
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"count must be a positive integer; got {count!r}")
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            self.conn.execute(LOCK_SQL, {"lock_key": CALL_BUDGET_LOCK_KEY})
            snap = self._read_snapshot(utc_now)
            refusal = check_reservation_refusal(snap, validated_use, group, count=count, claim_hourly=False)
            if refusal is not None:
                after = self._record_refusal_in_tx(
                    utc_now=utc_now,
                    op="reserve_planned_calls",
                    reason=refusal,
                    use_kind=validated_use,
                    band=band,
                    band_group=group,
                    requested_count=count,
                    caller_ref=caller_ref,
                    plan_batch_id=plan_batch_id,
                )
                return ReservationResult(allowed=False, call_ids=(), reason=refusal, snapshot=after)
            batch_id = plan_batch_id or f"mcb-{uuid4().hex}"
            plan_id = f"{batch_id}-{uuid4().hex[:12]}"  # a run may plan again
            ids: list[str] = []
            for idx in range(count):
                cid = f"{plan_id}-{idx + 1}"
                self.conn.execute(
                    INSERT_EVENT_SQL,
                    {
                        "call_id": cid,
                        "use_kind": validated_use,
                        "band": band,
                        "band_group": group,
                        "reserved_at": utc_now,
                        "hourly_claimed_at": None,
                        "caller_ref": caller_ref,
                        "gpu_lease_id": gpu_lease_id,
                        "plan_batch_id": batch_id,
                        "exploration_share_at_reserve": self.config.exploration_share,
                    },
                )
                ids.append(cid)
            after = self._read_snapshot(utc_now)
            return ReservationResult(allowed=True, call_ids=tuple(ids), reason=None, snapshot=after)

    def claim_hourly_slot(self, call_id: str, now: datetime) -> HourlyClaimResult:
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            self.conn.execute(LOCK_SQL, {"lock_key": CALL_BUDGET_LOCK_KEY})
            row = self.conn.execute(SELECT_EVENT_FOR_CLAIM_SQL, {"call_id": call_id}).fetchone()
            snap = self._read_snapshot(utc_now)
            if row is None:
                after = self._record_refusal_in_tx(
                    utc_now=utc_now,
                    op="claim_hourly_slot",
                    reason=REASON_CALL_NOT_FOUND,
                    call_id=call_id,
                )
                return HourlyClaimResult(
                    allowed=False, call_id=call_id, reason=REASON_CALL_NOT_FOUND, snapshot=after
                )
            status = _row_value(row, "status", 1)
            claimed_at = _row_value(row, "hourly_claimed_at", 2)
            row_use_kind = _row_value(row, "use_kind", 3)
            row_band = _row_value(row, "band", 4)
            row_band_group = _row_value(row, "band_group", 5)
            row_caller_ref = _row_value(row, "caller_ref", 6)
            row_plan_batch_id = _row_value(row, "plan_batch_id", 8)
            dispatched_at = _row_value(row, "dispatched_at", 9)
            if status != "reserved" or dispatched_at is not None:
                reason = _unclaimable_reason(status, _row_value(row, "refund_reason", 7))
                after = self._record_refusal_in_tx(
                    utc_now=utc_now,
                    op="claim_hourly_slot",
                    reason=reason,
                    use_kind=row_use_kind,
                    band=row_band,
                    band_group=row_band_group,
                    caller_ref=row_caller_ref,
                    plan_batch_id=row_plan_batch_id,
                    call_id=call_id,
                )
                return HourlyClaimResult(
                    allowed=False, call_id=call_id, reason=reason, snapshot=after
                )
            if claimed_at is not None:
                return HourlyClaimResult(allowed=True, call_id=call_id, reason=None, snapshot=snap)
            if snap.is_daytime_denver and snap.hourly_used_1h >= self.config.daytime_hourly_limit:
                after = self._record_refusal_in_tx(
                    utc_now=utc_now,
                    op="claim_hourly_slot",
                    reason=REASON_DAYTIME_HOURLY_EXHAUSTED,
                    use_kind=row_use_kind,
                    band=row_band,
                    band_group=row_band_group,
                    caller_ref=row_caller_ref,
                    plan_batch_id=row_plan_batch_id,
                    call_id=call_id,
                )
                return HourlyClaimResult(
                    allowed=False,
                    call_id=call_id,
                    reason=REASON_DAYTIME_HOURLY_EXHAUSTED,
                    snapshot=after,
                )
            self.conn.execute(STAMP_HOURLY_CLAIM_SQL, {"call_id": call_id, "now": utc_now})
            after = self._read_snapshot(utc_now)
            return HourlyClaimResult(allowed=True, call_id=call_id, reason=None, snapshot=after)

    def mark_dispatched(self, call_id: str, now: datetime) -> bool:
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            row = self.conn.execute(MARK_DISPATCHED_SQL, {"call_id": call_id, "now": utc_now}).fetchone()
            return row is not None

    def mark_consumed(self, call_id: str, now: datetime) -> bool:
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            row = self.conn.execute(
                MARK_CONSUMED_SQL,
                {"call_id": call_id, "now": utc_now},
            ).fetchone()
            return row is not None

    def refund_call(
        self,
        call_id: str,
        now: datetime,
        *,
        reason: str = "not_reached_model",
        sent_but_no_model_ran: bool = False,
    ) -> bool:
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            row = self.conn.execute(
                REFUND_CALL_SQL,
                {"call_id": call_id, "now": utc_now, "reason": reason, "sent_but_no_model_ran": sent_but_no_model_ran},
            ).fetchone()
            return row is not None

    def planned_calls(self, plan_batch_id: str) -> tuple[bool, list[str]]:
        """Whether this batch was ever planned, and which of its calls are held and not sent yet."""
        rows = self.conn.execute(PLANNED_CALLS_SQL, {"plan_batch_id": plan_batch_id}).fetchall()
        return bool(rows), [_row_value(r, "call_id", 0) for r in rows if _row_value(r, "waiting", 1)]

    def refund_calls(
        self,
        call_ids: Sequence[str],
        now: datetime,
        *,
        reason: str = "not_reached_model",
    ) -> int:
        return sum(1 for cid in call_ids if self.refund_call(cid, now, reason=reason))

    def sweep_orphaned_reservations(
        self,
        now: datetime,
        *,
        hourly_stale_after_sec: float = DEFAULT_HOURLY_STALE_AFTER_SEC,
        unclaimed_stale_after_sec: float = DEFAULT_UNCLAIMED_STALE_AFTER_SEC,
        max_hold_sec: float = DEFAULT_MAX_HOLD_SEC,
        live_plan_ids: Optional[Iterable[str]] = None,
        is_batch_live: Optional[Callable[[str], Optional[bool]]] = None,
    ) -> SweepResult:
        """Refund stale unsent rows and count stale sent ones, inside one advisory-locked transaction."""
        utc_now = _require_aware_utc(now, "now")
        _validate_positive_seconds(hourly_stale_after_sec, "hourly_stale_after_sec")
        _validate_positive_seconds(unclaimed_stale_after_sec, "unclaimed_stale_after_sec")
        with self.conn.transaction():
            self.conn.execute(LOCK_SQL, {"lock_key": CALL_BUDGET_LOCK_KEY})
            raw_rows = self.conn.execute(SELECT_RESERVED_FOR_SWEEP_SQL).fetchall()
            candidates = [
                (
                    str(_row_value(r, "call_id", 0)),
                    _row_value(r, "reserved_at", 1),
                    _last_touched(_row_value(r, "hourly_claimed_at", 2), _row_value(r, "dispatched_at", 4)),
                    _row_value(r, "plan_batch_id", 3),
                )
                for r in raw_rows
            ]
            hourly_stale, unclaimed_stale, held_too_long = _classify_stale_reserved(
                candidates,
                utc_now,
                hourly_stale_after_sec=hourly_stale_after_sec,
                unclaimed_stale_after_sec=unclaimed_stale_after_sec,
                max_hold_sec=max_hold_sec,
                live_plan_ids=live_plan_ids,
                is_batch_live=is_batch_live,
            )
            sent = {str(_row_value(r, "call_id", 0)) for r in raw_rows if _row_value(r, "dispatched_at", 4) is not None}
            to_count = [cid for cid in hourly_stale if cid in sent]
            counted: tuple[str, ...] = ()
            if to_count:
                counted_rows = self.conn.execute(
                    SWEEP_COUNT_SENT_CALLS_SQL, {"call_ids": to_count, "now": utc_now}
                ).fetchall()
                counted = tuple(str(_row_value(r, "call_id", 0)) for r in counted_rows)
            refunded_set: set[str] = set()
            for ids, reason in (
                (tuple(cid for cid in hourly_stale if cid not in sent) + unclaimed_stale, REASON_ORPHANED),
                (held_too_long, REASON_HELD_TOO_LONG),
            ):
                if ids:
                    refunded_rows = self.conn.execute(
                        SWEEP_REFUND_CALLS_SQL, {"call_ids": list(ids), "now": utc_now, "reason": reason}
                    ).fetchall()
                    refunded_set |= {str(_row_value(r, "call_id", 0)) for r in refunded_rows}
            hourly_done, unclaimed_done, held_done = (
                tuple(cid for cid in ids if cid in refunded_set)
                for ids in (hourly_stale, unclaimed_stale, held_too_long)
            )
        result = SweepResult(
            refunded_call_ids=hourly_done + unclaimed_done + held_done,
            hourly_refunded=len(hourly_done),
            unclaimed_refunded=len(unclaimed_done),
            checked_at=utc_now,
            counted_call_ids=counted,
            held_too_long_refunded=len(held_done),
        )
        _log_sweep(result)
        return result

    def prune_refusals(self, now: datetime, *, retention: timedelta = REFUSAL_RETENTION) -> int:
        """Delete refusals last seen before ``now - retention``, always keeping the newest one."""
        cutoff = _refusal_cutoff(now, retention)
        with self.conn.transaction():
            self.conn.execute(LOCK_SQL, {"lock_key": CALL_BUDGET_LOCK_KEY})
            return len(self.conn.execute(PRUNE_REFUSALS_SQL, {"cutoff": cutoff}).fetchall())
