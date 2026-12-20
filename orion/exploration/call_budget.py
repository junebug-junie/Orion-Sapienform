"""Shared model-call budget counter for replicants, explorers, and investigations (Step 7a, issue #5159).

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
- Reserve & refund semantics:
  - A GPU hold is not a call: ten calls inside one GPU hold create ten rows and count as ten.
  - A reserved call that never reaches a model (pre-model refusal/cancellation/hold expiry, or a
    gateway early error such as ``gpu_pool_unavailable`` / ``resource_lease_rejected`` with
    ``served_by is None``) is refunded (``status = 'refunded'``) and immediately stops consuming
    24h, share, band, and hourly quota.
  - A call that reaches a model (a normal reply, an upstream model error, or a post-grant gateway
    timeout/recall such as ``caller_budget_exhausted`` / ``gpu_pool_recalled`` with ``served_by``
    set) is marked ``consumed`` and stays counted even if the model call fails.
  - Refund is the caller's duty. The caller that reserves a row must, in a ``finally`` path,
    classify the gateway outcome with ``gateway_outcome_reached_model(...)`` and call
    ``mark_consumed`` when the call reached a model, or ``refund_call`` when it did not. Step 7a
    ships no sweeper: a row orphaned by a crash stays ``reserved`` and counts against every limit
    until ``reserved_at`` leaves the rolling 24-hour window (the hourly slot frees after 1 hour).
    A stale-reservation sweeper is tracked for Step 7b (issue #5570), before any caller reserves.
  - An investigation can reserve its planned calls up front against the 24h total, band, and
    exploration share (``reserve_planned_calls``), then claim hourly slots one call at a time
    (``claim_hourly_slot``), waiting when the Denver daytime hour is full.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence
from uuid import uuid4
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

TABLE_NAME = "model_call_budget_event"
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

UseKind = Literal["replicant", "explorer", "investigation"]
BandGroup = Literal["bands_0_1", "band_2", "band_3", "bands_4_5"]
CallStatus = Literal["reserved", "consumed", "refunded"]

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

# Gateway raw.error codes that fail BEFORE a model ever receives the request (served_by is None).
# These MUST trigger refund_call(); post-grant errors like "timeout" (caller_budget_exhausted) and
# "gpu_pool_recalled" ran on a granted model (served_by set) and MUST stay consumed.
PRE_MODEL_GATEWAY_ERRORS: frozenset[str] = frozenset(
    {
        "gpu_pool_unavailable",
        "resource_lease_rejected",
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


@dataclass(frozen=True)
class BudgetSnapshot:
    """Current rolling usage and remaining capacity at ``as_of``."""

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


# --- Pure budget evaluation (zero I/O) --------------------------------------------------------------------------------


def is_denver_daytime(now: datetime, *, config: Optional[CallBudgetConfig] = None) -> bool:
    """Return True when ``now`` falls in ``[06:00, 19:00)`` in ``America/Denver``."""
    cfg = config or CallBudgetConfig()
    utc_now = _require_aware_utc(now, "now")
    local = utc_now.astimezone(cfg.tz)
    return cfg.daytime_start_hour <= local.hour < cfg.daytime_end_hour


def evaluate_snapshot(
    events: Iterable[CallBudgetEvent],
    now: datetime,
    *,
    config: Optional[CallBudgetConfig] = None,
) -> BudgetSnapshot:
    """Compute rolling 24h and 1h counts from ``events`` at ``now``."""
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

    for ev in events:
        if ev.status == "refunded":
            continue
        reserved_utc = _require_aware_utc(ev.reserved_at, "reserved_at")
        if day_cutoff < reserved_utc <= utc_now:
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


# --- Pure in-memory counter (tests, local simulation) -----------------------------------------------------------------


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


class InMemoryCallBudget:
    """Zero-I/O reference implementation of the shared model-call counter."""

    def __init__(self, config: Optional[CallBudgetConfig] = None) -> None:
        self.config = config or CallBudgetConfig()
        self._events: dict[str, CallBudgetEvent] = {}

    @property
    def events(self) -> tuple[CallBudgetEvent, ...]:
        return tuple(self._events.values())

    def get_event(self, call_id: str) -> Optional[CallBudgetEvent]:
        return self._events.get(call_id)

    def snapshot(self, now: datetime) -> BudgetSnapshot:
        return evaluate_snapshot(self._events.values(), now, config=self.config)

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
        group = band_group_for(band)
        utc_now = _require_aware_utc(now, "now")
        snap = self.snapshot(utc_now)
        refusal = check_reservation_refusal(snap, validated_use, group, count=1, claim_hourly=True)
        if refusal is not None:
            _log_refusal(
                op="reserve_call",
                reason=refusal,
                snap=snap,
                use_kind=validated_use,
                band=band,
                caller_ref=caller_ref,
                call_id=call_id,
            )
            return ReservationResult(allowed=False, call_ids=(), reason=refusal, snapshot=snap)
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
        group = band_group_for(band)
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"count must be a positive integer; got {count!r}")
        utc_now = _require_aware_utc(now, "now")
        snap = self.snapshot(utc_now)
        refusal = check_reservation_refusal(snap, validated_use, group, count=count, claim_hourly=False)
        if refusal is not None:
            _log_refusal(
                op="reserve_planned_calls",
                reason=refusal,
                snap=snap,
                use_kind=validated_use,
                band=band,
                count=count,
                caller_ref=caller_ref,
            )
            return ReservationResult(allowed=False, call_ids=(), reason=refusal, snapshot=snap)
        batch_id = plan_batch_id or f"mcb-{uuid4().hex}"
        ids: list[str] = []
        for idx in range(count):
            cid = f"{batch_id}-{idx + 1}"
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
            _log_refusal(op="claim_hourly_slot", reason=REASON_CALL_NOT_FOUND, snap=snap, call_id=call_id)
            return HourlyClaimResult(allowed=False, call_id=call_id, reason=REASON_CALL_NOT_FOUND, snapshot=snap)
        if ev.status != "reserved":
            _log_refusal(
                op="claim_hourly_slot",
                reason=REASON_CALL_NOT_RESERVED,
                snap=snap,
                use_kind=ev.use_kind,
                band=ev.band,
                caller_ref=ev.caller_ref,
                call_id=call_id,
            )
            return HourlyClaimResult(allowed=False, call_id=call_id, reason=REASON_CALL_NOT_RESERVED, snapshot=snap)
        if ev.hourly_claimed_at is not None:
            return HourlyClaimResult(allowed=True, call_id=call_id, reason=None, snapshot=snap)
        if snap.is_daytime_denver and snap.hourly_used_1h >= self.config.daytime_hourly_limit:
            _log_refusal(
                op="claim_hourly_slot",
                reason=REASON_DAYTIME_HOURLY_EXHAUSTED,
                snap=snap,
                use_kind=ev.use_kind,
                band=ev.band,
                caller_ref=ev.caller_ref,
                call_id=call_id,
            )
            return HourlyClaimResult(
                allowed=False,
                call_id=call_id,
                reason=REASON_DAYTIME_HOURLY_EXHAUSTED,
                snapshot=snap,
            )
        self._events[call_id] = CallBudgetEvent(
            call_id=ev.call_id,
            use_kind=ev.use_kind,
            band=ev.band,
            band_group=ev.band_group,
            status=ev.status,
            reserved_at=ev.reserved_at,
            hourly_claimed_at=utc_now,
            consumed_at=ev.consumed_at,
            refunded_at=ev.refunded_at,
            refund_reason=ev.refund_reason,
            caller_ref=ev.caller_ref,
            gpu_lease_id=ev.gpu_lease_id,
            plan_batch_id=ev.plan_batch_id,
        )
        return HourlyClaimResult(allowed=True, call_id=call_id, reason=None, snapshot=self.snapshot(utc_now))

    def mark_consumed(self, call_id: str, now: datetime) -> bool:
        """Mark a reserved call as having reached a model (stays counted even if the call fails)."""
        utc_now = _require_aware_utc(now, "now")
        ev = self._events.get(call_id)
        if ev is None or ev.status != "reserved":
            return False
        self._events[call_id] = CallBudgetEvent(
            call_id=ev.call_id,
            use_kind=ev.use_kind,
            band=ev.band,
            band_group=ev.band_group,
            status="consumed",
            reserved_at=ev.reserved_at,
            hourly_claimed_at=ev.hourly_claimed_at or utc_now,
            consumed_at=utc_now,
            refunded_at=None,
            refund_reason=None,
            caller_ref=ev.caller_ref,
            gpu_lease_id=ev.gpu_lease_id,
            plan_batch_id=ev.plan_batch_id,
        )
        return True

    def refund_call(
        self,
        call_id: str,
        now: datetime,
        *,
        reason: str = "not_reached_model",
    ) -> bool:
        """Refund a reserved call that never reached a model so it no longer consumes quota."""
        utc_now = _require_aware_utc(now, "now")
        ev = self._events.get(call_id)
        if ev is None or ev.status != "reserved":
            return False
        self._events[call_id] = CallBudgetEvent(
            call_id=ev.call_id,
            use_kind=ev.use_kind,
            band=ev.band,
            band_group=ev.band_group,
            status="refunded",
            reserved_at=ev.reserved_at,
            hourly_claimed_at=ev.hourly_claimed_at,
            consumed_at=None,
            refunded_at=utc_now,
            refund_reason=reason,
            caller_ref=ev.caller_ref,
            gpu_lease_id=ev.gpu_lease_id,
            plan_batch_id=ev.plan_batch_id,
        )
        return True

    def refund_calls(
        self,
        call_ids: Sequence[str],
        now: datetime,
        *,
        reason: str = "not_reached_model",
    ) -> int:
        return sum(1 for cid in call_ids if self.refund_call(cid, now, reason=reason))


# --- Postgres-backed counter ------------------------------------------------------------------------------------------

LOCK_SQL = "SELECT pg_advisory_xact_lock(%(lock_key)s)"

ACTIVE_COUNTS_SQL = """
SELECT
    COUNT(*) FILTER (
        WHERE reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
    ) AS total_used_24h,
    COUNT(*) FILTER (
        WHERE use_kind = 'replicant' AND reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
    ) AS replicant_used_24h,
    COUNT(*) FILTER (
        WHERE use_kind = 'explorer' AND reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
    ) AS explorer_used_24h,
    COUNT(*) FILTER (
        WHERE use_kind = 'investigation' AND reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
    ) AS investigation_used_24h,
    COUNT(*) FILTER (
        WHERE band_group = 'bands_0_1' AND reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
    ) AS bands_0_1_used_24h,
    COUNT(*) FILTER (
        WHERE band_group = 'band_2' AND reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
    ) AS band_2_used_24h,
    COUNT(*) FILTER (
        WHERE band_group = 'band_3' AND reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
    ) AS band_3_used_24h,
    COUNT(*) FILTER (
        WHERE band_group = 'bands_4_5' AND reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s
    ) AS bands_4_5_used_24h,
    COUNT(*) FILTER (
        WHERE hourly_claimed_at IS NOT NULL
          AND hourly_claimed_at > %(hour_cutoff)s
          AND hourly_claimed_at <= %(now)s
    ) AS hourly_used_1h
FROM model_call_budget_event
WHERE status <> 'refunded'
  AND (
      (reserved_at > %(day_cutoff)s AND reserved_at <= %(now)s)
      OR (hourly_claimed_at IS NOT NULL AND hourly_claimed_at > %(hour_cutoff)s AND hourly_claimed_at <= %(now)s)
  )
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
    plan_batch_id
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
    %(plan_batch_id)s
)
"""

SELECT_EVENT_FOR_CLAIM_SQL = """
SELECT call_id, status, hourly_claimed_at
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

MARK_CONSUMED_SQL = """
UPDATE model_call_budget_event
SET status = 'consumed',
    consumed_at = %(now)s,
    hourly_claimed_at = COALESCE(hourly_claimed_at, %(now)s)
WHERE call_id = %(call_id)s
  AND status = 'reserved'
RETURNING call_id
"""

REFUND_CALL_SQL = """
UPDATE model_call_budget_event
SET status = 'refunded',
    refunded_at = %(now)s,
    refund_reason = %(reason)s
WHERE call_id = %(call_id)s
  AND status = 'reserved'
RETURNING call_id
"""


def _row_value(row: Any, key: str, index: int) -> Any:
    if isinstance(row, Mapping):
        return row[key]
    return row[index]


def snapshot_from_counts_row(
    row: Any,
    now: datetime,
    *,
    config: CallBudgetConfig,
) -> BudgetSnapshot:
    """Build a ``BudgetSnapshot`` from a row returned by ``ACTIVE_COUNTS_SQL``."""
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
        cur = self.conn.execute(
            ACTIVE_COUNTS_SQL,
            {
                "now": utc_now,
                "day_cutoff": utc_now - ROLLING_DAY_WINDOW,
                "hour_cutoff": utc_now - ROLLING_HOUR_WINDOW,
            },
        )
        row = cur.fetchone()
        return snapshot_from_counts_row(row, utc_now, config=self.config)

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
        group = band_group_for(band)
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            self.conn.execute(LOCK_SQL, {"lock_key": CALL_BUDGET_LOCK_KEY})
            snap = self._read_snapshot(utc_now)
            refusal = check_reservation_refusal(snap, validated_use, group, count=1, claim_hourly=True)
            if refusal is not None:
                _log_refusal(
                    op="reserve_call",
                    reason=refusal,
                    snap=snap,
                    use_kind=validated_use,
                    band=band,
                    caller_ref=caller_ref,
                    call_id=call_id,
                )
                return ReservationResult(allowed=False, call_ids=(), reason=refusal, snapshot=snap)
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
        group = band_group_for(band)
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"count must be a positive integer; got {count!r}")
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            self.conn.execute(LOCK_SQL, {"lock_key": CALL_BUDGET_LOCK_KEY})
            snap = self._read_snapshot(utc_now)
            refusal = check_reservation_refusal(snap, validated_use, group, count=count, claim_hourly=False)
            if refusal is not None:
                _log_refusal(
                    op="reserve_planned_calls",
                    reason=refusal,
                    snap=snap,
                    use_kind=validated_use,
                    band=band,
                    count=count,
                    caller_ref=caller_ref,
                )
                return ReservationResult(allowed=False, call_ids=(), reason=refusal, snapshot=snap)
            batch_id = plan_batch_id or f"mcb-{uuid4().hex}"
            ids: list[str] = []
            for idx in range(count):
                cid = f"{batch_id}-{idx + 1}"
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
                _log_refusal(op="claim_hourly_slot", reason=REASON_CALL_NOT_FOUND, snap=snap, call_id=call_id)
                return HourlyClaimResult(
                    allowed=False, call_id=call_id, reason=REASON_CALL_NOT_FOUND, snapshot=snap
                )
            status = _row_value(row, "status", 1)
            claimed_at = _row_value(row, "hourly_claimed_at", 2)
            if status != "reserved":
                _log_refusal(op="claim_hourly_slot", reason=REASON_CALL_NOT_RESERVED, snap=snap, call_id=call_id)
                return HourlyClaimResult(
                    allowed=False, call_id=call_id, reason=REASON_CALL_NOT_RESERVED, snapshot=snap
                )
            if claimed_at is not None:
                return HourlyClaimResult(allowed=True, call_id=call_id, reason=None, snapshot=snap)
            if snap.is_daytime_denver and snap.hourly_used_1h >= self.config.daytime_hourly_limit:
                _log_refusal(
                    op="claim_hourly_slot",
                    reason=REASON_DAYTIME_HOURLY_EXHAUSTED,
                    snap=snap,
                    call_id=call_id,
                )
                return HourlyClaimResult(
                    allowed=False,
                    call_id=call_id,
                    reason=REASON_DAYTIME_HOURLY_EXHAUSTED,
                    snapshot=snap,
                )
            self.conn.execute(STAMP_HOURLY_CLAIM_SQL, {"call_id": call_id, "now": utc_now})
            after = self._read_snapshot(utc_now)
            return HourlyClaimResult(allowed=True, call_id=call_id, reason=None, snapshot=after)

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
    ) -> bool:
        utc_now = _require_aware_utc(now, "now")
        with self.conn.transaction():
            row = self.conn.execute(
                REFUND_CALL_SQL,
                {"call_id": call_id, "now": utc_now, "reason": reason},
            ).fetchone()
            return row is not None

    def refund_calls(
        self,
        call_ids: Sequence[str],
        now: datetime,
        *,
        reason: str = "not_reached_model",
    ) -> int:
        return sum(1 for cid in call_ids if self.refund_call(cid, now, reason=reason))
