"""The pool runtime: the single writer that joins discovery, the scheduler, the lease graph,
the fenced projection and the bus.

Every entrypoint (RPC verb, announcement, tick) changes state under one asyncio lock, so decisions are
serial and the scheduler always sees a consistent world. The tick's network reads (role probes, the rest
record) run before it takes the lock, so their answers can be older than the state they meet. Only the Postgres advisory-lock holder
runs a runtime at all (see app/main.py), so this lock is the whole concurrency story.

Stage 4.3 adds durable-run holds (acquire kind=hold, ``attach`` for each call under one, ``status``
for resume) and the swap actuation engine: for a swap seat with a ``launch`` block the pool sends
GpuActuateV1 to the seat's host actuator and walks the card through
idle -> loading|unloading -> idle|fault from the GpuActuateResultV1 replies, persisting every step
on gpu_pool_cards so a restart reconciles (``status``) instead of issuing a second transition.

Stage 5.7 (enforce is the end state): a seat is actuated iff it has a launch block (the
GPU_POOL_ACTUATE_ROLES list is deleted). The one emergency stop is the ``pause_actuation`` control
verb, persisted on gpu_pool_cards: while paused every swap decision is published as
``swap_requested {actuated: false, paused: true}`` and no seat is drained. In enforce mode a boot (and
a resume) asks the actuator what each idle seat's cards really hold and adopts it.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.gpu_pool.client import WAIT_HOP_LABEL
from orion.gpu_pool.priority_ceiling import (TURN_CAP_EXEMPT_CLASSES, TURN_CAPPABLE, TurnHoldIndex, cap_exempt_route,
                                             capped_priority, is_hold_child)
from orion.gpu_pool.config import PoolConfig, launch_digest
from orion.gpu_pool.debug_lane import DebugLanes, DebugSession
from orion.gpu_pool.discovery import Probe, resolve_roles, swapped_in_backend
from orion.gpu_pool.lease_graph import FINAL, InvalidTransition, initial_state, transition
from orion.embodiment.physical_body_freshness import newer as body_state_newer
from orion.gpu_pool.body_session import body_session_yields
from orion.physiology.scale import SHEDDABLE
from orion.schemas.physical_body import PhysicalBodyStateV1
from orion.gpu_pool.scheduler import (
    BACKGROUND_MAX_HOLD,
    Abort, Backlog, CardLive, DeadLetter, Expire, Grant, LeaseView, Recall, Requeue, RoleLive,
    Reordered, Serialized, Shed, SwapBlocked, SwapLoad, SwapUnload, Unavailable, YieldMark, hold_cap, queue_position, schedule,
    resting_classes,
)
from orion.gpu_pool.value_order import ValueOrderConfig, is_operator_class
from orion.gpu_pool.short_system_cap import below_system_hold_floor, refuse_system_hold
from orion.gpu_pool.orion_shed import (
    SHED_DECISION_REASON as ORION_SHED_DECISION_REASON, MemoryOrionShedLedger, OrionShedCaps,
    OrionShedController, OrionShedLedger,
)
from orion.gpu_pool.shed import REFLEX_REASONS, ShedBoard, ShedSignal
from orion.schemas.hardware_watch import HardwareWatchIncidentV1, HardwareWatchReflexShedV1
from orion.gpu_pool.config import SWAP_GUARDS
from orion.gpu_pool.controller_health import ControllerHealth
from orion.gpu_pool.perception_load import PerceptionLoad
from orion.rest_mode.store import RestReader
from orion.schemas.gpu_pool import (
    BODY_SESSION,
    GPU_ACTUATE_KIND, GPU_POOL_ACTUATE_REQUEST_CHANNEL, GPU_POOL_EVENT_CHANNEL, GPU_POOL_EVENT_KIND,
    GPU_POOL_STATE_CHANNEL, GPU_POOL_STATE_KIND,
    DiscoveredRoleV1, GpuActuateResultV1, GpuActuateV1, GpuCardStateV1, GpuLeaseGrantV1, GpuLeaseReplyV1,
    GpuLeaseRequestV1, GpuLeaseRowV1, GpuPoolControlReplyV1, GpuPoolControlV1, GpuPoolEventV1,
    GpuPoolShedReasonRequestV1, GpuPoolShedResultV1, GpuPoolStateV1, LlmWorkerAnnounceV1,
)

logger = logging.getLogger("orion-gpu-pool.runtime")
# A hold in any of these still owns its turn's calls (#4217): granted, being recalled, or re-queued
# in place after a pause/recall (U2) and about to run again.
HOLD_CEILING_STATUSES = ("granted", "recalling", "queued", "backlogged", "retry_wait")

Prober = Callable[[str, str, str, str], Awaitable[Probe]]

# scheduler decision -> lease-graph event type
_EVENT_FOR = {Grant: "grant", Recall: "recall", Abort: "abort", Expire: "expire",
              Unavailable: "unavailable", Backlog: "backlog", Requeue: "requeue", DeadLetter: "dead_letter"}
# lease-graph status reached -> public event name
_PUBLIC = {"granted": "granted", "recalling": "recalled", "backlogged": "backlogged",
           "unavailable": "unavailable", "dead_letter": "dead_lettered", "released": "released",
           "retry_wait": "retried", "queued": "queued"}
# Resume events that keep the lease's status. They emit no pool event; the checkpoint history keeps them.
_SILENT_RESUMES = frozenset({"heartbeat", "mark_yield", "extend_deadline"})


# A reflex signal (v2 cabinet_hot/cabinet_unknown, v1 cooling_incident) lasts until the producer's
# valid_until (v2: 3 watcher ticks; v1 default 300 s), never longer than SHED_MAX_VALID_SEC from when
# the pool received it.
SHED_DEFAULT_VALID_SEC = 300.0
V2_REFLEX_REASONS = ("cabinet_hot", "cabinet_unknown")
SHED_MAX_VALID_SEC = 900.0


def event_envelope_correlation(event: GpuPoolEventV1) -> uuid.UUID:
    """The bus envelope correlation id for one pool event: its own ``event_id`` (a uuid4 hex),
    fresh per event and joinable to gpu_pool_events.event_id. Never the turn's id (see ``_emit``)."""
    try:
        return uuid.UUID(hex=str(event.event_id))
    except ValueError:
        return uuid.uuid4()


# Grammar carries the EXCEPTIONS only. Routine grants would add one grammar row per LLM call once
# the gateway leases (stage 3) to a ~475k/day, 3-day-retention table, for a fact gpu_pool_events
# already holds. Every event still goes to gpu_pool_events via orion:gpu_pool:event.
_GRAMMAR_EVENTS = {"recalled", "aborted", "expired", "backlogged", "unavailable",
                   "dead_lettered", "swap_requested", "discovery_mismatch", "swap_failed", "actuate_refused"}
# While a `status` reply says the action is still running, the pool asks again this often. A
# missed deadline is not a failure then: the actuator's own worst case (drain + ready wait +
# docker) can exceed the role's launch.timeout_sec, and its transition has budgets of its own.
STATUS_POLL_SEC = 30.0
# How long a `status` may take to answer before the actuator counts as unreachable and the card
# faults. Not actuate_ack_sec: the circe actuator answers status only after `docker` has reported
# the containers (up to ~60s, services/orion-gpu-lane-controller/app/actuator_bus.py).
STATUS_REPLY_SEC = 90.0
# Even while the actuator keeps saying "running", a card is faulted this many action timeouts after
# the action was sent: an actuator wedged mid-transition must not hold a card in `loading` forever.
MAX_ACTION_TIMEOUTS = 2.0
# Actions this process issued per seat, newest last: a late result for any of them is still ours.
RECENT_ACTIONS = 8
# A status reply that cannot say whether the action is running (an actuator predating the
# `in_flight` field) and shows a half-done card is re-asked this many times before the card faults.
MAX_STATUS_EXTENSIONS = 4


PROBE_REQUESTS = 3   # the most one role is asked (main._probe, vLLM)


def probe_deadline(http_timeout_sec: float) -> float:
    """The longest one role's whole probe may take. The HTTP timeout starts again on every read and every request,
    so a port that trickles bytes could keep the tick waiting for ever."""
    return PROBE_REQUESTS * http_timeout_sec + 1.0


POOL_MODES = ("enforce", "observe")


def _ts(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _action(value: Any) -> dict | None:
    if value is None:
        return None
    if isinstance(value, str):
        return json.loads(value)
    return dict(value)


SLOW_LOCK_MS = 250.0


class LockStats:
    """Per-op count / worst wait / worst hold since the last read -- /health reports and resets it,
    so a stall shows up without grepping logs."""

    def __init__(self) -> None:
        self._stats: dict[str, dict[str, float]] = {}

    def observe(self, op: str, waited_ms: float, held_ms: float) -> None:
        st = self._stats.setdefault(op, {"n": 0, "max_wait_ms": 0.0, "max_hold_ms": 0.0, "slow": 0})
        st["n"] += 1
        st["max_wait_ms"] = max(st["max_wait_ms"], round(waited_ms, 1))
        st["max_hold_ms"] = max(st["max_hold_ms"], round(held_ms, 1))
        if waited_ms >= SLOW_LOCK_MS or held_ms >= SLOW_LOCK_MS:
            st["slow"] += 1

    def drain(self) -> dict[str, dict[str, float]]:
        out, self._stats = self._stats, {}
        return out


class PoolRuntime:
    def __init__(self, *, cfg: PoolConfig, profiles: dict[str, Any], store: Any, graph: Any,
                 bus: Any = None, prober: Prober | None = None, now: Callable[[], datetime] = _utcnow,
                 mode: str = "enforce", service_name: str = "orion-gpu-pool",
                 announce_stale_sec: float = 120.0, probe_interval_sec: float = 15.0, probe_timeout_sec: float = 3.0,
                 state_publish_sec: float = 5.0, replay_payload_max_bytes: int = 262144,
                 shed_enabled: bool = False, orion_shed_enabled: bool = False,
                 orion_shed_caps: OrionShedCaps | None = None, orion_shed_ledger: OrionShedLedger | None = None,
                 controller_alert: Callable[[str, str, dict[str, Any]], Awaitable[Any]] | None = None,
                 fault_alert: Callable[[str, str, dict[str, Any]], Awaitable[Any]] | None = None,
                 fault_alert_after_sec: float = 1800.0, fault_realert_sec: float = 21600.0,
                 perception_alert: Callable[[str, str, dict[str, Any]], Awaitable[Any]] | None = None,
                 perception_alert_held_sec_per_hour: float = 3360.0,
                 perception_realert_sec: float = 21600.0,
                 value_order: ValueOrderConfig | None = None, operator_last: bool = True,
                 body_session_yield: bool = True,
                 event_stream: Callable[[BaseEnvelope], Awaitable[Any]] | None = None,
                 short_system_cap_armed: bool = False,
                 debug_key: Callable[[], str | None] = lambda: None, debug_lanes: dict[str, int] | None = None,
                 debug_idle_sec: float = 1800.0, debug_not_back_alert_sec: float = 600.0,
                 debug_alert: Callable[[str, str, dict[str, Any]], Awaitable[Any]] | None = None):
        if mode not in POOL_MODES:
            raise ValueError(f"GPU_POOL_MODE must be one of {POOL_MODES}, got {mode!r}")

        self.cfg, self.profiles, self.store, self.graph, self.bus = cfg, profiles, store, graph, bus
        # Orion r2/r3 on PR #4454: when system_max_hold_sec is below the floor (follows
        # hold_clawback_grace_sec), refuse new system holds unless this arm flag is set (then
        # verify-live: smoke + durable-run recovery holders recalled by H6 this window). See
        # orion/gpu_pool/short_system_cap.py. Default off — a forgotten short cap without arming
        # blocks every new system hold instead of silently recalling sittings.
        self.short_system_cap_armed = bool(short_system_cap_armed)
        self._short_cap_recovery_holders: set[str] = set()
        # #3920: every pool event is also XADDed to the durable stream (GPU_POOL_EVENT_STREAM) through
        # this sink. Pub/sub alone lost the events published while sql-writer restarted. None: off.
        self.event_stream = event_stream
        self.prober, self.now, self.mode = prober, now, mode
        # Rest mode (orion/rest_mode): hosts powered down on purpose, re-read once per tick.
        self._rest = RestReader()
        self.resting_hosts: frozenset[str] = frozenset()
        # Car session (B1): long sheddable jobs step aside while the body session is live.
        # False is the rollback. The listener may still note state; schedule() is called with it off.
        self.body_session_yield = bool(body_session_yield)
        self._body_reading: tuple[PhysicalBodyStateV1, datetime] | None = None
        self._body_yield_since: datetime | None = None
        # Falling-edge credit that has not finished. Cleared only after every selected lease
        # is extended (or given up). A retry skips leases already in ``_body_yield_credited``.
        self._body_yield_delta: timedelta | None = None
        self._body_yield_targets: list[str] | None = None
        self._body_yield_credited: set[str] = set()
        self._body_yield_attempts: dict[str, int] = {}
        # Attention patch 3b: the background class is served by value (None: arrival order).
        self.value_order = value_order
        # Leased evals (2026-11-12): operator-class background leases queue behind all of Orion's own.
        self.operator_last = operator_last
        self.service_name = service_name
        self.announce_stale_sec, self.probe_interval_sec = announce_stale_sec, probe_interval_sec
        self.probe_deadline_sec = probe_deadline(probe_timeout_sec)
        self.state_publish_sec, self.replay_payload_max_bytes = state_publish_sec, replay_payload_max_bytes
        self.lock = asyncio.Lock()
        self._lock_holder: str | None = None
        self._phases: dict[str, float] = {}
        self.lock_stats = LockStats()
        self.cards: dict[str, CardLive] = {}
        self.announcements: dict[str, LlmWorkerAnnounceV1] = {}
        self.probes: dict[str, Probe] = {}
        self.discovered: list[DiscoveredRoleV1] = []
        self.roles: dict[str, RoleLive] = {}
        self.unclaimed: list[str] = []
        self._last_probe: datetime | None = None
        self._probes_asked_at: datetime | None = None   # when the stored round of probes went out
        self._last_state: datetime | None = None
        self._swap_requested: set[tuple] = set()
        self._serialized_reported: set[tuple] = set()   # (lease_id, reason) already reported
        self._hold_cap_reported: dict[str, str | None] = {}   # role -> last logged clamp reason
        self._ctx_seen: dict[str, int] = {}
        # Priority ceiling (#4217, orion/gpu_pool/priority_ceiling.py): which hold each turn runs under,
        # so a call that leaves the hold for the same turn never outranks it.
        self._turn_holds = TurnHoldIndex()
        # lease_id -> the hold a call that LEFT its hold works for (the turn path), written into its
        # "admitted" event's detail (Orion's review of #4265, round 2, Q7): gpu_pool_events alone can then
        # tie a call to its hold, with no gpu_pool_leases grant. Popped by that event, or after a failed start.
        self._admit_detail: dict[str, dict[str, str]] = {}
        # Stage 5.7: config, not a list. A seat is actuated iff it has a launch block.
        self.actuated = cfg.actuated_seats()
        # The emergency stop (control verb pause_actuation), persisted on every gpu_pool_cards row:
        # {"since": datetime, "by": actor} while paused, else None.
        self.paused: dict[str, Any] | None = None
        # enforce: seat -> the `status` this process sent to learn what the seat's cards really hold
        # (boot and resume). Nothing is actuated on that seat until it is answered or times out.
        self._reconciling: dict[str, dict[str, Any]] = {}
        # Swap-load guards (app/guards.py fills these outside the lock). Every guard starts failing
        # ("unread"): a pool that has not read the thermal sensor yet must not load a model.
        self.guard_states: dict[str, str | None] = {g: "unread" for g in SWAP_GUARDS}
        # U4 shed lever (orion/gpu_pool/shed.py). GPU_POOL_SHED_ENABLED=false keeps every signal
        # visible but blocks nothing.
        self.shed_board = ShedBoard()
        self.shed_enabled = shed_enabled
        self._shed_reported: set[tuple] = set()   # (lease_id, reason) already reported
        self._shed_active: str | None = None      # last logged active reason (edge-triggered log)
        # Orion's learned shed (attend-to-act A1): the lower-precedence ``orion_self_shed`` reason, its
        # caps, ledger and manipulation check. GPU_POOL_ORION_SHED_ENABLED=false refuses every set.
        # (thermal controller v2, D2: the old _open_ac_incidents set is gone with its no-expiry bug, C12.
        # The learned action is refused while a REFLEX reason is active on the board, which expires.)
        self.orion_shed = OrionShedController(
            board=self.shed_board, ledger=orion_shed_ledger or MemoryOrionShedLedger(),
            caps=orion_shed_caps or OrionShedCaps(), enabled=orion_shed_enabled,
            lever_enabled=lambda: self.shed_enabled, now=lambda: self.now())
        # Can each seat's actuator act on what the pool asks? (orion/gpu_pool/controller_health.py; the
        # 2026-10-09 stale-controller incident.) controller_alert(seat, "degraded"|"recovered", view)
        # is fired once per transition, outside the lock (main.py wires it to a Hub attention card).
        self.controller_health = ControllerHealth()
        self.controller_alert = controller_alert
        self._alert_tasks: set[asyncio.Task] = set()
        # Card-fault alert (incident 2026-10-16 -> 10-20: gpu2 faulted 4 days, nobody was told -- the
        # painting-gap card fired once at "error", the guardian watches controller refusals, and a
        # faulted card is neither). A card in fault longer than fault_alert_after_sec raises a
        # critical card (immediate email), again every fault_realert_sec while it stays faulted, and
        # an info card when it clears. Memory only: a pool restart restarts the clock.
        self.fault_alert = fault_alert
        self.fault_alert_after_sec, self.fault_realert_sec = fault_alert_after_sec, fault_realert_sec
        self._fault_since: dict[str, datetime] = {}
        self._fault_alerted_at: dict[str, datetime] = {}
        self._fault_why: dict[str, dict[str, Any]] = {}
        # Perception load alert (body-economy design A0): perception leases are never shed by heat, so
        # their own GPU use is watched instead -- a card when the last hour's held slot-seconds pass
        # the ceiling, again every perception_realert_sec while still high, info when back under.
        self.perception_alert = perception_alert
        self.perception_load = PerceptionLoad(perception_alert_held_sec_per_hour)
        self.perception_realert_sec = perception_realert_sec
        # Gated debug lanes (orion/gpu_pool/debug_lane.py): closed unless a key opens one.
        self.debug = DebugLanes(key=debug_key, caps=debug_lanes, idle_sec=debug_idle_sec, started_at=now())
        self.debug_alert, self.debug_not_back_alert_sec = debug_alert, debug_not_back_alert_sec
        self._debug_alerted_at: dict[str, datetime] = {}
        self._debug_rested_at: dict[str, datetime] = {}   # a closed lane's host was last seen powered down on purpose
        self._resolved_engines: dict[str, str] = {}       # _other_engines() when discovery was last stored
        self._started = False
        self._recent_actions: dict[str, list[str]] = {}
        self._ctx_saved: dict[str, int] = {}

    # --- lifecycle --------------------------------------------------------------------
    async def start(self) -> None:
        stored = {r["card"]: r for r in await self.store.cards()}
        for card in self.cfg.cards:
            row = stored.get(card)
            if row is None:
                await self.store.upsert_card({"card": card, "lent": False, "swapped_in": [],
                                              "swap_state": "idle", "updated_at": self.now(),
                                              "updated_by": "boot"})
                self.cards[card] = CardLive(card)
            else:
                self.cards[card] = CardLive(
                    card, bool(row["lent"]), set(row["swapped_in"] or []), row["swap_state"],
                    _ts(row.get("cooldown_until")), _ts(row.get("last_active_at")),
                    swap_role=row.get("swap_role"), residency_until=_ts(row.get("residency_until")),
                    loaded_at=_ts(row.get("loaded_at")), swap_generation=int(row.get("swap_generation") or 0),
                    swap_action=_action(row.get("swap_action")))
            live = self.cards[card]
            if live.swap_state == "fault":
                # A fault that survived the restart keeps its start time and reason for the alert.
                act = live.swap_action or {}
                self._fault_since[card] = _ts(act.get("finished_at")) or self.now()
                self._fault_why[card] = {"seat": live.swap_role, "reason": act.get("reason"),
                                         "outcome": act.get("outcome"), "observed": None}
            for role, size in (_action((row or {}).get("seen_ctx")) or {}).items():
                if role in self.cfg.roles and size:
                    self._ctx_seen.setdefault(role, int(size))
            if (held := _action((row or {}).get("debug_session"))) and held.get("role") in self.cfg.roles \
                    and held["role"] not in self.debug.sessions:
                # Loaded whatever the key and the lanes list say now: a lane that was open must still be closed properly.
                self.debug.load(held, self.now())
                logger.warning("gpu_pool_debug_lane_at_boot role=%s state=%s actor=%s", held["role"],
                               "open" if self.debug.sessions[held["role"]].is_open else "closed", held.get("actor"))
        self._ctx_saved = dict(self._ctx_seen)
        await self._rebuild_turn_holds()
        # Residents' quiet clocks start at boot (in memory only): nothing says what ran on a card
        # while the pool was down, so a warm-standby seat waits a full standby_after_idle_sec first.
        boot = self.now()
        for r, spec in self.cfg.roles.items():
            if spec.swap is None:
                for card in spec.cards:
                    if card in self.cards:
                        self.cards[card].role_active_at.setdefault(r, boot)
        # Only configured cards: a row for a card since removed from the YAML must not pause the pool.
        paused = [r for c, r in stored.items() if c in self.cfg.cards and r.get("actuation_paused_at")]
        if paused:
            first = min(paused, key=lambda r: _ts(r["actuation_paused_at"]))
            self.paused = {"since": _ts(first["actuation_paused_at"]), "by": first.get("actuation_paused_by")}
            logger.warning("gpu_pool_actuation_paused_at_boot since=%s by=%s -- no model is loaded or unloaded "
                           "until verb=resume_actuation", self.paused["since"].isoformat(), self.paused["by"])
        for row in await self.store.live_leases():
            await self._sync_row(row["lease_id"])
        self._resolve()
        self._started = True
        # A swap in flight when the previous process died: ask the actuator what happened rather
        # than issue a second transition (acceptance check 6).
        for seat, act in self._pending_actions().items():
            logger.warning("gpu_pool_actuation_reconcile seat=%s action_id=%s state=%s",
                           seat, act.get("action_id"), self.cards[self.cfg.roles[seat].cards[0]].swap_state)
            await self._send_status(seat, act, reason="pool_restart")
        await self._reconcile_idle_seats("boot")
        for did in await self.orion_shed.boot():
            logger.warning("gpu_pool_orion_shed_boot %s enabled=%s", did, self.orion_shed.enabled)

    def _thread(self, lease_id: str) -> dict:
        return {"configurable": {"thread_id": f"gpu_pool:{lease_id}"}}

    # --- discovery --------------------------------------------------------------------
    @contextlib.asynccontextmanager
    async def _locked(self, op: str):
        """The runtime lock, timed. Every lease verb and the tick serialise on it, so one slow
        holder stalls every caller (live 2026-09-25: bursts of ~2 s waits per acquire). A wait or
        hold over SLOW_LOCK_MS is logged with what held it -- the evidence, not a guess."""
        t0 = time.monotonic()
        async with self.lock:
            waited = (time.monotonic() - t0) * 1000
            t1 = time.monotonic()
            prev, self._lock_holder = self._lock_holder, op
            self._phases = {}
            try:
                yield
            finally:
                self._lock_holder = prev
                held = (time.monotonic() - t1) * 1000
                self.lock_stats.observe(op, waited, held)
                if waited >= SLOW_LOCK_MS or held >= SLOW_LOCK_MS:
                    logger.warning("gpu_pool_slow_lock op=%s waited_ms=%.0f held_ms=%.0f phases=%s",
                                   op, waited, held, self._phases or "-")

    def _phase(self, name: str, started: float) -> None:
        self._phases[name] = round(self._phases.get(name, 0.0) + (time.monotonic() - started) * 1000, 1)

    async def on_announce(self, ann: LlmWorkerAnnounceV1) -> None:
        async with self._locked("on_announce"):
            self.announcements[ann.role] = ann

    async def _probe_all(self) -> dict[str, Probe]:
        """Ask every role at once and change nothing here. The caller must NOT hold the lock: a host that is
        off costs the whole probe timeout (#4267: every lease call waited 3 s behind hecate)."""
        async def one(role: str) -> Probe:
            spec = self.cfg.roles[role]
            asked = self.now()
            try:
                return await asyncio.wait_for(
                    self.prober(role, self.cfg.url(role), spec.kind, spec.discovery_path), self.probe_deadline_sec)
            except Exception as exc:  # noqa: BLE001
                return Probe(False, error=f"{type(exc).__name__}: {exc}", checked_at=asked)

        roles = list(self.cfg.roles) if self.prober is not None else []
        return dict(zip(roles, await asyncio.gather(*(one(r) for r in roles))))

    def _seat_alive(self, role: str) -> bool:
        """Its worker is really up: announced fresh AND answering /props."""
        ann = self.announcements.get(role)
        probe = self.probes.get(role)
        return bool(ann and (self.now() - ann.announced_at).total_seconds() <= self.announce_stale_sec
                    and probe and probe.ok and probe.props)

    def _pool_owns(self, seat: str) -> bool:
        """The pool's own swap state is the truth for a seat it actuates, from the first action it
        issued there (or whenever that card is mid-swap / faulted)."""
        if seat not in self.actuated:
            return False
        cards = [self.cards[c] for c in self.cfg.roles[seat].cards]
        return any(c.swap_generation > 0 or c.swap_state != "idle" for c in cards)

    def _observe_swap_seats(self) -> None:
        """observe mode only (the stage 5.7 rollback): a swap seat is marked loaded when its worker
        is really up, until the pool's first action there. That is how a seat loaded by hand is
        adopted without a reload. After the pool's first action its own intent is the truth, and
        discovery still gates grants on the worker being confirmed. enforce mode never guesses from
        liveness: it asks the actuator (``_reconcile_idle_seats``, at boot and on resume)."""
        if self.mode == "enforce":
            return
        for role, spec in self.cfg.roles.items():
            if spec.swap is None or self._pool_owns(role):
                continue
            alive = self._seat_alive(role)
            for card in spec.cards:
                c = self.cards[card]
                if alive:
                    if role in self.actuated and role not in c.swapped_in:
                        # Adopted: its max_hold_sec and idle-unload clocks start now. Without the
                        # second, an armed pool would unload a 27B the old path just loaded on
                        # its first tick, before the run that asked for it could be granted.
                        c.loaded_at = self.now()
                        c.last_active_at = self.now()
                    c.swapped_in.add(role)
                else:
                    if role in c.swapped_in and role in self.actuated:
                        c.loaded_at = None
                    c.swapped_in.discard(role)

    def _answers(self, role: str) -> bool:
        probe = self.probes.get(role)
        return bool(probe and probe.ok)

    def _shut_down(self, host: str) -> bool:
        """Resting and its heartbeats have stopped. Marked only: it may still be finishing a load."""
        entry = self._rest.state.hosts.get(host) if self._rest.state is not None else None
        return host in self.resting_hosts and entry is not None and entry.quiet_at is not None

    def _resting_roles(self) -> frozenset[str]:
        """Roles on a resting host that no longer answer. One that still does keeps serving until it is shut down."""
        return frozenset(r for r in self.cfg.roles
                         if self.cfg.role_host(r) in self.resting_hosts and not self._answers(r))

    def _resting_classes(self) -> list[str]:
        """Work classes nothing can serve until a host wakes (sql-writer and the Hub read this off the state)."""
        return resting_classes(self.cfg, self.roles, self.cards, self.now(), self._resting_roles())

    def engine(self, role: str) -> str | None:
        """The engine a role runs when it is not the one in config/gpu_pool.yaml: a debug session's, or that of an
        approved stand-in model that announced itself there."""
        if (test := self.debug.backend(role)) is not None:
            return test
        if role in self.debug.foreign:
            # Work from before the session is finishing: it stays on the model it started on, whatever is announced.
            name = self.debug.sessions[role].normal_profile
        else:
            ann = self.announcements.get(role)
            name = ann.profile_name if ann is not None else None
        return swapped_in_backend(self.profiles, role, name)

    def _other_engines(self) -> dict[str, str]:
        return {r: b for r in self.cfg.roles if (b := self.engine(r))}

    def _resolve(self) -> None:
        self._observe_swap_seats()
        self._resolved_engines = self._other_engines()
        before = {d.role: d.status for d in self.discovered}
        self.discovered, self.roles, self.unclaimed = resolve_roles(
            self.cfg, self.profiles, self.announcements, self.probes, self.cards, self.now(),
            self.announce_stale_sec, resting_hosts=self.resting_hosts,
            backends=self._resolved_engines)
        # Remember each role's last-seen context size. A role that is restarting reports none;
        # forgetting it would make its class look smaller and wrongly refuse big prompts
        # ("min_ctx_exceeds_class") while the one role that fits them is briefly away.
        for name, live in self.roles.items():
            if live.ctx_per_slot and name not in self.debug.sessions:   # a test engine's size is not the lane's
                self._ctx_seen[name] = live.ctx_per_slot
        self._discovery_changes = [
            d for d in self.discovered
            if d.status in ("confirmed", "mismatch") and before.get(d.role) != d.status
        ]

    # --- RPC verbs --------------------------------------------------------------------
    async def acquire(self, req: GpuLeaseRequestV1, *, operator: bool = False) -> GpuLeaseReplyV1:
        async with self._locked("acquire"):
            if not req.work_class or req.work_class not in self.cfg.classes:
                return GpuLeaseReplyV1(status="unavailable", reason=f"unknown_class:{req.work_class}")
            if is_operator_class(req.work_class) and req.want_net is not None:
                # Operator work (evals) never bids in Orion's want market (leased-evals design, C2).
                return GpuLeaseReplyV1(status="unavailable", reason="operator_class_never_bids")
            if is_operator_class(req.work_class) and req.priority != "background":
                # ...and never outranks Orion's background work (C2): background only.
                return GpuLeaseReplyV1(status="unavailable", reason="operator_class_background_only")
            roles = self.cfg.classes[req.work_class].roles
            if any(self.cfg.roles[r].operator_only for r in roles) and not operator:
                return GpuLeaseReplyV1(status="unavailable", reason="operator_only_class")
            if operator and (why := self._operator_refusal(req.work_class)):
                return GpuLeaseReplyV1(status="unavailable", reason=why)
            request_id = req.request_id or uuid.uuid4().hex
            existing = await self.store.lease_by_request(request_id)
            if existing is not None:
                if existing.get("kind") == "hold":
                    # A run re-asking for its hold (e.g. after a pool restart) re-teaches the turn index.
                    self._turn_holds.put(existing.get("turn_correlation_id"), existing.get("lease_id"))
                return await self._reply_for(existing)
            if req.debug_session is not None and (why := self.debug.acquire_refusal(
                    session_id=req.debug_session, proof=req.debug_proof, request_id=request_id,
                    holder=req.holder or "", work_class=req.work_class, roles=roles)):
                logger.warning("gpu_pool_debug_acquire_refused holder=%s class=%s reason=%s", req.holder,
                               req.work_class, why)
                return GpuLeaseReplyV1(status="unavailable", reason=why)
            if req.replay_payload is not None and \
                    len(json.dumps(req.replay_payload)) > self.replay_payload_max_bytes:
                return GpuLeaseReplyV1(status="unavailable", reason="replay_payload_too_large")
            # Short system-cap window (PR #4454 r2/r3): admit-time refuse so a sitting that starts
            # *inside* the window cannot land. Idempotent re-asks above still return the live row.
            # Recovery carve-out: durable-runs holders H6-recalled this armed window may re-acquire
            # (fresh request_id after abort); new sittings stay refused. Refuse also emits a ledger
            # event (unavailable, no lease row) so Orion can join gpu_pool_events.
            if (req.priority or "system") == "system":
                floor = float(self.cfg.defaults.hold_clawback_grace_sec)
                if not below_system_hold_floor(
                        self.cfg.defaults.system_max_hold_sec, floor_sec=floor):
                    self._short_cap_recovery_holders.clear()
                why = refuse_system_hold(
                    system_max_hold_sec=self.cfg.defaults.system_max_hold_sec,
                    armed=self.short_system_cap_armed,
                    holder=req.holder,
                    kind=req.kind,
                    floor_sec=floor,
                    recovery=bool(req.holder and req.holder in self._short_cap_recovery_holders),
                )
                if why:
                    logger.warning(
                        "gpu_pool_short_system_cap_refuse holder=%s class=%s kind=%s reason=%s "
                        "system_max_hold_sec=%s armed=%s",
                        req.holder, req.work_class, req.kind, why,
                        self.cfg.defaults.system_max_hold_sec, self.short_system_cap_armed,
                    )
                    await self._emit(GpuPoolEventV1(
                        event="unavailable",
                        lease_id=None,
                        holder=req.holder,
                        work_class=req.work_class,
                        priority="system",
                        reason=why,
                        detail={
                            "kind": req.kind,
                            "request_id": request_id,
                            "armed": self.short_system_cap_armed,
                            "system_max_hold_sec": self.cfg.defaults.system_max_hold_sec,
                            "floor_sec": floor,
                        },
                    ))
                    return GpuLeaseReplyV1(status="unavailable", reason=why)
            lease_id = uuid.uuid4().hex
            now = self.now()
            request = {**req.model_dump(mode="json", exclude={"verb", "lease_id", "outcome", "detail", "debug_proof"}),
                       "request_id": request_id, "holder": req.holder or "unknown", "operator": operator}
            if req.kind == "request" and not operator:
                request["priority"] = await self._turn_ceiling(lease_id, request)
            t = time.monotonic()
            try:
                await self._start_thread(lease_id, request, now)
            finally:
                self._admit_detail.pop(lease_id, None)   # never left behind by a start that raised
            self._phase("start_thread", t)
            if req.kind == "hold":
                self._turn_holds.put(req.turn_correlation_id, lease_id)
            await self._schedule_and_apply()
            return await self._reply_for(await self.store.lease(lease_id))

    async def _rebuild_turn_holds(self) -> None:
        """Boot: re-learn which turns run under which holds from the live leases (#4217), so a pool
        restart does not let a held turn's next one-shot call run above its hold. Best effort."""
        try:
            rows = await self.store.live_leases()
        except Exception:  # noqa: BLE001 -- the index is an optimisation of a cap, never a boot blocker
            logger.warning("gpu_pool_turn_index_rebuild_failed", exc_info=True)
            return
        for row in rows:
            if row.get("kind") == "hold":
                self._turn_holds.put(row.get("turn_correlation_id"), row.get("lease_id"))
            elif row.get("hold_lease_id"):
                self._turn_holds.put(row.get("turn_correlation_id"), row.get("hold_lease_id"))

    async def _turn_ceiling(self, lease_id: str, request: dict[str, Any]) -> str:
        """A one-shot call for a turn that runs under a live hold: never above that hold's priority
        (orion/gpu_pool/priority_ceiling.py). The finalize 5b judge leaving a gpu2-seat
        hold on route `judge` is EXEMPT (TURN_CAP_EXEMPT_CLASSES); any other system call that leaves
        a hold for its turn is capped."""
        requested = str(request.get("priority") or "system")
        if requested not in TURN_CAPPABLE:
            return requested   # never Juniper's turn, the senses, urgent work or Prime
        hold_id = self._turn_holds.get(request.get("turn_correlation_id"))
        if hold_id is None:
            return requested
        hold = await self.store.lease(hold_id)
        if hold is None or hold.get("kind") != "hold" or hold.get("status") not in HOLD_CEILING_STATUSES:
            return requested
        detail = self._admit_detail[lease_id] = {"turn_hold_lease_id": str(hold.get("lease_id"))}
        would_cap = capped_priority(self.cfg.priorities, requested, hold.get("priority")) != requested
        if request.get("work_class") in TURN_CAP_EXEMPT_CLASSES:
            # The 5b judge: capping it starves it on gpu1's one slot (priority_ceiling.py). Orion's review
            # of #4265, round 3, Q1: the caller's work_class alone is not enough. The gateway names the
            # route it resolved (request.route), and the pool checks that route against its own routes
            # table: the exemption holds only when that route maps to this exempt class. A caller that
            # names class judge with no route, an unknown route, or a route of another class is capped.
            route = cap_exempt_route(self.cfg.routes, request.get("route"), request.get("work_class"))
            if route is not None:
                if would_cap:
                    # Countable without trusting work_class (round 3, Q2): the admitted event carries
                    # cap_exempt_route, and the log line names the holder.
                    detail["cap_exempt_route"] = route
                    logger.info("gpu_pool_priority_cap_exempt lease=%s holder=%s class=%s route=%s kept=%s "
                                "hold=%s hold_priority=%s turn=%s", lease_id, request.get("holder"),
                                request.get("work_class"), route, requested, hold.get("lease_id"),
                                hold.get("priority"), request.get("turn_correlation_id") or "-")
                return requested
            if would_cap:
                detail["cap_exempt_refused"] = str(request.get("route") or "-")[:128]
                logger.warning("gpu_pool_priority_cap_exempt_refused lease=%s holder=%s class=%s route=%s "
                               "(no pool route of this class)", lease_id, request.get("holder"),
                               request.get("work_class"), request.get("route") or "-")
        return self._log_cap(lease_id, request, requested, hold, why="turn")

    def _log_cap(self, lease_id: str, request: dict[str, Any], requested: str, hold: dict[str, Any],
                 *, why: str) -> str:
        capped = capped_priority(self.cfg.priorities, requested, hold.get("priority"))
        if capped != requested:
            logger.info("gpu_pool_priority_capped lease=%s holder=%s class=%s from=%s to=%s hold=%s why=%s turn=%s",
                        lease_id, request.get("holder"), request.get("work_class"), requested, capped,
                        hold.get("lease_id"), why, request.get("turn_correlation_id") or "-")
        return capped

    def _operator_refusal(self, work_class: str) -> str | None:
        """Why an operator lease must not be admitted now, most permanent reason first (read under the
        runtime lock, so a pause cannot land between the check and the admit). A seat with no launch
        block can never load (stage 5.7: its lease would only drain residents or sit forever); observe
        mode (the rollback) keeps operator holds off; a paused pool cannot load the seat."""
        if why := self.cfg.not_actuatable_reason(work_class):
            return why
        if self.mode != "enforce":
            return "hold_refused_observe_mode"
        if self.paused is not None:
            return "actuation_paused"
        return None

    async def attach(self, req: GpuLeaseRequestV1) -> GpuLeaseReplyV1:
        """A call made under a durable run's hold: a request lease that runs in the hold's slot
        (H2), idempotent on request_id. The hold must be live at the generation the caller holds:
        a re-granted hold means the caller's view is stale and it must not attach."""
        async with self._locked("attach"):
            existing = await self.store.lease_by_request(req.request_id)
            if existing is not None:
                if existing.get("hold_lease_id") != req.hold_lease_id:
                    # A request_id that names some OTHER lease (e.g. the hold's own): never hand
                    # that lease back -- the caller would release/cancel it on exit.
                    return GpuLeaseReplyV1(status="unavailable", reason="request_id_conflict")
                return await self._reply_for(existing)
            if not req.work_class or req.work_class not in self.cfg.classes:
                return GpuLeaseReplyV1(status="unavailable", reason=f"unknown_class:{req.work_class}")
            # Refusals name the hold only in `reason`, NEVER in `lease_id`: a reply's lease_id is the
            # caller's own lease, and the client cancels that on failure -- echoing the hold's id
            # there would let one stale call cancel its whole run's hold.
            hold = await self.store.lease(req.hold_lease_id)
            if hold is None:
                return GpuLeaseReplyV1(status="unknown_lease", reason="hold_unknown")
            if hold.get("kind") != "hold":
                return GpuLeaseReplyV1(status="unavailable", reason="not_a_hold")
            if hold["status"] not in ("granted", "recalling"):
                return GpuLeaseReplyV1(status="unavailable", reason=f"hold_not_granted:{hold['status']}")
            if int(hold.get("generation") or 0) != req.hold_generation:
                return GpuLeaseReplyV1(status="unavailable",
                                       reason=f"stale_hold_generation:{hold.get('generation')}")
            if hold.get("debug_session") and (why := self.debug.attach_refusal(hold, req.debug_proof)):
                logger.warning("gpu_pool_debug_attach_refused hold=%s reason=%s", hold["lease_id"], why)
                return GpuLeaseReplyV1(status="unavailable", reason=why)
            if req.replay_payload is not None and \
                    len(json.dumps(req.replay_payload)) > self.replay_payload_max_bytes:
                return GpuLeaseReplyV1(status="unavailable", reason="replay_payload_too_large")
            lease_id = uuid.uuid4().hex
            request = {**req.model_dump(mode="json", exclude={"verb", "lease_id", "outcome", "detail", "debug_proof"}),
                       "debug_session": hold.get("debug_session"),
                       # never retryable: a re-grant after the caller left would sit in the run's slot
                       "kind": "request", "retryable": False, "holder": req.holder or hold["holder"],
                       "operator": False}
            # A child never outranks its hold (#4217): the route says `agent` (system), the run said
            # `background`. Placement is unchanged (H2 runs it in the hold's slot whatever its
            # priority); the row, the events and every reader of them now say what the run asked for.
            request["priority"] = self._log_cap(lease_id, request, str(request.get("priority") or "system"),
                                                hold, why="child")
            self._turn_holds.put(req.turn_correlation_id, hold["lease_id"])
            t = time.monotonic()
            await self._start_thread(lease_id, request, self.now())
            self._phase("start_thread", t)
            await self._schedule_and_apply()
            return await self._reply_for(await self.store.lease(lease_id))

    async def status(self, lease_id: str) -> GpuLeaseReplyV1:
        """Read-only: where ``lease_id`` stands (resume after restart, Door-A validation). No lock:
        the projection has one writer and this changes nothing."""
        row = await self.store.lease(lease_id)
        if row is None:
            return GpuLeaseReplyV1(status="unknown_lease", lease_id=lease_id)
        return await self._reply_for(row)

    async def heartbeat(self, lease_id: str) -> GpuLeaseReplyV1:
        async with self._locked("heartbeat"):
            row = await self.store.lease(lease_id)
            if row is None:
                return GpuLeaseReplyV1(status="unknown_lease", lease_id=lease_id)
            if row["status"] in ("granted", "recalling"):
                # Heartbeats only extend expires_at and mark the seat active; routing them through
                # LangGraph checkpoints bloated gpu_pool.checkpoint_* to 7+ GB and held the runtime
                # lock for 0.3-2.0 s per beat under Postgres I/O (live 2026-12-28).
                now = self.now()
                ttl = self.cfg.defaults.hold_lease_ttl_sec if row.get("kind") == "hold" \
                    else self.cfg.defaults.request_lease_ttl_sec
                expiry = None if row.get("operator") else now + timedelta(seconds=ttl)
                t = time.monotonic()
                touched = await self.store.touch_lease(lease_id, expires_at=expiry, updated_at=now)
                self._phase("touch_lease", t)
                if touched is None:
                    logger.warning("gpu_pool_heartbeat_touch_missed lease=%s prior_status=%s",
                                   lease_id, row.get("status"))
                    current = await self.store.lease(lease_id)
                    if current is None:
                        return GpuLeaseReplyV1(status="unknown_lease", lease_id=lease_id)
                    return await self._reply_for(current)
                row = touched
                seat = row.get("role")
                if seat in self.cfg.roles:
                    self._mark_active(seat, now)
            return await self._reply_for(row)

    async def release(self, lease_id: str, outcome: str = "ok", detail: str | None = None) -> GpuLeaseReplyV1:
        async with self._locked("release"):
            row = await self.store.lease(lease_id)
            if row is None:
                return GpuLeaseReplyV1(status="unknown_lease", lease_id=lease_id)
            if row["status"] in ("released",):
                return await self._reply_for(row)
            if row["status"] in ("granted", "recalling"):
                kind = "release_ok" if outcome == "ok" else "cancel" if outcome == "cancelled" else "release_failed"
            else:
                # The caller is done with it (finished after an abort, or gave up while it waited):
                # end it, so it is never granted again to nobody.
                kind = "release_ok" if outcome == "ok" else "cancel"
            row = await self._resume(lease_id, {"type": kind, "reason": detail or outcome}) or row
            await self._schedule_and_apply()
            return await self._reply_for(row)

    async def cancel(self, lease_id: str) -> GpuLeaseReplyV1:
        return await self.release(lease_id, "cancelled", "cancelled")

    async def control(self, ctl: GpuPoolControlV1) -> GpuPoolControlReplyV1:
        logger.info("gpu_pool_control verb=%s actor=%s card=%s lease=%s class=%s",
                    ctl.verb, ctl.actor, ctl.card, ctl.lease_id, ctl.work_class)
        if ctl.verb in ("lend", "unlend"):
            async with self._locked("control"):
                card = self.cards.get(ctl.card or "")
                if card is None or not self.cfg.cards[card.card].lendable:
                    return GpuPoolControlReplyV1(ok=False, reason="card_not_lendable")
                card.lent = ctl.verb == "lend"
                await self.store.upsert_card({"card": card.card, "lent": card.lent,
                                              "updated_at": self.now(), "updated_by": ctl.actor})
                await self._emit(GpuPoolEventV1(event="lent" if card.lent else "unlent",
                                                cards=[card.card], holder=ctl.actor))
                await self._schedule_and_apply()
            return GpuPoolControlReplyV1(ok=True, detail={"card": card.card, "lent": card.lent})
        if ctl.verb in ("replay", "cancel"):
            async with self._locked("control"):
                row = await self.store.lease(ctl.lease_id or "")
                if row is None:
                    return GpuPoolControlReplyV1(ok=False, reason="unknown_lease")
                if ctl.verb == "replay" and row.get("debug_session"):
                    return GpuPoolControlReplyV1(ok=False, reason="debug_lease_not_replayable")   # it would need the key
                event = {"type": "replay" if ctl.verb == "replay" else "cancel", "reason": f"operator:{ctl.actor}"}
                new = await self._resume(row["lease_id"], event)
                if new is None:
                    return GpuPoolControlReplyV1(ok=False, reason=f"not_{ctl.verb}able_from_{row['status']}")
                if ctl.verb == "replay":
                    await self._emit_row("replayed", new)
                await self._schedule_and_apply()
            return GpuPoolControlReplyV1(ok=True, detail={"lease_id": row["lease_id"], "status": new["status"]})
        if ctl.verb in ("pause_actuation", "resume_actuation"):
            return await self._set_paused(ctl.verb == "pause_actuation", ctl.actor)
        if ctl.verb == "hold":
            # Operator holds (e.g. the multi-card experiment seat): no heartbeat, bounded by the
            # role's max_hold_sec, released with verb=release.
            reply = await self.acquire(GpuLeaseRequestV1(
                verb="acquire", work_class=ctl.work_class, holder=f"operator:{ctl.actor}",
                priority="interactive", kind="hold"), operator=True)
            return GpuPoolControlReplyV1(ok=reply.status in ("granted", "queued"), reason=reply.reason,
                                         detail=reply.model_dump(mode="json"))
        if ctl.verb == "release":
            reply = await self.release(ctl.lease_id or "", "ok", f"operator:{ctl.actor}")
            return GpuPoolControlReplyV1(ok=reply.status == "ok", reason=reply.reason,
                                         detail=reply.model_dump(mode="json"))
        if ctl.verb == "backfill":
            return await self._backfill(ctl)
        if ctl.verb == "clear_fault":
            return await self._clear_fault(ctl)
        if ctl.verb == "debug_open":
            return await self._debug_open(ctl)
        if ctl.verb == "debug_close":
            async with self._locked("control"):
                return await self._debug_close(ctl.role or "", by=ctl.actor, reason="closed_by_hand")
        if ctl.verb == "debug_accept":
            return await self._debug_accept(ctl)
        return GpuPoolControlReplyV1(ok=False, reason="unknown_verb")

    async def _backfill(self, ctl: GpuPoolControlV1) -> GpuPoolControlReplyV1:
        """Replay a filtered set of past leases as linked child leases. ``preview`` counts only."""
        spec = ctl.backfill or {}
        limit = min(int(spec.get("limit", 100)), 1000)
        async with self._locked("_backfill"):
            rows = await self.store.find_leases(
                work_class=spec.get("work_class"), holder=spec.get("holder"), status=spec.get("status"),
                since=_ts(spec.get("since")), until=_ts(spec.get("until")), limit=limit)
            if spec.get("preview", True):
                return GpuPoolControlReplyV1(ok=True, detail={"would_replay": len(rows)})
            children, skipped = [], []
            for parent in rows:
                snap = await self.graph.aget_state(self._thread(parent["lease_id"]))
                request = dict((snap.values or {}).get("request") or {})
                if not request or request.get("debug_session"):
                    # a debug lane's lease (a new one needs the key), or history pruned (GPU_POOL_LEASE_RETENTION_HOURS): say so, don't drop it
                    skipped.append(parent["lease_id"])
                    continue
                request.update(request_id=uuid.uuid4().hex, parent_lease_id=parent["lease_id"],
                               deadline_at=None)
                child = uuid.uuid4().hex
                await self._start_thread(child, request, self.now(), parent_lease_id=parent["lease_id"])
                children.append(child)
            await self._schedule_and_apply()
        return GpuPoolControlReplyV1(ok=True, detail={"replayed": len(children), "children": children,
                                                       "skipped_no_history": skipped})

    # --- the tick ---------------------------------------------------------------------
    async def tick(self) -> None:
        """One caller, one at a time (main._tick_forever), so two probes are never out together. The network
        reads come first, without the lock; what they found is stored under it."""
        probed: dict[str, Probe] | None = None
        asked = self.now()
        if self._last_probe is None or (asked - self._last_probe).total_seconds() >= self.probe_interval_sec:
            probed = await self._probe_all()
        resting = await self._rest.refresh(lambda: self.bus.redis) if self.bus is not None else self.resting_hosts
        async with self._locked("tick"):
            now = self.now()
            if probed is not None:
                self.probes.update(probed)
                self._probes_asked_at, self._last_probe = asked, now
            self.resting_hosts = resting
            for role, why in self.debug.due(now):
                await self._debug_close(role, by="pool", reason=why, reschedule=False)
            t = time.monotonic()
            self._resolve()
            self._phase("resolve", t)
            await self._check_debug_lanes()
            self._report_hold_caps()
            for d in self._discovery_changes:
                await self._emit(GpuPoolEventV1(
                    event="discovery_confirmed" if d.status == "confirmed" else "discovery_mismatch",
                    role=d.role, cards=d.cards, reason=d.detail,
                    detail={"profile_name": d.profile_name, "model_file": d.model_file}))
            await self._save_seen_ctx()
            t = time.monotonic()
            await self._check_actuation()
            await self._clear_faults()
            self._check_fault_alerts()
            self._check_perception_load()
            self._phase("actuation", t)
            await self._schedule_and_apply()
            if self._last_state is None or (now - self._last_state).total_seconds() >= self.state_publish_sec:
                t = time.monotonic()
                await self.publish_state()
                self._phase("publish_state", t)

    def note_body_state(self, state: PhysicalBodyStateV1, received_at: datetime) -> None:
        """Remember the newest body state. Outbox replay of an older observed_at is dropped.

        One assignment, so a tick cannot see a state from one message and a clock from another.
        """
        current = self._body_reading
        if current is not None and not body_state_newer(current[0], state):
            return
        self._body_reading = (state, received_at)

    def body_session_live(self) -> bool:
        """The yield is on and the newest state is a fresh live session that has not expired."""
        if not self.body_session_yield:
            return False
        reading = self._body_reading
        if reading is None:
            return False
        state, received_at = reading
        return body_session_yields(state, now=self.now(), last_received_at=received_at)

    @staticmethod
    def _lease_gets_body_credit(row: dict) -> bool:
        """A live sheddable non-operator lease with a deadline. Children included. The others stay."""
        if row.get("operator") or row.get("priority") not in SHEDDABLE:
            return False
        if row.get("status") not in ("queued", "granted", "recalling", "backlogged", "retry_wait"):
            return False
        return row.get("deadline_at") is not None

    async def _credit_body_session(self, delta: timedelta) -> bool:
        """Add the session length onto each selected lease. True when every one is done.

        The set of leases is fixed on the first try. A later try skips a lease already extended,
        so the wait is not added twice. A rejected extend is tried again, up to three times, then
        given up so one dead thread cannot hold the clock. An exception is the same shape: the
        others still run, and the failed lease is tried on the next tick.
        """
        if delta.total_seconds() <= 0:
            return True
        if self._body_yield_targets is None:
            try:
                rows = await self.store.live_leases()
            except Exception:
                logger.exception("gpu_pool_body_session_credit_failed")
                return False
            self._body_yield_targets = [row["lease_id"] for row in rows if self._lease_gets_body_credit(row)]
        pending = [lid for lid in self._body_yield_targets if lid not in self._body_yield_credited]
        if not pending:
            return True
        try:
            rows = await self.store.live_leases()
        except Exception:
            logger.exception("gpu_pool_body_session_credit_failed")
            return False
        by_id = {row["lease_id"]: row for row in rows}
        finished = True
        for lease_id in pending:
            row = by_id.get(lease_id)
            if row is None or not self._lease_gets_body_credit(row):
                self._body_yield_credited.add(lease_id)
                continue
            deadline = row["deadline_at"]
            if isinstance(deadline, str):
                deadline = datetime.fromisoformat(deadline)
            try:
                result = await self._resume(lease_id, {
                    "type": "extend_deadline",
                    "deadline_at": (deadline + delta).isoformat(),
                })
            except Exception:
                logger.exception("gpu_pool_body_session_credit_failed lease=%s", lease_id)
                finished = False
                continue
            if result is None:
                tries = self._body_yield_attempts.get(lease_id, 0) + 1
                self._body_yield_attempts[lease_id] = tries
                if tries >= 3:
                    logger.warning("gpu_pool_body_session_credit_gave_up lease=%s", lease_id)
                    self._body_yield_credited.add(lease_id)
                else:
                    finished = False
                continue
            self._body_yield_credited.add(lease_id)
        return finished

    def _clear_body_credit(self) -> None:
        self._body_yield_since = None
        self._body_yield_delta = None
        self._body_yield_targets = None
        self._body_yield_credited = set()
        self._body_yield_attempts = {}

    async def _body_session_for_schedule(self) -> bool:
        """Rising edge starts the credit clock. Falling edge credits before this tick places work.

        The clock stays until every selected lease has been extended. Until then this tick still
        schedules as a live session, so a deadline that passed during the session is not an
        Unavailable on the tick the credit missed.
        """
        live = self.body_session_live()
        if not live and self._body_yield_since is not None and self._body_yield_delta is None:
            self._body_yield_delta = self.now() - self._body_yield_since
        pending = False
        if self._body_yield_delta is not None:
            pending = not await self._credit_body_session(self._body_yield_delta)
            if not pending:
                self._clear_body_credit()
        if live and self._body_yield_since is None:
            self._body_yield_since = self.now()
        return live or pending

    async def _schedule_and_apply(self) -> None:
        rows = []
        t = time.monotonic()
        body_session = await self._body_session_for_schedule()
        live = await self.store.live_leases()
        self._phase("live_leases", t)
        for row in live:
            if row["work_class"] not in self.cfg.classes or (row.get("role") and row["role"] not in self.cfg.roles):
                # The YAML no longer knows this class/role: end the lease rather than crash every tick.
                await self._resume(row["lease_id"], {"type": "cancel", "reason": "config_removed"})
                continue
            rows.append(row)
        self.debug.note_leases(rows, self.now())
        if self._other_engines() != self._resolved_engines:
            # The last of Orion's work just left a debug lane (from now on only the test engine counts there), or another
            # model announced itself. The seat waits for a probe that finds that engine; the stored answer is the old one's.
            self._resolve()
        try:
            await self.orion_shed.expire_due()
        except Exception:  # noqa: BLE001 -- bookkeeping must never stop the pool
            logger.exception("gpu_pool_orion_shed_expire_failed")
        shed = self.shed_view()
        t = time.monotonic()
        decisions = schedule(self.cfg, self.roles, self.cards, [self._view(r) for r in rows], self.now(),
                             seen_ctx=self._ctx_seen, guards=self.guard_states, shed=shed.blocked,
                             frozen=(self.actuated if self.paused is not None else frozenset()) | set(self._reconciling),
                             value=self.value_order, operator_last=self.operator_last,
                             resting=self._resting_roles(), body_session=body_session,
                             debug=self.debug.schedule_map())
        self._phase("schedule", t)
        self._phases["decisions"] = self._phases.get("decisions", 0) + len(decisions)
        swaps: set[tuple] = set()
        serialized: set[tuple] = set()
        shed_now: set[tuple] = set()
        by_id = {r["lease_id"]: r for r in rows}
        for d in decisions:
            try:
                if isinstance(d, Shed):
                    shed_now.add((d.lease_id, d.reason))
                    await self._report_shed(d, by_id.get(d.lease_id), shed)
                    continue
                if isinstance(d, Reordered):
                    await self._report_reordered(d, by_id.get(d.lease_id))
                    continue
                if isinstance(d, Serialized):
                    serialized.add((d.lease_id, d.reason))
                    await self._report_serialized(d, by_id.get(d.lease_id))
                    continue
                if isinstance(d, YieldMark):
                    await self._resume(d.lease_id, {"type": "mark_yield", "reason": BODY_SESSION})
                    continue
                if isinstance(d, (SwapLoad, SwapUnload, SwapBlocked)):
                    # Keep the key _swap actually reported under: it may rewrite the decision
                    # (a cooled-down unload becomes SwapBlocked(cooldown)). Keeping the scheduler's
                    # own key here wiped that memory every tick -- 628 events in 10 min on 09-30.
                    swaps.add(await self._swap(d))
                    continue
                event: dict[str, Any] = {"type": _EVENT_FOR[type(d)], "reason": getattr(d, "reason", None)}
                if isinstance(d, Grant):
                    event["role"] = d.role
                if isinstance(d, Recall):
                    event["recall_by"] = d.recall_by.isoformat()
                await self._resume(d.lease_id, event)
            except Exception:  # noqa: BLE001 -- one bad decision must not block the rest
                logger.exception("gpu_pool_decision_failed decision=%s", d)
        # Edge-triggered: a swap decision is reported when it starts, and again if it recurs later.
        self._swap_requested &= swaps
        self._serialized_reported &= serialized
        self._shed_reported &= shed_now
        try:
            await self.orion_shed.on_tick(
                live_rows=rows, withheld_lease_ids={lid for lid, why in shed_now if why == ORION_SHED_DECISION_REASON})
        except Exception:  # noqa: BLE001 -- bookkeeping must never stop the pool
            logger.exception("gpu_pool_orion_shed_tick_failed")
        await self._touch_swap_seats(rows)

    # --- U4 shed ------------------------------------------------------------------------
    def on_incident(self, ev: HardwareWatchIncidentV1) -> str:
        """v1 rollback path (HARDWARE_WATCH_HEAT_CONTROLLER=v1): a cooling incident -> the
        ``cooling_incident`` shed signal for that incident. Open + shed.requested sets (or refreshes)
        it; anything else clears it. A v2 watcher's cooling incidents carry ``shed=None`` and only
        clear. The signal lapses at ``shed.valid_until``, capped at SHED_MAX_VALID_SEC from now so a
        bad clock can never latch shedding. Returns what it did, for the log."""
        if ev.rule != "cooling":
            return "ignored"
        if ev.status != "open" or ev.shed is None or not ev.shed.requested:
            return "cleared" if self.shed_board.clear("cooling_incident", ev.incident_id) else "noop"
        now = self.now()
        cap = now + timedelta(seconds=SHED_MAX_VALID_SEC)
        valid_until = min(ev.shed.valid_until or (now + timedelta(seconds=SHED_DEFAULT_VALID_SEC)), cap)
        self.shed_board.set(ShedSignal(
            "cooling_incident", ev.incident_id, ev.shed.requested_at or ev.opened_at, valid_until,
            {"subject": ev.subject, "open_reason": ev.open_reason, "shed_reason": ev.shed.reason,
             "cabinet_temp_c": ev.shed.cabinet_temp_c}))
        return "set"

    async def handle_incident(self, ev: HardwareWatchIncidentV1) -> str:
        """on_incident + the learned action's rule: when the reflex starts shedding (v1: a cooling
        incident sets ``cooling_incident``), any active ``orion_self_shed`` ends at once (settles
        ``preempted_by_reflex``). An incident that does not shed (any v2 incident, a heat incident)
        no longer touches the learned action (C7)."""
        async with self._locked("incident"):
            did = self.on_incident(ev)
            if did == "set" and await self.orion_shed.preempt_by_reflex(f"cooling_incident:{ev.incident_id}"):
                did = f"{did}+orion_shed_preempted"
            return did

    def on_reflex_shed(self, sig: HardwareWatchReflexShedV1) -> str:
        """v2 reflex (D2): one tick of hardware-watch's ``cabinet_hot``/``cabinet_unknown`` claim.
        Active sets (or refreshes) that reason for ``source_id`` and clears the other reflex reason
        from the same source; inactive clears both. Capped at SHED_MAX_VALID_SEC from now."""
        cleared = False
        for reason in V2_REFLEX_REASONS:
            if not sig.active or reason != sig.reason:
                cleared = self.shed_board.clear(reason, sig.source_id) or cleared
        if not sig.active:
            return "cleared" if cleared else "noop"
        now = self.now()
        valid_until = min(sig.valid_until, now + timedelta(seconds=SHED_MAX_VALID_SEC))
        if valid_until <= now:
            return "expired_on_arrival"
        fresh = not any(r["name"] == sig.reason and r["active"] for r in self.shed_board.view(now, True).reasons)
        self.shed_board.set(ShedSignal(sig.reason, sig.source_id, now, valid_until, {
            k: sig.cabinet.get(k) for k in ("temp_c", "thermal_state", "age_sec", "critical", "ac_low")}))
        return "set" if fresh else "refreshed"

    async def handle_reflex_shed(self, sig: HardwareWatchReflexShedV1) -> str:
        """on_reflex_shed + the learned action's rule: a reflex reason starting preempts it."""
        async with self._locked("reflex_shed"):
            did = self.on_reflex_shed(sig)
            if did == "set" and await self.orion_shed.preempt_by_reflex(f"{sig.reason}:{sig.source_id}"):
                did = f"{did}+orion_shed_preempted"
            return did

    def reflex_active(self) -> str | None:
        """The active reflex reason on the board (any precedence-0 hardware-watch reason), or None."""
        view = self.shed_board.view(self.now(), True)
        return next((r["name"] for r in view.reasons if r["name"] in REFLEX_REASONS and r["active"]), None)

    async def orion_shed_request(self, req: GpuPoolShedReasonRequestV1) -> GpuPoolShedResultV1:
        """The shed RPC. Under the runtime lock: it reads live leases and changes the board."""
        async with self._locked("orion_shed"):
            live = await self.store.live_leases()
            # Runs and one-shots, not a hold's calls (they read 'background' since #4217; review of #4265).
            background_live = sum(1 for r in live if r.get("priority") == "background" and not is_hold_child(r))
            return await self.orion_shed.handle(req, background_live=background_live,
                                                reflex_active=self.reflex_active() is not None)

    def shed_view(self):
        """The board as the scheduler will use it now; logs when the active reason changes."""
        now = self.now()
        for gone in self.shed_board.prune(now):
            logger.warning("gpu_pool_shed_lapsed reason=%s source=%s valid_until=%s -- no refresh from its producer",
                           gone.reason, gone.source_id, gone.valid_until.isoformat())
        view = self.shed_board.view(now, self.shed_enabled)
        active = next((r["name"] for r in view.reasons if r["active"]), None)
        if active != self._shed_active:
            logger.warning("gpu_pool_shed_%s reason=%s enabled=%s blocked=%s", "on" if active else "off",
                           active or self._shed_active, self.shed_enabled, view.blocked)
            self._shed_active = active
        return view

    async def _report_shed(self, d: Shed, row: dict | None, view) -> None:
        """U4: a ``queued`` event naming the shed reason (and the incident behind it), once per
        lease and reason while it lasts. Not a lease transition: the row stays where it is."""
        key = (d.lease_id, d.reason)
        if key in self._shed_reported or row is None:
            return
        name = d.reason.removeprefix("shed:")
        sources = next((r["sources"] for r in view.reasons if r["name"] == name), [])
        await self._emit(GpuPoolEventV1(
            event="queued", lease_id=d.lease_id, holder=row.get("holder"), work_class=row.get("work_class"),
            priority=row.get("priority"), turn_correlation_id=row.get("turn_correlation_id"),
            attempt=row.get("attempt"), reason=d.reason,
            detail={"shed": True, "shed_reason": name, "sources": [s["source_id"] for s in sources]}))
        self._shed_reported.add(key)   # only once sent: a failed publish is retried next tick

    async def _report_reordered(self, d: Reordered, row: dict | None) -> None:
        """Attention patch 3b: one ``pool_queue_reordered`` event per grant the value order decided
        (emitted on the grant's tick only, so never repeated). Both lease ids, both nets and families,
        and the margin, so every reorder can be inspected in gpu_pool_events."""
        if row is None:
            return
        vo = self.value_order
        detail = {"jumped_lease_id": d.jumped_lease_id, "net": d.net, "jumped_net": d.jumped_net,
                  "family": d.family, "jumped_family": d.jumped_family, "want_id": row.get("want_id"),
                  "margin": vo.margin if vo else None, "aging_per_h": vo.aging_per_h if vo else None}
        logger.info("gpu_pool_queue_reordered lease=%s family=%s net=%.3f jumped=%s jumped_family=%s jumped_net=%s role=%s",
                    d.lease_id, d.family, d.net, d.jumped_lease_id, d.jumped_family, d.jumped_net, d.role)
        await self._emit(GpuPoolEventV1(
            event="pool_queue_reordered", lease_id=d.lease_id, holder=row["holder"], work_class=row["work_class"],
            priority=row["priority"], role=d.role, cards=list(self.cfg.roles[d.role].cards),
            turn_correlation_id=row.get("turn_correlation_id"), reason="value_order", detail=detail))

    async def _report_serialized(self, d: Serialized, row: dict | None) -> None:
        """serialize_with (stage 5 Z1): a ``queued`` event naming the blocking role, once per lease
        and blocker while it lasts. Not a lease transition: the row stays queued."""
        key = (d.lease_id, d.reason)
        if key in self._serialized_reported or row is None:
            return
        await self._emit(GpuPoolEventV1(
            event="queued", lease_id=d.lease_id, holder=row.get("holder"), work_class=row.get("work_class"),
            priority=row.get("priority"), role=d.role, cards=list(self.cfg.roles[d.role].cards),
            turn_correlation_id=row.get("turn_correlation_id"), attempt=row.get("attempt"),
            reason=d.reason, detail={"serialized": True}))
        self._serialized_reported.add(key)   # only once sent: a failed publish is retried next tick

    @staticmethod
    def _swap_key(role: str, action: str, reason: str, wanted: str) -> tuple:
        """One reporting episode: seat + action + the reason reported + the scheduler's own reason.
        Never the guard's state text or anything else that can change tick to tick (a key that
        flips re-fires every tick)."""
        return (role, action, reason, wanted)

    async def _swap(self, d: SwapLoad | SwapUnload | SwapBlocked) -> tuple:
        """A seat with a launch block is actuated. While actuation is paused, for a seat with no launch
        block, and for every blocked load, the decision is reported as ``swap_requested {actuated:
        false}`` instead -- once per episode (same seat, action and reason); a new reason, or the block
        clearing and recurring, is a new episode. Returns the episode key the caller must keep alive
        for this tick."""
        action = "unload" if isinstance(d, SwapUnload) else "load"
        if d.role in self._reconciling and not isinstance(d, SwapBlocked):
            # the actuator has not said yet what the card holds: decide again next tick
            return self._swap_key(d.role, action, "reconciling", d.reason)
        paused = self.paused is not None and isinstance(d, (SwapLoad, SwapUnload))
        if isinstance(d, (SwapLoad, SwapUnload)) and d.role in self.actuated and not paused:
            now = self.now()
            if not any(c.cooldown_until and c.cooldown_until > now for c in self._seat_cards(d.role)):
                await self._begin_actuation(d)
                return self._swap_key(d.role, action, "actuated", d.reason)
            # Backoff after a refused/unanswered action. The scheduler already reports blocked
            # LOADS; an unload has no scheduler-side cooldown, and without this a dead actuator
            # would get a fresh unload every actuate_ack_sec.
            d = SwapBlocked(d.role, "cooldown", action)
        detail: dict[str, Any] = {"action": action, "actuated": False, "mode": self.mode}
        reason = d.reason
        if isinstance(d, SwapBlocked):
            detail.update(blocked=True, guard_state=d.detail)
        elif paused:
            detail.update(paused=True, wanted=d.reason)
            reason = "actuation_paused"
        elif d.role not in self.actuated:
            reason = f"not_actuatable:{d.role}"
            detail.update(wanted=d.reason)
        key = self._swap_key(d.role, action, reason, d.reason)
        if key in self._swap_requested:
            return key
        await self._emit(GpuPoolEventV1(
            event="swap_requested", role=d.role, cards=list(self.cfg.roles[d.role].cards), reason=reason,
            detail=detail))
        # After the emit: an emit that raises is retried next tick (publish errors are swallowed inside).
        self._swap_requested.add(key)
        return key

    # --- actuation engine -----------------------------------------------------------------
    def _seat_cards(self, seat: str) -> list[CardLive]:
        return [self.cards[c] for c in self.cfg.roles[seat].cards]

    def _action_timeout(self, seat: str) -> float:
        """The whole action: a load drains+stops what it evicts then starts the seat; an unload
        stops the seat then starts the residents. Budget every launch it touches.

        agent-gpu2 after the stage-5.3 cutover: 900 (seat) + 600 (diffusion) = 1500 s to the first
        `status`, faulted as stuck at MAX_ACTION_TIMEOUTS x that = 3000 s. The controller's realistic
        worst case -- a failed load: two `docker ps` reads (<= 30 s each) + diffusion drain
        (controller GPU_LANE_DRAIN_TIMEOUT_SEC, 300) + seat ready wait (900) + diffusion's restore ready wait (600) +
        four quick `docker stop`/`up` calls -- is ~1900 s: past the first deadline (the pool keeps
        polling while `status` says in_flight) and inside the ceiling. NOT inside it: docker calls
        that each run near their own GPU_LANE_COMMAND_TIMEOUT_SEC (900 s, four of them on a failed
        load, ~4100 s in all). That is a wedged actuator, and faulting the card is this ceiling's job;
        a late result is then ignored and an operator `clear_fault` reconciles. Both bounds pinned by tests/test_stage5_3_cutover_e2e.py."""
        names = [seat, *self.cfg.evicted_by(seat)]
        total = sum(self.cfg.roles[r].launch.timeout_sec for r in names if self.cfg.roles[r].launch)
        return total or 900.0

    def _pending_actions(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for card in self.cards.values():
            if card.swap_state in ("loading", "unloading") and card.swap_action and card.swap_role \
                    and card.swap_role in self.cfg.roles:
                out.setdefault(card.swap_role, card.swap_action)
        return out

    async def _save_cards(self, cards: list[CardLive], by: str) -> None:
        for c in cards:
            await self.store.upsert_card({
                "card": c.card, "lent": c.lent, "swapped_in": sorted(c.swapped_in), "swap_state": c.swap_state,
                "cooldown_until": c.cooldown_until, "last_active_at": c.last_active_at, "swap_role": c.swap_role,
                "swap_generation": c.swap_generation, "swap_action": c.swap_action,
                "residency_until": c.residency_until, "loaded_at": c.loaded_at,
                "updated_at": self.now(), "updated_by": by})

    def _set_action(self, seat: str, **fields: Any) -> dict:
        cards = self._seat_cards(seat)
        act = {**(cards[0].swap_action or {}), **fields}
        for c in cards:
            c.swap_action = act
        return act

    async def _begin_actuation(self, d: SwapLoad | SwapUnload) -> None:
        seat = d.role
        spec = self.cfg.roles[seat]
        cards = self._seat_cards(seat)
        action = "load" if isinstance(d, SwapLoad) else "unload"
        now = self.now()
        generation = max(c.swap_generation for c in cards) + 1
        timeout = self._action_timeout(seat)
        # Stage 5.3: a load names the seat's model -- launch.profiles[0], or None (compose default)
        # when the role lists none. An unload stops the seat and restarts residents on their own
        # compose defaults, so it never carries one.
        profile = self.cfg.load_profile(seat) if action == "load" else None
        msg = GpuActuateV1(
            action_id=f"{seat}:{action}:g{generation}:{uuid.uuid4().hex[:8]}", generation=generation,
            actuator=spec.launch.actuator, role=seat, action=action, cards=list(spec.cards), profile=profile,
            launch_digest=launch_digest(self.cfg, seat), deadline_at=now + timedelta(seconds=timeout),
            reason=d.reason)
        act = {"action_id": msg.action_id, "role": seat, "action": action, "generation": generation,
               "profile": profile,
               "reason": d.reason, "sent_at": now.isoformat(), "deadline_at": msg.deadline_at.isoformat(),
               "acked_at": None, "phase": None, "outcome": None, "status_action_id": None,
               "status_sent_at": None, "extensions": 0}
        for c in cards:
            c.swap_state = "loading" if action == "load" else "unloading"
            c.swap_role = seat
            c.swap_generation = generation
            c.swap_action = act
        recent = self._recent_actions.setdefault(seat, [])
        recent.append(msg.action_id)
        del recent[:-RECENT_ACTIONS]
        # Persisted BEFORE the request leaves: a crash after the send still finds the action and
        # reconciles with `status` instead of sending a second transition.
        await self._save_cards(cards, "actuate")
        logger.info("gpu_pool_actuate_send seat=%s action=%s action_id=%s generation=%s profile=%s reason=%s",
                    seat, action, msg.action_id, generation, profile, d.reason)
        await self._emit(GpuPoolEventV1(event="swap_started", role=seat, cards=list(spec.cards), reason=d.reason,
                                        detail={"action": action, "action_id": msg.action_id,
                                                "generation": generation, "profile": profile, "actuated": True}))
        await self._publish(GPU_POOL_ACTUATE_REQUEST_CHANNEL, GPU_ACTUATE_KIND, msg.model_dump(mode="json"), None)

    async def _send_status(self, seat: str, act: dict, *, reason: str) -> None:
        spec = self.cfg.roles[seat]
        now = self.now()
        status_id = f"{act.get('action_id')}:status:{uuid.uuid4().hex[:6]}"
        self._set_action(seat, status_action_id=status_id, status_sent_at=now.isoformat())
        await self._save_cards(self._seat_cards(seat), "actuate_status")
        msg = GpuActuateV1(
            action_id=status_id, generation=max(1, int(act.get("generation") or 1)),
            actuator=spec.launch.actuator if spec.launch else "unknown", role=seat, action="status",
            cards=list(spec.cards), profile=None, launch_digest=launch_digest(self.cfg, seat),
            deadline_at=now + timedelta(seconds=self.cfg.defaults.actuate_ack_sec), reason=reason)
        logger.info("gpu_pool_actuate_status seat=%s for=%s reason=%s", seat, act.get("action_id"), reason)
        await self._publish(GPU_POOL_ACTUATE_REQUEST_CHANNEL, GPU_ACTUATE_KIND, msg.model_dump(mode="json"), None)

    async def _finish(self, seat: str, *, state: str, loaded: bool | None, outcome: str,
                      event: str | None, reason: str | None, detail: dict | None = None) -> None:
        """Settle a seat's card set. ``loaded``: True puts the seat in swapped_in, False takes it out,
        None leaves swapped_in as it was (a refused/unanswered action changed nothing)."""
        now = self.now()
        cards = self._seat_cards(seat)
        prev_loaded = all(seat in c.swapped_in for c in cards)
        act = self._set_action(seat, outcome=outcome, finished_at=now.isoformat(), status_action_id=None)
        d = self.cfg.defaults
        for c in cards:
            c.swap_state = state
            c.swap_role = seat if state == "fault" else None
            if loaded is True:
                c.swapped_in.add(seat)
                if not prev_loaded or c.loaded_at is None:
                    c.loaded_at = now
                c.last_active_at = now   # idle unload counts from the load, not from before it
            elif loaded is False:
                c.swapped_in.discard(seat)
                c.loaded_at = None
                if prev_loaded:
                    c.residency_until = now + timedelta(seconds=d.swap_min_residency_sec)
            # Every way a load did not simply succeed backs off before the next attempt, including a
            # fault discovery cleared: otherwise a card whose rollback keeps half-failing flaps.
            if outcome in ("failed_restored", "refused", "unreachable", "fault_cleared", "stuck"):
                c.cooldown_until = now + timedelta(seconds=d.swap_cooldown_sec)
        await self._save_cards(cards, "actuate_result")
        if state == "fault":
            for c in cards:
                self._fault_since.setdefault(c.card, now)
                self._fault_why[c.card] = {"seat": seat, "reason": reason, "outcome": outcome,
                                           "observed": (detail or {}).get("observed")}
        log = logger.warning if state == "fault" or event in ("swap_failed", "actuate_refused") else logger.info
        log("gpu_pool_actuate_done seat=%s action_id=%s outcome=%s state=%s reason=%s",
            seat, act.get("action_id"), outcome, state, reason)
        if event:
            await self._emit(GpuPoolEventV1(
                event=event, role=seat, cards=list(self.cfg.roles[seat].cards), reason=reason,
                detail={"action": act.get("action"), "action_id": act.get("action_id"),
                        "generation": act.get("generation"), "profile": act.get("profile"),
                        "swap_state": state, "actuated": True, **(detail or {})}))

    def _observed_outcome(self, seat: str, observed: dict[str, str]) -> bool | None:
        """What the containers say: True = seat up and its evictees down, False = evictees up and
        seat down, None = neither (a half-done card is a fault, not a guess)."""
        residents = self.cfg.evicted_by(seat)
        seat_up = observed.get(seat) == "running"
        residents_up = [observed.get(r) == "running" for r in residents]
        if seat_up and not any(residents_up):
            return True
        if not seat_up and observed.get(seat) in ("exited", "absent") and all(residents_up):
            return False
        return None

    async def _adopt(self, seat: str, observed: dict[str, str], *, why: str) -> None:
        loaded = self._observed_outcome(seat, observed)
        if loaded is None:
            await self._finish(seat, state="fault", loaded=None, outcome="reconcile_ambiguous", event="swap_failed",
                               reason=f"reconcile_ambiguous:{why}", detail={"observed": observed})
        else:
            await self._finish(seat, state="idle", loaded=loaded, outcome="reconciled", event="swapped",
                               reason=f"reconciled:{why}", detail={"observed": observed, "loaded": loaded})

    async def on_actuate_result(self, res: GpuActuateResultV1) -> None:
        if not self._started:
            logger.warning("gpu_pool_actuate_result_before_start action_id=%s", res.action_id)
            return
        async with self._locked("actuate_result"):
            seat = res.role
            if seat not in self.cfg.roles or self.cfg.roles[seat].swap is None:
                logger.warning("gpu_pool_actuate_result_unknown_role role=%s action_id=%s", seat, res.action_id)
                return
            cards = self._seat_cards(seat)
            act = cards[0].swap_action or {}
            pending = cards[0].swap_state in ("loading", "unloading")
            now = self.now()
            rec = self._reconciling.get(seat)
            if res.action == "status" and rec is not None and res.action_id == rec["action_id"]:
                self._reconciling.pop(seat, None)
                await self._on_reconcile(seat, res, rec)
                return
            if res.action == "status":
                if not pending or res.action_id != act.get("status_action_id"):
                    # Also the normal end of a reconcile: the actuator re-publishes the last result it
                    # recorded under ITS action_id first, which settled the card before this arrived.
                    logger.info("gpu_pool_actuate_status_stale seat=%s action_id=%s", seat, res.action_id)
                    return
                if res.status in ("accepted", "progress"):
                    return
                if res.status == "refused":
                    self._controller_refused(seat, res.reason)
                elif res.status == "succeeded":
                    self._controller_answered(seat, via_status=True)
                if res.status != "succeeded":
                    await self._finish(seat, state="fault", loaded=None, outcome=f"status_{res.status}",
                                       event="swap_failed", reason=f"status_{res.status}:{res.reason}")
                    return
                # Any status answer proves the actuator is reachable; without acked_at the ack
                # timeout would call a live, running action "actuator_unreachable" next tick.
                acked = act.get("acked_at") or now.isoformat()
                running = res.in_flight
                if running is None:   # an actuator that does not say: a reported phase means mid-action
                    running = res.phase is not None
                if running:
                    self._set_action(seat, status_action_id=None, phase=res.phase, in_flight=True, acked_at=acked,
                                     deadline_at=(now + timedelta(seconds=STATUS_POLL_SEC)).isoformat())
                    await self._save_cards(cards, "actuate_status")
                    logger.info("gpu_pool_actuate_still_running seat=%s action_id=%s phase=%s",
                                seat, act.get("action_id"), res.phase)
                    return
                observed = dict(res.observed)
                if res.in_flight is None:
                    # The actuator cannot say whether our action runs: between `accepted` and its first
                    # `progress` it reports no phase although it is working. Ask again (a running
                    # action reports a phase within one poll) before believing the containers.
                    n = int(act.get("extensions") or 0) + 1
                    if n <= MAX_STATUS_EXTENSIONS:
                        self._set_action(seat, status_action_id=None, extensions=n, acked_at=acked,
                                         deadline_at=(now + timedelta(seconds=STATUS_POLL_SEC)).isoformat())
                        await self._save_cards(cards, "actuate_status")
                        return
                # Nothing running there and our action's own result never came: the card is what the
                # containers say it is (or a fault when they say something half-done).
                await self._adopt(seat, observed, why="status")
                return

            if not pending and rec is not None:
                # The actuator re-publishes its last recorded result before answering a reconcile
                # `status`; that row's `observed` is as old as the action. The fresh answer decides.
                logger.info("gpu_pool_actuate_result_during_reconcile seat=%s action_id=%s", seat, res.action_id)
                return
            if not pending or res.action_id != act.get("action_id"):
                # A result for an action we already gave up on (unanswered in time, or superseded by
                # a refused retry). If this process issued it and the card is idle, believe the
                # containers it reports.
                terminal = res.status in ("succeeded", "failed")
                ours = res.action_id == act.get("action_id") or res.action_id in self._recent_actions.get(seat, [])
                if terminal and ours and cards[0].swap_state == "idle" \
                        and res.observed and self._observed_outcome(seat, dict(res.observed)) is not None:
                    loaded = self._observed_outcome(seat, dict(res.observed))
                    if loaded != all(seat in c.swapped_in for c in cards):
                        await self._finish(seat, state="idle", loaded=loaded, outcome="late_result",
                                           event="swapped", reason="late_result",
                                           detail={"observed": dict(res.observed), "loaded": loaded})
                        return
                logger.info("gpu_pool_actuate_result_stale seat=%s action_id=%s status=%s",
                            seat, res.action_id, res.status)
                return

            # Our own action's answer: anything but a refusal means the controller read its config
            # (it admits, i.e. resolves against the config, before it says accepted).
            if res.status == "refused":
                self._controller_refused(seat, res.reason)
            else:
                self._controller_answered(seat)
            if res.status in ("accepted", "progress"):
                self._set_action(seat, acked_at=act.get("acked_at") or now.isoformat(), phase=res.phase)
                await self._save_cards(cards, "actuate_progress")
                return
            action = act.get("action")
            if res.status == "succeeded":
                await self._finish(seat, state="idle", loaded=(action == "load"), outcome="succeeded",
                                   event="swapped", reason=act.get("reason"),
                                   detail={"elapsed_ms": res.elapsed_ms, "observed": dict(res.observed)})
            elif res.status == "refused":
                await self._finish(seat, state="idle", loaded=None, outcome="refused", event="actuate_refused",
                                   reason=res.reason or "refused")
            elif action == "load" and (res.restored is True or (
                    res.restored is None and self._observed_outcome(seat, dict(res.observed)) is False)):
                # restored=None: no rollback ran (nothing had been evicted yet); the containers say
                # whether the residents are still there.
                await self._finish(seat, state="idle", loaded=False, outcome="failed_restored",
                                   event="swap_failed", reason=res.reason or "failed",
                                   detail={"restored": res.restored, "phase": res.phase,
                                           "observed": dict(res.observed)})
            else:
                # A load that could not put the residents back, or an unload that failed: nobody
                # knows what the card holds. No grants on it until an operator or discovery clears it.
                await self._finish(seat, state="fault", loaded=None, outcome="failed", event="swap_failed",
                                   reason=res.reason or "failed",
                                   detail={"restored": res.restored, "phase": res.phase,
                                           "observed": dict(res.observed)})

    # --- controller health (orion/gpu_pool/controller_health.py) ---------------------------------------
    def _controller_host(self, seat: str) -> str:
        launch = self.cfg.roles[seat].launch
        return launch.actuator if launch else "unknown"

    def _controller_refused(self, seat: str, reason: str | None) -> None:
        t = self.controller_health.on_refused(seat, reason, host=self._controller_host(seat), now=self.now())
        if t is None:
            return
        view = t.view()
        logger.error("gpu_pool_controller_degraded seat=%s host=%s kind=%s reason=%s refusals=%s first_seen=%s -- %s",
                     seat, t.host, t.kind, t.reason, t.count, view["first_seen"], view["advice"])
        self._fire_controller_alert(seat, "degraded", view)

    def _controller_answered(self, seat: str, *, via_status: bool = False) -> None:
        t = self.controller_health.on_answered(seat, via_status=via_status)
        if t is None:
            return
        view = {**t.view(), "degraded": False, "recovered_at": self.now().isoformat()}
        logger.warning("gpu_pool_controller_recovered seat=%s host=%s kind=%s refusals=%s degraded_since=%s",
                       seat, t.host, t.kind, t.count, view["degraded_since"])
        self._fire_controller_alert(seat, "recovered", view)

    def _check_fault_alerts(self) -> None:
        """Called every tick after _clear_faults: alert on a card stuck in fault (see __init__)."""
        now = self.now()
        for name, card in self.cards.items():
            if self.cfg.card_host(name) in self.resting_hosts:
                self._fault_since.pop(name, None)   # powered down on purpose: the clock starts again on wake
                continue
            if card.swap_state in ("loading", "unloading") and name in self._fault_since:
                # An operator clear_fault (or anything else) is reconciling a faulted card: not
                # recovered until it settles idle. If it faults again the clock keeps running.
                continue
            if card.swap_state != "fault":
                self._fault_since.pop(name, None)
                why = self._fault_why.pop(name, None)
                if self._fault_alerted_at.pop(name, None) is not None:
                    self._fire_fault_alert(name, "recovered", {"card": name, "cleared_at": now.isoformat(),
                                                               **(why or {})})
                continue
            since = self._fault_since.setdefault(name, now)
            age = (now - since).total_seconds()
            last = self._fault_alerted_at.get(name)
            if age < self.fault_alert_after_sec or (last is not None and
                                                    (now - last).total_seconds() < self.fault_realert_sec):
                continue
            self._fault_alerted_at[name] = now
            view = {"card": name, "seat": card.swap_role, "since": since.isoformat(),
                    "minutes": round(age / 60),
                    **self._fault_why.get(name, {"seat": card.swap_role})}
            logger.error("gpu_pool_card_fault_alert card=%s seat=%s minutes=%.0f reason=%s",
                         name, view.get("seat"), age / 60, view.get("reason"))
            self._fire_fault_alert(name, "faulted", view)

    def _check_perception_load(self) -> None:
        """Called every tick: alert when perception's last-hour GPU hold passes its ceiling (see __init__)."""
        now = self.now()
        state = self.perception_load.check(now, timedelta(seconds=self.perception_realert_sec))
        if state is None:
            return
        view = {"held_sec_last_hour": round(self.perception_load.held_last_hour(now)),
                "ceiling_sec": round(self.perception_load.ceiling_sec), "at": now.isoformat()}
        log = logger.error if state == "high" else logger.info
        log("gpu_pool_perception_load state=%s held_sec_last_hour=%s ceiling_sec=%s",
            state, view["held_sec_last_hour"], view["ceiling_sec"])
        if self.perception_alert is None:
            return

        async def send() -> None:
            try:
                await self.perception_alert("perception", state, view)
            except Exception:  # noqa: BLE001
                logger.exception("gpu_pool_perception_alert_failed state=%s", state)

        task = asyncio.create_task(send())
        self._alert_tasks.add(task)
        task.add_done_callback(self._alert_tasks.discard)

    def _fire_fault_alert(self, card: str, state: str, view: dict[str, Any]) -> None:
        """Fire-and-forget, like the controller alert. An undelivered "faulted" card is retried in
        ~10 min (not on every tick, and not only after fault_realert_sec)."""
        if self.fault_alert is None:
            return
        sent_at = self.now()

        async def send() -> None:
            ok = False
            try:
                ok = bool(await self.fault_alert(card, state, view))
            except Exception:  # noqa: BLE001
                logger.exception("gpu_pool_fault_alert_failed card=%s state=%s", card, state)
            if not ok and state == "faulted" and self._fault_alerted_at.get(card) == sent_at:
                self._fault_alerted_at[card] = sent_at - timedelta(
                    seconds=max(0.0, self.fault_realert_sec - 600.0))

        task = asyncio.create_task(send())
        self._alert_tasks.add(task)
        task.add_done_callback(self._alert_tasks.discard)

    def _fire_controller_alert(self, seat: str, state: str, view: dict[str, Any]) -> None:
        """Fire-and-forget: the alert does HTTP and must never hold the lease lock or fail a result."""
        if self.controller_alert is None:
            return

        async def send() -> None:
            try:
                await self.controller_alert(seat, state, view)
            except Exception:  # noqa: BLE001
                logger.exception("gpu_pool_controller_alert_failed seat=%s state=%s", seat, state)

        task = asyncio.create_task(send())
        self._alert_tasks.add(task)
        task.add_done_callback(self._alert_tasks.discard)

    async def drain_alerts(self, timeout: float = 5.0) -> None:
        """Shutdown: let an in-flight alert POST finish (bounded), then cancel what is left."""
        tasks = list(self._alert_tasks)
        if not tasks:
            return
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    def _card_actuation(self, c: CardLive) -> dict[str, Any] | None:
        """The card's action record, plus ``controller_degraded`` (not persisted) for a degraded seat on
        it: the state payload's card ``actuation`` is a free dict, so old consumers just carry it."""
        bad = {s: t.view() for s, t in self.controller_health.degraded().items()
               if c.card in self.cfg.roles[s].cards}
        if not bad:
            return c.swap_action
        return {**(c.swap_action or {}), "controller_degraded": bad}

    async def _check_actuation(self) -> None:
        """Timeouts (spec "Timeouts"): no accepted within actuate_ack_sec -> actuator_unreachable;
        no terminal result by deadline_at -> ask `status`; no answer to that -> fault."""
        now = self.now()
        ack = self.cfg.defaults.actuate_ack_sec
        for seat, rec in list(self._reconciling.items()):
            if (now - rec["sent_at"]).total_seconds() >= max(ack, STATUS_REPLY_SEC):
                # Nothing was in flight, so nothing to fault: keep the persisted state, say so, and
                # let the next real action meet the actuator (unreachable -> the usual cooldown).
                self._reconciling.pop(seat, None)
                logger.warning("gpu_pool_reconcile_unanswered seat=%s action_id=%s why=%s -- keeping the "
                               "persisted card state", seat, rec["action_id"], rec["why"])
        for seat, act in self._pending_actions().items():
            if self._shut_down(self.cfg.role_host(seat)) and not self._answers(seat):
                await self._finish(seat, state="idle", loaded=None, outcome="host_resting", event=None,
                                   reason="host_resting")
                continue
            sent0 = _ts(act.get("sent_at"))
            if sent0 and (now - sent0).total_seconds() >= MAX_ACTION_TIMEOUTS * self._action_timeout(seat):
                await self._finish(seat, state="fault", loaded=None, outcome="stuck", event="swap_failed",
                                   reason="actuator_stuck", detail={"phase": act.get("phase")})
                continue
            if act.get("status_action_id"):
                sent = _ts(act.get("status_sent_at"))
                if sent and (now - sent).total_seconds() >= max(ack, STATUS_REPLY_SEC):
                    await self._finish(seat, state="fault", loaded=None, outcome="unreachable", event="swap_failed",
                                       reason="actuator_unreachable", detail={"during": "status"})
                continue
            sent = _ts(act.get("sent_at"))
            if not act.get("acked_at") and sent and (now - sent).total_seconds() >= ack:
                await self._finish(seat, state="idle", loaded=None, outcome="unreachable", event="swap_failed",
                                   reason="actuator_unreachable")
                continue
            deadline = _ts(act.get("deadline_at"))
            if deadline and now >= deadline:
                await self._send_status(seat, act, reason="deadline")

    # --- stage 5.7: adoption and the emergency stop ---------------------------------------
    async def _reconcile_idle_seats(self, why: str) -> None:
        """enforce mode: ask the actuator (one read-only ``status`` per seat) what each idle actuated
        seat's cards really hold, and adopt the answer. This is how a seat loaded or unloaded outside
        the pool (by hand, while paused, or before this process) is adopted, never reloaded. observe
        mode keeps the older liveness shortcut instead (``_observe_swap_seats``)."""
        if self.mode != "enforce":
            return
        for seat in sorted(self.actuated):
            cards = self._seat_cards(seat)
            if any(c.swap_state != "idle" for c in cards) or seat in self._reconciling:
                continue   # in flight: the pending-action reconcile owns it; fault: clear_fault does
            spec = self.cfg.roles[seat]
            now = self.now()
            rec = {"action_id": f"{seat}:reconcile:{uuid.uuid4().hex[:8]}", "sent_at": now, "why": why}
            self._reconciling[seat] = rec
            msg = GpuActuateV1(
                action_id=rec["action_id"], generation=max(1, max(c.swap_generation for c in cards)),
                actuator=spec.launch.actuator, role=seat, action="status", cards=list(spec.cards), profile=None,
                launch_digest=launch_digest(self.cfg, seat),
                deadline_at=now + timedelta(seconds=self.cfg.defaults.actuate_ack_sec), reason=f"reconcile:{why}")
            logger.info("gpu_pool_reconcile_send seat=%s action_id=%s why=%s", seat, rec["action_id"], why)
            await self._publish(GPU_POOL_ACTUATE_REQUEST_CHANNEL, GPU_ACTUATE_KIND, msg.model_dump(mode="json"), None)

    async def _on_reconcile(self, seat: str, res: GpuActuateResultV1, rec: dict[str, Any]) -> None:
        why = rec["why"]
        cards = self._seat_cards(seat)
        if any(c.swap_state != "idle" for c in cards):
            logger.info("gpu_pool_reconcile_superseded seat=%s swap_state=%s", seat, cards[0].swap_state)
            return
        if res.status in ("accepted", "progress"):
            self._reconciling[seat] = rec   # not the answer yet
            return
        if res.status == "refused":
            self._controller_refused(seat, res.reason)
        elif res.status == "succeeded":
            self._controller_answered(seat, via_status=True)
        if res.status != "succeeded":
            logger.warning("gpu_pool_reconcile_refused seat=%s status=%s reason=%s -- keeping the persisted "
                           "card state", seat, res.status, res.reason)
            return
        observed = dict(res.observed)
        if res.in_flight is None:
            # An actuator that cannot say whether something runs: believe neither way, keep the card.
            logger.warning("gpu_pool_reconcile_unknown_in_flight seat=%s -- keeping the persisted card state", seat)
            return
        loaded = None if res.in_flight else self._observed_outcome(seat, observed)
        if loaded is not None and loaded == all(seat in c.swapped_in for c in cards):
            # Nothing changed: the card keeps its last load/unload record (the Hub shows that, not this).
            logger.info("gpu_pool_reconcile_agrees seat=%s loaded=%s why=%s", seat, loaded, why)
            return
        # The card changes (adopted or faulted): it gets this reconcile as its action record, so its
        # outcome is never read as the previous load/unload's.
        gen = max(c.swap_generation for c in cards)
        for c in cards:
            c.swap_action = {"action_id": rec["action_id"], "role": seat, "action": "status", "generation": gen,
                             "profile": None, "reason": f"reconcile:{why}", "sent_at": rec["sent_at"].isoformat(),
                             "acked_at": self.now().isoformat(), "phase": None, "outcome": None,
                             "status_action_id": None, "status_sent_at": None, "extensions": 0}
        if res.in_flight:
            # The actuator is running an action this pool never sent (or no longer knows about).
            await self._finish(seat, state="fault", loaded=None, outcome="reconcile_foreign_action",
                               event="swap_failed", reason=f"reconcile_foreign_action:{why}",
                               detail={"observed": observed, "phase": res.phase})
        elif loaded is None:
            await self._finish(seat, state="fault", loaded=None, outcome="reconcile_ambiguous", event="swap_failed",
                               reason=f"reconcile_ambiguous:{why}", detail={"observed": observed})
        else:
            await self._finish(seat, state="idle", loaded=loaded, outcome="adopted", event="swapped",
                               reason=f"adopted:{why}", detail={"observed": observed, "loaded": loaded})

    async def _set_paused(self, pause: bool, actor: str) -> GpuPoolControlReplyV1:
        """The emergency stop. Persisted on every gpu_pool_cards row, so a restart stays paused. An
        action already in flight is NOT stopped (the actuator owns it; stop circe's
        orion-gpu-lane-controller for that); the pool keeps following its result."""
        async with self._locked("control"):
            if pause == (self.paused is not None):
                return GpuPoolControlReplyV1(ok=True, reason="already_paused" if pause else "not_paused",
                                             detail=self._paused_detail())
            now = self.now()
            try:
                # One statement over EVERY card row (also rows of cards since removed from the YAML), and
                # before memory: a failed write must not leave the pool running while the rows say paused.
                await self.store.set_actuation_paused(now if pause else None, actor if pause else None, now, actor)
            except Exception as exc:  # noqa: BLE001
                logger.exception("gpu_pool_actuation_pause_not_persisted pause=%s actor=%s", pause, actor)
                return GpuPoolControlReplyV1(ok=False, reason=f"not_persisted:{type(exc).__name__}",
                                             detail=self._paused_detail())
            self.paused = {"since": now, "by": actor} if pause else None
            in_flight = sorted(self._pending_actions())
            log = logger.warning if pause else logger.info
            log("gpu_pool_actuation_%s actor=%s in_flight=%s", "paused" if pause else "resumed", actor, in_flight or "-")
            await self._emit(GpuPoolEventV1(event="actuation_paused" if pause else "actuation_resumed",
                                            holder=actor, cards=list(self.cfg.cards),
                                            detail={"in_flight": in_flight, "actuated": sorted(self.actuated)}))
            if not pause:
                # Whatever an operator did by hand while paused: ask, adopt, then decide.
                await self._reconcile_idle_seats("resume")
            await self._schedule_and_apply()
            await self.publish_state()
        return GpuPoolControlReplyV1(ok=True, reason="paused" if pause else "resumed",
                                     detail={**self._paused_detail(), "in_flight": in_flight})

    # --- gated debug lanes (orion/gpu_pool/debug_lane.py) ------------------------------------
    async def _save_debug(self, role: str, session: DebugSession | None, by: str) -> bool:
        try:
            await self.store.upsert_cards([{"card": card, "debug_session": session.to_row() if session else None,
                                            "updated_at": self.now(), "updated_by": by}
                                           for card in self.cfg.roles[role].cards])
        except Exception:  # noqa: BLE001 -- the caller decides what an unsaved session means
            logger.exception("gpu_pool_debug_lane_not_persisted role=%s", role)
            return False
        return True

    async def _debug_open(self, ctl: GpuPoolControlV1) -> GpuPoolControlReplyV1:
        if ctl.debug is None:
            return GpuPoolControlReplyV1(ok=False, reason="debug_block_missing")
        role = ctl.debug.role
        async with self._locked("control"):
            if getattr(self.store, "schema_degraded", False):
                # A write would land in memory only: a restart would forget the session and hand the lane to Orion's work.
                return GpuPoolControlReplyV1(ok=False, reason="schema_degraded")
            session, reason = self.debug.open(ctl.debug, ctl.actor, profile=self._confirmed_profile(role), now=self.now())
            if session is None:
                logger.warning("gpu_pool_debug_open_refused role=%s actor=%s reason=%s", role, ctl.actor, reason)
                return GpuPoolControlReplyV1(ok=False, reason=reason)
            # Saved first: a session the rows do not know would lose its time limit in a restart.
            if not await self._save_debug(role, session, ctl.actor):
                return GpuPoolControlReplyV1(ok=False, reason="not_persisted")
            self.debug.put(session)
            await self._debug_changed(session, "debug_opened", session.purpose, extended=reason == "extended")
            self._fire_debug_alert(role, "opened", {**session.view(), "extended": reason == "extended"})
            await self._schedule_and_apply()
            await self.publish_state()
        return GpuPoolControlReplyV1(ok=True, reason=reason, detail=session.view())

    def _confirmed_profile(self, role: str) -> str | None:
        return next((d.profile_name for d in self.discovered if d.role == role and d.status == "confirmed"), None)

    async def _debug_accept(self, ctl: GpuPoolControlV1) -> GpuPoolControlReplyV1:
        if ctl.debug_accept is None:
            return GpuPoolControlReplyV1(ok=False, reason="debug_accept_block_missing")
        role = ctl.debug_accept.role
        async with self._locked("control"):
            session, what = self.debug.accept(ctl.debug_accept, ctl.actor, profile=self._confirmed_profile(role),
                                              now=self.now())
            if session is None:
                logger.warning("gpu_pool_debug_accept_refused role=%s actor=%s reason=%s", role, ctl.actor, what)
                return GpuPoolControlReplyV1(ok=False, reason=what)
            if not await self._save_debug(role, session, ctl.actor):
                return GpuPoolControlReplyV1(ok=False, reason="not_persisted")
            self.debug.put(session)
            await self._debug_changed(session, "debug_closed", what, actor=ctl.actor)
            await self.publish_state()
        return GpuPoolControlReplyV1(ok=True, reason=what, detail=session.view())

    async def _debug_close(self, role: str, *, by: str, reason: str, reschedule: bool = True) -> GpuPoolControlReplyV1:
        """Caller holds the lock. Memory first: a close that could not be saved still closes (the time limit in the
        rows closes it again after a restart)."""
        session, what = self.debug.close(role, by=by, reason=reason, now=self.now())
        if session is None:
            return GpuPoolControlReplyV1(ok=False, reason=what)
        self.debug.put(session)
        saved = await self._save_debug(role, session, by)
        await self._debug_changed(session, "debug_closed", reason, saved=saved)
        if reschedule:
            await self._schedule_and_apply()
            await self.publish_state()
        return GpuPoolControlReplyV1(ok=True, reason=what if saved else f"{what}:not_persisted", detail=session.view())

    async def _debug_changed(self, session: DebugSession, event: str, reason: str, **extra: Any) -> None:
        self._resolve()   # the engine this role is expected to run may just have changed
        logger.warning("gpu_pool_%s role=%s actor=%s until=%s reason=%s", event, session.role, session.actor,
                       session.expires_at.isoformat(), reason)
        await self._emit(GpuPoolEventV1(event=event, role=session.role, cards=list(self.cfg.roles[session.role].cards),
                                        holder=session.actor, reason=reason, detail={**session.view(), **extra}))

    async def _check_debug_lanes(self) -> None:
        """A closed lane goes back to Orion's work only when it serves its normal model again. Until then it takes
        nobody's, and past debug_not_back_alert_sec Juniper hears about it, again every fault_realert_sec."""
        now = self.now()
        for role, s in list(self.debug.sessions.items()):
            if s.is_open:
                continue
            disc = next((d for d in self.discovered if d.role == role), None)
            if self.debug.is_back(role, probes_asked_at=self._probes_asked_at, status=disc.status if disc else None,
                                  profile=disc.profile_name if disc else None):
                if not await self._save_debug(role, None, "pool"):
                    continue   # next tick
                self.debug.drop(role)
                self._debug_alerted_at.pop(role, None)
                self._debug_rested_at.pop(role, None)
                logger.warning("gpu_pool_debug_lane_back role=%s profile=%s", role, disc.profile_name)
                await self._emit(GpuPoolEventV1(event="discovery_confirmed", role=role, cards=disc.cards,
                                                reason="debug_lane_back", detail={"session_id": s.session_id,
                                                                                  "profile_name": disc.profile_name}))
                self._fire_debug_alert(role, "back", {**s.view(), "profile_name": disc.profile_name})
                continue
            if self.cfg.role_host(role) in self.resting_hosts:
                self._debug_rested_at[role] = now   # off on purpose is not a fault; the wait starts when it wakes
                continue
            last = self._debug_alerted_at.get(role)
            if (now - max(s.closed_at, self._debug_rested_at.get(role, s.closed_at))).total_seconds() >= self.debug_not_back_alert_sec \
                    and (last is None or (now - last).total_seconds() >= self.fault_realert_sec):
                self._debug_alerted_at[role] = now
                self._fire_debug_alert(role, "not_back", {
                    **s.view(), "status": disc.status if disc else None, "profile_name": disc.profile_name if disc else None,
                    "minutes": round((now - s.closed_at).total_seconds() / 60)})

    def _fire_debug_alert(self, role: str, state: str, view: dict[str, Any]) -> None:
        if self.debug_alert is None:
            return

        async def send() -> None:
            try:
                await self.debug_alert(role, state, view)
            except Exception:  # noqa: BLE001
                logger.exception("gpu_pool_debug_alert_failed role=%s state=%s", role, state)

        task = asyncio.create_task(send())
        self._alert_tasks.add(task)
        task.add_done_callback(self._alert_tasks.discard)

    def hold_limits(self) -> dict[str, dict[str, Any]]:
        """Stage 7.3: each role configured above one hold (or with a one-off reserve), as the
        scheduler applies it right now: configured max_holds, discovered slots, the limit in force,
        and why it is lower (None when it is not). /health shows it; 7.4 puts holds/max_holds in
        pool state and Hub."""
        out: dict[str, dict[str, Any]] = {}
        for role, spec in self.cfg.roles.items():
            if spec.max_holds <= 1 and not spec.reserve_one_off_slots:
                continue
            live = self.roles.get(role)
            cap, reason = hold_cap(self.cfg, role, live)
            out[role] = {"max_holds": spec.max_holds, "reserve_one_off_slots": spec.reserve_one_off_slots,
                         "slots": live.slots if live else 0, "effective": cap, "reason": reason}
        return out

    def _report_hold_caps(self) -> None:
        """Edge-triggered: say once when a role's hold limit is clamped below its max_holds (fewer
        discovered slots than configured, or the one-off reserve), and once when it clears. An
        unloaded seat (no slots) is not news: it takes no holds of any kind."""
        for role, row in self.hold_limits().items():
            reason = row["reason"]
            if reason == "no_slots" or self._hold_cap_reported.get(role, "unset") == reason:
                continue      # an unloaded seat changes nothing: keep the last state said
            self._hold_cap_reported[role] = reason
            if reason:
                logger.warning("gpu_pool_max_holds_clamped role=%s max_holds=%s effective=%s slots=%s reason=%s",
                               role, row["max_holds"], row["effective"], row["slots"], reason)
            else:
                logger.info("gpu_pool_max_holds_in_force role=%s max_holds=%s slots=%s",
                            role, row["max_holds"], row["slots"])

    def _paused_detail(self) -> dict[str, Any]:
        if self.paused is None:
            return {"paused": False}
        return {"paused": True, "since": self.paused["since"].isoformat(), "by": self.paused["by"]}

    async def _clear_fault(self, ctl: GpuPoolControlV1) -> GpuPoolControlReplyV1:
        """Operator: take a card out of fault. A seat still in the YAML is reconciled with the
        actuator (`status` -> adopt what it reports; unanswered -> fault again, visibly). A seat the
        YAML no longer knows, or a card with nothing to ask about, settles from discovery (seat
        worker alive -> loaded, else not) with a cooldown before any new load."""
        async with self._locked("control"):
            card = self.cards.get(ctl.card or "")
            if card is None:
                return GpuPoolControlReplyV1(ok=False, reason="unknown_card")
            if card.swap_state != "fault":
                return GpuPoolControlReplyV1(ok=False, reason=f"not_faulted:{card.swap_state}")
            seat = card.swap_role
            spec = self.cfg.roles.get(seat or "")
            if spec is not None and spec.swap is not None and spec.launch is not None:
                for c in self._seat_cards(seat):   # whatever it settles to, no new load right away
                    c.cooldown_until = self.now() + timedelta(seconds=self.cfg.defaults.swap_cooldown_sec)
                for c in self._seat_cards(seat):
                    c.swap_state = "loading" if not all(seat in x.swapped_in for x in self._seat_cards(seat)) \
                        else "unloading"
                act = self._set_action(seat, status_action_id=None, extensions=MAX_STATUS_EXTENSIONS,
                                       sent_at=self.now().isoformat(), acked_at=self.now().isoformat(),
                                       outcome=None, reason=f"operator_clear:{ctl.actor}")
                await self._send_status(seat, act, reason=f"operator_clear:{ctl.actor}")
                return GpuPoolControlReplyV1(ok=True, reason="reconciling", detail={"card": card.card, "seat": seat})
            loaded_roles = {r for r in card.swapped_in if r in self.cfg.roles and self._seat_alive(r)}
            card.swapped_in = loaded_roles
            card.swap_state, card.swap_role = "idle", None
            card.cooldown_until = self.now() + timedelta(seconds=self.cfg.defaults.swap_cooldown_sec)
            await self._save_cards([card], f"operator:{ctl.actor}")
            await self._emit(GpuPoolEventV1(event="swapped", cards=[card.card], holder=ctl.actor,
                                            reason="fault_cleared:operator", detail={"swap_role": seat}))
            return GpuPoolControlReplyV1(ok=True, reason="cleared", detail={"card": card.card})

    async def _save_seen_ctx(self) -> None:
        """Persist each role's last-seen context on its card, only when it changed (rare): the load
        decision for an unloaded seat needs it after a pool restart too."""
        changed = {r for r, n in self._ctx_seen.items() if self._ctx_saved.get(r) != n}
        if not changed:
            return
        for card in {c for r in changed for c in self.cfg.roles[r].cards}:
            sizes = {r: n for r, n in self._ctx_seen.items() if card in self.cfg.roles[r].cards}
            await self.store.upsert_card({"card": card, "seen_ctx": sizes, "updated_at": self.now(),
                                          "updated_by": "discovery"})
        self._ctx_saved.update({r: self._ctx_seen[r] for r in changed})

    async def _clear_faults(self) -> None:
        """fault -> idle once discovery sees a consistent card: the evicted residents healthy and
        the seat down (unloaded), or the seat confirmed up and its residents down (loaded). A
        launch-managed resident counts as up only when its ``launch.ready`` says so
        (RoleSpec.discovery_path): diffusion's /health said up beside the seat for 4 days
        (2026-10-16), so neither branch matched and the card never left fault."""
        for card in list(self.cards.values()):
            seat = card.swap_role
            if card.swap_state != "fault" or not seat or seat not in self.cfg.roles:
                continue
            residents = self.cfg.evicted_by(seat)
            # This fault's own time: _fault_since is the alert clock and keeps the first fault's.
            since = _ts((card.swap_action or {}).get("finished_at")) or self._fault_since.get(card.card)
            if since and self._probes_asked_at and self._probes_asked_at < since:
                continue   # asked before the fault (results land while a probe is out): not evidence about it
            up = [bool(self.probes.get(r) and self.probes[r].ok) for r in residents]
            alive = self._seat_alive(seat)
            if all(up) and not alive:
                loaded = False
            elif alive and not any(up):
                loaded = True
            else:
                continue
            await self._finish(seat, state="idle", loaded=loaded, outcome="fault_cleared", event="swapped",
                               reason="fault_cleared:discovery", detail={"loaded": loaded})

    async def _touch_swap_seats(self, rows: list[dict]) -> None:
        now = self.now()
        for row in rows:
            role = row.get("role")
            if row["status"] in ("granted", "recalling") and role in self.cfg.roles:
                self._mark_active(role, now)

    def _mark_active(self, role: str, now: datetime) -> None:
        """A lease holds ``role``: a swap seat's idle-unload clock, or a resident's quiet clock
        (CardLive.role_active_at, which a warm-standby seat waits on before it loads)."""
        for card in self.cfg.roles[role].cards:
            if card not in self.cards:
                continue
            if self.cfg.roles[role].swap:
                self.cards[card].last_active_at = now
            else:
                self.cards[card].role_active_at[role] = now

    # --- lease-graph plumbing ---------------------------------------------------------
    async def _start_thread(self, lease_id: str, request: dict, now: datetime,
                            parent_lease_id: str | None = None) -> None:
        state = initial_state(lease_id, request, now)
        await self.graph.ainvoke(state, self._thread(lease_id))
        row = self._row(state, request, parent_lease_id)
        await self.store.upsert_lease(row)
        await self._emit_row("admitted", row)

    async def _resume(self, lease_id: str, event: dict[str, Any]) -> dict | None:
        t = time.monotonic()
        try:
            return await self._resume_inner(lease_id, event)
        finally:
            self._phase("resume", t)

    async def _heal_thread(self, lease_id: str, cfg: dict, snap: Any) -> Any:
        """A live lease whose thread has no next step is wedged: an event the graph rejected inside
        ``wait`` (before the pre-check in ``_resume_inner``) left an errored task, so every later
        resume found ``snap.next == ()`` and was dropped without a word (live 2026-11-24: one hold
        sat in retry_wait 3 h). Re-enter ``wait`` with the state unchanged; the rejected event is
        discarded, which is what rejecting it meant."""
        await self.graph.aupdate_state(cfg, None, as_node="admit")
        healed = await self.graph.aget_state(cfg)
        logger.warning("gpu_pool_lease_thread_healed lease=%s status=%s next=%s",
                       lease_id, healed.values.get("status"), healed.next)
        return healed

    async def _resume_inner(self, lease_id: str, event: dict[str, Any]) -> dict | None:
        from langgraph.types import Command

        cfg = self._thread(lease_id)
        snap = await self.graph.aget_state(cfg)
        if snap.values and not snap.next and snap.values.get("status") not in FINAL:
            snap = await self._heal_thread(lease_id, cfg, snap)
        if not snap.values or not snap.next:
            return None
        event = {**event, "at": self.now().isoformat()}
        try:
            # Check the move before the graph runs it: a node that raises leaves an errored task in
            # the checkpoint, and every later resume of that thread replays the same rejected event.
            transition(snap.values, event, self.cfg)
        except InvalidTransition as exc:
            logger.info("gpu_pool_transition_rejected lease=%s %s", lease_id, exc)
            await self._sync_row(lease_id)
            return None
        try:
            values = await self.graph.ainvoke(Command(resume=event), cfg)
        except Exception as exc:  # noqa: BLE001 -- LangGraph may wrap node errors
            if isinstance(exc, InvalidTransition) or isinstance(exc.__cause__, InvalidTransition) \
                    or "-/->" in str(exc):
                logger.info("gpu_pool_transition_rejected lease=%s %s", lease_id, exc)
                await self._sync_row(lease_id)  # heal a projection that fell behind its checkpoint
                return None
            raise
        prior = await self.store.lease(lease_id)
        row = self._row(values, values["request"], (prior or {}).get("parent_lease_id"))
        self._keep_heartbeat_expiry(row, prior)
        await self.store.upsert_lease(row)
        # A lease granted on, or leaving, a swap seat is activity there: the idle-unload clock must
        # see a lease that came and went between two ticks, not only what a tick happened to catch.
        seat = row.get("role") or (prior or {}).get("role")
        if seat in self.cfg.roles \
                and (row["status"] in ("granted", "recalling") or (prior or {}).get("status") in ("granted", "recalling")):
            self._mark_active(seat, self.now())
        # What happened (aborted / expired / cancelled), then where it ended up when that is a
        # terminal outcome (dead_lettered / released), so neither fact hides the other.
        names: list[str] = []
        if event["type"] == "abort":
            names.append("aborted")
        elif event["type"] == "expire":
            names.append("expired")
        elif event["type"] == "cancel":
            names.append("cancelled")
        # A heartbeat, a mark_yield or an extend_deadline keeps the status. Naming that status again
        # would emit a second "granted" (with a false waited_ms), "recalled" or "queued" row.
        if event["type"] not in _SILENT_RESUMES and (not names or row["status"] == "dead_letter"
                                             or (row["status"] == "released" and names != ["cancelled"])):
            outcome = _PUBLIC.get(row["status"])
            if outcome and outcome not in names:
                names.append(outcome)
        for name in names:
            await self._emit_row(name, row, prior=prior, reason=row.get("reason") or event.get("reason"))
        # Armed short-cap window (PR #4454 r3): remember durable holders H6-recalled so they can
        # re-acquire after abort (fresh request_id) instead of parking for the whole window.
        recall_reason = row.get("reason") or event.get("reason")
        if ("recalled" in names and recall_reason == BACKGROUND_MAX_HOLD
                and row.get("priority") == "system"
                and below_system_hold_floor(
                    self.cfg.defaults.system_max_hold_sec,
                    floor_sec=float(self.cfg.defaults.hold_clawback_grace_sec))
                and self.short_system_cap_armed
                and row.get("holder")):
            self._short_cap_recovery_holders.add(row["holder"])
        # Perception load (body-economy A0): once per transition -- one transition can emit two names
        # (expired+released) -- and only when the lease actually leaves a slot it held. granted_at is
        # never cleared, so a retry_wait lease being released must not count its old grant again.
        if (row.get("priority") == "perception" and prior and prior.get("granted_at")
                and prior.get("status") in ("granted", "recalling")
                and row["status"] not in ("granted", "recalling")):
            self.perception_load.record(self.now(), (self.now() - prior["granted_at"]).total_seconds())
        return row

    async def _sync_row(self, lease_id: str) -> dict | None:
        """The checkpoint is the truth for status/role/attempt; rewrite the projection row from it
        if they disagree (e.g. a crash between the graph commit and the row upsert). Exception:
        heartbeat-extended ``expires_at`` lives only on ``gpu_pool_leases`` and is preserved while
        the lease remains ``granted`` or ``recalling``."""
        snap = await self.graph.aget_state(self._thread(lease_id))
        values = snap.values or {}
        if not values:
            return None
        prior = await self.store.lease(lease_id)
        if prior is not None and prior["status"] == values["status"] and prior.get("role") == values.get("role"):
            return prior
        row = self._row(values, values["request"], (prior or {}).get("parent_lease_id"))
        self._keep_heartbeat_expiry(row, prior)
        await self.store.upsert_lease(row)
        logger.warning("gpu_pool_projection_healed lease=%s %s->%s", lease_id,
                       (prior or {}).get("status"), row["status"])
        return row

    @staticmethod
    def _keep_heartbeat_expiry(row: dict[str, Any], prior: dict[str, Any] | None) -> None:
        """Heartbeats advance expires_at on gpu_pool_leases without checkpointing LangGraph.
        A later transition that stays granted/recalling (recall, extend_deadline, or boot sync)
        must not overwrite that newer expiry with the stale grant-time expiry from the checkpoint."""
        if (row.get("status") in ("granted", "recalling") and not row.get("operator")
                and prior and prior.get("status") in ("granted", "recalling")
                and prior.get("expires_at") is not None):
            prior_exp = prior["expires_at"]
            row_exp = row.get("expires_at")
            if prior_exp.tzinfo is None:
                prior_exp = prior_exp.replace(tzinfo=timezone.utc)
            if row_exp is not None and row_exp.tzinfo is None:
                row_exp = row_exp.replace(tzinfo=timezone.utc)
            if row_exp is None or prior_exp > row_exp:
                row["expires_at"] = prior_exp

    def _row(self, values: dict, request: dict, parent_lease_id: str | None) -> dict[str, Any]:
        return {
            "lease_id": values["lease_id"], "request_id": request["request_id"],
            "holder": request.get("holder") or "unknown", "work_class": request["work_class"],
            "priority": request.get("priority", "system"), "kind": request.get("kind", "request"),
            "status": values["status"], "role": values.get("role"), "attempt": values.get("attempt", 1),
            "generation": values.get("generation", 0), "operator": bool(request.get("operator")),
            "min_ctx_tokens": int(request.get("min_ctx_tokens") or 0),
            "needs_vision": bool(request.get("needs_vision")),
            "retryable": bool(request.get("retryable")),
            "created_at": _ts(values["created_at"]), "queued_since": _ts(values.get("queued_since")),
            "granted_at": _ts(values.get("granted_at")), "recall_by": _ts(values.get("recall_by")),
            "not_before": _ts(values.get("not_before")), "deadline_at": _ts(request.get("deadline_at")),
            "expires_at": _ts(values.get("expires_at")),
            "turn_correlation_id": request.get("turn_correlation_id"),
            "parent_lease_id": parent_lease_id or request.get("parent_lease_id"),
            "hold_lease_id": request.get("hold_lease_id"),
            "reason": values.get("reason"), "updated_at": self.now(),
            "want_id": request.get("want_id"), "want_net": request.get("want_net"),
            "want_family": request.get("want_family"), "debug_session": request.get("debug_session"),
        }

    @staticmethod
    def _view(row: dict) -> LeaseView:
        return LeaseView(
            lease_id=row["lease_id"], work_class=row["work_class"], priority=row["priority"],
            status=row["status"], created_at=row["created_at"], role=row.get("role"),
            min_ctx_tokens=row.get("min_ctx_tokens") or 0, needs_vision=bool(row.get("needs_vision")),
            deadline_at=row.get("deadline_at"), recall_by=row.get("recall_by"),
            not_before=row.get("not_before"), queued_since=row.get("queued_since"),
            granted_at=row.get("granted_at"), expires_at=row.get("expires_at"),
            operator=bool(row.get("operator")), retryable=bool(row.get("retryable")),
            kind=row.get("kind") or "request", hold_lease_id=row.get("hold_lease_id"),
            reason=row.get("reason"), want_net=row.get("want_net"), want_family=row.get("want_family"),
            debug_session=row.get("debug_session"),
        )

    # --- replies ------------------------------------------------------------------------
    def grant_for(self, role: str, lease_id: str, generation: int) -> GpuLeaseGrantV1:
        disc = next((d for d in self.discovered if d.role == role), None)
        return GpuLeaseGrantV1(
            lease_id=lease_id, generation=max(1, generation), role=role,
            cards=list(self.cfg.roles[role].cards), url=self.cfg.url(role),
            profile_name=disc.profile_name if disc else None, model_file=disc.model_file if disc else None,
            ctx_per_slot=disc.ctx_per_slot if disc else None,
            # "{node}-worker-{role}": cortex-exec reads the node before "-worker" to attribute
            # reasoning_load (executor._normalize_served_by_to_node); any other shape loses it.
            served_by=f"{self.cfg.role_host(role)}-worker-{role}", backend=self.engine(role))

    async def _reply_for(self, row: dict) -> GpuLeaseReplyV1:
        status = row["status"]
        if status == "granted":
            return GpuLeaseReplyV1(status="granted", lease_id=row["lease_id"],
                                   grant=self.grant_for(row["role"], row["lease_id"], row["generation"]))
        if status == "recalling":
            # reason = why it is recalled; a durable run waits out an urgent_preempt (re-queued in place).
            return GpuLeaseReplyV1(status="recall", lease_id=row["lease_id"], recall_by=row["recall_by"],
                                   reason=row.get("reason"),
                                   grant=self.grant_for(row["role"], row["lease_id"], row["generation"]))
        if status in ("queued", "retry_wait"):
            return GpuLeaseReplyV1(status="queued", lease_id=row["lease_id"], position=await self._position(row),
                                   reason=row.get("reason"))
        if status == "backlogged":
            return GpuLeaseReplyV1(status="backlogged", lease_id=row["lease_id"], reason=row.get("reason"))
        if status == "released":
            return GpuLeaseReplyV1(status="ok", lease_id=row["lease_id"], reason=row.get("reason"))
        return GpuLeaseReplyV1(status="unavailable", lease_id=row["lease_id"], reason=row.get("reason") or status)

    async def _position(self, row: dict) -> int:
        """Place among the queued leases of the row's class, in the grant pass's own order (by value
        inside the background class when ``value_order`` is on)."""
        peers = [self._view(r) for r in await self.store.live_leases()
                 if r["status"] == "queued" and r["work_class"] == row["work_class"] and r["lease_id"] != row["lease_id"]]
        return queue_position(self.cfg, peers + [self._view(row)], row["lease_id"], self.now(), self.value_order,
                              self.operator_last) or 1

    # --- state + events ---------------------------------------------------------------
    async def snapshot(self, include_leases: bool = True, include_config: bool = False,
                       history_for: str | None = None) -> GpuPoolStateV1:
        rows = await self.store.live_leases()
        queue: dict[str, int] = {}
        backlog: dict[str, int] = {}
        for r in rows:
            if r["status"] == "queued":
                queue[r["work_class"]] = queue.get(r["work_class"], 0) + 1
            elif r["status"] == "backlogged":
                backlog[r["work_class"]] = backlog.get(r["work_class"], 0) + 1
        return GpuPoolStateV1(
            mode="enforce" if self.mode == "enforce" else "observe", config_digest=self.cfg.digest,
            host=self.cfg.host.name,
            cards=[GpuCardStateV1(card=c.card, vram_gb=self.cfg.cards[c.card].vram_gb,
                                  index=self.cfg.cards[c.card].index,
                                  host=self.cfg.card_host(c.card),
                                  lendable=self.cfg.cards[c.card].lendable, lent=c.lent,
                                  swapped_in=sorted(c.swapped_in), swap_state=c.swap_state,
                                  cooldown_until=c.cooldown_until, swap_role=c.swap_role,
                                  residency_until=c.residency_until, loaded_at=c.loaded_at,
                                  actuated_roles=sorted(r for r in self.actuated
                                                        if c.card in self.cfg.roles[r].cards),
                                  actuation=self._card_actuation(c)) for c in self.cards.values()],
            roles=self.discovered, unclaimed_servers=self.unclaimed,
            leases=[GpuLeaseRowV1(
                lease_id=r["lease_id"], request_id=r["request_id"], holder=r["holder"],
                work_class=r["work_class"], priority=r["priority"], kind=r["kind"], status=r["status"],
                role=r.get("role"), attempt=r.get("attempt", 1), created_at=r["created_at"],
                granted_at=r.get("granted_at"), recall_by=r.get("recall_by"),
                turn_correlation_id=r.get("turn_correlation_id"), generation=int(r.get("generation") or 0),
                hold_lease_id=r.get("hold_lease_id")) for r in rows] if include_leases else [],
            queue_depth=queue, backlog_depth=backlog, swap_guards=dict(self.guard_states),
            actuation_paused=self._paused_detail() if self.paused is not None else None,
            shed={**self.shed_board.view(self.now(), self.shed_enabled).as_dict(),
                  "orion_self_shed": self.orion_shed.health(),
                  "resting_classes": self._resting_classes(), "debug_sessions": self.debug.view()},
            config=self.cfg.model_dump(mode="json", by_alias=True, exclude={"digest"}) if include_config else None,
            config_yaml=self.cfg.source_text if include_config else None,
            history_lease_id=history_for,
            history=await self.history(history_for) if history_for else None)

    async def publish_state(self) -> None:
        self._last_state = self.now()
        if self.bus is None:
            return
        state = await self.snapshot()
        await self._publish(GPU_POOL_STATE_CHANNEL, GPU_POOL_STATE_KIND, state.model_dump(mode="json"), None)

    async def history(self, lease_id: str) -> list[dict[str, Any]]:
        """The walker's path: the lease's own history as its last checkpoint recorded it."""
        snap = await self.graph.aget_state(self._thread(lease_id))
        return list((snap.values or {}).get("history") or [])

    async def _emit_row(self, event: str, row: dict, *, prior: dict | None = None, reason: str | None = None) -> None:
        waited_ms = held_ms = None
        now = self.now()
        if event == "granted" and row.get("queued_since"):
            waited_ms = (now - row["queued_since"]).total_seconds() * 1000
        if event in ("released", "aborted", "expired", "retried") and prior and prior.get("granted_at"):
            held_ms = (now - prior["granted_at"]).total_seconds() * 1000
        detail: dict[str, Any] = {}
        if event == "granted" and row.get("role"):
            detail["grant"] = self.grant_for(row["role"], row["lease_id"], row["generation"]).model_dump(mode="json")
        if event == "recalled":
            detail["recall_by"] = row["recall_by"].isoformat() if row.get("recall_by") else None
        if event == "admitted":
            # Which hold this call works for, readable from gpu_pool_events alone (Orion's review of #4265,
            # round 2): a call inside a hold, or one that left it for the same turn (_turn_ceiling).
            if row.get("hold_lease_id"):
                detail["hold_lease_id"] = row["hold_lease_id"]
            detail.update(self._admit_detail.pop(row["lease_id"], {}))
        await self._emit(GpuPoolEventV1(
            event=event, lease_id=row["lease_id"], holder=row["holder"], work_class=row["work_class"],
            priority=row["priority"], role=row.get("role") or (prior or {}).get("role"),
            cards=list(self.cfg.roles[row["role"]].cards) if row.get("role") else [],
            turn_correlation_id=row.get("turn_correlation_id"), attempt=row.get("attempt"),
            waited_ms=waited_ms, held_ms=held_ms, reason=reason or row.get("reason"), detail=detail))
        if self.bus is not None:
            hop = f"gpu_pool:{row['work_class']}#{WAIT_HOP_LABEL}"
            if event == "granted" and waited_ms is not None:
                self.bus.record_hop_success(hop, waited_ms)
            elif event == "unavailable" and (reason or row.get("reason")) == "deadline":
                self.bus.record_hop_timeout(hop, None)

    async def _emit(self, event: GpuPoolEventV1) -> None:
        """Pool events travel on their OWN envelope correlation id (derived from ``event_id``), never
        the turn's. bus-mirror turns every shared envelope correlation_id into CAUSALLY_FOLLOWED_BY
        edges, so publishing on the turn's id put orion-gpu-pool inside turn causal chains (36 live
        pool edges on 2026-09-29, feeding bus_synaptic_prediction_error). Spec 2026-09-24-gpu-pool-design.md,
        "Transport-metric and reader impacts" item 1. No consumer reads the envelope correlation_id;
        the turn stays joinable through the payload's ``turn_correlation_id``."""
        if self.bus is None:
            return
        env = await self._publish(GPU_POOL_EVENT_CHANNEL, GPU_POOL_EVENT_KIND, event.model_dump(mode="json"),
                                  event_envelope_correlation(event))
        if self.event_stream is not None and env is not None:
            await self._stream_event(env)
        if event.event in _GRAMMAR_EVENTS:
            await self._grammar(event)

    async def _publish(self, channel: str, kind: str, payload: dict, corr: str | None) -> BaseEnvelope | None:
        t = time.monotonic()
        try:
            return await self._publish_inner(channel, kind, payload, corr)
        finally:
            self._phase("bus_publish", t)

    async def _publish_inner(self, channel: str, kind: str, payload: dict, corr: str | None) -> BaseEnvelope | None:
        """Returns the envelope (also when the publish failed, so the stream still gets it), or
        None when it could not even be built."""
        try:
            cid = uuid.UUID(str(corr)) if corr else uuid.uuid4()
        except ValueError:
            cid = uuid.uuid4()
        env = None
        try:
            env = BaseEnvelope(kind=kind, source=ServiceRef(name=self.service_name), correlation_id=cid,
                               payload=payload)
            await self.bus.publish(channel, env)
        except Exception:  # noqa: BLE001 -- telemetry must never break scheduling
            logger.warning("gpu_pool_publish_failed channel=%s", channel, exc_info=True)
        return env

    async def _stream_event(self, env: BaseEnvelope) -> None:
        """The durable copy (#3920): the same envelope the pub/sub publish carried, XADDed to the
        stream sql-writer reads through a consumer group. Written even when the publish failed.
        Best-effort like the publish: a Redis error is logged, never raised into scheduling."""
        t = time.monotonic()
        try:
            await self.event_stream(env)
        except Exception:  # noqa: BLE001 -- telemetry must never break scheduling
            logger.warning("gpu_pool_event_stream_failed event_id=%s",
                           (env.payload or {}).get("event_id"), exc_info=True)
        finally:
            self._phase("event_stream", t)

    async def _grammar(self, event: GpuPoolEventV1) -> None:
        """Lease facts land in grammar_events via sql-writer. Layer "capacity", never "transport":
        waiting in line is not transport. No reducer reads these until the metric gate (stage 6)."""
        try:
            from orion.grammar.publish import publish_grammar_event
            from orion.schemas.grammar import GrammarAtomV1, GrammarEventV1, GrammarProvenanceV1

            trace_id = f"gpu_pool.lease:{event.lease_id or event.role or 'pool'}"
            event_id = f"{trace_id}:{event.event_id[:12]}"
            dims = ["capacity", "gpu", event.work_class or "pool"]
            atom = GrammarAtomV1(
                atom_id=event_id, trace_id=trace_id, atom_type="observation",
                semantic_role=f"gpu_lease_{event.event}", layer="capacity", dimensions=dims,
                summary=(f"{event.event} class={event.work_class} role={event.role} "
                         f"waited_ms={event.waited_ms} reason={event.reason}"),
                text_value=event.role or event.work_class or "pool", confidence=1.0, salience=0.5,
                source_event_id=event.event_id)
            await publish_grammar_event(self.bus, GrammarEventV1(
                event_id=event_id, event_kind="atom_emitted", trace_id=trace_id,
                correlation_id=event.turn_correlation_id, emitted_at=event.generated_at, layer="capacity",
                dimensions=dims, atom=atom,
                provenance=GrammarProvenanceV1(source_service=self.service_name, source_component="lease_graph",
                                               source_event_id=event.event_id, source_trace_id=trace_id)),
                source_name=self.service_name, correlation_id=event_envelope_correlation(event))
        except Exception:  # noqa: BLE001
            logger.warning("gpu_pool_grammar_failed event=%s", event.event, exc_info=True)
