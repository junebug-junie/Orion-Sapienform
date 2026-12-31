"""The pool's only decision-maker: a pure function from (config, live roles, cards, leases, now)
to a list of decisions. No I/O, no clock, no randomness, so every rule in the spec is a unit
test and the eval can replay a day of traffic through it.

Rules implemented (numbers match docs/superpowers/specs/2026-09-24-gpu-pool-design.md):
  2  context and capability requirements are checked against the discovered model
  3  home first
  4  borrowing only along the YAML's class -> roles lists
  5  owners win on their own role: borrowers are never granted while an owner waits, and are
     recalled (grace, then abort) when an owner is starved
  6  queue order: priority, then oldest; inside the background class, by value when ``value`` is
     given (attention patch 3b, orion/gpu_pool/value_order.py). With ``operator_last`` (default on,
     GPU_POOL_OPERATOR_LAST), operator-class leases (``operator*``, evals) sort after every other
     background lease and are never moved ahead by value (2026-11-12 leased-evals design, C2)
  7  swap seats: load only when the evicted residents are idle; reclaimed by the residents'
     owners; cooldown; idle unload
  8  operator-only multi-card seats drain everything they evict
  9  lendable cards: non-owners only while lent; unlending recalls borrowers
  10 on_unavailable: wait / backlog / fail

Stage 4.3 (docs/superpowers/specs/2026-09-25-gpu-pool-stage4-durable-runs-and-actuation.md):
  H1 a hold (kind="hold") is placed like any lease and reserves one slot; a non-urgent hold is
     granted only while the role carries fewer than ``hold_cap`` holds -- urgent holds on the role
     count toward that (stage 7.3: roles.<r>.max_holds, default 1, clamped to the discovered slots,
     less roles.<r>.reserve_one_off_slots but never below one hold)
  H2 a child (hold_lease_id set) runs in its hold's slot: only on the hold's role, ahead of the
     role's queue, never behind its own run, never taking a second slot for the pair
  H3 interleave: while a hold has no child in flight, a lease of STRICTLY higher priority may use
     that slot (gaps are shared, Juniper 2026-09-25); equal/lower priority and other holds may not
     (except the borrowed role's owner, H7).
     Stage 7.3 gap pinning: a call using a gap is charged to ONE idle hold (rebuilt every tick from
     the active leases, ``_Ctx.charged``): the lowest-priority idle hold, then one whose run has no
     call waiting, then the most recently granted. Only the charged run waits for it; another idle
     run's next call gets its own slot at once. Without this one interloper on a 2-hold role stalled
     both runs
  H4 hold recall uses defaults.hold_clawback_grace_sec; a swap seat with max_hold_sec drains once
     it has been loaded that long, then unloads (today's DURABLE_RUNS_ELASTIC_MAX_BORROW_SEC)
  H5 a swap seat that drains only because background-priority owner work waits (every diffusion
     job today) recalls its holds with ``draining_background`` and defaults.background_drain_grace_sec,
     so the running node finishes instead of dying at hold_clawback_grace_sec (live 10-28..11-04: 81
     gpu2 turns killed for ~1 min images). If the seat later drains for anything else, the hold gets
     hold_clawback_grace_sec counted from its recall, then is aborted
  H6 a background-priority hold granted for defaults.background_max_hold_sec without a break is
     recalled (``background_max_hold``) with the normal hold grace, on any role and for any work
     class: a trial hold kept the agent lane 7 h on 2026-11-13 (#3391). Operator holds are exempt.
     A retryable hold is re-queued in its old place, as in H4, so it may be granted again at once
     when nothing of higher priority waits; a hold nobody retries is released. If another recall
     reason fires in the same tick (a drain), that reason and its grace win: the hold still leaves
  H7 owner shares a borrowed gap (2026-12-08, Juniper; defaults.owner_gap_wait_sec): on a role a hold
     BORROWS, an owner ONE-OFF call (kind "request", no hold_lease_id, its class owns the role) may
     use that hold's gap whatever its priority. Owner demand made only of such non-urgent one-off calls
     -- running, or waiting less than owner_gap_wait_sec on a role with a borrowing hold and no
     borrowing one-off -- does not recall the hold (rule 5 / owner_waiting). Once one has waited
     owner_gap_wait_sec it recalls as before. Owner holds, urgent owners, card_unlent and drains
     recall as before. Live 12-07..12-08: 22 round-up holds on the lent chat card recalled within
     seconds by ~10 s orion-mind calls. A waiting owner one-off also goes before the hold's next call
     (H2 exception), so it waits at most the call in flight, not a chain of them. owner_gap_wait_sec
     0/None is the rollback (old rule exactly)
  S1 a seat load is blocked -- reported as SwapBlocked, never silent -- by min residency after an
     unload, cooldown after a failed load, or a failing guard (thermal)
  S2 a card in "fault" grants nothing on any of its roles; a card mid-swap grants nothing on the
     seat or the roles it evicts

Urgent (docs/superpowers/specs/2026-09-28-urgent-curiosity-and-hardware-watch-design.md):
  U1 a waiting urgent lease that got no slot pauses one granted background (then system)
     durable-run hold on a role it could use: recall urgent_preempt with urgent_preempt_grace_sec;
     most recently granted first; never interactive, urgent, operator or request leases, and never
     the owner of a role the urgent lease only borrows (re-queued, the owner would win it back).
     A pause under way (recalling or re-queued for urgent_preempt or body_session, including a
     re-queued hold whose last call is still on the slot) on a slot the lease could take serves it
     first. Only urgent leases the cap has room for are owed a pause or count as waiting owners.
     An urgent owner reclaiming its own role pauses that role's pausable borrowing hold whatever
     its priority (system as well as background, even if a background hold elsewhere could be
     paused instead): that is its pause (urgent_preempt, short grace), not owner_waiting with the
     hold grace
  U2 the paused hold's abort re-queues it in place without spending an attempt (lease_graph); so does
     the abort of any other recalled retryable hold (H4 max_hold, owner reclaim, unlend, drain)
  U3 urgent holds are exempt from H1 (bounded by slots and urgent_max_concurrent) and skip a
     swap seat's after_wait_sec when no pause serves them (guards still apply). On a role it
     borrows, an urgent hold's gaps stay open to that role's owners (rule 5)
  urgent_max_concurrent caps active urgent leases; 0 is the rollback: urgent is background
  U4 shed (docs/superpowers/plans/2026-09-29-urgent-curiosity-plan-4-5-hardware-watch-and-shedding.md):
     ``shed`` maps a priority to the shed reason blocking it (orion/gpu_pool/shed.py decides which;
     only background/system are ever passed). A queued, backlogged or retrying lease of a shed
     priority gets no NEW grant and is reported as Shed(reason="shed:<name>"); it is not demand
     anywhere (no owner-waiting recall, no swap load, no seat drain, no wait/backlog/fail verdict)
     and keeps its place in line and its deadline. Running work is untouched: nothing is recalled,
     and a granted hold's own calls (children) are still granted. Decided on the lease's ORIGINAL
     priority, so the urgent rollback never makes urgent work sheddable.
     One-shot refusal (D3, docs/superpowers/specs/2026-10-06-thermal-controller-redesign-design.md):
     a ONE-SHOT request -- kind "request", no hold_lease_id, status "queued" at the start of the
     tick, and not a lease someone comes back for (its class is not on_unavailable "backlog" with
     retryable set; a non-retryable backlog lease already behaves like "wait", rule 10) -- is
     refused at once with Unavailable(reason="shed:<name>") instead of waiting out its deadline,
     so the caller's fallback runs now. Durable-run holds, backlog leases and retry_wait leases
     keep the Shed (wait) behavior above; a retry_wait lease is Requeue'd this tick and is not
     also refused, so one lease never gets two transitions in one tick

Stage 5 (docs/superpowers/specs/2026-09-29-gpu-pool-stage5-world-diffusion-generic-actuation.md):
  Z1 serialize_with: nothing is placed on a role while a lease (request, hold or child) is active on
     a role it serializes with, in either direction. No recall and no preemption across the pair:
     the waiting lease keeps its place in queue order (priority, then age) and its own deadline --
     a lease blocked only by the mutex reserves the partner role, so later leases are not granted
     there and the partner drains. A lease a free role would otherwise
     take is reported as Serialized(reason="serialized:<role>"), never silent

Rest mode (docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md):
  R1 ``resting``: roles whose host is powered down on purpose and that do not answer. A lease whose class has no other
     role is shed with reason ``shed:host_resting``, whatever its priority (U4's rules: a one-shot request is refused
     at once, work someone comes back for keeps its place). It does not age out or miss a deadline in the backlog: the
     wait was a decision. No seat on a resting host is loaded or unloaded. A resting host's role that still answers is
     not in ``resting`` and serves as before. A run's hold on a role that went to rest is recalled and queues again

Car session (docs/superpowers/specs/2026-12-18-body-session-gpu-yield.md):
  B1 ``body_session``: a live car session. Sheddable leases (background, system, starved) that are not
     operator and not a child are not granted. No sheddable non-operator lease, child included, misses
     a deadline while the session is live. A granted sheddable hold is recalled with reason
     body_session and urgent_preempt_grace_sec, then re-queued in place. Chat, interactive, urgent,
     perception and operator stay, and a child is still granted when its hold is. A child whose hold
     is not granted is ``hold_not_granted``, not ``deadline``. A spared hold or one-off is not demand:
     it does not drain a swap seat and it does not block a child. A queued, backlogged or retrying
     sheddable hold or one-off is marked once (YieldMark) so its reason is body_session. A child is
     not marked. False is the old behavior exactly. The session length is credited onto the deadline
     by the runtime when the session ends, not by this function.

Warm standby (2026-10-14, Juniper: "gpu2 should not sit idle while agent work exists"):
  W1 a swap seat with ``swap.standby: warm`` loads with no demand (SwapLoad reason="standby") once
     every role it evicts has no lease, none waiting, and none held for standby_after_idle_sec
     (CardLive.role_active_at; a clock not started blocks). Guards, cooldown and min_residency apply
     (SwapBlocked); so does any active shed (SwapBlocked "shed:<name>") and, after a failed standby
     load, standby_retry_after_fail_sec (SwapBlocked "standby_backoff"). Still settling is silent.
  W2 a loaded warm seat is never unloaded for idleness and never drained on the max_hold_sec clock;
     a resident's own demand drains and unloads it exactly as for any swap seat (rule 2 above)

Debug lane (2026-12-24, Juniper: a debug queue that is gated so Orion's work can never use it):
  G1 ``debug`` maps a role to the debug session open on it. A lease is placed there only when its own
     ``debug_session`` is that id, and a lease with a session is placed nowhere else. One equality, both ways
     (``_Ctx.debug_ok``). Owner and lent-card rules do not apply to it: the pool checked the key when it was admitted
  G2 on open, everything else on the role is recalled (``debug_session``, the normal grace) and nothing of the session
     starts until it has left. A debug lease is not a borrower: no owner, unlend, car session or max-hold clock recalls
     it. The session's own time limit does
  G3 on close, its leases and their calls are recalled (``debug_closed``, clawback_grace_sec) and its queued ones are
     refused. The runtime keeps the role mapped to a value no lease carries until the normal model is back
  G4 a test engine's context size never makes other work look too big (``_exceeds_class`` reads the last normal size)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Callable, Collection, Iterable, Mapping, Union

from orion.gpu_pool.config import PoolConfig, RoleSpec
from orion.gpu_pool.value_order import VALUE_PRIORITY, ValueOrderConfig, is_operator_class, sequence
from orion.physiology.scale import H6_HOLD_CAP_PRIORITIES, SHEDDABLE as PREEMPTIBLE
from orion.schemas.gpu_pool import BACKGROUND_MAX_HOLD as BACKGROUND_MAX_HOLD
from orion.schemas.gpu_pool import BODY_SESSION, URGENT_PREEMPT as PREEMPT

ACTIVE = ("granted", "recalling")
# The shed reason of a lease only a resting host could serve (rule R1). Readers know "shed:" as "not a failure".
HOST_RESTING = "host_resting"
URGENT = "urgent"
# H5 recall reason: a hold recalled from a seat that drains only for background owner demand.
BACKGROUND_DRAIN = "draining_background"
# H5 abort reason: that long grace cut back because the seat now drains for something else.
BACKGROUND_DRAIN_CUT = "background_drain_cut"
# G2/G3 recall reasons: the role went to a debug session / the session a lease belongs to is over.
DEBUG_SESSION = "debug_session"
DEBUG_CLOSED = "debug_closed"
# H6 reason: BACKGROUND_MAX_HOLD imported from orion.schemas.gpu_pool (re-exported above).


@dataclass(frozen=True)
class RoleLive:
    """What discovery knows about a role right now."""

    role: str
    healthy: bool                 # confirmed announcement + /props agree, or service /health ok
    slots: int = 0
    ctx_per_slot: int | None = None
    vision: bool | None = None


@dataclass
class CardLive:
    card: str
    lent: bool = False
    swapped_in: set[str] = field(default_factory=set)
    swap_state: str = "idle"      # idle | loading | unloading | fault
    cooldown_until: datetime | None = None   # set after a failed/refused load; blocks reload
    last_active_at: datetime | None = None   # last time a lease held a swap seat on this card
    swap_role: str | None = None             # the seat a loading/unloading/fault state is about
    residency_until: datetime | None = None  # after an unload, the evicted residents stay until this
    loaded_at: datetime | None = None        # when the seat on this card was loaded (max_hold_sec)
    # Last time a lease held each non-swap role on this card (diffusion, world on gpu2): a
    # warm-standby seat loads only once every role it evicts is standby_after_idle_sec quiet. A
    # role missing here = its clock has not started (the runtime starts every clock at boot):
    # no warm load, fail closed.
    role_active_at: dict[str, datetime] = field(default_factory=dict)
    # Runtime bookkeeping for the actuation engine; the scheduler reads neither.
    swap_generation: int = 0
    swap_action: dict | None = None


@dataclass(frozen=True)
class LeaseView:
    lease_id: str
    work_class: str
    priority: str
    status: str
    created_at: datetime
    role: str | None = None
    min_ctx_tokens: int = 0
    needs_vision: bool = False
    deadline_at: datetime | None = None
    recall_by: datetime | None = None
    not_before: datetime | None = None
    queued_since: datetime | None = None
    granted_at: datetime | None = None
    expires_at: datetime | None = None
    operator: bool = False
    retryable: bool = False   # someone will use a re-grant; otherwise "backlog" behaves like "wait"
    kind: str = "request"     # request | hold
    hold_lease_id: str | None = None   # set on a child: the hold whose slot it runs in
    reason: str | None = None          # the row's last transition reason (the recall reason while recalling)
    # Attention patch 3b: the body-economy decision this lease serves (None: no bid, i.e. upkeep).
    # Read only to order the background class (orion/gpu_pool/value_order.py).
    want_net: float | None = None
    want_family: str | None = None
    debug_session: str | None = None   # G1: the debug session this lease proved the key for; a child has its hold's


@dataclass(frozen=True)
class Grant:
    lease_id: str
    role: str


@dataclass(frozen=True)
class Recall:
    lease_id: str
    recall_by: datetime
    reason: str


@dataclass(frozen=True)
class Abort:
    lease_id: str
    reason: str = "recall_grace_exceeded"


@dataclass(frozen=True)
class Expire:
    lease_id: str
    reason: str = "heartbeat_lost"


@dataclass(frozen=True)
class Unavailable:
    lease_id: str
    reason: str


@dataclass(frozen=True)
class Backlog:
    lease_id: str
    reason: str


@dataclass(frozen=True)
class Requeue:
    lease_id: str
    reason: str


@dataclass(frozen=True)
class YieldMark:
    """Name a sheddable lease as waiting out a live car session. Once, not every tick."""

    lease_id: str
    reason: str = BODY_SESSION


@dataclass(frozen=True)
class DeadLetter:
    lease_id: str
    reason: str


@dataclass(frozen=True)
class SwapLoad:
    role: str
    reason: str


@dataclass(frozen=True)
class SwapUnload:
    role: str
    reason: str


@dataclass(frozen=True)
class SwapBlocked:
    """A load the demand justifies but a precondition refuses: min_residency, cooldown or
    guard:<name>. Reported (edge-triggered by the runtime), never actuated."""
    role: str
    reason: str
    detail: str | None = None


@dataclass(frozen=True)
class Serialized:
    """A queued lease a role could otherwise take right now, held back by ``serialize_with``
    (stage 5): ``reason`` is ``serialized:<role>`` naming the role whose active lease blocks it.
    Reported (edge-triggered by the runtime), never a lease transition: the lease stays queued."""
    lease_id: str
    role: str
    reason: str


@dataclass(frozen=True)
class Shed:
    """A lease a shed reason keeps waiting (U4): ``reason`` is ``shed:<name>``. Reported
    (edge-triggered by the runtime), never a lease transition: the lease stays where it is."""
    lease_id: str
    reason: str


@dataclass(frozen=True)
class Reordered:
    """Attention patch 3b: ``lease_id`` (a later background lease with a bid) was granted ``role`` this
    tick while ``jumped_lease_id`` -- earlier, another family, able to use that role -- still waits,
    because the value order served the higher-valued want first. Reported as one
    ``pool_queue_reordered`` event; never a lease transition (nothing is cancelled or refused)."""
    lease_id: str
    jumped_lease_id: str
    role: str
    net: float
    jumped_net: float | None
    family: str | None
    jumped_family: str | None


Decision = Union[Grant, Recall, Abort, Expire, Unavailable, Backlog, Requeue, DeadLetter, SwapLoad, SwapUnload,
                 SwapBlocked, Serialized, Shed, Reordered, YieldMark]


def _one_shot(cfg: PoolConfig, lease: LeaseView) -> bool:
    """D3: a lease nobody comes back for -- refused at once when shed instead of waiting.

    Status "queued" only: a retry_wait lease got Requeue this tick (and is retryable by definition),
    a backlogged one is a backlog lease. "backlog" counts only with ``retryable``: without it rule 10
    already treats the class as "wait" (the gateway's metacog/agent calls are this case)."""
    if lease.kind != "request" or lease.hold_lease_id is not None or lease.status != "queued":
        return False
    return not (cfg.classes[lease.work_class].on_unavailable == "backlog" and lease.retryable)


def hold_cap(cfg: PoolConfig, role: str, live: RoleLive | None) -> tuple[int, str | None]:
    """H1 (stage 7.3): how many holds ``role`` may carry before a non-urgent one waits (urgent holds
    count toward it and may stack past it, U3), and why it is below the
    configured ``max_holds`` (None when it is not). Bounded by the DISCOVERED slots: a profile that
    comes up with fewer slots than the YAML expects never gets more holds than it can run. A
    ``reserve_one_off_slots`` reserve is taken from the slots beyond the first hold only, so a 1-slot
    role always runs one. A role with no live slots takes no hold (it is not usable anyway)."""
    spec = cfg.roles[role]
    slots = live.slots if live is not None else 0
    if slots <= 0:
        return 0, "no_slots"
    cap, reason = spec.max_holds, None
    if slots < cap:
        cap, reason = slots, f"max_holds {spec.max_holds} > discovered slots {slots}"
    if spec.reserve_one_off_slots:
        room = max(1, slots - spec.reserve_one_off_slots)
        if room < cap:
            cap, reason = room, f"reserve_one_off_slots {spec.reserve_one_off_slots} of {slots} slots"
    return cap, reason


@dataclass
class _Ctx:
    cfg: PoolConfig
    roles: dict[str, RoleLive]
    cards: dict[str, CardLive]
    now: datetime
    used: dict[str, int]                  # active requests + children, per role
    holds: dict[str, list[LeaseView]]     # active holds, per role (urgent ones count toward hold_cap)
    busy_holds: set[str]                  # holds with a child in flight (the child sits in `used`)
    draining: set[str]
    operator_granted: set[str]
    # Stage 7.3 gap pinning: holds whose run has a call waiting this tick (charged last).
    wanting: set[str] = field(default_factory=set)
    # Seats draining this tick only for background-priority owner demand (H5).
    background_drain: set[str] = field(default_factory=set)
    # G1: role -> the debug session on it. ``debug_foreign``: those roles that still run something else.
    debug: Mapping[str, str] = field(default_factory=dict)
    debug_foreign: set[str] = field(default_factory=set)

    def debug_ok(self, lease: LeaseView, role: str) -> bool:
        """G1, both ways: a debug role takes only its own session, and a session's lease runs only there."""
        return lease.debug_session == self.debug.get(role)

    def charged(self, role: str) -> set[str]:
        """H3 gap pinning: the idle holds on ``role`` whose gap a one-off call is using right now.

        Rebuilt from active leases on every call, never stored: the slot count says how many idle
        holds are lent out (occupancy beyond the slots), not which -- so each lent gap is charged to
        the idle hold that loses least: one whose run has no call waiting, then the most recently
        granted (the urgent pause's victim order). One borrow charges one hold, so it stalls at most
        one run. At one slot and one hold this is exactly the old rule (``lent`` is capped by the
        active calls, so a seat whose probe failed -- slots 0 -- still shows its idle hold)."""
        live = self.roles.get(role)
        slots = live.slots if live else 0
        idle = [h for h in self.holds.get(role, []) if h.lease_id not in self.busy_holds]
        used = self.used.get(role, 0)
        # Only a call actually running can be in a gap: never charge more holds than active calls
        # (a failed probe reads slots 0, and an idle hold must still count as occupying its seat).
        lent = min(used, used + len(idle) - slots)
        if lent <= 0 or not idle:
            return set()
        rank = self.cfg.priority_rank
        # Lowest-priority hold first: any call allowed into some hold's gap (strictly higher priority
        # than that hold) is allowed into the lowest one's, so an urgent run is never charged for a
        # one-off it outranks. Then a run with no call waiting, then the most recently granted.
        # H7: at equal priority a borrowing hold whose gap the owner shares lends it first, so an owner
        # call in a gap never stalls the owner's own run (off: every hold ranks 1, the old order).
        on = bool(self.cfg.defaults.owner_gap_wait_sec)
        idle.sort(key=lambda h: (-rank(h.priority),
                                 0 if on and _gap_sharing(h) and not self.cfg.owns(h.work_class, role) else 1,
                                 h.lease_id in self.wanting,
                                 -(h.granted_at or h.created_at).timestamp(), h.lease_id))
        return {h.lease_id for h in idle[:lent]}

    def loaded(self, role: str) -> bool:
        spec = self.cfg.roles[role]
        if spec.swap is not None:
            return all(role in self.cards[c].swapped_in for c in spec.cards)
        return not self.evicted(role)

    def evicted(self, role: str) -> bool:
        for other, spec in self.cfg.roles.items():
            if spec.swap is None or other == role:
                continue
            if any(other in self.cards[c].swapped_in for c in spec.cards) and role in self.cfg.evicted_by(other):
                return True
        return False

    def swap_blocked(self, role: str) -> bool:
        """S2: a faulted card grants nothing; a card mid-swap grants nothing on the seat or on
        what it evicts (a mid-swap card with no recorded seat blocks everything on it)."""
        for c in self.cfg.roles[role].cards:
            card = self.cards[c]
            if card.swap_state == "fault":
                return True
            if card.swap_state in ("loading", "unloading"):
                seat = card.swap_role
                if seat is None or seat not in self.cfg.roles or role == seat \
                        or role in self.cfg.evicted_by(seat):
                    return True
        return False

    def usable(self, role: str) -> bool:
        live = self.roles.get(role)
        return bool(live and live.healthy and live.slots > 0 and self.loaded(role)
                    and not self.swap_blocked(role))

    def idle_holds(self, role: str) -> list[LeaseView]:
        """Holds whose slot is empty right now: no child in flight and no one-off in their gap."""
        charged = self.charged(role)
        return [h for h in self.holds.get(role, [])
                if h.lease_id not in self.busy_holds and h.lease_id not in charged]

    def occupancy(self, role: str) -> int:
        """Slots taken, counting a hold with no child in flight as holding its one slot."""
        return self.used.get(role, 0) + len(self.idle_holds(role))

    def free_for(self, lease: LeaseView, role: str) -> int:
        """H1-H3: free slots on ``role`` as ``lease`` sees them."""
        if lease.kind == "hold" and lease.priority != URGENT and lease.debug_session is None \
                and len(self.holds.get(role, [])) >= hold_cap(self.cfg, role, self.roles.get(role))[0]:
            return 0  # H1: the role's hold limit (U3: urgent holds stack, bounded by slots)
        live = self.roles.get(role)
        n = (live.slots if live else 0) - self.used.get(role, 0)
        rank = self.cfg.priority_rank
        owns = self.cfg.owns
        for hold in self.idle_holds(role):
            if lease.hold_lease_id == hold.lease_id:
                continue  # a child runs in its own hold's slot
            if lease.kind != "hold" and lease.hold_lease_id is None:
                if rank(lease.priority) < rank(hold.priority):
                    continue  # strictly higher priority may use the gap between the run's calls
                borrowed = owns(lease.work_class, role) and not owns(hold.work_class, role)
                if borrowed and (hold.priority == URGENT
                                 or (self.cfg.defaults.owner_gap_wait_sec and _gap_sharing(hold))):
                    # rule 5: an urgent borrower never outranks the role's owners; H7: with
                    # owner_gap_wait_sec on, no borrower does in its gap
                    continue
            n -= 1
        return n

    def fits(self, lease: LeaseView, role: str) -> bool:
        spec = self.cfg.roles[role]
        if spec.operator_only and not lease.operator:
            return False
        if role in self.draining or not self.debug_ok(lease, role):
            return False
        if lease.debug_session is None and not self.cfg.owns(lease.work_class, role):
            for card in self.cfg.lendable_cards(role):
                if not self.cards[card].lent:
                    return False
        live = self.roles.get(role)
        if live is None:
            return False
        if lease.min_ctx_tokens and spec.kind == "llm":
            if live.ctx_per_slot is None or live.ctx_per_slot < lease.min_ctx_tokens:
                return False
        if lease.needs_vision and not live.vision:
            return False
        return True

    def fits_for_load(self, lease: LeaseView, role: str, seen_ctx: dict[str, int]) -> bool | None:
        """``fits`` for the LOAD decision only: an unloaded seat reports no live context, so its
        expected context is the last one seen there. None = cannot tell (never seen): the caller
        reports that instead of staying silent. Placement still uses live context alone."""
        spec = self.cfg.roles[role]
        live = self.roles.get(role)
        if live is None:
            return False
        if lease.min_ctx_tokens and spec.kind == "llm":
            expected = live.ctx_per_slot or seen_ctx.get(role)
            if expected is None:
                probe = RoleLive(role, live.healthy, live.slots, None, live.vision)
                return None if self._fits_ignoring_ctx(lease, role, probe) else False
            live = RoleLive(role, live.healthy, live.slots, expected, live.vision)
        return self._fits_ignoring_ctx(lease, role, live) and (
            not lease.min_ctx_tokens or spec.kind != "llm" or live.ctx_per_slot >= lease.min_ctx_tokens)

    def _fits_ignoring_ctx(self, lease: LeaseView, role: str, live: RoleLive) -> bool:
        spec = self.cfg.roles[role]
        if spec.operator_only and not lease.operator:
            return False
        if role in self.draining or not self.debug_ok(lease, role):
            return False
        if lease.debug_session is None and not self.cfg.owns(lease.work_class, role):
            for card in self.cfg.lendable_cards(role):
                if not self.cards[card].lent:
                    return False
        if lease.needs_vision and not live.vision:
            return False
        return True

    def serialized_by(self, role: str) -> str | None:
        """The ``serialize_with`` partner (either direction) with an active lease, or None. Reads
        ``used``/``holds``, which this tick's grants update, so two partners are never both granted
        in one tick."""
        for other in self.cfg.serialized_with(role):
            if self.used.get(other) or self.holds.get(other):
                return other
        return None

    def placeable(self, lease: LeaseView, role: str) -> bool:
        return self.usable(role) and self.fits(lease, role) and self.serialized_by(role) is None \
            and not (lease.debug_session is not None and role in self.debug_foreign)   # G2


def _operator_last_rank(lease: LeaseView, operator_last: bool) -> int:
    """1 for an operator-class lease at background priority (it waits behind all of Orion's own
    background work), else 0. Higher priorities are never touched: an operator route is always
    background (config/gpu_pool.yaml), and a hand-pressed operator hold (control verb ``hold``,
    interactive) keeps its place."""
    return 1 if operator_last and lease.priority == VALUE_PRIORITY and is_operator_class(lease.work_class) else 0


def _order(cfg: PoolConfig, leases: Iterable[LeaseView], now: datetime | None = None,
           value: ValueOrderConfig | None = None, operator_last: bool = True) -> list[LeaseView]:
    """Queue order: priority, then oldest. With ``value`` enabled, the background block alone is
    re-sequenced by ``value_order.sequence`` (every other class keeps arrival order). With
    ``operator_last``, operator-class background leases come after every other background lease;
    they are their own work classes, so the value pass below never moves them ahead."""
    base = sorted(leases, key=lambda l: (cfg.priority_rank(l.priority), _operator_last_rank(l, operator_last),
                                         l.created_at, l.lease_id))
    if value is None or not value.enabled or now is None:
        return base
    # One work class at a time: leases of different classes wait for different seats, so an upkeep
    # call of one class must not freeze the value order of another (review finding 1).
    by_class: dict[str, list[LeaseView]] = {}
    for l in base:
        if l.priority == VALUE_PRIORITY:
            by_class.setdefault(l.work_class, []).append(l)
    if not any(len(g) > 1 for g in by_class.values()):
        return base
    seqs = {wc: iter(sequence(g, now, net=lambda l: l.want_net, family=lambda l: l.want_family,
                              arrived=lambda l: l.created_at, aging_per_h=value.aging_per_h, margin=value.margin))
            for wc, g in by_class.items()}
    # Each class keeps the slots its leases held in arrival order; inside them, value order.
    return [next(seqs[l.work_class]) if l.priority == VALUE_PRIORITY else l for l in base]


def queue_position(cfg: PoolConfig, leases: Iterable[LeaseView], lease_id: str, now: datetime,
                   value: ValueOrderConfig | None = None, operator_last: bool = True) -> int:
    """1-based place of ``lease_id`` among ``leases`` (the queued leases of its class), in the same
    order the grant pass uses. 0 when it is not among them."""
    for i, l in enumerate(_order(cfg, leases, now, value, operator_last), start=1):
        if l.lease_id == lease_id:
            return i
    return 0


def waits_on_rest(cfg: PoolConfig, work_class: str, resting: Collection[str], ctx: "_Ctx",
                  fits: Callable[[str], bool] = lambda role: True) -> bool:
    """R1: can only a resting host serve this class? A role on an awake host counts when its card may be used (the
    class owns it or it is lent) and it answers or is a seat that can come back to its card. One that is simply off
    serves nobody, so it does not keep work waiting. ``fits``: what one lease needs beyond its class."""
    def serves(role: str) -> bool:
        live = ctx.roles.get(role)
        allowed = cfg.owns(work_class, role) or all(ctx.cards[c].lent for c in cfg.lendable_cards(role))
        return role not in resting and allowed and fits(role) \
            and (bool(live and live.healthy) or not ctx.loaded(role) or ctx.swap_blocked(role))
    roles = cfg.classes[work_class].roles
    return any(r in resting for r in roles) and not any(serves(r) for r in roles)


def resting_classes(cfg: PoolConfig, roles: dict[str, RoleLive], cards: dict[str, CardLive], now: datetime,
                    resting: Collection[str]) -> list[str]:
    """The work classes nothing can serve until a host wakes."""
    ctx = _Ctx(cfg, roles, cards, now, {}, {}, set(), set(), set())
    return sorted(name for name in cfg.classes if waits_on_rest(cfg, name, resting, ctx))


def schedule(
    cfg: PoolConfig,
    roles: dict[str, RoleLive],
    cards: dict[str, CardLive],
    leases: list[LeaseView],
    now: datetime,
    seen_ctx: dict[str, int] | None = None,
    guards: dict[str, str | None] | None = None,
    shed: Mapping[str, str] | None = None,
    frozen: Collection[str] | None = None,
    value: ValueOrderConfig | None = None,
    operator_last: bool = True,
    resting: Collection[str] | None = None,
    body_session: bool = False,
    debug: Mapping[str, str] | None = None,
) -> list[Decision]:
    """``seen_ctx``: each role's last-seen per-slot context, kept by the caller across restarts of
    the role. Used ONLY to decide "too big for this class" -- a briefly-down big role must not make
    its class look small. Placement, swaps and serviceability use live ``roles`` alone.

    ``guards``: swap-guard name -> None when clear, else why it fails (a guard the caller could not
    read must be passed as failing, e.g. "unavailable"). A name missing from a dict fails closed.
    ``None`` means the caller evaluates no guards at all (pure tests, the replay eval).

    ``shed``: priority -> shed reason name (U4). None or empty = nothing shed.

    ``frozen``: swap seats whose load/unload cannot happen right now (stage 5.7: the operator paused
    actuation). A swap seat with no ``launch`` block is always frozen (nothing can load it). A frozen
    seat is never drained -- not for an owner reclaim, not at max_hold_sec, and an operator lease on
    it never drains its residents -- because a drain only exists to empty a card for a swap, and a
    swap that cannot happen would leave the card serving nobody. Swap decisions are still returned,
    so the caller can report them.

    ``value``: attention patch 3b. Enabled: the background class is granted by value
    (orion/gpu_pool/value_order.py), and each grant that served a later want before an earlier one is
    reported as ``Reordered``. None or disabled: arrival order, exactly as before.

    ``operator_last``: operator-class background leases (evals) queue after every other background
    lease (rule 6). False: plain arrival order for them too (the rollback, GPU_POOL_OPERATOR_LAST).

    ``body_session``: a live car session (B1). False grants the same leases as omitting it.
    The value-order probe is also given ``resting``, so a Reordered note can name a resting host
    that the probe used to ignore. That note is not a grant.

    ``debug``: role -> the debug session on it (G1). None or empty = no debug lane is open."""
    d = cfg.defaults
    debug = dict(debug or {})
    # G4: other work is measured against the role's last normal size (seen_ctx), not the test engine's.
    normal_roles = {r: replace(v, ctx_per_slot=None) if r in debug else v for r, v in roles.items()}
    out: list[Decision] = []
    # B1 uses the original priority, same as U4: the urgent rollback must not make urgent sheddable.
    original_priority = {l.lease_id: l.priority for l in leases}
    # U4, on the ORIGINAL priority (before the urgent rollback below rewrites urgent to background).
    shed_of = {l.lease_id: shed[l.priority] for l in leases
               if shed and l.hold_lease_id is None and l.priority in shed
               and l.status in ("queued", "backlogged", "retry_wait")}
    if d.urgent_max_concurrent <= 0:
        # Rollback switch: urgent behaves exactly like background (no pause, no stacking).
        leases = [replace(l, priority="background") if l.priority == URGENT else l for l in leases]

    active_now = [l for l in leases if l.status in ACTIVE and l.role
                  and not (l.expires_at is not None and l.expires_at <= now)]
    used: dict[str, int] = {}
    holds: dict[str, list[LeaseView]] = {}
    for lease in active_now:
        if lease.kind == "hold":
            holds.setdefault(lease.role, []).append(lease)
        else:
            used[lease.role] = used.get(lease.role, 0) + 1
    hold_by_id = {h.lease_id: h for hs in holds.values() for h in hs}
    # A child only fills its hold's slot when both sit on the same role (a re-granted hold may
    # have moved while an old child finishes elsewhere; that child then just counts as used).
    busy = {l.hold_lease_id for l in active_now
            if l.hold_lease_id in hold_by_id and hold_by_id[l.hold_lease_id].role == l.role}

    ctx = _Ctx(cfg, roles, cards, now, used, holds, busy, set(), set(), debug=debug,
               debug_foreign={l.role for l in active_now if l.role in debug and l.debug_session != debug[l.role]})
    # R1: nothing else can serve these until a host wakes.
    resting = frozenset(resting or ())
    resting_held = {l.lease_id for l in leases
                    if resting and l.hold_lease_id is None and l.status in ("queued", "backlogged", "retry_wait")
                    and waits_on_rest(cfg, l.work_class, resting, ctx,
                                      lambda r, l=l: ctx.fits_for_load(l, r, seen_ctx or {}) is not False)}
    shed_of.update({lease_id: HOST_RESTING for lease_id in resting_held})
    rank = cfg.priority_rank

    def _sheddable(lease: LeaseView) -> bool:
        """A sheddable non-operator lease during a live session, child included."""
        return bool(body_session) and not lease.operator and lease.debug_session is None \
            and original_priority.get(lease.lease_id, lease.priority) in PREEMPTIBLE

    def _spared(lease: LeaseView) -> bool:
        """B1: a sheddable non-operator hold or one-off steps aside. A child does not.

        Placement, demand and YieldMark stay on holds and one-offs. Recall is its own pass.
        A child whose hold is granted this tick is still granted. A child whose hold is not
        granted is still ``hold_not_granted``.
        """
        return _sheddable(lease) and lease.hold_lease_id is None

    def deadline_hit(lease: LeaseView) -> str | None:
        """Why this lease has missed its deadline, or None.

        A sheddable non-operator lease does not miss one during the session, child included.
        """
        if lease.deadline_at is None or lease.deadline_at > now or _sheddable(lease):
            return None
        if lease.lease_id in resting_held:
            return f"shed:{HOST_RESTING}"
        return "deadline"

    # --- 1. timeouts that need no placement -----------------------------------------
    queued: list[LeaseView] = []
    children: list[LeaseView] = []
    backlogged: list[LeaseView] = []
    expiring: set[str] = set()   # expired this tick: no later step may act on them as granted
    for lease in leases:
        if lease.debug_session is not None and lease.hold_lease_id is None and lease.status in ("queued", "retry_wait") \
                and lease.debug_session not in debug.values():
            out.append(Unavailable(lease.lease_id, DEBUG_CLOSED))   # G3: its session is over
            continue
        if lease.hold_lease_id in hold_by_id and hold_by_id[lease.hold_lease_id].role in resting \
                and lease.status in ("queued", "retry_wait"):
            # R1: a run's own call to a role that went to rest. Its hold is recalled below and waits for the wake.
            out.append(Unavailable(lease.lease_id, f"shed:{HOST_RESTING}"))
            continue
        if lease.status == "retry_wait":
            why = deadline_hit(lease)
            if why is not None:
                out.append(Unavailable(lease.lease_id, why))
            elif lease.hold_lease_id is not None and lease.hold_lease_id not in hold_by_id:
                out.append(Unavailable(lease.lease_id, "hold_not_granted"))   # never re-queue for a gone run
            elif lease.not_before is None or lease.not_before <= now:
                out.append(Requeue(lease.lease_id, "retry_due"))
                (children if lease.hold_lease_id else queued).append(lease)
            continue
        if lease.status == "queued" and lease.hold_lease_id is not None:
            why = deadline_hit(lease)
            if why is not None:
                out.append(Unavailable(lease.lease_id, why))
            elif lease.hold_lease_id not in hold_by_id:
                out.append(Unavailable(lease.lease_id, "hold_not_granted"))
            else:
                children.append(lease)
            continue
        if lease.status == "queued":
            too_big = _exceeds_class(cfg, roles if lease.debug_session else normal_roles, lease, seen_ctx or {})
            why = deadline_hit(lease)
            if why is not None:
                out.append(Unavailable(lease.lease_id, why))
            elif too_big is not None:
                # No card this class can use has a slot that big: say so now, naming the biggest,
                # instead of queueing until the deadline for a placement that can never happen.
                out.append(Unavailable(lease.lease_id, f"min_ctx_exceeds_class:{too_big}"))
            else:
                queued.append(lease)
        elif lease.status == "backlogged":
            # U4: a shed lease still ages out here -- deadlines apply under shed by design (plan
            # 2026-09-29 "Deadlines still apply"); only a very long cooling incident reaches it.
            if lease.lease_id not in resting_held \
                    and (now - lease.created_at).total_seconds() >= d.backlog_max_age_sec:
                out.append(DeadLetter(lease.lease_id, "backlog_max_age"))
            else:
                backlogged.append(lease)
        elif lease.status == "recalling" and lease.recall_by is not None and lease.recall_by <= now:
            out.append(Abort(lease.lease_id, lease.reason) if lease.reason in (PREEMPT, BODY_SESSION, DEBUG_SESSION)
                       else Abort(lease.lease_id))
        elif lease.status in ACTIVE and lease.expires_at is not None and lease.expires_at <= now:
            out.append(Expire(lease.lease_id))
            expiring.add(lease.lease_id)

    ctx.wanting = {c.hold_lease_id for c in children}

    # --- 2. what is draining this tick (no new grants there) -------------------------
    swap_roles = [r for r, spec in cfg.roles.items() if spec.swap is not None]
    frozen_seats = set(frozen or ()) | {r for r in swap_roles if cfg.roles[r].launch is None}
    max_held: set[str] = set()
    operator_drain: set[str] = set()
    for seat in swap_roles:
        spec = cfg.roles[seat]
        if seat in frozen_seats:
            continue
        if ctx.loaded(seat):
            # A resident owner that could actually run there wants its card back: the seat drains.
            # B1: a spared waiter is not demand. It must not drain this seat out from under
            # urgent, perception, or operator work that is staying.
            demand = [q for q in queued + backlogged if q.lease_id not in shed_of and not _spared(q)
                      and any(ctx.cfg.owns(q.work_class, ev) and ctx.fits(q, ev)
                              for ev in cfg.evicted_by(seat))]
            if not spec.operator_only and demand:
                ctx.draining.add(seat)
                # H5: only background owners waiting -> running holds get the long grace.
                if all(q.priority == "background" for q in demand):
                    ctx.background_drain.add(seat)
            # H4: a seat loaded for max_hold_sec gives its card back (loaded_at is only set when
            # the pool itself loaded or adopted the seat, never by observation alone).
            # A warm-standby seat gives its card back on a resident's demand (above), not on a
            # clock: a max_hold drain with nobody waiting would only unload and re-warm it.
            loaded_at = [cards[c].loaded_at for c in spec.cards if cards[c].loaded_at]
            if not spec.operator_only and spec.max_hold_sec and loaded_at and not _warm(spec) \
                    and (now - min(loaded_at)).total_seconds() >= spec.max_hold_sec:
                ctx.draining.add(seat)
                max_held.add(seat)
        elif spec.operator_only and any(q.work_class in spec.owner and q.operator and q.lease_id not in shed_of
                                        for q in queued):
            # An operator is taking the cards: everything the seat evicts drains.
            ctx.draining.update(cfg.evicted_by(seat))
            operator_drain.update(cfg.evicted_by(seat))
    # H5 holds only while background demand is the seat's sole reason to drain.
    ctx.background_drain -= max_held | operator_drain

    # Backlogged work that something can serve again rejoins the queue in its original place.
    still_backlogged: list[LeaseView] = []
    for lease in backlogged:
        if any(ctx.placeable(lease, r) for r in cfg.classes[lease.work_class].roles):
            out.append(Requeue(lease.lease_id, "role_available"))
            queued.append(lease)
        else:
            still_backlogged.append(lease)
    backlogged = still_backlogged

    # U4: shed leases leave the placement pass entirely -- reported, never granted, never demand.
    # D3: a one-shot request is refused now (its caller falls back at once); the rest wait.
    for lease in _order(cfg, [l for l in queued if l.lease_id in shed_of], operator_last=operator_last):
        if _one_shot(cfg, lease):
            out.append(Unavailable(lease.lease_id, f"shed:{shed_of[lease.lease_id]}"))
        else:
            out.append(Shed(lease.lease_id, f"shed:{shed_of[lease.lease_id]}"))
    queued = [l for l in queued if l.lease_id not in shed_of]
    backlogged = [l for l in backlogged if l.lease_id not in shed_of]

    # --- 3. grants: a run's own calls first, then owners on their own roles, then the rest
    order = _order(cfg, queued, now, value, operator_last)
    # B1: sheddable work is not placed and is not demand. The child loop below still grants a
    # call whose hold is granted this tick, so the node in flight can finish inside the grace.
    if body_session:
        order = [lease for lease in order if not _spared(lease)]
    granted: set[str] = set()
    granted_role: dict[str, str] = {}
    urgent_n = [sum(1 for l in active_now if l.hold_lease_id is None and l.priority == URGENT)]

    def capped(lease: LeaseView) -> bool:
        return lease.priority == URGENT and urgent_n[0] >= d.urgent_max_concurrent

    # Z1 queue order: a lease a role would take now but for serialize_with reserves the blocking
    # partner(s): no LATER lease in queue order is granted there, so a stream of overlapping calls
    # on one side cannot starve an older waiter on the other. role -> the role that reserved it.
    serial_reserved: dict[str, str] = {}

    def serial_blocked(lease: LeaseView, role: str) -> bool:
        """``lease`` could take ``role`` now except for serialize_with (Z1)."""
        return ctx.serialized_by(role) is not None and ctx.usable(role) and ctx.fits(lease, role) \
            and ctx.free_for(lease, role) > 0

    def reserve_partners(lease: LeaseView, roles: Iterable[str]) -> None:
        if capped(lease):
            return
        for role in roles:
            if serial_blocked(lease, role):
                for partner in cfg.serialized_with(role):
                    if ctx.used.get(partner) or ctx.holds.get(partner):
                        serial_reserved.setdefault(partner, role)

    def grant(lease: LeaseView, role: str) -> None:
        out.append(Grant(lease.lease_id, role))
        granted.add(lease.lease_id)
        granted_role[lease.lease_id] = role
        if lease.priority == URGENT and lease.hold_lease_id is None:
            urgent_n[0] += 1
        if lease.kind == "hold":
            holds.setdefault(role, []).append(lease)
            hold_by_id[lease.lease_id] = lease
        else:
            used[role] = used.get(role, 0) + 1
            if lease.hold_lease_id is not None:
                busy.add(lease.hold_lease_id)

    # H2: a child jumps its role's queue and needs only its hold's slot. Not `fits`: a recalled or
    # draining hold still finishes its current node inside the grace, and that needs its calls.
    # One slot per hold: while one of its calls is in flight the next waits for it, and never takes
    # a second slot ahead of the role's queue.
    # H7: a waiting owner one-off goes before the next call of a hold borrowing its role, so it waits
    # at most the call already in flight, not a chain of them. One run's call per waiting owner call
    # steps back, and a call that has itself waited owner_gap_wait_sec goes (no unbounded run stall).
    owner_queue: dict[str, int] = {}
    if d.owner_gap_wait_sec:
        # order, not queued: a spared owner one-off is not in order, so it does not block a child.
        # With the yield off, order is the same leases as queued, only re-ranked, and this loop
        # counts them. Rank does not change which child steps back.
        for q in order:
            if q.kind == "request" and q.hold_lease_id is None and not capped(q):
                role = next((r for r in cfg.classes[q.work_class].roles if cfg.owns(q.work_class, r)
                             and ctx.placeable(q, r) and ctx.free_for(q, r) > 0), None)
                if role is not None:
                    owner_queue[role] = owner_queue.get(role, 0) + 1

    def owner_first(child: LeaseView, hold: LeaseView) -> bool:
        if not owner_queue.get(hold.role) or not _gap_sharing(hold) or cfg.owns(hold.work_class, hold.role) \
                or (now - (child.queued_since or child.created_at)).total_seconds() >= d.owner_gap_wait_sec:
            return False
        owner_queue[hold.role] -= 1
        return True

    for lease in sorted(children, key=lambda l: (l.created_at, l.lease_id)):
        hold = hold_by_id.get(lease.hold_lease_id)
        if hold is None or lease.hold_lease_id in busy or owner_first(lease, hold):
            continue
        if ctx.usable(hold.role) and ctx.free_for(lease, hold.role) > 0:
            grant(lease, hold.role)

    # Roles whose owner already has work running there: a hold must not borrow them only to be
    # recalled on the next tick (the owner-demand recall below).
    owner_active = {l.role for l in active_now if l.hold_lease_id is None and cfg.owns(l.work_class, l.role)}

    for lease in order:
        if capped(lease):
            continue
        own = [r for r in cfg.classes[lease.work_class].roles if cfg.owns(lease.work_class, r)]
        for role in own:
            if role not in serial_reserved and ctx.placeable(lease, role) and ctx.free_for(lease, role) > 0:
                grant(lease, role)
                break
        else:
            reserve_partners(lease, own)

    def admitted_urgent() -> list[LeaseView]:
        """The waiting urgent leases the cap still has room for, in queue order. Only these are owed
        a slot: one past the cap is not a waiting owner and pauses nothing."""
        room = max(0, d.urgent_max_concurrent - urgent_n[0])
        return [q for q in order if q.priority == URGENT and q.lease_id not in granted
                and q.hold_lease_id is None][:room]

    admitted = {q.lease_id for q in admitted_urgent()}

    def owners_waiting(role: str) -> list[LeaseView]:
        # usable+fits, not placeable: an owner held back only by serialize_with (Z1) still waits for
        # its role, so no borrower may slip in ahead of it.
        return [q for q in order if q.lease_id not in granted
                and (q.priority != URGENT or q.lease_id in admitted)
                and cfg.owns(q.work_class, role) and ctx.usable(role) and ctx.fits(q, role)]

    for lease in order:
        if lease.lease_id in granted or capped(lease):
            continue
        for role in cfg.classes[lease.work_class].roles:
            if role in serial_reserved or not ctx.placeable(lease, role) or ctx.free_for(lease, role) <= 0:
                if role not in serial_reserved and (cfg.owns(lease.work_class, role) or not owners_waiting(role)):
                    reserve_partners(lease, [role])
                continue
            if not cfg.owns(lease.work_class, role) and owners_waiting(role):
                continue
            if lease.kind == "hold" and not cfg.owns(lease.work_class, role) and (
                    role in owner_active or any(granted_role.get(q.lease_id) == role
                                                and cfg.owns(q.work_class, role) for q in order)):
                continue
            grant(lease, role)
            break

    # serialize_with: say why a lease that a free role would otherwise take is still waiting --
    # blocked by an active partner, or by a role reserved for an older waiter on the other side.
    # Not for a lease the urgent cap holds back, nor on a borrowed role whose owners come first.
    for lease in order:
        if lease.lease_id in granted or capped(lease):
            continue
        for role in cfg.classes[lease.work_class].roles:
            if not cfg.owns(lease.work_class, role) and owners_waiting(role):
                continue
            blocker = ctx.serialized_by(role)
            if blocker is None and role in serial_reserved and ctx.usable(role) and ctx.fits(lease, role) \
                    and ctx.free_for(lease, role) > 0:
                blocker = serial_reserved[role]
            elif blocker is not None and not serial_blocked(lease, role):
                blocker = None
            if blocker is not None:
                out.append(Serialized(lease.lease_id, role, f"serialized:{blocker}"))
                break

    # Attention patch 3b: name each grant the value order decided. Exact, not a guess: the same tick
    # is scheduled again in arrival order (pure, so this is safe), and a pair is reported only when
    # arrival order would have granted the earlier lease that role and the value order gave it to a
    # later lease with a bid instead (review finding 2: owner precedence, hold caps and
    # serialize_with are then already accounted for). Runs only on a tick that granted a background
    # lease with a bid -- a rare event, not every tick.
    if value is not None and value.enabled and any(
            l.priority == VALUE_PRIORITY and l.want_net is not None for l in order if l.lease_id in granted_role):
        arrival = {d_.lease_id: d_.role for d_ in schedule(cfg, roles, cards, leases, now, seen_ctx=seen_ctx,
                                                           guards=guards, shed=shed, frozen=frozen, value=None,
                                                           operator_last=operator_last, resting=resting,
                                                           body_session=body_session, debug=debug)
                   if isinstance(d_, Grant)}
        by_id = {l.lease_id: l for l in queued}
        displaced = [by_id[lid] for lid, r in arrival.items()
                     if lid in by_id and lid not in granted_role and by_id[lid].priority == VALUE_PRIORITY]
        for lease in order:
            role = granted_role.get(lease.lease_id)
            if role is None or lease.priority != VALUE_PRIORITY or lease.want_net is None or lease.lease_id in arrival:
                continue
            jumped = min((q for q in displaced if arrival[q.lease_id] == role and q.created_at < lease.created_at),
                         key=lambda q: (q.created_at, q.lease_id), default=None)
            if jumped is not None:
                displaced.remove(jumped)
                out.append(Reordered(lease.lease_id, jumped.lease_id, role, lease.want_net, jumped.want_net,
                                     lease.want_family, jumped.want_family))

    # --- 4. recalls ------------------------------------------------------------------
    recalled: set[str] = set()
    # A child is never recalled on its own: its hold is, and the child finishes inside that grace.
    # Not a lease this tick expires: Expire leaves it in retry_wait, where a recall is illegal.
    # Live 2026-11-24 after a planned outage: a hold came back past both its TTL and
    # background_max_hold_sec, one tick sent Expire then Recall, and the rejected Recall wedged it.
    active = [l for l in leases if l.status == "granted" and l.role and l.hold_lease_id is None
              and l.lease_id not in expiring]

    def recall(lease: LeaseView, reason: str) -> None:
        if lease.lease_id not in recalled:
            recalled.add(lease.lease_id)
            if reason in (PREEMPT, BODY_SESSION):
                grace = d.urgent_preempt_grace_sec
            elif reason == DEBUG_CLOSED:
                grace = d.clawback_grace_sec   # its time is up: a hold gets no longer than a call
            elif reason == "draining" and lease.kind == "hold" and lease.role in ctx.background_drain:
                # H5: background owner waiting -> let the running node finish (own reason, so a
                # later non-background owner can cut it back to the normal grace below).
                reason = BACKGROUND_DRAIN
                grace = max(d.hold_clawback_grace_sec, d.background_drain_grace_sec)
            else:
                grace = d.hold_clawback_grace_sec if lease.kind == "hold" else d.clawback_grace_sec
            out.append(Recall(lease.lease_id, now + timedelta(seconds=grace), reason))

    # B1 first, so the reason is body_session rather than a seat limit that happened to fire the same tick.
    if body_session:
        for lease in active:
            if lease.kind == "hold" and _sheddable(lease):
                recall(lease, BODY_SESSION)

    # R1: a run cannot go on where its host rests. Given back, it queues again in its place and starts after the wake.
    for lease in active:
        if lease.kind == "hold" and lease.role in resting:
            recall(lease, HOST_RESTING)

    # G2/G3: whatever does not belong to the role's session leaves. A closed session's running calls are recalled too,
    # not only their hold: the caller may sit in one long call and never look at the hold.
    for lease in leases:
        if lease.status == "granted" and lease.role and lease.lease_id not in expiring \
                and lease.debug_session != debug.get(lease.role) \
                and (lease.hold_lease_id is None or lease.debug_session is not None):
            recall(lease, DEBUG_CLOSED if lease.debug_session is not None else DEBUG_SESSION)
    # No borrower, owner, limit or urgent rule below applies to a debug lease: its session bounds it.
    active = [l for l in active if l.debug_session is None]

    # H5: a hold on its long background-drain grace whose seat now drains for anything else
    # (a non-background owner, max_hold, an operator) gets only the normal hold grace, counted
    # from its recall; past that it is aborted like any expired recall.
    long_grace = max(d.hold_clawback_grace_sec, d.background_drain_grace_sec)
    for lease in leases:
        if (lease.status == "recalling" and lease.reason == BACKGROUND_DRAIN and lease.recall_by is not None
                and lease.recall_by > now and lease.role in ctx.draining
                and lease.role not in ctx.background_drain
                # Section 1 already expired it this tick (heartbeat lost): one decision per lease.
                and (lease.expires_at is None or lease.expires_at > now)):
            # Derived from config, so a grace change across a restart only shifts the cut (never
            # past recall_by, which section 1 still enforces).
            recalled_at = lease.recall_by - timedelta(seconds=long_grace)
            if (now - recalled_at).total_seconds() >= d.hold_clawback_grace_sec:
                # Own reason: the published recall_by said +long_grace; the history must say why
                # the hold went earlier.
                out.append(Abort(lease.lease_id, BACKGROUND_DRAIN_CUT))

    # U1 bookkeeping, before any recall: each waiting urgent lease (up to the cap) is owed one
    # pause. A pause already under way (recalling urgent_preempt, or recalling body_session) on a
    # slot it could take pays that debt first, so the short grace is not re-spent every tick
    # (including the tick it runs out and the hold is aborted). Greedy in queue order:
    # <= urgent_max_concurrent leases. Recounted after this tick's grants, which took cap room.
    waiting_urgent = admitted_urgent()
    admitted = {q.lease_id for q in waiting_urgent}
    pausing = [l for l in leases if l.status == "recalling" and l.reason in (PREEMPT, BODY_SESSION)
               and l.role and l.hold_lease_id is None]
    # Past the abort, a paused hold's call still in flight keeps the slot until it ends (durable-runs
    # beats within the grace, then cancels it ~1 s after the abort). That call is still the pause:
    # without this the urgent lease, not yet granted, would pause another hold every tick until it
    # did. A car-session yield is the same shape. Matched on the call's role.
    requeued = {l.lease_id: l for l in leases if l.status == "queued"
                and l.reason in (PREEMPT, BODY_SESSION)
                and l.kind == "hold" and l.hold_lease_id is None}
    pausing += [replace(requeued[c.hold_lease_id], role=c.role) for c in active_now
                if c.hold_lease_id in requeued and c.hold_lease_id not in hold_by_id]

    def preemptible(l: LeaseView) -> bool:
        return l.kind == "hold" and not l.operator and l.priority in PREEMPTIBLE \
            and not (l.expires_at is not None and l.expires_at <= now)

    def could_take(u: LeaseView, v: LeaseView) -> bool:
        """Would ``u`` get ``v``'s slot once ``v`` is aborted and re-queued in place? Only on a role
        ``u``'s class may use, and not when ``u`` only borrows a role ``v`` owns: owners are granted
        first, so ``v`` would win it back and be paused again every grace. (A non-owner hold on a
        role with owner demand is recalled by the owner rules below, so U1 never sees it.)"""
        return v.role in cfg.classes[u.work_class].roles and ctx.placeable(u, v.role) \
            and (cfg.owns(u.work_class, v.role) or not cfg.owns(v.work_class, v.role))

    owed: list[LeaseView] = []
    for u in waiting_urgent:
        serving = next((p for p in pausing if could_take(u, p)), None)
        if serving is not None:
            pausing.remove(serving)
        else:
            owed.append(u)

    def reclaim(lease: LeaseView) -> None:
        """Owner demand takes a borrower back. When a waiting urgent owner is owed a pause and the
        borrower is pausable, this IS that pause: the short grace, re-queued in place (U2)."""
        if lease.lease_id in recalled:
            return
        u = next((u for u in owed if cfg.owns(u.work_class, lease.role) and could_take(u, lease)), None) \
            if preemptible(lease) else None
        if u is None:
            recall(lease, "owner_waiting")
        else:
            owed.remove(u)
            recall(lease, PREEMPT)

    # H7: owner one-off calls the borrowing holds' gaps serve (or will within owner_gap_wait_sec)
    # are not demand that recalls those holds. 0/None: off, the old rule exactly.
    gap_wait = d.owner_gap_wait_sec or 0

    def gap_served(role: str) -> bool:
        """Something borrows the role, and every borrower is a gap-sharing hold (H7). A borrowing
        one-off, an urgent or an operator hold there: the old rule, exactly."""
        borrowers = [l for l in active_now if l.role == role and l.hold_lease_id is None
                     and l.lease_id not in expiring and not cfg.owns(l.work_class, role)]
        return bool(borrowers) and all(_gap_sharing(l) for l in borrowers)

    def gap_call(q: LeaseView) -> bool:
        # kind is "request" or "hold" (LeaseView); free_for's "not a hold" is the same set
        return gap_wait > 0 and q.kind == "request" and q.hold_lease_id is None and q.priority != URGENT

    def patient(q: LeaseView, role: str) -> bool:
        """A waiting owner one-off a borrowing hold's gap can serve, not yet waiting gap_wait."""
        return gap_call(q) and gap_served(role) \
            and (now - (q.queued_since or q.created_at)).total_seconds() < gap_wait

    for role in cfg.roles:
        starving = [q for q in owners_waiting(role) if not patient(q, role)]
        if not starving:
            continue
        # Borrowers already giving the slot back count toward the owners waiting for it; without
        # this one waiting owner would recall one more borrower every tick of the grace period.
        already = sum(1 for l in leases if l.status == "recalling" and l.role == role
                      and l.hold_lease_id is None and not cfg.owns(l.work_class, role))
        needed = len(starving) - already
        if needed <= 0:
            continue
        borrowers = sorted(
            (l for l in active if l.role == role and not cfg.owns(l.work_class, role)),
            key=lambda l: (l.granted_at or l.created_at), reverse=True,
        )
        for lease in borrowers[:needed]:
            reclaim(lease)

    # A hold borrowing someone else's role gives it back once the owner has ANY demand there --
    # also when that demand is being served through the hold's gaps right now (H3), which would
    # otherwise hide the owner from `owners_waiting` for as long as the run keeps pausing.
    owner_demand: set[str] = set()
    for l in leases:
        if l.hold_lease_id is not None:
            continue
        role = granted_role.get(l.lease_id) or (l.role if l.status in ACTIVE else None)
        if role and cfg.owns(l.work_class, role) and not (gap_call(l) and gap_served(role)):
            owner_demand.add(role)   # H7: an owner one-off already running is served, not demand
    for role in cfg.roles:
        if any(not patient(q, role) for q in owners_waiting(role)):
            owner_demand.add(role)
    for lease in active:
        if lease.kind == "hold" and lease.role in owner_demand and not cfg.owns(lease.work_class, lease.role):
            reclaim(lease)

    for lease in active:
        if not cfg.owns(lease.work_class, lease.role):
            if any(not cards[c].lent for c in cfg.lendable_cards(lease.role)):
                recall(lease, "card_unlent")
        if lease.role in max_held:
            recall(lease, "max_hold")
        elif lease.role in ctx.draining:
            recall(lease, "draining")
        spec = cfg.roles[lease.role]
        if lease.kind == "hold" and not lease.operator and spec.swap is None and spec.max_hold_sec \
                and lease.granted_at and (now - lease.granted_at).total_seconds() >= spec.max_hold_sec:
            recall(lease, "max_hold")
        # H6: background uses background_max_hold_sec (#3391); system uses system_max_hold_sec
        # (#4305 / PR #4415). Separate knobs so system can be rolled back without reopening the
        # background hole. Reason string stays background_max_hold (historical); join on priority.
        if lease.kind == "hold" and not lease.operator and lease.priority in H6_HOLD_CAP_PRIORITIES \
                and lease.granted_at:
            cap = d.background_max_hold_sec if lease.priority == "background" else d.system_max_hold_sec
            if cap and (now - lease.granted_at).total_seconds() >= cap:
                recall(lease, BACKGROUND_MAX_HOLD)

    # U1: each urgent lease still owed a pause pauses one preemptible hold it could replace:
    # background before system, most recently granted first.
    victims = sorted((l for l in active if preemptible(l)),
                     key=lambda l: (-rank(l.priority), -(l.granted_at or l.created_at).timestamp(), l.lease_id))
    unserved_urgent: set[str] = set()
    for u in owed:
        victim = next((v for v in victims if v.lease_id not in recalled and could_take(u, v)), None)
        if victim is None:
            unserved_urgent.add(u.lease_id)
        else:
            recall(victim, PREEMPT)

    # --- 5. nothing can serve it: wait / backlog / fail ------------------------------
    def reclaimable(role: str) -> bool:
        """Evicted by a non-operator swap seat: the owner's own demand drains that seat."""
        return any(cfg.roles[s].swap is not None and not cfg.roles[s].operator_only
                   and ctx.loaded(s) and role in cfg.evicted_by(s) for s in cfg.roles)

    def serviceable(lease: LeaseView) -> bool:
        for role in cfg.classes[lease.work_class].roles:
            if ctx.fits(lease, role) and (ctx.usable(role) or _loadable(ctx, role)):
                return True
            if role in ctx.draining and role not in max_held and ctx.roles.get(role) \
                    and ctx.roles[role].healthy:
                return True  # it comes back after the drain
            if cfg.owns(lease.work_class, role) and reclaimable(role):
                return True  # waiting for its card back is not "nothing can serve it"
        return False

    for lease in order:
        if lease.lease_id in granted or serviceable(lease):
            continue
        policy = cfg.classes[lease.work_class].on_unavailable
        if policy == "backlog" and not lease.retryable:
            policy = "wait"  # a backlog nobody comes back for would only hand slots to ghosts
        if policy == "backlog":
            out.append(Backlog(lease.lease_id, "no_serviceable_role"))
        elif policy == "fail":
            out.append(Unavailable(lease.lease_id, "no_serviceable_role"))

    # --- 6. swap seats ----------------------------------------------------------------
    waiting = [q for q in order if q.lease_id not in granted] + [q for q in backlogged if not _spared(q)]
    for seat in swap_roles:
        spec = cfg.roles[seat]
        seat_cards = [cards[c] for c in spec.cards]
        if seat in resting or any(c.swap_state != "idle" for c in seat_cards):
            continue
        evicted = cfg.evicted_by(seat)
        if ctx.loaded(seat):
            busy_seat = ctx.occupancy(seat) > 0
            if seat in ctx.draining and not busy_seat:
                out.append(SwapUnload(seat, "max_hold" if seat in max_held else "owner_reclaim"))
            elif spec.operator_only:
                holders = [l for l in leases if l.work_class in spec.owner and l.status in ACTIVE + ("queued",)]
                over = spec.max_hold_sec and any(
                    l.granted_at and (now - l.granted_at).total_seconds() >= spec.max_hold_sec for l in holders)
                if not holders:
                    out.append(SwapUnload(seat, "operator_released"))
                elif over and seat not in frozen_seats:   # frozen: its unload cannot happen, keep the holders
                    for l in holders:
                        if l.status == "granted" and l.lease_id not in expiring:
                            recall(l, "max_hold")
            elif _warm(spec):
                pass   # warm standby: stays loaded while idle; only a resident's demand drains it
            elif not busy_seat and not any(seat in cfg.classes[q.work_class].roles for q in waiting):
                last = max((c.last_active_at for c in seat_cards if c.last_active_at), default=None)
                if last is None or (now - last).total_seconds() >= d.swap_idle_unload_sec:
                    out.append(SwapUnload(seat, "idle"))
            continue
        if spec.operator_only:
            wanting = [q for q in order if q.work_class in spec.owner and q.operator]
            if wanting and all(ctx.occupancy(r) == 0 for r in evicted):
                out.append(SwapLoad(seat, "operator"))
            continue
        # U3: urgent work no pause can serve justifies a load at once; guards below still apply.
        waited = [q for q in waiting if seat in cfg.classes[q.work_class].roles
                  and (q.lease_id in unserved_urgent
                       or (now - (q.queued_since or q.created_at)).total_seconds() >= cfg.swap_after_wait_sec(seat))]
        fit = {q.lease_id: ctx.fits_for_load(q, seat, seen_ctx or {}) for q in waited}
        wanting = [q for q in waited if fit[q.lease_id]]
        unknown = [q for q in waited if fit[q.lease_id] is None]
        residents_idle = all(ctx.occupancy(r) == 0 for r in evicted)
        residents_wanted = any(cfg.owns(q.work_class, r) for q in waiting for r in evicted)
        if residents_idle and not residents_wanted and unknown and not wanting:
            # Demand the seat could serve, but its context size was never seen: say so, not silence.
            out.append(SwapBlocked(seat, "ctx_unknown",
                                   f"min_ctx_tokens={max(q.min_ctx_tokens for q in unknown)}"))
            continue
        if not (wanting and residents_idle and not residents_wanted):
            if _warm(spec) and residents_idle and not residents_wanted and not ctx.evicted(seat):
                standby = _standby_blocked(cfg, spec, seat_cards, evicted, now, shed)
                if standby is not None:
                    if standby[0] != "residents_recent":
                        out.append(SwapBlocked(seat, *standby))
                    continue   # residents_recent: hysteresis, silent (it changes every tick)
                blocked = _load_blocked(spec.swap.guards, seat_cards, now, guards)
                out.append(SwapBlocked(seat, *blocked) if blocked else SwapLoad(seat, "standby"))
            continue
        blocked = _load_blocked(spec.swap.guards if spec.swap else [], seat_cards, now, guards)
        out.append(SwapBlocked(seat, *blocked) if blocked else SwapLoad(seat, "demand"))
    # B1: name a sheddable lease once. Skip any lease this tick already moved (one transition).
    if body_session:
        moved = {d.lease_id for d in out if isinstance(d, (Grant, Recall, Abort, Expire, Unavailable, Backlog, Requeue, DeadLetter))}
        for lease in leases:
            if _spared(lease) and lease.status in ("queued", "backlogged", "retry_wait") \
                    and lease.reason != BODY_SESSION and lease.lease_id not in moved:
                out.append(YieldMark(lease.lease_id))
                moved.add(lease.lease_id)
    return out


def _gap_sharing(hold: LeaseView) -> bool:
    """H7: a borrowing hold whose gaps the role's owner shares instead of recalling it. Urgent holds
    keep U3 (their gap was already open, an owner using it still recalls them) and operator holds
    keep the leased-evals promise (an owner that waits recalls them, 2026-11-12)."""
    return hold.kind == "hold" and hold.priority != URGENT and not hold.operator \
        and not is_operator_class(hold.work_class)


# Outcomes of a load that did not leave the seat serving (runtime._finish).
_STANDBY_FAILED = frozenset({"failed_restored", "failed", "refused", "unreachable", "fault_cleared", "stuck"})


def _warm(spec: RoleSpec) -> bool:
    return spec.swap is not None and spec.swap.standby == "warm" and not spec.operator_only


def _standby_blocked(cfg: PoolConfig, spec: RoleSpec, seat_cards: list[CardLive], evicted: list[str], now: datetime,
                     shed: Mapping[str, str] | None) -> tuple[str, str | None] | None:
    """Why a warm-standby load may not start (on top of _load_blocked), or None.
    residents_recent: what the seat evicts was active less than standby_after_idle_sec ago (or
    the clock has not started) -- the hysteresis that keeps a painting burst from flapping the
    seat. shed: the pool is shedding work for heat/power; a 27B load is not started then."""
    if shed:
        name = sorted(set(shed.values()))[0]
        return f"shed:{name}", None
    act = seat_cards[0].swap_action or {}
    # Any failed load of this seat (standby or demand): a seat that cannot start must not be
    # warm-retried on the 600 s swap cooldown.
    if act.get("action") == "load" and act.get("outcome") in _STANDBY_FAILED and act.get("finished_at"):
        try:
            finished = datetime.fromisoformat(str(act["finished_at"]))
        except ValueError:
            finished = None
        if finished is not None and (now - finished).total_seconds() < spec.swap.standby_retry_after_fail_sec:
            return "standby_backoff", str(act.get("outcome"))
    for role in evicted:
        for c in seat_cards:
            if c.card not in cfg.roles[role].cards:
                continue
            seen = c.role_active_at.get(role)
            if seen is None or (now - seen).total_seconds() < spec.swap.standby_after_idle_sec:
                return "residents_recent", role
    return None


def _load_blocked(seat_guards: list[str], seat_cards: list[CardLive], now: datetime,
                  guards: dict[str, str | None] | None) -> tuple[str, str | None] | None:
    """S1: why a justified load may not start yet, or None."""
    if any(c.residency_until and c.residency_until > now for c in seat_cards):
        return "min_residency", None
    if any(c.cooldown_until and c.cooldown_until > now for c in seat_cards):
        return "cooldown", None
    if guards is None:
        return None
    for name in seat_guards:
        state = guards.get(name, "unavailable")
        if state:
            return f"guard:{name}", state
    return None


def _exceeds_class(cfg: PoolConfig, roles: dict[str, RoleLive], lease: LeaseView,
                   seen_ctx: dict[str, int]) -> int | None:
    """The largest known per-slot context of the class's LLM roles, when it is smaller than the
    lease needs; else None. Known = live now, or last seen (a role restarting keeps its size). A
    role never seen (a swap seat not yet loaded) might be bigger, so no known context means
    "cannot tell yet", never "too big"."""
    if not lease.min_ctx_tokens:
        return None
    known = []
    for r in cfg.classes[lease.work_class].roles:
        if cfg.roles[r].kind != "llm":
            continue
        size = (roles[r].ctx_per_slot if r in roles else None) or seen_ctx.get(r)
        if size:
            known.append(size)
    if not known or max(known) >= lease.min_ctx_tokens:
        return None
    return max(known)


def _loadable(ctx: _Ctx, role: str) -> bool:
    """A swap seat that is not loaded can still serve work once loaded."""
    spec = ctx.cfg.roles[role]
    if spec.swap is None or ctx.loaded(role) or ctx.evicted(role):
        return False
    return all(ctx.cards[c].swap_state == "idle" for c in spec.cards)
