"""The only GPU pool client. Every caller (gateway, durable runs, world-model, diffusion) uses it.

    async with gpu_lease(bus, work_class="metacog", holder="orion-llm-gateway",
                         priority="system", deadline_sec=30, turn_correlation_id=corr) as lease:
        call(lease.grant.url)          # the card the pool chose, with its discovered model
        if lease.recalled.is_set(): ...  # an owner wants it back: finish up, take no new work

On exit the lease is released with ``ok``, or ``upstream_error`` if the block raised. A caller
always gets a grant or a typed exception (``LeaseUnavailable`` / ``LeaseBacklogged``); never an
unexplained timeout.

Transport rule (spec, "Transport-metric and reader impacts" item 1): the lease RPC travels on a
FRESH correlation id, with the turn's id carried as ``turn_correlation_id``. Waiting in line is
not transport, so it must never enter the turn's bus-synaptic causal chain.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.gpu_pool import (
    GPU_LEASE_REQUEST_KIND, GPU_POOL_EVENT_CHANNEL, GPU_POOL_LEASE_REPLY_PREFIX, GPU_POOL_LEASE_REQUEST_CHANNEL, GpuLeaseGrantV1,
    GpuLeaseRefV1, GpuLeaseReplyV1, GpuLeaseRequestV1,
)
from orion.gpu_pool.shed import HOST_RESTING
from orion.gpu_pool.shed_backoff import ShedBackoff, is_shed_reason

logger = logging.getLogger(__name__)

REPLY_PREFIX = GPU_POOL_LEASE_REPLY_PREFIX
# One lease RPC never waits longer than this (and never longer than the caller's own deadline):
# the pool answers acquire at once (queued/granted), so a silent pool is an unreachable pool.
LEASE_RPC_TIMEOUT_SEC = 10.0
LEASE_RPC_MIN_TIMEOUT_SEC = 1.0
# Withdrawing a failed acquire is best effort; it must not add another full RPC wait on top.
WITHDRAW_RPC_TIMEOUT_SEC = 2.0
RPC_HEALTH_LABEL = "gpu_pool_lease"   # the RPC itself answers at once: real transport, not excluded
# The pool records queue wait under this label; equilibrium excludes it (waiting is not transport).
WAIT_HOP_LABEL = "gpu_pool_wait"
# A durable run's hold is held by "durable-runs:<run_id>" (stage 4 spec, Decision 1 rule 1). Hub
# checks a carried GpuLeaseRefV1 against it; field-digester joins legacy demands to holds on it.
DURABLE_RUN_HOLDER_PREFIX = "durable-runs:"
# A hold the pool still counts as live answers ``status`` with one of these (recall = still held,
# inside its clawback grace).
HOLD_LIVE_STATUSES = frozenset({"granted", "recall"})


def durable_run_holder(run_id: str) -> str:
    return f"{DURABLE_RUN_HOLDER_PREFIX}{run_id}"


class LeaseUnavailable(RuntimeError):
    """``retry_after_sec``: set on a shed refusal -- how long this process will keep refusing the
    same priority locally (SHED_BACKOFF). ``local``: True when this refusal never reached the pool
    (the shed backoff answered it), so callers can log it quietly."""

    def __init__(self, reason: str, lease_id: str | None = None, *, retry_after_sec: float | None = None,
                 local: bool = False):
        super().__init__(reason)
        self.reason, self.lease_id = reason, lease_id
        self.retry_after_sec, self.local = retry_after_sec, local


class PoolRpcTimeout(asyncio.TimeoutError):
    """The acquire RPC went unanswered. ``full`` is True only when the wait was the full
    LEASE_RPC_TIMEOUT_SEC: a timeout shortened by a caller's tiny deadline says nothing about the
    pool's health, so callers must not treat it as "pool down"."""

    def __init__(self, full: bool):
        super().__init__("gpu pool acquire RPC timed out")
        self.full = full


_BACKGROUND: set = set()

# One per process, keyed by lease priority: the pool sheds by priority (orion/gpu_pool/shed.py), so a
# "shed:cabinet_hot" for one background call holds for every background call this process makes.
SHED_BACKOFF = ShedBackoff(name="gpu_pool_client")
# A probe still queued after this long was not shed (the pool refuses a shed one-shot lease on its
# first tick, GPU_POOL_TICK_SEC = 1 s): three ticks of margin.
QUEUED_PROBE_CLEARS_SEC = 3.0
# What a caller refused "shed:host_resting" is told to wait: a rest lasts hours, and the answer costs one pool tick.
RESTING_RETRY_SEC = 60.0


class LeaseBacklogged(LeaseUnavailable):
    """Nothing can serve this class right now. Only raised for ``retryable=True`` callers: the pool
    keeps the lease and re-grants it later, and the caller is expected to come back by lease_id."""


@dataclass
class Lease:
    lease_id: str
    grant: GpuLeaseGrantV1
    recalled: asyncio.Event = field(default_factory=asyncio.Event)
    recall_by: datetime | None = None
    # Set when the pool no longer considers this lease held (expired, aborted, gone): stop using
    # the GPU now. ``recalled`` is set too, so callers watching only that still stop.
    lost: asyncio.Event = field(default_factory=asyncio.Event)
    # A caller that stopped work on purpose (e.g. aborted its upstream call because the lease was
    # recalled or lost) sets this so the release reports that outcome instead of ok/upstream_error.
    release_outcome: str | None = None
    release_detail: str | None = None


# Attention patch 3b's optional request fields: omitted from the wire when unset, so a pool built
# before them (GpuLeaseRequestV1 is extra="forbid") keeps accepting every request that carries none.
VALUE_FIELDS = ("want_id", "want_net", "want_family")
# Every optional request field left off the wire when unset. `route` (#4265 round 3): a pool built before
# it refuses a request that carries it ("invalid: ... route ... Extra inputs"), so gpu_lease retries once
# without it (ROUTE_REFUSED_MARK) -- a gateway deployed before the pool keeps working.
OPTIONAL_WIRE_FIELDS = VALUE_FIELDS + ("route",)
ROUTE_REFUSED_MARK = "route"


def request_payload(req: GpuLeaseRequestV1) -> dict[str, Any]:
    payload = req.model_dump(mode="json")
    for k in OPTIONAL_WIRE_FIELDS:
        if payload.get(k) is None:
            payload.pop(k, None)
    return payload


async def lease_rpc(bus: Any, req: GpuLeaseRequestV1, *, source: str, timeout_sec: float = 10.0) -> GpuLeaseReplyV1:
    reply_channel = f"{REPLY_PREFIX}{uuid.uuid4().hex}"
    # rpc_request only listens on reply_channel; the responder (Rabbit) replies to env.reply_to and
    # stays silent without it. Both must name the same channel.
    env = BaseEnvelope(kind=GPU_LEASE_REQUEST_KIND, source=ServiceRef(name=source), correlation_id=uuid.uuid4(),
                       reply_to=reply_channel, payload=request_payload(req))
    raw = await bus.rpc_request(GPU_POOL_LEASE_REQUEST_CHANNEL, env, reply_channel=reply_channel,
                                timeout_sec=timeout_sec, health_label=RPC_HEALTH_LABEL)
    decoded = bus.codec.decode(raw["data"])  # rpc_request returns the raw pubsub message
    return GpuLeaseReplyV1.model_validate(decoded.envelope.payload)


@contextlib.asynccontextmanager
async def gpu_lease(
    bus: Any, *, work_class: str, holder: str, priority: str = "system", kind: str = "request",
    deadline_sec: float = 60.0, min_ctx_tokens: int = 0, turn_correlation_id: str | None = None,
    request_id: str | None = None, heartbeat_sec: float | None = None, retryable: bool = False,
    hold: GpuLeaseRefV1 | None = None, route: str | None = None, debug: tuple[str, str] | None = None,
) -> AsyncIterator[Lease]:
    """``hold`` set -> ``attach`` under that hold instead of ``acquire`` (stage 4): the pool makes a
    child request lease on the hold's role, which jumps that role's queue, so a call made under a
    run's hold never waits behind the run itself. Everything after the verb -- queue wait on the
    event channel, heartbeat, recall, release, withdraw -- is identical to a plain request lease.
    A refused attach (hold gone, stale generation, a pool without the verb) raises LeaseUnavailable;
    it never falls back to ``acquire``, which is exactly the self-deadlock attach exists to avoid."""
    source = holder
    deadline = datetime.now(timezone.utc) + timedelta(seconds=deadline_sec)
    rpc_timeout = max(LEASE_RPC_MIN_TIMEOUT_SEC, min(LEASE_RPC_TIMEOUT_SEC, float(deadline_sec)))
    req = build_lease_request(work_class=work_class, holder=holder, priority=priority, kind=kind,
                              deadline_at=deadline, min_ctx_tokens=min_ctx_tokens,
                              turn_correlation_id=turn_correlation_id, request_id=request_id,
                              retryable=retryable, hold=hold, route=route, debug=debug)
    # Shed backoff (orion/gpu_pool/shed_backoff.py): only a one-shot request can be refused with
    # "shed:<name>" (scheduler D3); holds, attach children and retryable leases wait in the pool
    # instead, so they are never gated here.
    shed_key = priority if (hold is None and kind == "request" and not retryable) else None
    token: int | None = None
    on_queued = None
    if shed_key is not None:
        wait, token = SHED_BACKOFF.admit(shed_key)
        if wait is not None:
            raise LeaseUnavailable(SHED_BACKOFF.reason(shed_key) or "shed:backoff", retry_after_sec=wait, local=True)
        if token is not None:
            # The pool refuses a shed one-shot lease on its first tick (~1 s). A probe it QUEUED and
            # still holds after QUEUED_PROBE_CLEARS_SEC was not shed: end the episode now, so the
            # rest of this process is not refused while the probe waits in line.
            key, tok = shed_key, token

            def on_queued() -> None:
                timers.append(asyncio.get_running_loop().call_later(
                    QUEUED_PROBE_CLEARS_SEC, lambda: SHED_BACKOFF.resolve(key, None, token=tok)))
    timers: list[asyncio.TimerHandle] = []
    try:
        try:
            lease, req = await _acquire(bus, req, source=source, deadline=deadline, rpc_timeout=rpc_timeout,
                                        retryable=retryable, on_queued=on_queued)
        except LeaseUnavailable as exc:
            if not (req.route and _route_refused(exc.reason)):
                raise
            # A pool that predates the route field (consumer-first, #4265 round 3): ask again without it.
            # The only thing lost is the judge's cap exemption on that old pool, which never had it.
            logger.warning("gpu_pool_route_field_refused holder=%s route=%s (pool predates it; retrying without)",
                           holder, req.route)
            req = req.model_copy(update={"route": None})
            lease, req = await _acquire(bus, req, source=source, deadline=deadline, rpc_timeout=rpc_timeout,
                                        retryable=retryable, on_queued=on_queued)
    except LeaseUnavailable as exc:
        if shed_key is not None and exc.reason == f"shed:{HOST_RESTING}":
            # About this work class only (its host is powered down on purpose), never about the priority: another class
            # at the same priority may be served right now, so nothing here may hold it back.
            SHED_BACKOFF.abandon(shed_key, token=token)
            exc.retry_after_sec = RESTING_RETRY_SEC
        elif shed_key is not None:
            SHED_BACKOFF.resolve(shed_key, exc.reason, token=token)
            if is_shed_reason(exc.reason):
                exc.retry_after_sec = SHED_BACKOFF.remaining(shed_key)
        raise
    except BaseException:
        if shed_key is not None:
            SHED_BACKOFF.abandon(shed_key, token=token)
        raise
    finally:
        for t in timers:
            t.cancel()
    if shed_key is not None:
        SHED_BACKOFF.resolve(shed_key, None, token=token)

    beat = asyncio.create_task(_heartbeat(bus, lease, source, heartbeat_sec or (10.0 if req.kind == "request" else 30.0)))
    outcome, detail = "ok", None
    try:
        yield lease
    except BaseException as exc:
        outcome, detail = "upstream_error", f"{type(exc).__name__}: {exc}"[:2000]
        raise
    finally:
        beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await beat
        if lease.release_outcome:
            outcome, detail = lease.release_outcome, lease.release_detail or detail
        await _quiet(lease_rpc(bus, GpuLeaseRequestV1(verb="release", lease_id=lease.lease_id,
                                                      outcome=outcome, detail=detail), source=source))


def build_lease_request(
    *, work_class: str, holder: str, deadline_at: datetime, priority: str = "system", kind: str = "request",
    min_ctx_tokens: int = 0, turn_correlation_id: str | None = None, request_id: str | None = None,
    retryable: bool = False, hold: GpuLeaseRefV1 | None = None, route: str | None = None,
    debug: tuple[str, str] | None = None,
) -> GpuLeaseRequestV1:
    """The one place a call's acquire/attach request is built, from ``gpu_lease``'s own arguments.
    Test stand-ins for ``gpu_lease`` (services/orion-durable-runs/tests/pool_fixture.py) build through
    this too, so a field the client adds reaches their pool the same way (Orion, PR #4355 Q1/Q2).

    Under a hold (``attach``) three arguments are dropped on purpose:
    * ``kind`` -- a child is always a one-shot request lease;
    * ``retryable`` -- the pool forces a child non-retryable (a re-grant after the caller left would sit
      in the run's slot);
    * ``route`` -- the pool runs a child in its hold's slot and always records it at the hold's
      priority (#4217); ``attach`` never checks the judge's turn-cap exemption, which only ``acquire``
      reads (#4265). So a route on an attach would change nothing. A judge that needs the exemption
      leaves the hold and acquires on class judge (services/orion-durable-runs/tests/
      test_durable_acceptance.py, gpu2 cases).

    ``debug``: (session id, proof) for a hold in an open debug lane (orion/gpu_pool/debug_lane.py). A call under such a
    hold carries the proof its ``hold`` ref brought."""
    rid = request_id or uuid.uuid4().hex
    if hold is not None:
        return GpuLeaseRequestV1(verb="attach", request_id=rid, holder=holder, work_class=work_class,
                                 priority=priority, kind="request", min_ctx_tokens=min_ctx_tokens,
                                 deadline_at=deadline_at, turn_correlation_id=turn_correlation_id,
                                 hold_lease_id=hold.lease_id, hold_generation=hold.generation,
                                 debug_proof=hold.debug_proof)
    return GpuLeaseRequestV1(verb="acquire", request_id=rid, holder=holder, work_class=work_class,
                             priority=priority, kind=kind, min_ctx_tokens=min_ctx_tokens, deadline_at=deadline_at,
                             turn_correlation_id=turn_correlation_id, retryable=retryable, route=route or None,
                             debug_session=debug[0] if debug else None, debug_proof=debug[1] if debug else None)


def _route_refused(reason: str | None) -> bool:
    """The pool refused the request's shape because of the route field (a pool built before it)."""
    text = str(reason or "")
    # pydantic prints the field name on its own line before "Extra inputs are not permitted"; the input
    # dict (which also contains 'route') is printed for every error, so the mark alone is not enough.
    return text.startswith("invalid:") and f"\n{ROUTE_REFUSED_MARK}\n" in text and "Extra inputs" in text


async def _acquire(bus: Any, req: GpuLeaseRequestV1, *, source: str, deadline: datetime, rpc_timeout: float,
                   retryable: bool, on_queued: Any = None) -> tuple[Lease, GpuLeaseRequestV1]:
    """The acquire/attach exchange: a granted Lease, or a typed exception (withdrawn first).
    ``on_queued()`` runs once when the pool queues the lease (the shed probe's timer)."""
    lease: Lease | None = None
    reply: GpuLeaseReplyV1 | None = None
    unreachable = False
    try:
        async with bus.subscribe(GPU_POOL_EVENT_CHANNEL) as pubsub:  # before acquire: no missed grant
            try:
                reply = await lease_rpc(bus, req, source=source, timeout_sec=rpc_timeout)
            except (asyncio.TimeoutError, TimeoutError) as exc:
                unreachable = True
                raise PoolRpcTimeout(full=rpc_timeout >= LEASE_RPC_TIMEOUT_SEC) from exc
            wait_reason = None
            if reply.status == "granted" and reply.grant:
                lease = Lease(reply.lease_id, reply.grant)
            elif reply.status == "queued":
                if on_queued is not None:
                    on_queued()
                lease, wait_reason = await _wait_for_grant(bus, pubsub, reply.lease_id, deadline)
    except BaseException:
        # Cancelled or failed mid-acquire: withdraw by request_id (idempotent; works even if the
        # acquire reply never arrived) so nothing is later granted to a caller that has left.
        if unreachable:
            # A slow (not dead) pool may still have admitted the acquire: withdraw in the
            # background, bounded, rather than stall this caller or leave a slot for nobody.
            task = asyncio.ensure_future(_quiet(_withdraw(bus, req, None, source)))
            _BACKGROUND.add(task)
            task.add_done_callback(_BACKGROUND.discard)
        else:
            await _withdraw(bus, req, reply, source)
        raise
    if lease is None:
        if reply.status == "backlogged" and retryable:
            raise LeaseBacklogged(reply.reason or "backlogged", reply.lease_id)
        await _withdraw(bus, req, reply, source)
        raise LeaseUnavailable(reply.reason or wait_reason
                               or ("deadline" if reply.status == "queued" else reply.status), reply.lease_id)
    return lease, req


async def lease_status(bus: Any, lease_id: str, *, source: str,
                       timeout_sec: float = LEASE_RPC_TIMEOUT_SEC) -> GpuLeaseReplyV1:
    """``status`` verb: read one lease, no side effect (stage 4: Door-A / turn validation of a
    carried hold ref, and durable-runs resume). Raises on an unreachable pool; callers that fence
    on it must fail closed."""
    return await lease_rpc(bus, GpuLeaseRequestV1(verb="status", lease_id=lease_id), source=source,
                           timeout_sec=timeout_sec)


async def validate_hold_ref(bus: Any, ref: GpuLeaseRefV1, *, source: str, expected_holder: str | None = None,
                            timeout_sec: float = LEASE_RPC_TIMEOUT_SEC) -> None:
    """Fail closed: raise LeaseUnavailable(reason) unless the pool still holds ``ref`` at its
    generation (and, when given, for ``expected_holder``). The pool is the fencing authority; this
    is the pool-side replacement of durable-runs ``/leases/validate`` for a GpuLeaseRefV1."""
    if expected_holder is not None and ref.holder != expected_holder:
        raise LeaseUnavailable("gpu_lease_holder_mismatch", ref.lease_id)
    try:
        reply = await lease_status(bus, ref.lease_id, source=source, timeout_sec=timeout_sec)
    except Exception as exc:  # noqa: BLE001 -- unreachable pool: cannot prove the hold, so refuse
        raise LeaseUnavailable("gpu_lease_validation_unavailable", ref.lease_id) from exc
    if reply.status not in HOLD_LIVE_STATUSES:
        raise LeaseUnavailable(f"gpu_lease_{reply.status}" + (f":{reply.reason}" if reply.reason else ""),
                               ref.lease_id)
    grant = reply.grant
    if grant is None or grant.generation != ref.generation:
        raise LeaseUnavailable("gpu_lease_stale_generation", ref.lease_id)


async def _wait_for_grant(bus: Any, pubsub: Any, lease_id: str,
                          deadline: datetime) -> tuple[Lease | None, str | None]:
    """(lease, None) on grant; (None, the pool's reason) when it refused while we waited -- e.g.
    "min_ctx_exceeds_class:65536" -- so the caller reports the real cause, not a generic deadline."""
    async def listen() -> tuple[Lease | None, str | None]:
        async for msg in bus.iter_messages(pubsub):
            payload = bus.codec.decode(msg["data"]).envelope.payload or {}
            if payload.get("lease_id") != lease_id:
                continue
            if payload.get("event") == "granted" and (payload.get("detail") or {}).get("grant"):
                return Lease(lease_id, GpuLeaseGrantV1.model_validate(payload["detail"]["grant"])), None
            if payload.get("event") in ("unavailable", "backlogged", "cancelled", "dead_lettered"):
                return None, payload.get("reason") or payload.get("event")
        return None, None

    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    try:
        return await asyncio.wait_for(listen(), timeout=max(0.0, remaining))
    except asyncio.TimeoutError:
        return None, "deadline"


async def _heartbeat(bus: Any, lease: Lease, source: str, every: float) -> None:
    while True:
        await asyncio.sleep(every)
        try:
            reply = await lease_rpc(bus, GpuLeaseRequestV1(verb="heartbeat", lease_id=lease.lease_id), source=source)
        except Exception:  # noqa: BLE001 -- a missed beat is survivable; the TTL is 3x this
            continue
        if reply.status == "recall":
            lease.recall_by = reply.recall_by
            lease.recalled.set()
        elif reply.status != "granted":
            lease.lost.set()
            lease.recalled.set()
            return


async def _withdraw(bus: Any, req: GpuLeaseRequestV1, reply: GpuLeaseReplyV1 | None, source: str) -> None:
    """Best effort, bounded to WITHDRAW_RPC_TIMEOUT_SEC per RPC. When the acquire RPC itself
    timed out, callers run it in the background instead: an unreachable pool must not cost the
    caller a second wait."""
    if reply is not None and reply.lease_id is None:
        return  # the pool answered and created nothing (e.g. a refused attach): nothing to withdraw
    lease_id = reply.lease_id if reply is not None else None
    if lease_id is None:
        # The acquire may have landed without us seeing the reply: re-acquire is idempotent on
        # request_id and returns the lease_id, which we then cancel.
        try:
            lease_id = (await lease_rpc(bus, req, source=source, timeout_sec=WITHDRAW_RPC_TIMEOUT_SEC)).lease_id
        except BaseException:  # noqa: BLE001
            return
    if lease_id:
        await _quiet(asyncio.shield(lease_rpc(bus, GpuLeaseRequestV1(verb="cancel", lease_id=lease_id),
                                              source=source, timeout_sec=WITHDRAW_RPC_TIMEOUT_SEC)))


async def _quiet(coro) -> None:
    with contextlib.suppress(Exception):
        await coro


# --- stage 4.3: a durable run's own hold (what durable-runs calls in 4.5) --------------------------
# The calls made UNDER a hold go through ``gpu_lease(..., hold=ref)`` above (verb=attach).
#
#     reply = await acquire_hold(bus, holder=durable_run_holder(run_id), work_class="agent",
#                                request_id=f"{run_id}:{attempt}", priority="background")
#     granted -> ref = hold_ref(reply, holder); queued/backlogged -> interrupt, wake on the pool's
#     "granted" event for reply.lease_id; unavailable -> fail the run with reply.reason
#     beat = await heartbeat_lease(bus, ref.lease_id, source=...)  # "recall": release at next node
#     st = await lease_status(bus, lease_id, source=...)           # resume after restart
#     await release_lease(bus, ref.lease_id, source=...)


async def acquire_hold(
    bus: Any, *, holder: str, work_class: str, request_id: str, priority: str = "background",
    deadline_at: datetime | None = None, min_ctx_tokens: int = 0, turn_correlation_id: str | None = None,
    source: str | None = None, timeout_sec: float = LEASE_RPC_TIMEOUT_SEC,
    want_id: str | None = None, want_net: float | None = None, want_family: str | None = None,
) -> GpuLeaseReplyV1:
    """Ask for a durable run's hold; answers at once (granted / queued / backlogged / unavailable).
    Idempotent on ``request_id`` (``<run_id>:<attempt>``): re-asking after a lost reply returns the
    same lease. Always retryable: an expired or aborted hold re-queues with the same lease_id (and a
    new generation -- refs to the old one are refused by attach and by validate_hold_ref).

    ``want_*`` (attention patch 3b): the run's body-economy decision; the pool orders its background
    class by ``want_net``. A pool older than these fields refuses them (``invalid:``, extra forbidden):
    the hold is then asked again without them, so the run is queued in arrival order, never refused."""
    value = {"want_id": want_id, "want_net": want_net, "want_family": want_family} \
        if want_net is not None and want_family else {}
    req = GpuLeaseRequestV1(verb="acquire", request_id=request_id, holder=holder, work_class=work_class,
                            priority=priority, kind="hold", min_ctx_tokens=min_ctx_tokens, deadline_at=deadline_at,
                            turn_correlation_id=turn_correlation_id, retryable=True, **value)
    reply = await lease_rpc(bus, req, source=source or holder, timeout_sec=timeout_sec)
    if value and reply.status == "unavailable" and not reply.lease_id and "want_" in (reply.reason or "") \
            and (reply.reason or "").startswith("invalid:"):
        logger.info("gpu_pool_hold_value_fields_refused request_id=%s: asking again without them", request_id)
        req = req.model_copy(update={k: None for k in value})
        reply = await lease_rpc(bus, req, source=source or holder, timeout_sec=timeout_sec)
    return reply


async def heartbeat_lease(bus: Any, lease_id: str, *, source: str,
                          timeout_sec: float = LEASE_RPC_TIMEOUT_SEC) -> GpuLeaseReplyV1:
    """granted -> keep going; recall -> finish the current node and release before ``recall_by``
    (hold_clawback_grace_sec); anything else -> no longer held (``lease_status`` says why)."""
    return await lease_rpc(bus, GpuLeaseRequestV1(verb="heartbeat", lease_id=lease_id), source=source,
                           timeout_sec=timeout_sec)


async def release_lease(bus: Any, lease_id: str, *, source: str, outcome: str = "ok", detail: str | None = None,
                        timeout_sec: float = LEASE_RPC_TIMEOUT_SEC) -> GpuLeaseReplyV1:
    return await lease_rpc(bus, GpuLeaseRequestV1(verb="release", lease_id=lease_id, outcome=outcome,
                                                  detail=detail), source=source, timeout_sec=timeout_sec)


def hold_ref(reply: GpuLeaseReplyV1, holder: str) -> GpuLeaseRefV1:
    """The GpuLeaseRefV1 a granted hold's calls carry (header X-Orion-Gpu-Lease / options.gpu_lease)."""
    if reply.status not in HOLD_LIVE_STATUSES or reply.grant is None:
        raise LeaseUnavailable(f"hold_not_granted:{reply.status}", reply.lease_id)
    return GpuLeaseRefV1(lease_id=reply.grant.lease_id, generation=reply.grant.generation,
                         role=reply.grant.role, holder=holder)
