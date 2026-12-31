"""Resource and retry boundaries around the established Curiosity graph.

The graph is the only workflow state machine. Each wait exits via interrupt; the runtime later
supplies a wakeup, which is never trusted as a grant: ``resource_wait`` always re-reads the GPU
pool's own answer for the run's hold (stage 4.5 -- the pool is the only scheduler).

State keys this shell owns (all checkpointed, so a restart resumes with them):

* ``hold``     -- the run's current pool hold request ``{"lease_id", "request_id"}``, queued or
                  granted. Re-asking with the same ``request_id`` is idempotent at the pool.
* ``hold_seq`` -- which ``<run_id>:<seq>`` request id the hold was taken under; bumped only when a
                  previous hold is gone (released, cancelled), never on a re-ask.
* ``lease``    -- the granted hold's ``GpuLeaseRefV1`` fields; every LLM call of the run carries it.
* ``turn_fence`` -- bumped when a restarted driver fences a turn still running under the SAME hold
                  generation, so the replay gets a new turn identity (graph.turn_correlation_id).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from app.graph import CuriosityRunState, Deps, failed_turn_meta, is_urgent, make_nodes
from app.pool_hold import BODY_SESSION, URGENT_PREEMPT
from orion.cognition.model_output import ModelOutputRejected
from orion.core.bus.async_service import RpcNoListener, RpcPublishedToNobody
from orion.schemas.durable_run import CURIOSITY_NODES

logger = logging.getLogger(__name__)


class RunControlPending(RuntimeError):
    """Operator control: preserve the graph position without treating it as failure."""


class WorkflowDeadline(RuntimeError):
    """The optional overall deadline expired, independently of inference timeout."""


class HoldRecalled(RuntimeError):
    """The hold was already being recalled when the work node was about to start. The runtime has
    released it; the run queues afresh. Not a failed attempt."""


class HoldLost(RuntimeError):
    """The pool took this run's hold back mid-node: a recall ran out its grace (gpu2's max_hold
    seat limit, an owner reclaiming its card, an unlend), the heartbeat was lost, or the pool ended
    the hold. The turn is stopped. NOT a failed attempt (stage 4.3/4.5: "re-queued under the same
    lease id"; "a lost hold stops the turn, and the run keeps the same lease id and its place in
    line"): every admitted graph releases with ``keep_requeued=True`` -- the run waits for the SAME
    hold when the pool kept it in line, and asks afresh when the pool ended it -- then replays the
    node. A refusal that is a property of the run (deadline, ...) is never raised as HoldLost.

    Live 2026-09-26..28: 19 runs failed on ``HoldLost`` (each recall spent one of three attempts;
    self-sense failed on the first), all of them the pool taking a seat back, none the run's fault."""

    release_reason = "hold_lost"


class HoldPreempted(HoldLost):
    """An urgent run took this run's slot mid-node; the pool re-queued the hold in its original
    place. The node replays when it is granted again. Not a failed attempt. The one HoldLost that
    records ``run.preempted`` (via release's pool read) and is released as ``urgent_preempt``."""

    release_reason = URGENT_PREEMPT


class HoldYielded(HoldLost):
    """A live car session took this run's slot. The pool re-queued the hold in its original place.
    The node replays when the session ends. Not a failed attempt. Records ``run.yielded``."""

    release_reason = BODY_SESSION


# ``AdmissionDeps.lease`` outcomes (resource_wait's decision).
GRANTED, WAITING, GONE, REFUSED = "granted", "waiting", "gone", "refused"


@dataclass
class AdmissionDeps:
    # resource_request: make sure the run has a live pool hold request -> state update
    register: Callable[[dict], Awaitable[dict]]
    # resource_wait: the pool's answer for the run's hold -> (GRANTED|WAITING|GONE|REFUSED, state update)
    lease: Callable[[dict], Awaitable[tuple[str, dict]]]
    execute: Callable[[dict, Callable], Awaitable[dict]]
    # (state, reason, keep_requeued=False) -> state update clearing ``lease`` (and ``hold`` unless kept)
    release: Callable[..., Awaitable[dict]]
    event: Callable[[dict, str, dict], Awaitable[None]]
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    max_attempts: int = 3
    retry_base_seconds: float = 30.0
    retry_max_seconds: float = 300.0
    # Node boundary: deadline + control, then heartbeat the hold. Returns the (possibly now
    # released) lease; never waits for a GPU -- the tail nodes do not use one.
    guard: Callable[[dict], Awaitable[dict | None]] | None = None
    # Door-A: keep heartbeating the run's hold after ``finish`` until Hub releases it.
    keep_for_outreach: Callable[[dict], Awaitable[None]] | None = None
    # One pool read: did the pool take this run's hold back (re-queued it: urgent pause, a recall past
    # its grace, a lost heartbeat)? The release reason to use (``urgent_preempt`` / ``hold_lost``), or
    # None. For a node whose failed turn comes back as a result rather than an exception.
    requeued: Callable[[dict], Awaitable[str | None]] | None = None
    # Bound on pool take-backs per run (DURABLE_RUNS_HOLD_MAX_TAKEBACKS); 0 = unbounded. A take-back
    # is not a failed attempt, but a step that never fits the seats it lands on must not replay
    # forever: past this many, the run fails with ``hold_takeback_limit``.
    max_takebacks: int = 0
    # A step whose RPC was published to nobody (its service restarting in a deploy) waits
    # base * 2^(n-1) s (capped at max) and replays, no attempt spent, at most this many times per
    # run (DURABLE_RUNS_LISTENER_WAIT_*). 0 = off: the failure takes the normal attempt path.
    listener_wait_max_tries: int = 6
    listener_wait_base_seconds: float = 60.0
    listener_wait_max_seconds: float = 300.0


# Urgent runs (brief.urgent) must end in a report within minutes: at most two
# attempts per node, 10 s·2^n backoff. Never looser than the service budget.
URGENT_MAX_ATTEMPTS = 2
URGENT_RETRY_BASE_SECONDS = 10.0


def retry_cannot_finish(state: dict, retry_at: datetime, attempt_sec: float | None = None) -> bool:
    """A retry starting at ``retry_at`` cannot get a whole attempt before the run's deadline.

    An attempt is ``brief.timeout_sec`` long, and the motor inside it is budgeted from that
    same figure (Hub keeps a finalize reserve out of it), so a retry with less left than one
    attempt is cut by ``workflow_deadline`` mid-motor and ends with nothing: run a153451fe423's
    attempt 2 restarted from zero with ~290 s of a 900 s attempt left. Runs with no deadline
    (or no timeout on the brief) always retry, as before. ``attempt_sec`` overrides the brief's
    figure for a node whose attempt is shorter (self-sense: one question's share)."""
    deadline = (state.get("admission") or {}).get("deadline_at")
    timeout = attempt_sec or (state.get("brief") or {}).get("timeout_sec")
    if not deadline or not timeout:
        return False
    left = (datetime.fromisoformat(deadline) - retry_at).total_seconds()
    return left < float(timeout)


def retry_budget(admission: AdmissionDeps, state: dict) -> tuple[int, float]:
    """(max_attempts, retry_base_seconds) for this run."""
    if is_urgent(state):
        return min(admission.max_attempts, URGENT_MAX_ATTEMPTS), URGENT_RETRY_BASE_SECONDS
    return admission.max_attempts, admission.retry_base_seconds


# Exception types a retry cannot fix: the same checkpointed input raises them again, so they fail
# the run on the spot instead of spending the GPU on more attempts. Classified by type, never by
# matching error strings.
#
# * TypeError / LookupError / AttributeError / NameError / NotImplementedError / AssertionError:
#   programming errors.
# * ValueError (pydantic ``ValidationError`` and ``json.JSONDecodeError`` are subclasses): the
#   attempt's input cannot satisfy the contract -- a code or input bug, and the same checkpointed
#   input raises it again. A graph whose parse failures recover on a fresh sample without this
#   policy (journal.compose, memory.episode_distill: explicit minimum attempts) keeps its own.
#
# EXCEPT ``ModelOutputRejected`` (a ValueError subclass, ``orion/cognition/model_output.py``): the
# node's own parser says the MODEL's answer broke the contract, and a fresh sample can pass. It is a
# bounded attempt like a transport error. #2899 classed these as deterministic on 14 days of data
# to 2026-10-23 (curiosity.compaction: 22 runs ended on TopicPass body too long / bad refs / over
# budget); failing them fast then stopped compaction dead -- 0 batches saved from 2026-10-24 00:42Z
# over 9 runs -- since each accepted batch is saved before the next call and a retry is what got
# the next batch through. Compaction now also constrains its answers with a JSON schema. Only code
# that parses an LLM answer raises it; any other ValueError still fails at once.
#
# Everything else -- TimeoutError, OSError/ConnectionError, RuntimeError from a failed turn or
# transport (HarnessTurnFailed, SelfSenseAskFailed, ReflectLlmCallFailed) -- is transient: a
# bounded, backed-off attempt.
DETERMINISTIC_ERRORS: tuple[type[BaseException], ...] = (
    ValueError, TypeError, LookupError, AttributeError, NameError, NotImplementedError, AssertionError,
)


def is_deterministic(exc: BaseException) -> bool:
    """True when retrying ``exc`` cannot help (see ``DETERMINISTIC_ERRORS``). A rejected model
    answer (``ModelOutputRejected``) is never deterministic: the next sample differs."""
    if isinstance(exc, ModelOutputRejected):
        return False
    return isinstance(exc, DETERMINISTIC_ERRORS) or getattr(exc, "never_retry", False) is True


# hold.listener_wait: the hold dict of a run parked by ``listener_wait`` (value: the firing case's
# count, read only as a truthy marker; ``hold.case`` names the case). ``register`` keeps the
# run waiting (no pool request) until hold.retry_at; ``_hold_ready`` resumes it then.
LISTENER_WAIT_HOLD_KEY = "listener_wait"


# Which kind of missing listener a ``listener_wait`` was for (``run.listener_wait`` detail ``case``).
PUBLISHED_TO_NOBODY = "published_to_nobody"   # the request reached no worker: a replay duplicates nothing
LOST_IN_FLIGHT = "lost_in_flight"             # a worker got it, then its listener vanished mid-reply
# A step waited 30 s for a Postgres connection and got none (psycopg_pool.PoolTimeout). Transient: the
# pool frees up. Where in the step it fired is unknown (a model turn may already have run), so it is
# replayed only by a workflow that declared its step duplicate-safe, under the LOST_IN_FLIGHT cap.
# Live 2026-12-08: 129 reading and round-up runs failed on their first PoolTimeout.
POOL_TIMEOUT = "pool_timeout"

# A chat turn holds no GPU, and the GPU pool gave one of its model calls no card (busy, restarting, or shedding heat). Juniper
# waits, so the first waits are short. The run's own deadline ends the waiting; the count is only a backstop.
NO_GPU = "no_gpu"
NO_GPU_WAITS_MAX = 30
NO_GPU_WAIT_BASE_SECONDS = 15.0


# A wonder sitting found Juniper talking, or the body busy, before its next turn. Its saved turns are never asked again,
# so it waits as long as the run's deadline allows. The wait is Hub's own 5 quiet minutes; the count is only a backstop.
WONDER_IN_FLIGHT_RESENDS = 3   # Hub restarts one sitting waits out free of charge: every saved turn is kept, none is asked twice
WAITS_FOR_QUIET = "waits_for_quiet"
QUIET_WAITS_MAX = 100
QUIET_WAIT_SECONDS = 300.0


def _is_pool_timeout(exc: BaseException) -> bool:
    try:
        from psycopg_pool import PoolTimeout
    except ImportError:  # pragma: no cover -- psycopg_pool is a service requirement
        return False
    return isinstance(exc, PoolTimeout)


def listener_absence(exc: BaseException | None) -> tuple[str, BaseException] | None:
    """``(case, error)`` for the ``RpcNoListener`` behind ``exc``, or None. Follows
    ``__cause__``/``__context__`` because some steps wrap their transport error (self-sense:
    ``SelfSenseAskFailed from exc``). Classified by type, never by message. The first
    ``RpcNoListener`` on the chain decides: a delivered request orphaned later
    (``LOST_IN_FLIGHT``) stays that, whatever earlier publish-time failure it chains to."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, RpcPublishedToNobody):
            return PUBLISHED_TO_NOBODY, exc
        if isinstance(exc, RpcNoListener):
            return LOST_IN_FLIGHT, exc
        if _is_pool_timeout(exc):
            return POOL_TIMEOUT, exc
        if getattr(exc, "waits_for_gpu", False) is True:
            return NO_GPU, exc
        if getattr(exc, "waits_for_quiet", False) is True:
            return WAITS_FOR_QUIET, exc
        seen.add(id(exc))
        exc = exc.__cause__ if exc.__cause__ is not None else (None if exc.__suppress_context__ else exc.__context__)
    return None


def published_to_nobody(exc: BaseException | None) -> RpcPublishedToNobody | None:
    """The ``RpcPublishedToNobody`` behind ``exc``, or None (``listener_absence``). Only the
    publish-time case: a request that was delivered and lost its listener while awaiting the
    reply may already have done work."""
    found = listener_absence(exc)
    return found[1] if found is not None and found[0] == PUBLISHED_TO_NOBODY else None  # type: ignore[return-value]


async def listener_wait(admission: AdmissionDeps, state: dict, exc: BaseException, *, waiting: dict,
                        extra: dict | None = None, attempt_sec: float | None = None,
                        in_flight_resends: int = 0) -> dict | None:
    """A step's RPC lost its listener: the service that answers it is restarting. Live
    2026-10-31: 16 reading runs failed this way in four bursts, each a redeploy.

    ``published_to_nobody``: nobody received the request, so replaying it duplicates nothing.
    Counted in ``listener_waits``, at most ``listener_wait_max_tries`` per run.

    ``LOST_IN_FLIGHT`` (delivered, then the listener vanished "while awaiting its reply"): a
    worker may have done work, and a request that itself crashes the worker would loop. Only a
    workflow that declares its step duplicate-safe opts in, with ``in_flight_resends`` (its own
    cap, owned where the workflow is defined; 0 = today: the caller's attempt path runs). Counted
    separately in ``listener_in_flight_resends``. Live 2026-11-03: 3 readings failed this way
    during Hub redeploys at 18:12 and 18:26 UTC.

    ``NO_GPU``: the pool refused a chat turn's own model call. Counted in ``no_gpu_waits``, 15 s doubling to
    ``listener_wait_max_seconds``, until the run's deadline leaves no whole attempt.

    ``WAITS_FOR_QUIET``: a wonder sitting may not go on while Juniper is talking. Counted in ``quiet_waits``, 5 minutes
    each, until the run's deadline leaves no whole attempt.

    Either way the hold is handed back (nothing to run on it meanwhile), the run is parked until
    ``retry_at`` -- ``hold.retry_at`` for a graph that goes straight to ``resource_request``
    (``register`` waits it out), plus ``retry_at`` on the state for a graph with a ``retry_wait``
    node -- and the step replays. No attempt is spent.

    None (the caller's normal failure handling runs, as before this existed) when the error is
    anything else, the feature is off (``listener_wait_max_tries`` 0 turns off every case), the
    case's counter is spent, or the wait would leave no whole attempt before the run's deadline.

    A graph that passes ``in_flight_resends > 0`` must declare ``listener_in_flight_resends`` in
    its state TypedDict (LangGraph drops undeclared keys: the cap would never trip;
    tests/test_listener_wait.py checks every graph that opts in)."""
    found = listener_absence(exc)
    if found is None:
        return None
    case, err = found
    max_tries, base, cap = (admission.listener_wait_max_tries, admission.listener_wait_base_seconds,
                            admission.listener_wait_max_seconds)
    counter = "listener_waits"
    if case in (LOST_IN_FLIGHT, POOL_TIMEOUT):
        # POOL_TIMEOUT shares the in-flight cap and counter: both may replay work already done.
        max_tries, counter = min(max_tries, max(int(in_flight_resends), 0)), "listener_in_flight_resends"
    if case == NO_GPU and max_tries > 0:
        max_tries, base, counter = NO_GPU_WAITS_MAX, min(base, NO_GPU_WAIT_BASE_SECONDS), "no_gpu_waits"
    if case == WAITS_FOR_QUIET and max_tries > 0:
        max_tries, base, cap, counter = QUIET_WAITS_MAX, QUIET_WAIT_SECONDS, QUIET_WAIT_SECONDS, "quiet_waits"
    if is_urgent(state):
        # Urgent runs end in a report within minutes: the urgent retry budget bounds the wait too.
        max_tries, base = min(max_tries, URGENT_MAX_ATTEMPTS), min(base, URGENT_RETRY_BASE_SECONDS)
        cap = min(cap, base * 2 ** max(max_tries - 1, 0))
    if max_tries <= 0:
        return None
    count = int(state.get(counter) or 0) + 1
    if count > max_tries:
        return None
    delay = min(cap, base * 2 ** (count - 1))
    retry_at = admission.now() + timedelta(seconds=delay)
    if retry_cannot_finish(state, retry_at, attempt_sec):
        return None
    released = await admission.release(state, "listener_absent")
    at = retry_at.isoformat()
    label = {PUBLISHED_TO_NOBODY: "listener_wait", POOL_TIMEOUT: "pool_wait", NO_GPU: "no_gpu_wait",
             WAITS_FOR_QUIET: "quiet_wait"}.get(case, "listener_wait_in_flight")
    error = f"{label}:{count}/{max_tries}: {err}"[:500]
    logger.warning("durable_listener_wait run=%s case=%s waits=%s retry_in=%.0fs err=%s", state.get("run_id"),
                   case, count, delay, err)
    await admission.event(state, "run.listener_wait",
                          {"waits": count, "case": case, "retry_at": at, "error": str(err)[:300],
                           "attempts_spent": int(state.get("attempt") or 0)})    # unchanged by this wait
    update = {**released, **waiting, counter: count, "last_error": error,
              "hold": {"retry_at": at, LISTENER_WAIT_HOLD_KEY: count, "case": case}, **(extra or {})}
    if waiting.get("status") == "retrying":
        update["retry_at"] = at   # a retry_wait node sleeps on the state's retry_at
    return update


def _retry_at(admission: AdmissionDeps, attempt: int, retry_base: float, backoff: bool) -> datetime:
    delay = min(admission.retry_max_seconds, retry_base * 2 ** (attempt - 1)) if backoff else 0.0
    return admission.now() + timedelta(seconds=delay)


def retry_would_run(admission: AdmissionDeps, state: dict, *, attempt_sec: float | None = None,
                    backoff: bool = True, after_sec: float = 0.0) -> bool:
    """Whether ``failed_attempt`` would retry this state rather than fail it (budget left and a whole
    attempt fits before the deadline). For a node that may keep a weak result instead of failing:
    it retries only when a retry will actually run. ``after_sec`` asks it ahead of time: would a retry
    run if this attempt ended that many seconds from now."""
    attempt = int(state.get("attempt") or 0) + 1
    max_attempts, retry_base = retry_budget(admission, state)
    if attempt >= max_attempts:
        return False
    retry_at = _retry_at(admission, attempt, retry_base, backoff) + timedelta(seconds=after_sec)
    return not retry_cannot_finish(state, retry_at, attempt_sec)


async def failed_attempt(admission: AdmissionDeps, state: dict, exc: BaseException, *, waiting: dict,
                         extra: dict | None = None, attempt_sec: float | None = None,
                         backoff: bool = True) -> dict:
    """The one retry policy for a work node whose attempt raised (shared by every admitted graph
    that uses it, so a run resumes from its checkpoint instead of going terminal on the first
    error). Returns the state update:

    * deterministic (``is_deterministic``): released, ``failed``, ``last_error`` prefixed
      ``deterministic:`` -- no retry loop on an error that cannot change;
    * budget spent (``retry_budget``) or a retry that cannot get a whole attempt before the
      deadline (``retry_cannot_finish``): released, ``failed``;
    * otherwise: released with ``keep_requeued=True`` (a hold the pool already re-queued keeps its
      lease_id and place), ``attempt`` +1, exponential ``retry_at``, and ``waiting`` merged in --
      the caller's resume status (``{"status": "retrying", "retry_node": None}`` for a graph with
      a ``retry_wait`` node, ``{"status": "waiting_resource"}`` for one that re-queues at once).

    ``extra`` is merged into every outcome (e.g. the failed turn's identity, partial answers).
    ``backoff=False`` for a graph with no ``retry_wait`` node: the retry starts now, so the
    deadline check uses now and no ``retry_at`` is written (it would be a lie)."""
    parked = await listener_wait(admission, state, exc, waiting=waiting, extra=extra, attempt_sec=attempt_sec)
    if parked is not None:
        return parked
    attempt = int(state.get("attempt") or 0) + 1
    error = f"{type(exc).__name__}: {exc}"[:500]
    extra = extra or {}
    if is_deterministic(exc):
        released = await admission.release(state, "attempt_failed")
        return {**released, "status": "failed", "attempt": attempt,
                "last_error": f"deterministic: {error}"[:500], **extra}
    max_attempts, retry_base = retry_budget(admission, state)
    if attempt >= max_attempts:
        released = await admission.release(state, "attempt_failed")
        return {**released, "status": "failed", "attempt": attempt, "last_error": error, **extra}
    retry_at = _retry_at(admission, attempt, retry_base, backoff)
    if retry_cannot_finish(state, retry_at, attempt_sec):
        # A doomed retry only burns the GPU until the deadline kills it: end now.
        released = await admission.release(state, "attempt_failed")
        return {**released, "status": "failed", "attempt": attempt,
                "last_error": f"retry_skipped_insufficient_time: {error}"[:500], **extra}
    # A hold still granted (at this generation or, since nothing heartbeats it through the
    # backoff, a newer one) is handed back.
    released = await admission.release(state, "attempt_failed", keep_requeued=True)
    return {**released, **waiting, "attempt": attempt, "last_error": error,
            **({"retry_at": retry_at.isoformat()} if backoff else {}), **extra}


def retry_wait_node(admission: AdmissionDeps):
    """The backoff a ``failed_attempt`` retry waits out: an interrupt until ``retry_at`` (the
    runtime re-drives the run once it passes; ``TIMED_WAIT_NODES``)."""
    from langgraph.types import interrupt

    async def retry_wait(state) -> dict:
        until = datetime.fromisoformat(state["retry_at"])
        if admission.now() < until:
            interrupt({"reason": "retrying", "until": state["retry_at"]})
        return {"status": "retrying"}

    return retry_wait


async def taken_back(admission: AdmissionDeps, state: dict, reason: str, error: str, waiting: dict) -> dict:
    """The pool took the run's hold back mid-node: keep the re-queued hold (``keep_requeued``) and
    return ``waiting`` so the node replays -- no attempt spent. Counted in ``hold_takebacks``; past
    ``admission.max_takebacks`` the run fails instead (``hold_takeback_limit:<n>``)."""
    count = int(state.get("hold_takebacks") or 0) + 1
    if admission.max_takebacks and count > admission.max_takebacks:
        released = await admission.release(state, "hold_takeback_limit")
        return {**released, "status": "failed", "hold_takebacks": count,
                "last_error": f"hold_takeback_limit:{admission.max_takebacks}: {error}"[:500]}
    released = await admission.release(state, reason, keep_requeued=True)
    return {**released, **waiting, "hold_takebacks": count, "last_error": error[:500]}


async def replay_if_requeued(admission: AdmissionDeps, state: dict, waiting: dict,
                             exc: BaseException | None = None) -> dict | None:
    """A node's turn came back failed: if the pool says it took the hold back meanwhile, the failure
    is the pool's (the turn's calls could not attach to the aborted hold). Returns ``taken_back``'s
    update (the node replays, or the take-back limit fails the run); None when it was a real failure, or when ``exc``
    is never retried (Orion's no): the turn was answered, whatever the pool did after."""
    if getattr(exc, "never_retry", False) is True:
        return None
    reason = None if admission.requeued is None else await admission.requeued(state)
    if not reason:
        return None
    return await taken_back(admission, state, reason, f"HoldLost: gpu_hold_requeued:{reason}", waiting)


def resource_nodes(admission: AdmissionDeps):
    """``resource_request`` / ``resource_wait`` shared by every admitted workflow graph."""
    from langgraph.types import interrupt

    async def resource_request(state) -> dict:
        return {"lease": None, **await admission.register(dict(state))}

    async def resource_wait(state) -> dict:
        # The hold was requested (and checkpointed) by the preceding node. Re-evaluation after the
        # interrupt always asks the pool again; a wakeup payload is never a grant.
        outcome, update = await admission.lease(dict(state))
        if outcome == WAITING:
            interrupt({"reason": "waiting_resource", "run_id": state["run_id"]})
            outcome, update = await admission.lease(dict(state))
        return update

    def after_wait(state) -> str:
        if state.get("lease"):
            return "granted"
        return "failed" if state.get("status") == "failed" else "request"

    return resource_request, resource_wait, after_wait


def build_admitted_graph(deps: Deps, admission: AdmissionDeps, checkpointer: Any):
    from langgraph.graph import END, START, StateGraph

    original = make_nodes(deps)
    resource_request, resource_wait, after_wait = resource_nodes(admission)

    async def harness_turn(state: CuriosityRunState) -> dict:
        # The identity this attempt was (or would have been) issued under,
        # captured from the same state the wrapped node derives it from.
        # Every failure return below clears `lease`, after which it can no
        # longer be re-derived -- so a failed attempt stashes it here for the
        # terminal `failed` detail. Guarded: a malformed lease must still
        # raise inside the try below and take the release/attempt path.
        failed_meta = failed_turn_meta(state)
        try:
            result = await admission.execute(dict(state), original["harness_turn"])
            return {**result, "status": "running", "last_error": None, "retry_at": None}
        except WorkflowDeadline:
            released = await admission.release(dict(state), "workflow_deadline")
            return {**released, "status": "failed", "last_error": "workflow_deadline", **failed_meta}
        except RunControlPending:
            raise
        except HoldRecalled as exc:
            # Released by the runtime (before start, or mid-node on H6 ``background_max_hold``):
            # straight back to resource_request for a fresh acquire. Does not spend an attempt
            # (same as HoldLost). Mid-node max-hold gets retry_base backoff so an armed short-cap
            # window cannot burn a partial turn every heartbeat (Orion r1 on PR #4509).
            delay = 0.0
            if "max_hold" in str(exc):
                _, retry_base = retry_budget(admission, state)
                delay = float(retry_base)
            return {"status": "retrying", "lease": None, "hold": None, "retry_node": None,
                    "retry_at": (admission.now() + timedelta(seconds=delay)).isoformat()}
        except HoldLost as exc:
            # The pool took the hold back (urgent pause, recall past its grace, lost heartbeat): wait
            # for the same hold again now (or ask afresh if the pool ended it), attempt untouched.
            update = await taken_back(admission, dict(state), exc.release_reason, f"{type(exc).__name__}: {exc}",
                                      {"status": "retrying", "retry_node": None,
                                       "retry_at": admission.now().isoformat()})
            return {**update, **failed_meta}
        except Exception as exc:
            # GraphBubbleUp/interrupt is a BaseException and is not caught here.
            waiting = {"status": "retrying", "retry_node": None}
            if (state.get("brief") or {}).get("line") == "wonder":
                parked = await listener_wait(admission, dict(state), exc, waiting=waiting, extra=failed_meta,
                                             in_flight_resends=WONDER_IN_FLIGHT_RESENDS)
                if parked is not None:
                    return parked
            return await failed_attempt(admission, dict(state), exc, waiting=waiting, extra=failed_meta)

    async def run_started(state: CuriosityRunState) -> dict:
        return {"status": "running"}

    retry_wait = retry_wait_node(admission)

    def guarded_tail(name, operation):
        async def tail(state):
            state = dict(state)
            if admission.guard is not None:
                # Deadline/control, and the hold's heartbeat. A recalled or lost hold is let go here
                # (the node boundary the pool's clawback grace waits for); the tail itself needs no GPU.
                state["lease"] = await admission.guard(state)
                if state["lease"] is None:
                    state["hold"] = None
            try:
                result = await operation(state)
            except RunControlPending:
                raise
            except Exception as exc:
                attempts = dict(state.get("tail_attempts") or {})
                attempts[name] = attempts.get(name, 0) + 1
                released = await admission.release(state, "node_failed")
                max_attempts, retry_base = retry_budget(admission, state)
                delay = min(admission.retry_max_seconds, retry_base * 2 ** (attempts[name]-1))
                return {**released, "status": "failed" if attempts[name] >= max_attempts else "retrying",
                        "last_error": f"{type(exc).__name__}: {exc}"[:500],
                        "tail_attempts": attempts, "retry_node": name,
                        "retry_at": (admission.now()+timedelta(seconds=delay)).isoformat()}
            # A control received on another replica while the side effect was in flight stops
            # every subsequent node and completion handoff.
            if admission.guard is not None:
                state["lease"] = await admission.guard(state)
                if state["lease"] is None:
                    state["hold"] = None
            return {**result, "status": "running", "lease": state.get("lease"), "hold": state.get("hold"),
                    "retry_node": None}
        return tail

    async def failed(state: CuriosityRunState) -> dict:
        released = await admission.release(dict(state), "failed")
        return {**released, "status": "failed"}

    async def finish(state: CuriosityRunState) -> dict:
        # Door-A (2026-09-22): when Orion asked to share, keep the run's pool hold through Hub's
        # composition turn. finish_detail carries the hold's ref (``gpu_lease``); Hub releases it
        # via /runs/{id}/release-outreach-lease, and durable-runs heartbeats it until then.
        # Urgent runs end in a report, never in Hub's Door-A composition, so nothing would ever
        # release a kept hold: always hand it back here.
        outcome = state.get("outcome") or {}
        lease = state.get("lease")
        if bool(outcome.get("reach_out")) and lease and not is_urgent(state):
            if admission.guard is not None:
                try:
                    lease = await admission.guard(dict(state))
                except Exception:  # noqa: BLE001 -- the run is done; Hub re-checks the hold with the pool
                    logger.warning("door_a_hold_check_failed run=%s", state.get("run_id"), exc_info=True)
            if lease:
                await admission.event(state, "run.outreach_pending", {**lease, "lane": lease.get("role")})
                if admission.keep_for_outreach is not None:
                    await admission.keep_for_outreach({**dict(state), "lease": lease})
                return {"status": "completed", "lease": lease}
        released = await admission.release(dict(state), "completed")
        return {**released, "status": "completed"}

    g = StateGraph(CuriosityRunState)
    nodes = {**original, "resource_request": resource_request, "resource_wait": resource_wait,
             "run_started": run_started, "harness_turn": harness_turn, "retry_wait": retry_wait, "failed": failed, "finish": finish}
    for name in CURIOSITY_NODES[1:-1]:
        nodes[name] = guarded_tail(name, original[name])
    for name, node in nodes.items():
        g.add_node(name, node)
    g.add_edge(START, "resource_request")
    g.add_conditional_edges("resource_request", lambda s: "failed" if s.get("status") == "failed" else "resource_wait")
    g.add_conditional_edges("resource_wait", after_wait,
                            {"granted": "run_started", "request": "resource_request", "failed": "failed"})
    g.add_edge("run_started", "harness_turn")
    g.add_conditional_edges("harness_turn", lambda s: {"retrying": "retry_wait", "failed": "failed"}.get(s.get("status"), "read_turn_result"))
    g.add_conditional_edges("retry_wait", lambda s: s.get("retry_node") or "resource_request")
    for a, b in zip(CURIOSITY_NODES[1:], CURIOSITY_NODES[2:]):
        g.add_conditional_edges(a, lambda s, successor=b: "retry_wait" if s.get("status") == "retrying" else "failed" if s.get("status") == "failed" else successor)
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)
