"""dream.carry: one dream carried through words and pictures (admitted only).

Design: docs/superpowers/specs/2026-10-10-dream-carry-through-design.md ("As built").
Contract: orion/schemas/dream_carry.py.

    next_hop -> resource_request -> resource_wait -> text_hop -> next_hop        (even hop: text)
    next_hop -> image_submit -> image_wait (polls itself) -> next_hop             (odd hop: image)
    next_hop -> finish_dream -> finish                                            (all hops made)
    any hop stage: retry_wait -> same stage;  deadline / terminal -> finish_dream (partial)

* **text hop** (even index): one ``DreamCarryStepRequestV1(step="text")`` to orion-dream, run
  under the run's own LLM hold (``llm.route.metacog_background``) exactly like journal.compose's
  compose node: ``resource_request -> resource_wait -> text_hop`` under ``AdmissionRuntime.execute``,
  the hold released as soon as the answer is checkpointed. A ``retry`` answer (or transport trouble)
  hands the hold back, backs off and asks again; it never spends an attempt (as reverie.visual).
* **image hop** (odd index): a child ``reverie.visual`` run submitted inside durable-runs (the
  store, not the bus) with ``dream_hop`` set: it paints the previous text hop's ``image_prompt`` and
  captions it. Its run id is deterministic per (carry, hop), so a replayed submit dedupes. The carry
  holds nothing while it waits: ``image_wait`` re-reads the child's terminal fact every
  ``child_poll_sec`` (an interrupt, woken by the driver at ``retry_at``). A child that ends without a
  picture for a retryable reason (its window ran out deferring to heat, busy, resource) is replaced
  by a fresh child for the same hop (dispatch ``...:r<n>``) after a backoff, at most
  ``child_max_attempts`` per hop and only while ``child_min_window_sec`` of the carry is left.
* **finish_dream**: ``step="finish"`` with every hop made and ``stopped_reason``; orion-dream
  publishes the dream. It keeps retrying for ``finish_grace_sec`` past the deadline so a partial
  carry is still written; after that the run fails with the last error.
* **Deadline** (``admission.deadline_at``): any hop stage past it goes to ``finish_dream`` with
  ``stopped_reason="deadline at hop N: <last reason>"``: partial, never failed-and-empty. A carry
  that made no hop at all has nothing to write and fails instead (no empty dream).
* Hops already in the checkpoint are never redone: the next hop index is ``len(hops)``.
* **Orion's now** (#3972, ``DREAM_CARRY_NOW_ENABLED``): ``next_hop`` reads GET /temporal-self/now?organ=dream once,
  just before hop 0 is requested (``reader_run_ref = dream_carry:<run_id>``, an explicit ``since``: the later of
  NOW_LOOKBACK ago and the dream organ's newest closed read (a carry's or the day dream's), so carries do not repeat each other;
  an inspection read that never moves the dream organ's cursor, so carries never shrink dream.day's window), and
  checkpoints ``now_shown_id`` and the items. Hop 0's request carries the items; its result's ``now_cites`` (kept
  again to the shown ids) are checkpointed. When the run ends at finish (done, terminal or past its grace), the
  cites (possibly none) are posted to /temporal-self/now/use, which closes the read. Only a run whose hop 0 came
  back closes (the model answered having seen the now); otherwise the read stays open ("shown, never closed").
  A crash between the GET and the checkpoint re-reads: the first row stays open (rare, harmless to any cursor).
  The now unavailable -> the carry runs as before; a failed close never fails the run. An orion-dream older than
  #3972 refuses ``now`` (invalid_request): hop 0 is asked again without it (now_status=refused, never closed).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
from typing import Any, Awaitable, Callable, Optional, TypedDict
from uuid import NAMESPACE_URL, uuid5

from app.admitted_graph import (
    AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, resource_nodes, taken_back,
)
from orion.schemas.dream_carry import (
    NOW_MAX_ITEMS,
    DreamCarryBriefV1,
    DreamCarryHopV1,
    DreamCarryStepRequestV1,
    DreamCarryStepResultV1,
    clip_image_prompt,
    dream_hop_dispatch_id,
)
from orion.schemas.dream_day import DreamDayNowItemV1
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.resource_admission import ResourceRequirementV1
from orion.schemas.reverie_visual import VisualRunRequestV1
from orion.schemas.reverie_visual_run import (
    REVERIE_VISUAL_HOLD_LANE,
    REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC,
    REVERIE_VISUAL_WORKFLOW,
    DreamHopImageV1,
    ReverieVisualRunBriefV1,
    reverie_visual_run_id,
)
from orion.schemas.temporal_self import NOW_MAX_CITES, TemporalNowV1

logger = logging.getLogger("orion-durable-runs.dream_carry")

# The reader_run_ref / citing_ref prefix of a carry's read of the now (#3972).
NOW_RUN_REF_PREFIX = "dream_carry"
# How far back a carry's now looks at most (the endpoint's own default window for a reader with no cursor). A carry
# reads from the later of this and the dream organ's newest closed read (a carry's or the day dream's) (app/admission_runtime.py _carry_now_deps), so
# consecutive carries are shown what is new since the last one, not the same day's top items again.
NOW_LOOKBACK = timedelta(hours=24)
# orion-dream's answer to a request it cannot validate (app/carry_listener.py _invalid_result).
INVALID_REQUEST = "invalid_request"

# How often a waiting image hop re-reads its child's terminal fact (one indexed row read).
CHILD_POLL_SEC = 30.0
DEFAULT_FINISH_GRACE_SEC = 1800.0
DEFAULT_CHILD_MAX_ATTEMPTS = 3
DEFAULT_CHILD_MIN_WINDOW_SEC = 900.0
DEFAULT_CHILD_WINDOW_SEC = 2400.0
DEFAULT_CHILD_RETRY_GAP_SEC = 900.0
# A child that ended without a picture for one of these may be replaced by a fresh child: its window
# ran out deferring (reverie.visual's only failure is its deadline), or thought deferred the run.
RETRYABLE_CHILD_ERRORS = frozenset({"retry_window_expired", "workflow_deadline"})
RETRYABLE_CHILD_OUTCOMES = frozenset({"deferred_thermal", "deferred_busy", "deferred_resource", "unknown"})
# Floor for any backoff, including an orion-dream retry_after_sec of 0.
MIN_BACKOFF_SEC = 1.0
# The child outcome that means "a picture was painted and seen".
PRODUCED = "produced"
# DreamHopImageV1.prompt's max_length: a text hop's image_prompt is clipped to it as well as to words.
IMAGE_PROMPT_MAX_CHARS = 1000

# (request, budget_sec) -> result. Raises on transport/identity trouble (a retry, never an attempt).
CarryStep = Callable[[DreamCarryStepRequestV1, float | None], Awaitable[DreamCarryStepResultV1]]
# Submit one child reverie.visual run (idempotent per run_id).
SubmitChild = Callable[[DurableRunRequestV1], Awaitable[Any]]
# (child run_id) -> (terminal status, terminal detail), or None while it is still running.
ChildTerminal = Callable[[str], Awaitable[tuple[str, dict] | None]]
# (run_id) -> Orion's now for the dream organ. Raises when it is unavailable (off, down, invalid).
ReadNow = Callable[[str], Awaitable[TemporalNowV1]]
# (shown_id, cites, citing_ref) -> the use endpoint's answer. Closes the read. Raises on failure.
CloseNow = Callable[[str, list[str], str], Awaitable[Any]]


def now_run_ref(run_id: str) -> str:
    return f"{NOW_RUN_REF_PREFIX}:{run_id}"


@dataclass
class DreamCarryDeps:
    run_step: CarryStep
    submit_child: SubmitChild
    child_terminal: ChildTerminal
    finish_grace_sec: float = DEFAULT_FINISH_GRACE_SEC
    child_poll_sec: float = CHILD_POLL_SEC
    # Children per image hop (the first one included) before a retryable miss stops the carry.
    child_max_attempts: int = DEFAULT_CHILD_MAX_ATTEMPTS
    # A fresh child is only worth submitting with at least this much of the carry left.
    child_min_window_sec: float = DEFAULT_CHILD_MIN_WINDOW_SEC
    # One child's own window (capped at REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC): a hot cabinet must not
    # keep thought's single painting slot on a dream picture for hours.
    child_window_sec: float = DEFAULT_CHILD_WINDOW_SEC
    # Least wait before a replacement child (thought's 600 s cooldown + a baseline tick), so a waking
    # painting can claim the slot in between.
    child_retry_gap_sec: float = DEFAULT_CHILD_RETRY_GAP_SEC
    # Orion's now (#3972): None = off (DREAM_CARRY_NOW_ENABLED=false): no read, no close.
    read_now: Optional[ReadNow] = None
    close_now: Optional[CloseNow] = None


class DreamCarryState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict
    admission: dict
    requested_at: str
    attempt: int
    hold_takebacks: int
    lease: dict | None
    hold: dict | None
    hold_seq: int
    turn_fence: int
    status: str
    last_error: str | None
    retry_at: str | None
    retry_node: str | None
    route: str
    # Every hop made, in order (DreamCarryHopV1 dumps). The next hop's index is len(hops).
    hops: list
    step_calls: dict
    retries: int
    retry_streak: int
    # The last stage reason (a deferral being retried, ...): what a deadline stop names.
    reason: str | None
    # Why the carry finished short; None when every hop was made.
    stopped_reason: str | None
    # The image hop currently waited on, and every child submitted.
    child_run_id: str | None
    child_hop: int | None
    # Which child of the current image hop is (or will be) submitted: 0 first, then 1, 2, ...
    # Bumped in image_wait before image_submit runs again, so a replayed submit dedupes.
    child_attempt: int
    child_run_ids: list
    dream_id: str | None
    started_at: str | None
    finished_at: str | None
    # Orion's now (#3972): read once before hop 0, carried to finish. now_status: ok | empty | unavailable | refused
    # (an orion-dream older than #3972 refused the field; hop 0 asked again without it, read never closed).
    now_status: str | None
    now_shown_id: str | None
    now_candidates: int | None   # experiences in the read's window (the now shows at most NOW_MAX_ITEMS of them)
    now_dropped: int | None      # of those, not shown (any cut)
    now_items: list        # DreamDayNowItemV1 dumps, what hop 0 is shown
    now_cites: list        # event ids hop 0 cited, kept to now_items
    now_closed: bool
    now_close_error: str | None


def _brief(state: dict) -> DreamCarryBriefV1:
    return DreamCarryBriefV1.model_validate(state["brief"])


def _hops(state: dict) -> list[DreamCarryHopV1]:
    return [DreamCarryHopV1.model_validate(h) for h in (state.get("hops") or [])]


def _deadline(state: dict) -> datetime | None:
    value = (state.get("admission") or {}).get("deadline_at")
    return datetime.fromisoformat(str(value)) if value else None


def _expired(state: dict, now: datetime) -> bool:
    deadline = _deadline(state)
    return deadline is not None and now >= deadline


def step_correlation_id(state: dict, step: str, hop: int) -> str:
    """Per-RPC identity: a late reply for an earlier call can never be read as this one's."""
    n = int((state.get("step_calls") or {}).get(f"{step}:{hop}", 0))
    fence = int(state.get("turn_fence") or 0)
    return str(uuid5(NAMESPACE_URL, f"orion:dream-carry:{state['run_id']}:{step}:{hop}:{n}:{fence}"))


def _bumped(state: dict, step: str, hop: int) -> dict:
    calls = dict(state.get("step_calls") or {})
    key = f"{step}:{hop}"
    calls[key] = int(calls.get(key, 0)) + 1
    return calls


def _stop(reason: str) -> dict:
    """Go to finish_dream with the hops made so far and why the carry stopped."""
    return {"status": "running", "route": "finish_dream", "stopped_reason": reason[:500],
            "retry_at": None, "retry_node": None, "lease": None}


def _deadline_reason(state: dict, waiting_on: str = "no reason recorded") -> str:
    last = state.get("reason") or state.get("last_error") or waiting_on
    return f"deadline at hop {len(state.get('hops') or [])}: {last}"


def child_request(state: dict, hop_index: int, prompt: str, now: datetime,
                  window_sec: float = DEFAULT_CHILD_WINDOW_SEC) -> DurableRunRequestV1:
    """The child reverie.visual run for one image hop (its current attempt). A pure function of
    checkpointed state (plus ``requested_at``/``deadline_at``, which the store ignores on a
    resubmit), so a replay dedupes."""
    run_id = state["run_id"]
    dispatch_id = dream_hop_dispatch_id(run_id, hop_index, int(state.get("child_attempt") or 0))
    window_end = now + timedelta(seconds=min(float(window_sec), REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC))
    deadline = _deadline(state)
    child_deadline = min(deadline, window_end) if deadline is not None else window_end
    return DurableRunRequestV1(
        run_id=reverie_visual_run_id(dispatch_id),
        workflow=REVERIE_VISUAL_WORKFLOW,
        correlation_id=state["correlation_id"],
        requested_at=now,
        brief=ReverieVisualRunBriefV1(
            visual_request=VisualRunRequestV1(dispatch_id=dispatch_id, correlation_id=state["correlation_id"]),
            dream_hop=DreamHopImageV1(carry_run_id=run_id, hop_index=hop_index, prompt=prompt)),
        admission=ResourceRequirementV1(
            resource=f"service.route.{REVERIE_VISUAL_HOLD_LANE}", preferred_lane=REVERIE_VISUAL_HOLD_LANE,
            deadline_at=child_deadline),
    )


def child_miss(status: str, detail: dict) -> tuple[bool, str]:
    """(retryable, label) for a child that ended without a picture. The label prefers the stage
    reason the child was deferring on (thermal_refused) over the generic window error."""
    error = str(detail.get("last_error") or detail.get("error") or "")
    outcome = detail.get("outcome")
    if status == "failed" and error.split(":", 1)[0] in RETRYABLE_CHILD_ERRORS:
        return True, str(detail.get("reason") or error)
    if status == "completed" and outcome in RETRYABLE_CHILD_OUTCOMES:
        return True, str(detail.get("reason") or f"outcome:{outcome}")
    if status != "completed":
        return False, error or str(detail.get("reason") or status)
    if outcome != PRODUCED:
        return False, f"outcome:{outcome}" + (f" ({detail['reason']})" if detail.get("reason") else "")
    return False, "completed without an image or caption"


def _common_detail(state: dict) -> dict[str, Any]:
    brief = state.get("brief") or {}
    return {"line": "dream", "trigger_id": brief.get("trigger_id"),
            "hops_planned": brief.get("hops"), "hops_made": len(state.get("hops") or []),
            "stopped_reason": state.get("stopped_reason"),
            "child_run_ids": list(state.get("child_run_ids") or []),
            "retries": int(state.get("retries") or 0)}


def _now_detail(state: dict) -> dict[str, Any]:
    return {"now_status": state.get("now_status"), "now_shown_id": state.get("now_shown_id"),
            "now_shown": len(state.get("now_items") or []), "now_candidates": state.get("now_candidates"),
            "now_dropped": state.get("now_dropped"), "now_cites": list(state.get("now_cites") or []),
            "now_closed": bool(state.get("now_closed")), "now_close_error": state.get("now_close_error")}


def finish_detail(state: dict) -> dict[str, Any]:
    """``run.completed`` detail."""
    return {**_common_detail(state), **_now_detail(state), "dream_id": state.get("dream_id")}


def grounded_cites(cites: Any, items: list) -> list[str]:
    """Cites kept to the event ids the run was shown, deduplicated in order, at most NOW_MAX_CITES."""
    shown = {str((i or {}).get("event_id")) for i in items or [] if isinstance(i, dict)}
    out: list[str] = []
    for c in cites or []:
        c = str(c)
        if c in shown and c not in out:
            out.append(c)
    return out[:NOW_MAX_CITES]


def terminal_detail(state: dict, status: str) -> dict[str, Any]:
    """``run.failed`` / ``run.cancelled`` detail, read from the checkpoint at terminal time."""
    error = "cancelled" if status == "cancelled" else (state.get("last_error") or status)
    return {**_common_detail(state), **_now_detail(state), "error": error, "last_error": error,
            "child_run_id": state.get("child_run_id")}


def build_dream_carry_graph(carry: DreamCarryDeps, admission: AdmissionDeps, checkpointer: Any):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    shared_request, shared_wait, _ = resource_nodes(admission)

    def hard_deadline(state: dict) -> datetime | None:
        deadline = _deadline(state)
        return None if deadline is None else deadline + timedelta(seconds=carry.finish_grace_sec)

    def retry(state: dict, node: str, reason: str, retry_after: float | None = None, **extra) -> dict:
        """A deferral: back off, resume at ``node``. Counted, never an attempt. Never sleeps past the
        bound that applies to ``node`` (the deadline for a hop, deadline + grace for finish)."""
        if retry_after is not None:
            delay = max(MIN_BACKOFF_SEC, float(retry_after))
        else:
            streak = int(state.get("retry_streak") or 0)
            delay = max(MIN_BACKOFF_SEC, min(admission.retry_max_seconds,
                                             admission.retry_base_seconds * 2 ** min(streak, 30)))
        now = admission.now()
        retry_at = now + timedelta(seconds=delay)
        bound = hard_deadline(state) if node == "finish_dream" else _deadline(state)
        if bound is not None and bound > now:
            retry_at = min(retry_at, bound)
        return {**extra, "status": "retrying", "route": "retry_wait", "retry_node": node,
                "retry_at": retry_at.isoformat(), "reason": reason[:500], "last_error": reason[:500],
                "retries": int(state.get("retries") or 0) + 1,
                "retry_streak": int(state.get("retry_streak") or 0) + 1}

    def poll_at(state: dict) -> str:
        """The next child read, never past the deadline (so the stop is noticed on time)."""
        at = admission.now() + timedelta(seconds=carry.child_poll_sec)
        deadline = _deadline(state)
        if deadline is not None and deadline > admission.now():
            at = min(at, deadline)
        return at.isoformat()

    async def call(req: DreamCarryStepRequestV1, budget_sec: float | None) -> DreamCarryStepResultV1:
        result = await carry.run_step(req, budget_sec)
        if (result.run_id, result.correlation_id, result.step) != (req.run_id, req.correlation_id, req.step):
            raise ValueError("dream carry step identity mismatch")
        return result

    async def read_now_once(state: dict) -> dict:
        """Before hop 0, once per run: Orion's now for the dream organ. Never raises."""
        if carry.read_now is None or state.get("now_status") or (state.get("hops") or []):
            return {}
        try:
            view = await carry.read_now(state["run_id"])
        except Exception as exc:  # noqa: BLE001 -- the carry runs on without the now
            logger.warning("dream_carry_now_unavailable run=%s err=%s: %s", state["run_id"], type(exc).__name__,
                           str(exc)[:200])
            return {"now_status": "unavailable"}
        items = [DreamDayNowItemV1(event_id=i.event_id, organ=i.organ, label=i.label).model_dump(mode="json")
                 for i in view.items[:NOW_MAX_ITEMS]]
        # now_dropped: every candidate not shown (the store's per-kind cut, unregistered kinds and build_now's caps).
        candidates = int(view.candidates or 0)
        counts = {"now_candidates": candidates, "now_dropped": max(0, candidates - len(view.items[:NOW_MAX_ITEMS]))}
        logger.info("dream_carry_now run=%s shown_id=%s items=%d of %d candidates", state["run_id"], view.shown_id,
                    len(items), counts["now_candidates"])
        if not items:
            # Nothing to show (Orion's review of #4092, round 3): hop 0 gets no now and the read is never closed, so
            # it is not counted as "read and cited nothing" and never moves the next carry's floor.
            return {"now_status": "empty", "now_shown_id": view.shown_id, "now_items": [], "now_cites": [], **counts}
        return {"now_status": "ok", "now_shown_id": view.shown_id, "now_items": items, "now_cites": [], **counts}

    async def close_now(state: dict) -> dict:
        """At the run's end (finish done, terminal, or past its grace): post hop 0's cites (possibly none) against the
        shown read. Closes it. Only when hop 0 came back (the model answered having seen the now); otherwise the read
        stays open. Never raises: a failed close is recorded, never a failed run."""
        shown_id = state.get("now_shown_id")
        if carry.close_now is None or not shown_id or state.get("now_closed") or state.get("now_status") != "ok":
            return {}
        if not any((h or {}).get("index") == 0 and (h or {}).get("kind") == "text" for h in state.get("hops") or []):
            return {}
        cites = grounded_cites(state.get("now_cites"), state.get("now_items") or [])
        try:
            res = await carry.close_now(shown_id, cites, now_run_ref(state["run_id"]))
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("dream_carry_now_close_failed run=%s shown_id=%s err=%s", state["run_id"], shown_id, reason)
            return {"now_close_error": reason}
        stored = len((res or {}).get("uses") or []) if isinstance(res, dict) else None
        logger.info("dream_carry_now_use run=%s shown_id=%s cited=%d stored=%s", state["run_id"], shown_id,
                    len(cites), stored)
        return {"now_closed": True, "now_close_error": None}

    async def next_hop(state):
        state = dict(state)
        started = {"started_at": state.get("started_at") or admission.now().isoformat()}
        made = len(state.get("hops") or [])
        if made >= _brief(state).hops:
            return {**started, "status": "running", "route": "finish_dream", "stopped_reason": None}
        if _expired(state, admission.now()):
            return {**started, **_stop(_deadline_reason(state))}
        if made == 0:   # only a carry about to ask for hop 0 reads the now
            started.update(await read_now_once(state))
        return {**started, "status": "running", "route": "resource_request" if made % 2 == 0 else "image_submit"}

    # --- text hop: under the run's LLM hold ------------------------------------------------------
    async def resource_request(state):
        state = dict(state)
        if _expired(state, admission.now()):
            released = await admission.release(state, "workflow_deadline")
            return {**released, **_stop(_deadline_reason(state, "waiting for the LLM hold"))}
        update = await shared_request(state)
        if update.get("status") == "failed":
            return {**update, **_stop(f"text hop {len(state.get('hops') or [])}: {update.get('last_error')}")}
        return update

    async def resource_wait(state):
        state = dict(state)
        if _expired(state, admission.now()):
            released = await admission.release(state, "workflow_deadline")
            return {**released, **_stop(_deadline_reason(state, "waiting for the LLM hold"))}
        update = await shared_wait(state)
        if update.get("status") == "failed":
            if update.get("last_error") == "workflow_deadline":
                return {**update, **_stop(_deadline_reason(state))}
            return {**update, **_stop(f"text hop {len(state.get('hops') or [])}: {update.get('last_error')}")}
        return update

    def after_wait(state) -> str:
        if state.get("lease"):
            return "text_hop"
        return "finish_dream" if state.get("route") == "finish_dream" else "resource_request"

    async def text_hop(state):
        state = dict(state)
        hops = list(state.get("hops") or [])
        idx = len(hops)
        if idx % 2 or idx >= _brief(state).hops:
            # This text hop is already made (a replay): never redo it.
            released = await admission.release(state, "completed")
            return {**released, "status": "running", "route": "next_hop"}
        corr = step_correlation_id(state, "text", idx)
        calls = {"step_calls": _bumped(state, "text", idx)}

        async def operation(held: dict) -> DreamCarryStepResultV1:
            lease = held["lease"]
            ref = GpuLeaseRefV1.model_validate({k: lease[k] for k in ("lease_id", "generation", "role", "holder")})
            brief = _brief(held)
            now = [DreamDayNowItemV1.model_validate(i) for i in (held.get("now_items") or [])] if idx == 0 else []
            req = DreamCarryStepRequestV1(run_id=held["run_id"], correlation_id=corr, step="text", brief=brief,
                                          hops=_hops(held), hop_index=idx, gpu_lease=ref, now=now)
            return await call(req, brief.timeout_sec)

        try:
            result = await admission.execute({**state, "step_correlation_id": corr}, operation)
        except RunControlPending:
            raise
        except WorkflowDeadline:
            released = await admission.release(state, "workflow_deadline")
            return {**released, **calls, **_stop(_deadline_reason(state))}
        except HoldRecalled:
            # Released by the runtime before the hop started: queue afresh, no retry counted.
            return {**calls, "status": "waiting_resource", "route": "resource_request", "lease": None, "hold": None}
        except HoldLost as exc:   # a pool take-back: wait for the same hold again, not a retry
            update = await taken_back(admission, state, exc.release_reason, f"{type(exc).__name__}: {exc}",
                                      {"status": "waiting_resource", "route": "resource_request"})
            if update.get("status") == "failed":
                return {**update, **calls, **_stop(f"text hop {idx}: {update.get('last_error')}")}
            return {**update, **calls}
        except Exception as exc:  # noqa: BLE001 -- timeout/transport/identity: a deferral, not a failure
            if str(exc).startswith("run_control:"):
                raise RunControlPending(str(exc)) from exc
            released = await admission.release(state, "step_retry")
            return retry(state, "resource_request", f"transport:{type(exc).__name__}: {exc}", None,
                         **released, **calls)
        if result.status == "done":
            released = await admission.release(state, "text_done")
            hop = result.hop
            if hop is None or hop.index != idx or hop.kind != "text":
                return retry(state, "resource_request",
                             f"hop_mismatch:{getattr(hop, 'kind', None)}:{getattr(hop, 'index', None)}!=text:{idx}",
                             None, **released, **calls)
            # Words for CLIP, characters for the child brief (DreamHopImageV1.prompt max_length).
            prompt = clip_image_prompt(hop.image_prompt or "")[:IMAGE_PROMPT_MAX_CHARS]
            hop = hop.model_copy(update={"image_prompt": prompt})
            cited = ({"now_cites": grounded_cites(result.now_cites, state.get("now_items") or [])}
                     if idx == 0 and state.get("now_items") else {})
            return {**released, **calls, **cited, "hops": hops + [hop.model_dump(mode="json")], "status": "running",
                    "route": "next_hop", "retry_streak": 0, "reason": None, "last_error": None}
        if result.status == "retry":
            released = await admission.release(state, "step_retry")
            return retry(state, "resource_request", result.reason or "retry", result.retry_after_sec,
                         **released, **calls)
        released = await admission.release(state, "terminal")
        if (idx == 0 and state.get("now_items") and str(result.reason or "").startswith(INVALID_REQUEST)
                and "now" in str(result.reason)):
            # An orion-dream that predates #3972 (extra="forbid") refuses the `now` field. Ask for hop 0 again
            # without it, so a durable-runs deployed first never costs a sleep its carry. The read stays open
            # (the model never saw it) and is never closed (now_status != "ok").
            logger.warning("dream_carry_now_refused_by_orion_dream run=%s reason=%s: hop 0 asked again without the now",
                           state["run_id"], str(result.reason)[:200])
            return retry(state, "resource_request", f"now_refused: {result.reason}", MIN_BACKOFF_SEC,
                         **released, **calls, now_status="refused", now_items=[], now_cites=[])
        return {**released, **calls, **_stop(f"text hop {idx}: {result.reason or 'terminal'}")}

    # --- image hop: a child reverie.visual run, nothing held -------------------------------------
    async def image_submit(state):
        state = dict(state)
        hops = _hops(state)
        idx = len(hops)
        if idx % 2 == 0 or idx >= _brief(state).hops:
            return {"status": "running", "route": "next_hop"}
        if _expired(state, admission.now()):
            return _stop(_deadline_reason(state))
        deadline = _deadline(state)
        left = None if deadline is None else (deadline - admission.now()).total_seconds()
        if left is not None and left < carry.child_min_window_sec:
            # Not worth a painting (first child or a replacement): finish with what was made.
            after = f" (after {state['reason']})" if int(state.get("child_attempt") or 0) and state.get("reason") else ""
            return _stop(f"image hop {idx}: only {int(left)}s left{after}")
        try:
            request = child_request(state, idx, hops[-1].image_prompt or "", admission.now(), carry.child_window_sec)
        except ValueError as exc:   # an unbuildable brief: deterministic, retrying cannot fix it
            return _stop(f"image hop {idx}: invalid_child_request: {exc}")
        try:
            await carry.submit_child(request)
        except Exception as exc:  # noqa: BLE001
            from orion.durable_runs.registry_store import SubmissionConflict

            # Deterministic, retrying cannot fix it. Rare: only if a deploy between a submit and its replay
            # changed ReverieVisualRunBriefV1's dump (e.g. a new defaulted field).
            if isinstance(exc, SubmissionConflict):
                return _stop(f"image hop {idx}: child_submission_conflict")
            return retry(state, "image_submit", f"child_submit:{type(exc).__name__}: {exc}")
        children = list(state.get("child_run_ids") or [])
        if request.run_id not in children:
            children.append(request.run_id)
        return {"status": "running", "route": "image_wait", "child_run_id": request.run_id,
                "child_hop": idx, "child_run_ids": children,
                "retry_at": poll_at(state)}

    async def image_wait(state):
        state = dict(state)
        child = state["child_run_id"]
        idx = int(state.get("child_hop") if state.get("child_hop") is not None else len(state.get("hops") or []))
        expired = _expired(state, admission.now())
        if not expired and state.get("retry_at") and admission.now() < datetime.fromisoformat(state["retry_at"]):
            interrupt({"reason": "waiting_child", "child_run_id": child, "until": state["retry_at"]})
        try:
            terminal = await carry.child_terminal(child)
        except Exception as exc:  # noqa: BLE001 -- a store read failed: look again next poll
            terminal, read_error = None, f"child_read:{type(exc).__name__}: {exc}"
        else:
            read_error = None
        if terminal is None:
            if _expired(state, admission.now()):
                return _stop(f"deadline at hop {idx}: image hop still running ({child})")
            return {"status": "running", "route": "image_wait", "reason": read_error or state.get("reason"),
                    "retry_at": poll_at(state)}
        status, detail = terminal
        detail = detail or {}
        sha, caption = detail.get("artifact_sha256"), (detail.get("caption") or "").strip()
        if status == "completed" and detail.get("outcome") == PRODUCED and sha and caption:
            hop = DreamCarryHopV1(index=idx, kind="image", sha256=sha, caption=caption, child_run_id=child,
                                  elapsed_sec=float(detail.get("visual_elapsed_sec") or 0.0))
            hops = list(state.get("hops") or [])
            if len(hops) == idx:
                hops.append(hop.model_dump(mode="json"))
            return {"hops": hops, "status": "running", "route": "next_hop", "child_run_id": None,
                    "child_hop": None, "child_attempt": 0, "retry_streak": 0, "reason": None,
                    "last_error": None, "retry_at": None}
        retryable, why = child_miss(status, detail)
        made = int(state.get("child_attempt") or 0) + 1   # children tried for this hop, this one included
        label = f"image hop {idx}: {why}" + (f" x{made}" if made > 1 else "")
        if retryable and made < carry.child_max_attempts:
            deadline = _deadline(state)
            left = None if deadline is None else (deadline - admission.now()).total_seconds()
            if left is None or left >= carry.child_min_window_sec:
                # A fresh child for the same hop, after the admission backoff on this hop's misses
                # (never immediate). child_attempt is checkpointed here, before image_submit runs.
                delay = max(carry.child_retry_gap_sec,
                            min(admission.retry_max_seconds, admission.retry_base_seconds * 2 ** (made - 1)))
                return retry(state, "image_submit", f"child_retry:{why}", delay, child_run_id=None,
                             child_hop=None, child_attempt=made)
            label += f" (only {int(left)}s left)"
        return {**_stop(label), "child_run_id": None, "child_hop": None}

    async def retry_wait(state):
        state = dict(state)
        node = state.get("retry_node") or "resource_request"
        hop_stage = node != "finish_dream"
        if hop_stage and _expired(state, admission.now()):
            return _stop(_deadline_reason(state))
        if admission.now() < datetime.fromisoformat(state["retry_at"]):
            interrupt({"reason": "retrying", "until": state["retry_at"]})
        if hop_stage and _expired(state, admission.now()):
            return _stop(_deadline_reason(state))
        return {"status": "retrying", "route": node}

    # --- the end -----------------------------------------------------------------------------------
    async def finish_dream(state):
        state = dict(state)
        released = await admission.release(state, "completed")   # nothing should be held here
        hops = _hops(state)
        # Zero hops still calls finish (contract): orion-dream falls back to the sleep's one-paragraph
        # story (done, dream_id "story-fallback:<trigger_id>") or answers terminal for a hand-started carry.
        bound = hard_deadline(state)
        if bound is not None and admission.now() >= bound:
            closed = await close_now(state)
            return {**released, **closed, "status": "failed", "route": "failed",
                    "last_error": f"finish_grace_expired: {state.get('last_error') or 'finish never answered'}"[:500]}
        corr = step_correlation_id(state, "finish", len(hops))
        calls = {"step_calls": _bumped(state, "finish", len(hops))}
        brief = _brief(state)
        req = DreamCarryStepRequestV1(run_id=state["run_id"], correlation_id=corr, step="finish", brief=brief,
                                      hops=hops, stopped_reason=state.get("stopped_reason"))
        try:
            result = await call(req, brief.timeout_sec)
        except RunControlPending:
            raise
        except Exception as exc:  # noqa: BLE001 -- transport: retry, bounded by deadline + grace
            return retry(state, "finish_dream", f"finish_transport:{type(exc).__name__}: {exc}", None,
                         **released, **calls)
        if result.status == "done":
            closed = await close_now(state)
            return {**released, **calls, **closed, "status": "running", "route": "finish",
                    "dream_id": result.dream_id, "last_error": None, "retry_at": None}
        if result.status == "retry":
            return retry(state, "finish_dream", f"finish:{result.reason or 'retry'}", result.retry_after_sec,
                         **released, **calls)
        closed = await close_now(state)
        return {**released, **calls, **closed, "status": "failed", "route": "failed",
                "last_error": f"finish:{result.reason or 'terminal'}"[:500]}

    async def finish(state):
        released = await admission.release(dict(state), "completed")
        return {**released, "status": "completed", "finished_at": admission.now().isoformat()}

    async def failed(state):
        released = await admission.release(dict(state), "failed")
        return {**released, "status": "failed", "finished_at": admission.now().isoformat()}

    graph = StateGraph(DreamCarryState)
    for name, node in {
        "next_hop": next_hop, "resource_request": resource_request, "resource_wait": resource_wait,
        "text_hop": text_hop, "image_submit": image_submit, "image_wait": image_wait,
        "retry_wait": retry_wait, "finish_dream": finish_dream, "finish": finish, "failed": failed,
    }.items():
        graph.add_node(name, node)
    route = lambda s: s.get("route") or "failed"  # noqa: E731
    graph.add_edge(START, "next_hop")
    graph.add_conditional_edges("next_hop", route, ["resource_request", "image_submit", "finish_dream"])
    # The restart fence re-enters here via aupdate_state(as_node=...) with status waiting_resource;
    # route is finish_dream only after a _stop, which never re-enters resource_request.
    graph.add_conditional_edges("resource_request",
                                lambda s: "finish_dream" if s.get("route") == "finish_dream" else "resource_wait",
                                ["resource_wait", "finish_dream"])
    graph.add_conditional_edges("resource_wait", after_wait, ["text_hop", "resource_request", "finish_dream"])
    graph.add_conditional_edges("text_hop", route, ["next_hop", "retry_wait", "resource_request", "finish_dream"])
    graph.add_conditional_edges("image_submit", route, ["image_wait", "retry_wait", "finish_dream", "next_hop"])
    graph.add_conditional_edges("image_wait", route, ["image_wait", "next_hop", "retry_wait", "finish_dream"])
    graph.add_conditional_edges("retry_wait", route, ["resource_request", "image_submit", "finish_dream"])
    graph.add_conditional_edges("finish_dream", route, ["finish", "retry_wait", "failed"])
    graph.add_edge("finish", END)
    graph.add_edge("failed", END)
    return graph.compile(checkpointer=checkpointer)
