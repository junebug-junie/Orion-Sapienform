"""Drive admitted LangGraph threads on GPU pool holds (stage 4.5).

The GPU pool is the only scheduler (spec: docs/superpowers/specs/2026-09-25-gpu-pool-stage4-
durable-runs-and-actuation.md, Decision 1). A run asks the pool for one *hold* for its whole life
and every LLM call it makes attaches to that hold. This runtime only:

* drives each run's graph (``resource_request`` asks the pool, ``resource_wait`` interrupts until
  the pool grants, the work nodes run under the hold, the last node releases it);
* heartbeats the hold while a node works, and at each node boundary lets a recalled hold go;
* wakes a waiting run on the pool's ``granted`` event for its holder (``on_pool_event``), falling
  back to one ``status`` read per run per DURABLE_RUNS_HOLD_STATUS_POLL_SEC -- never a poll storm;
* keeps a Door-A hold alive for Hub's outreach composition until Hub releases it.

Deleted here in 4.5 (kill means kill, no fallback): the durable broker, its lane policy and
widening, the gpu2 elastic decider and its controller calls, ``/leases/validate``,
``/admission`` and ``/elastic/*``. The run registry and lifecycle outbox
(``durable_admission_runs`` / ``durable_resource_events``) are unchanged, so Hub's run views read
the same event names (``run.waiting_resource``, ``run.resource_granted`` + ``run.lane_assigned``
with lane = the hold's role, ``resource.lease_released``, ``resource.lease_expired``).
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

from langgraph.graph import START
from langgraph.types import Command

from app.admitted_graph import (
    GONE, GRANTED, REFUSED, WAITING, AdmissionDeps, HoldPreempted, HoldRecalled, RunControlPending,
    WorkflowDeadline, build_admitted_graph,
)
from app.compactor_digest_graph import build_compactor_digest_graph, finish_detail as compactor_digest_finish_detail
from app.reading_resonance_graph import build_reading_resonance_graph, finish_detail as resonance_finish_detail
from orion.schemas.reading_resonance import READING_RESONANCE_WORKFLOW, ReadingResonanceRunBriefV1
from app.reading_resonance_store import persist_resonance
from app.journal_compose_graph import build_journal_compose_graph, finish_detail as journal_compose_finish_detail
from app.harness_smoke_graph import (
    build_chat_turn_graph, build_consult_turn_graph, build_harness_smoke_graph, build_intention_carry_graph, build_pursuit_turn_graph, pursuit_turn_finish_detail,
    chat_turn_finish_detail, consult_turn_finish_detail, intention_carry_finish_detail, intention_carry_view,
    build_session_roundup_graph, kept_cut_short, session_roundup_finish_detail,
    build_orion_pr_fix_graph, orion_pr_fix_finish_detail,
    finish_detail as harness_smoke_finish_detail,
)
from app.harness_step import harness_step_correlation_id
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_STEP_KEY, CHAT_ORION_TURN_WORKFLOW
from orion.schemas.consult_turn_run import CONSULT_ORION_TURN_STEP_KEY, CONSULT_ORION_TURN_WORKFLOW
from orion.schemas.intention import INTENTION_CARRY_STEP_KEY, INTENTION_CARRY_WORKFLOW
from orion.schemas.orion_pursuit import PURSUIT_TURN_STEP_KEY, PURSUIT_TURN_WORKFLOW
from orion.schemas.session_roundup_run import SESSION_ROUNDUP_STEP_KEY, SESSION_ROUNDUP_WORKFLOW
from orion.schemas.orion_pr_fix_run import ORION_PR_FIX_STEP_KEY, ORION_PR_FIX_WORKFLOW
from orion.schemas.harness_step_run import HARNESS_ECHO_SMOKE_STEP_KEY, HARNESS_ECHO_SMOKE_WORKFLOW
from app.pr_field_note_graph import build_pr_field_note_graph, finish_detail as pr_field_note_finish_detail
from app.pr_field_note_ledger import FieldNoteLedger
from orion.schemas.pr_field_note_run import PR_FIELD_NOTE_STEP_KEY, PR_FIELD_NOTE_WORKFLOW
from app.pr_review_brief_graph import (
    build_pr_review_brief_graph, finish_detail as pr_review_brief_finish_detail, runtime_deps as pr_review_brief_deps,
)
from orion.schemas.pr_review_brief_run import PR_REVIEW_BRIEF_WORKFLOW
from app.reminiscence_graph import build_reminiscence_graph, finish_detail as reminiscence_finish_detail, pending_step
from app.reminiscence_ledger import ReminiscenceLedger
from app.reminiscence_now import ReminiscenceNow
from app import look_back_event, look_back_marks
from app.look_back_graph import build_look_back_graph, finish_detail as look_back_finish_detail, pending_step as look_back_pending_step
from app.look_back_store import LookBackStore
from orion.schemas.look_back_run import LOOK_BACK_WORKFLOW
from orion.schemas.reminiscence_run import REMINISCENCE_WORKFLOW
from app.dream_day_graph import (
    DreamDayDeps, build_dream_day_graph, check_persist_wiring, finish_detail as dream_day_finish_detail,
)
from orion.schemas.dream_day import DREAM_DAY_STEP_KEY, DREAM_DAY_WORKFLOW
from app.integration_measure_graph import (
    IntegrationMeasureDeps, build_integration_measure_graph, finish_detail as integration_measure_finish_detail, run_measure_process,
)
from app.integration_measure_store import store_measure
from orion.schemas.integration_measure import INTEGRATION_MEASURE_WORKFLOW, last_window_end
from app.expecting_step import ExpectingDeps, expecting_started
from app.understanding_graph import UnderstandingDeps, build_understanding_graph, finish_detail as understanding_finish_detail
from orion.schemas.understanding import UNDERSTANDING_WORKFLOW
from app.commission_graph import build_commission_graph, finish_detail as commission_finish_detail
from app.commissions import CommissionReads, Commissions, build_deps as build_commission_deps, is_on as commission_is_on
from app.prime_presence import pick_refusal_now
from orion.schemas.exploration_commission import EXPLORATION_COMMISSION_WORKFLOW
from app.dream_carry_graph import (
    DEFAULT_CHILD_MAX_ATTEMPTS as DREAM_CARRY_DEFAULT_CHILD_MAX_ATTEMPTS,
    DEFAULT_CHILD_MIN_WINDOW_SEC as DREAM_CARRY_DEFAULT_CHILD_MIN_WINDOW_SEC,
    DEFAULT_CHILD_RETRY_GAP_SEC as DREAM_CARRY_DEFAULT_CHILD_RETRY_GAP_SEC,
    DEFAULT_CHILD_WINDOW_SEC as DREAM_CARRY_DEFAULT_CHILD_WINDOW_SEC,
    DEFAULT_FINISH_GRACE_SEC as DREAM_CARRY_DEFAULT_FINISH_GRACE_SEC, DreamCarryDeps, build_dream_carry_graph,
    finish_detail as dream_carry_finish_detail, terminal_detail as dream_carry_terminal_detail,
)
from orion.durable_runs.turn_identity import WONDER_MAX_TURNS, wonder_turn_correlation_id
from orion.schemas.dream_carry import DREAM_CARRY_WORKFLOW, dream_hop_dispatch_id
from orion.schemas.curiosity_compaction import CURIOSITY_COMPACTION_WORKFLOW
from orion.curiosity.compaction_store import Store as CuriosityCompactionStore
from app.curiosity_compaction_graph import build_curiosity_compaction_graph, finish_detail as curiosity_compaction_finish_detail
from app.episode_distill_graph import (
    build_episode_distill_graph, failed_split_detail, finish_detail as episode_distill_finish_detail,
)
from orion.schemas.memory_episode import MEMORY_EPISODE_DISTILL_WORKFLOW
from orion.schemas.journal_compose_run import JOURNAL_COMPOSE_WORKFLOW
from app.admitted_self_sense_graph import build_admitted_self_sense_graph
from app.graph import failed_turn_meta, finish_detail, recorded_turn_correlation_id, turn_correlation_id, urgent_detail
from app.pool_hold import (
    BACKGROUND_MAX_HOLD, BODY_SESSION, HELD, NO_HOLD, URGENT_PREEMPT, WAITING as POOL_WAITING, PoolHolds, UnknownRoute,
    is_hold_ref, is_pool_trouble, hold_placement, ref_dict, refusal_is_terminal, takes_no_hold,
)
from orion.gpu_pool.body_session import extend_iso_deadline
from app.run_acts import RunActEmitter
from app.run_bids import HOLD_EVENT, RELEASE_EVENT, RunBidder
from app.orion_day_graph import (
    LETTER_STEP_KEY as ORION_DAY_LETTER_STEP_KEY, OrionDayDeps, build_orion_day_graph,
    finish_detail as orion_day_finish_detail, letter_turn_correlation_id as orion_day_letter_turn_id,
    slim_brief as orion_day_slim_brief,
)
from app.orion_day_store import persist_letter as persist_orion_day_letter
from app.orion_day_store import read_letter_inputs as read_orion_letter_inputs
from orion.orion_day.letter_turn import MAX_THREADS as ORION_DAY_MAX_THREADS
from app.reading_graph import build_reading_graph, finish_detail as reading_finish_detail
from app.reverie_visual_graph import (
    RETRY_WINDOW_EXPIRED, abandon_request, build_reverie_visual_graph,
    finish_detail as reverie_visual_finish_detail, send_abandon,
    terminal_detail as reverie_visual_terminal_detail,
)
from orion.schemas.compactor_digest_run import COMPACTOR_DIGEST_WORKFLOW
from orion.schemas.reading_turn import READING_WORKFLOW
from orion.schemas.reverie_visual_run import REVERIE_VISUAL_WORKFLOW, reverie_visual_run_id
from orion.schemas.orion_day import ORION_DAY_WORKFLOW, OrionDayRunBriefV1
from app.self_sense_graph import finish_detail as self_sense_finish_detail, next_unanswered, question_turn_id
from orion.durable_runs.registry_store import (
    ABANDON_ACKED_EVENT,
    ABANDON_GIVE_UP_SEC,
    ABANDON_PENDING_EVENT,
    PENDING_PAGE,
    DurableRunRegistryStore,
)
from orion.gpu_pool.client import DURABLE_RUN_HOLDER_PREFIX, durable_run_holder
from orion.schemas.gpu_pool import GpuLeaseReplyV1
from orion.schemas.durable_run import DurableRunRequestV1, DurableRunStateV1, DURABLE_RUN_STATE_KIND
from orion.schemas.harness_finalize import HarnessRunCancelV1
from orion.schemas.resource_admission import RESOURCE_EVENT_CHANNEL, RESOURCE_EVENT_KIND, ResourceEventV1

logger = logging.getLogger(__name__)
TERMINAL = {"completed", "failed", "cancelled"}
DEFAULT_WORKFLOW = "curiosity.investigate"
SELF_SENSE_WORKFLOW = "self_sense_eval"
# The node of each admitted workflow that does GPU work under the hold. A restarted driver that
# finds one of these still pending fences the previous attempt and replays it under the same hold.
WORK_NODES = {READING_RESONANCE_WORKFLOW: {"judge"}, DEFAULT_WORKFLOW: {"run_started", "harness_turn"}, SELF_SENSE_WORKFLOW: {"ask_questions"},
              READING_WORKFLOW: {"reading_turn"},
              # Only generate holds the diffusion hold; it releases it before its result is
              # checkpointed, so a restart after generate resumes at caption with no lease.
              REVERIE_VISUAL_WORKFLOW: {"generate"},
              # One LLM call per digest run; finalize lets the hold go before it calls cortex-orch.
              COMPACTOR_DIGEST_WORKFLOW: {"digest"},
              # Only compose holds the GPU; publish lets the hold go before it sends the write.
              JOURNAL_COMPOSE_WORKFLOW: {"compose"},
              # The letter's one unified turn runs under the hold; it releases the hold once the
              # letter is checkpointed (never regenerated). persist needs no GPU.
              ORION_DAY_WORKFLOW: {"write_letter"},
              # Only a text hop holds the LLM hold; it releases it before its hop is checkpointed.
              # Image hops are child reverie.visual runs and hold nothing in the carry.
              DREAM_CARRY_WORKFLOW: {"text_hop"},
              CURIOSITY_COMPACTION_WORKFLOW: {"compact"},
              # One harness turn under the hold (app/harness_step.py); finish needs no GPU.
              HARNESS_ECHO_SMOKE_WORKFLOW: {"harness_step"},
              # One of Orion's consult turns (Hub's consult loop): the same single-step graph.
              CONSULT_ORION_TURN_WORKFLOW: {"harness_step"},
              # The carry turn of a concern Prime took on: the same single-step graph.
              INTENTION_CARRY_WORKFLOW: {"harness_step"},
              # The next turn of a pursuit: the same single-step graph.
              PURSUIT_TURN_WORKFLOW: {"harness_step"},
              # Orion's hourly read of the messages coding sessions sent: the same single-step graph.
              SESSION_ROUNDUP_WORKFLOW: {"harness_step"},
              # Orion's fresh-session self-fix turn for an Orion-authored PR: the same single-step graph.
              ORION_PR_FIX_WORKFLOW: {"harness_step"},
              # Juniper's Hub chat turns: the same single-step graph at interactive priority.
              CHAT_ORION_TURN_WORKFLOW: {"harness_step"},
              # One harness turn (plus verify_receipt) under the hold; precheck and finish need none.
              PR_FIELD_NOTE_WORKFLOW: {"field_note"},
              # One harness turn per step (five hops, then the cross-read), each under the run's one hold;
              # precheck and finish need none.
              REMINISCENCE_WORKFLOW: {"step"},
              # Two calls for each act looked back at, all under the run's one hold; precheck and finish need none.
              LOOK_BACK_WORKFLOW: {"step"},
              # The day dream's one turn under the hold; it releases the hold once its answer is
              # checkpointed. gather and persist need none.
              DREAM_DAY_WORKFLOW: {"dream"},
              # About a CPU-hour in a child process, no hold. A restart in it starts it again.
              INTEGRATION_MEASURE_WORKFLOW: {"measure"},
              # Understanding's picture call, and then its guesses under a hold of their own. Each lets its hold go before
              # anything is stored.
              UNDERSTANDING_WORKFLOW: {"synthesize", "expect"},
              # An investigation or a review Prime asked for: one thing per pass, no hold. A restart in it does that one again.
              EXPLORATION_COMMISSION_WORKFLOW: {"work"}}
# Workflows whose one step is a harness turn on app/harness_step.py: workflow -> its step key.
HARNESS_STEP_WORKFLOWS = {HARNESS_ECHO_SMOKE_WORKFLOW: HARNESS_ECHO_SMOKE_STEP_KEY,
                          PR_FIELD_NOTE_WORKFLOW: PR_FIELD_NOTE_STEP_KEY,
                          CONSULT_ORION_TURN_WORKFLOW: CONSULT_ORION_TURN_STEP_KEY,
                          INTENTION_CARRY_WORKFLOW: INTENTION_CARRY_STEP_KEY,
                          PURSUIT_TURN_WORKFLOW: PURSUIT_TURN_STEP_KEY,
                          SESSION_ROUNDUP_WORKFLOW: SESSION_ROUNDUP_STEP_KEY,
                          ORION_PR_FIX_WORKFLOW: ORION_PR_FIX_STEP_KEY,
                          CHAT_ORION_TURN_WORKFLOW: CHAT_ORION_TURN_STEP_KEY,
                          DREAM_DAY_WORKFLOW: DREAM_DAY_STEP_KEY}
# Workflows of several harness steps on that seam: workflow -> (state -> the step key not yet done).
HARNESS_MULTI_STEP_WORKFLOWS = {REMINISCENCE_WORKFLOW: pending_step, LOOK_BACK_WORKFLOW: look_back_pending_step}
# Interrupt nodes the driver resumes only once the run's checkpointed ``retry_at`` has passed, and
# whose loop iterations are not lifecycle facts (no run.<status> / run.resumed event per wake).
TIMED_WAIT_NODES = frozenset({"retry_wait", "image_wait"})
# The DurableRunStateV1.node each admitted terminal is published under (the graph node it ends at).
TERMINAL_STATE_NODE = {"completed": "finish", "failed": "failed", "cancelled": "finish"}
# Pool events (for a durable-run holder) after which a waiting run should look at its hold now.
HINT_EVENTS = frozenset({"granted", "recalled", "aborted", "expired", "retried", "backlogged", "unavailable",
                         "dead_lettered", "released", "cancelled"})
# A request id already used for an ended hold is skipped (a checkpoint older than the pool's
# record); bounded so a broken pool cannot spin a run forever.
HOLD_SEQ_SKIP_MAX = 20
# A hold recalled for urgent work before its step started is not released (that forfeits its place in
# line): the driver polls the pool every PREEMPT_POLL_SEC until the pool's abort re-queues it in place,
# for at most urgent_preempt_grace_sec + PREEMPT_REQUEUE_MARGIN_SEC from first sight (local clock).
PREEMPT_POLL_SEC = 1.0
PREEMPT_REQUEUE_MARGIN_SEC = 3.0
# Background drivers at once. Urgent drivers are outside it, capped at urgent_max_concurrent.
MAX_CONCURRENT_DRIVERS = 4
# "system" runs are also outside the background cap, capped here: a system run must not wait behind
# four background turns before it even asks the pool, where it then ranks above background.
# Was 1 (2026-10-02): only the distiller (~1-2/day) and the day letter. Session round-ups then moved
# to system (2026-11-30) and Hub runs up to HUB_SESSION_ROUNDUP_MAX_CONCURRENT=3 at once; with the
# cap at 1, parallel rounds sat in waiting_resource with no pool lease while chat/agent-gpu2 sat
# free (live 2026-12-06). Cap matches that Hub default so concurrent round-ups can ask the pool and
# spread across agent / agent-gpu2 / lent chat. Distill and the day letter share the same slots.
MAX_CONCURRENT_SYSTEM_DRIVERS = 3
# "interactive" runs (durable chat turns) are outside both background and system caps and rank
# ahead of system (right after urgent), so ordinary chat never waits behind curiosity or round-ups
# before asking the GPU pool.
MAX_CONCURRENT_INTERACTIVE_DRIVERS = 4
# The weekly integration measure waits an hour or more on its own process and asks the pool for nothing. It has one place of
# its own, so it never takes one of the four background places, and two measures never run at once.
MAX_CONCURRENT_MEASURE_DRIVERS = 1
# Which pool refusals fail the run is decided in one place: ``pool_hold.refusal_is_terminal``.
# Any other unavailable (dead-lettered after expiries during a durable-runs outage, an abort) is
# the hold's own history, not the run's: end it and ask again under a new request id. A refusal
# that says the POOL is in trouble (version skew, config roll, unreachable) keeps the run waiting
# and retries with bounded backoff (``_pool_refused``).


def _priority(row: dict) -> str | None:
    """A pending run's admitted priority (ResourceRequirementV1.priority on the stored request)."""
    return (((row.get("request") or {}).get("admission")) or {}).get("priority")


def _bind_mode(value: Any) -> str:
    """ORION_PHYSIOLOGY_BID_CURIOSITY_INVESTIGATE: ``on`` binds, ``shadow`` does not. Anything else is
    shadow, said loudly (a typo must not silently change what binds -- nor crash admission)."""
    mode = str(value or "").strip().lower()
    if mode not in ("on", "shadow"):
        logger.warning("physiology_bind_flag_unknown value=%r -> shadow (expected on|shadow)", value)
        return "shadow"
    return mode


def make_bidder(settings, market_getter=None) -> RunBidder:
    """The process's bid site, from settings (one place, so the flag wiring is testable)."""
    return RunBidder(
        enabled=bool(getattr(settings, "physiology_shadow_bids_enabled", True)),
        market_getter=market_getter or (lambda: None),
        binding_enabled=_bind_mode(getattr(settings, "physiology_bid_curiosity_investigate", "shadow")) == "on",
        # Attention 3c: reading stage 1 binds (live week; shadow = 3b's value-only bid).
        reading_binding_enabled=_bind_mode(getattr(settings, "physiology_bid_reading", "on")) == "on")


def _economy_held(state: dict) -> bool:
    """The run is held by its binding bid (``_economy_gate``): no pool request exists yet."""
    return bool((state.get("hold") or {}).get("economy"))


def _without_backoff(hold: dict) -> dict:
    """The hold minus the pool-refusal backoff fields: the pool answered, the episode is over."""
    return {k: v for k, v in hold.items() if k not in ("retry_at", "refusals")}


def _role_dsn(uri: str) -> str:
    from orion.postgres.dsn import require_nonempty, with_application_name

    return with_application_name(
        require_nonempty(uri, "DURABLE_RUNS_PG_DSN", "orion_durable_runs"),
        "orion-durable-runs",
    )


from app.admitted_graph import LISTENER_WAIT_HOLD_KEY, HoldLost, HoldYielded
from app.pursuit_now import PursuitNow
from app.pursuit_store import keep_marked_shown
from app.pursuit_turns import PursuitTurnRunner

# release() reasons of a pool take-back (HoldLost / HoldPreempted / HoldYielded): the node goes
# straight back to resource_wait, so a hold the pool already re-granted is kept for it.
TAKEBACK_RELEASE_REASONS = frozenset({HoldLost.release_reason, URGENT_PREEMPT, BODY_SESSION})


def _in_place(reason: str | None) -> bool:
    """A recall the pool re-queued in place: urgent work, or a live car session."""
    return reason in (URGENT_PREEMPT, BODY_SESSION)


class AdmissionRuntime:
    pursuit_turns = None    # app.pursuit_turns.PursuitTurns, set by main.py
    _pending_page_full = False    # whether the last tick's pending page was full (reconcile)

    def __init__(self, settings, runner, pool, *, store=None, clock=None, holds=None, market_getter=None,
                 lock_pool=None):
        self.settings, self.runner, self.pool = settings, runner, pool
        # claim()'s own pool: a claim keeps its connection for the whole drive (a model turn), so it
        # must never draw from the shared pool. None (tests): claims fall back to the shared pool.
        self.lock_pool = lock_pool
        self.store = store or DurableRunRegistryStore(pool)
        self.now = clock or (lambda: datetime.now(timezone.utc))
        # run_id -> yielded_at iso. The graph interrupt drops a waiting update, so the stamp also
        # lives here and in the run.yielded event. Cleared on the next grant.
        self._body_yielded: dict[str, str] = {}
        # Runs whose event log has no open yield. One history read per run, not one per grant.
        self._body_yield_checked: set[str] = set()
        self.holds = holds or PoolHolds(runner._bus, source=settings.service_name)
        # Body economy A5: want-family runs open an act at their first grant, close it at terminal.
        self.acts = RunActEmitter(
            enabled=bool(getattr(settings, "durable_act_emit_enabled", True)), store=self.store,
            publish=lambda *args: runner._publish(*args), corr_for=lambda c: runner._corr_for_admission(c),
            now=self.now)
        # Body economy C3a (SHADOW): want-family runs bid at submit, open at first grant, release at
        # terminal. Logged to want_ledger, never obeyed: admission below is unchanged.
        # Patch D: curiosity investigate's bid BINDS (``_economy_gate`` in ``register``).
        self.bids = make_bidder(settings, market_getter)
        self._commission_market = market_getter or (lambda: None)
        self.commission_deps, self._commission_reads = self._commission_deps(settings, runner)
        if settings.lease_heartbeat_sec * 2 > self.holds.hold_ttl_sec:
            # Two missed beats must still land inside the pool's TTL, or a slow bus expires a
            # healthy run's hold mid-turn.
            raise ValueError(f"DURABLE_RUNS_LEASE_HEARTBEAT_SEC={settings.lease_heartbeat_sec} must be at most half "
                             f"the pool's hold_lease_ttl_sec={self.holds.hold_ttl_sec}")
        admission_deps = AdmissionDeps(
            self.register, self.lease, self.execute, self.release, self.event,
            now=self.now, max_attempts=settings.retry_max_attempts,
            retry_base_seconds=settings.retry_base_sec, retry_max_seconds=settings.retry_max_sec,
            guard=self.guard, keep_for_outreach=self.keep_for_outreach, requeued=self.requeued,
            max_takebacks=settings.hold_max_takebacks,
            # getattr: bare test settings predate these keys; the AdmissionDeps defaults match Settings'.
            listener_wait_max_tries=int(getattr(settings, "listener_wait_max_tries", 6)),
            listener_wait_base_seconds=float(getattr(settings, "listener_wait_base_sec", 60.0)),
            listener_wait_max_seconds=float(getattr(settings, "listener_wait_max_sec", 300.0)))
        self.deps = admission_deps
        # One compiled graph per workflow. Before 2026-09-22 every admitted run shared the
        # curiosity graph.
        self.graphs = {
            DEFAULT_WORKFLOW: build_admitted_graph(runner._curiosity_deps(), admission_deps, runner._checkpointer),
            SELF_SENSE_WORKFLOW: build_admitted_self_sense_graph(
                runner._self_sense_deps(), admission_deps, runner._checkpointer),
            READING_WORKFLOW: build_reading_graph(lambda request: runner._run_reading_turn(request), admission_deps, runner._checkpointer),
            REVERIE_VISUAL_WORKFLOW: build_reverie_visual_graph(self._reverie_step, admission_deps, runner._checkpointer),
            # Late-bound (like reading above): the runner's method is read per call.
            CURIOSITY_COMPACTION_WORKFLOW: build_curiosity_compaction_graph(
                CuriosityCompactionStore(lambda: _role_dsn(settings.postgres_uri), driver="psycopg"),
                lambda *args, **kwargs: runner._call_verb_text(*args, **kwargs),
                lambda entry: runner._publish_journal(entry), admission_deps, runner._checkpointer),
            COMPACTOR_DIGEST_WORKFLOW: build_compactor_digest_graph(
                lambda payload, **kw: runner._cortex_orch_rpc(payload, **kw), admission_deps, runner._checkpointer),
            # Late-bound (like reading/reverie above): the runner's methods are read per call.
            READING_RESONANCE_WORKFLOW: build_reading_resonance_graph(
                lambda prompt, **kw: runner._call_reading_resonance_llm(prompt, **kw),
                lambda result: persist_resonance(self.pool, result), admission_deps, runner._checkpointer),
            JOURNAL_COMPOSE_WORKFLOW: build_journal_compose_graph(
                lambda brief, **kw: runner._compose_journal(brief, **kw),
                lambda write: runner._publish_journal_write(write), admission_deps, runner._checkpointer),
            # Memory episode distiller (shadow, 2026-10-02). Late-bound like journal.compose.
            MEMORY_EPISODE_DISTILL_WORKFLOW: build_episode_distill_graph(
                lambda brief: self._load_episode(brief),
                lambda prompt, **kw: runner._call_memory_distill_llm(prompt, **kw),
                lambda **kw: self._persist_episode(**kw), admission_deps, runner._checkpointer,
                link=(lambda result, ask, **kw: self._plan_supersede(result, ask, **kw))
                if getattr(settings, "memory_supersede_enabled", False) else None),
            # Durable-run -> harness step seam smoke. Late-bound: the same Hub turn RPC curiosity and
            # self_sense_eval use (orion:curiosity:turn:request), resolved on the runner per call.
            HARNESS_ECHO_SMOKE_WORKFLOW: build_harness_smoke_graph(
                lambda request: runner._run_turn(request), admission_deps, runner._checkpointer),
            # Consults: one of Orion's turns per run, on the same seam (orion/schemas/consult_turn_run.py).
            CONSULT_ORION_TURN_WORKFLOW: build_consult_turn_graph(
                lambda request: runner._run_turn(request), admission_deps, runner._checkpointer),
            # Intentions Prime took on: one carry turn per run, on the same seam (orion/schemas/intention.py).
            INTENTION_CARRY_WORKFLOW: build_intention_carry_graph(
                lambda request: runner._run_turn(request), admission_deps, runner._checkpointer),
            # The next turn of a pursuit (app/pursuit_turns.py). main.py sets pursuit_turns once the database pool is up.
            PURSUIT_TURN_WORKFLOW: build_pursuit_turn_graph(
                PursuitTurnRunner(lambda: self.pursuit_turns, lambda request: runner._run_turn(request), PursuitNow()), admission_deps, runner._checkpointer),
            # Session threads: Orion's hourly round-up turn (orion/schemas/session_roundup_run.py).
            SESSION_ROUNDUP_WORKFLOW: build_session_roundup_graph(
                lambda request: runner._run_turn(request), admission_deps, runner._checkpointer),
            # Orion self-fix turn: fresh single-PR turn for an Orion-authored PR (orion/schemas/orion_pr_fix_run.py).
            ORION_PR_FIX_WORKFLOW: build_orion_pr_fix_graph(
                lambda request: runner._run_turn(request), admission_deps, runner._checkpointer,
                head_of=self._pr_head),
            # Durable chat turns: Juniper's Hub chat turns (orion/schemas/chat_turn_run.py).
            CHAT_ORION_TURN_WORKFLOW: build_chat_turn_graph(
                lambda request: runner._run_turn(request), admission_deps, runner._checkpointer),
            # PR field notes Patch 2: the same seam, plus a code receipt check against Orion's ledger.
            PR_FIELD_NOTE_WORKFLOW: build_pr_field_note_graph(
                lambda request: runner._run_turn(request), admission_deps, runner._checkpointer,
                ledger=FieldNoteLedger(getattr(settings, "field_note_ledger_dir", "/mnt/orion-fcc/self"))),
            # Code-review briefs: no harness turn and no pool hold. The node writes the dig line
            # and the SQL mirror. Admission is stored because POST /runs requires it.
            PR_REVIEW_BRIEF_WORKFLOW: build_pr_review_brief_graph(
                admission_deps, runner._checkpointer, deps=pr_review_brief_deps(settings, self.pool)),
            # The weekly integration measure: CPU only, in its own low-priority process. No pool hold.
            INTEGRATION_MEASURE_WORKFLOW: build_integration_measure_graph(
                admission_deps, runner._checkpointer, deps=self._integration_measure_deps(settings)),
            # Daily reminiscence Patch 2: six steps on the same seam, each checked against Orion's ledger.
            REMINISCENCE_WORKFLOW: build_reminiscence_graph(
                lambda request: runner._run_turn(request), admission_deps, runner._checkpointer,
                ledger=ReminiscenceLedger(getattr(settings, "reminiscence_ledger_dir", "/mnt/orion-fcc/self")),
                # Integration patch 7b: the memory organ reads Orion's now in the where_i_am_now hop.
                now=ReminiscenceNow(enabled=bool(getattr(settings, "reminiscence_now_enabled", True)))),
            # The daily look-back: for each act a call with no tools, then a turn with them, each checked against Orion's files.
            LOOK_BACK_WORKFLOW: build_look_back_graph(
                lambda request: runner._run_turn(request), lambda *args, **kwargs: runner._call_verb_reply(*args, **kwargs),
                admission_deps, runner._checkpointer, store=LookBackStore(getattr(settings, "look_back_ledger_dir", "/mnt/orion-fcc/self")),
                cover=lambda act_ids, until: look_back_marks.cover(self.pool, act_ids, until),
                uncover=lambda act_ids: look_back_marks.uncover(self.pool, act_ids),
                enabled=lambda: bool(getattr(settings, "look_back_enabled", True)),
                chronicle=lambda day: look_back_event.store_day(
                    self.pool, LookBackStore(getattr(settings, "look_back_ledger_dir", "/mnt/orion-fcc/self")), day,
                    getattr(settings, "orion_situation_timezone", "America/Denver"))),
            # The day dream Patch 2: one turn that reads the closed Denver day; code keeps what it remembers.
            DREAM_DAY_WORKFLOW: build_dream_day_graph(
                self._dream_day_deps(runner), admission_deps, runner._checkpointer,
                call_llm=lambda prompt, **kw: runner._call_memory_distill_llm(prompt, **kw),
                link=(lambda result, ask, **kw: self._plan_supersede(result, ask, **kw))
                if getattr(settings, "memory_supersede_enabled", False) else None,
                wiring_fatal=bool(getattr(settings, "dream_day_enabled", True))),
            # Understanding Step 1a (shadow): Orion's standing picture between turns.
            UNDERSTANDING_WORKFLOW: build_understanding_graph(
                self._understanding_deps(runner), admission_deps, runner._checkpointer),
            # An investigation or a review Prime asked for (issue #5159, step 7b). Off by default.
            EXPLORATION_COMMISSION_WORKFLOW: build_commission_graph(admission_deps, runner._checkpointer, deps=self.commission_deps),
            # Bound lazily (like reading's run_turn): resolved on the runner at call time.
            ORION_DAY_WORKFLOW: build_orion_day_graph(OrionDayDeps(
                run_turn=lambda request: runner._run_turn(request),
                persist_letter=lambda row, input_ids: persist_orion_day_letter(self.pool, row, input_ids),
                publish_journal=lambda entry: runner._publish_journal(entry),
                load_brief=self._orion_day_brief,
                read_letter_inputs=lambda window_end: read_orion_letter_inputs(self.pool, window_end),
                mark_pursuits_shown=lambda turn_id, ids: keep_marked_shown(self.pool, turn_id, ids),
            ), admission_deps, runner._checkpointer),
            # Dream carry-through (2026-10-10). Late-bound: text/finish steps go to orion-dream through
            # the runner; image hops are child reverie.visual runs submitted to this same runtime.
            DREAM_CARRY_WORKFLOW: build_dream_carry_graph(DreamCarryDeps(
                run_step=lambda request, budget_sec=None: runner._run_dream_carry_step(request, budget_sec),
                submit_child=lambda request: self.submit(request),
                child_terminal=lambda run_id: self.store.terminal_detail(run_id),
                finish_grace_sec=self._carry_grace_sec(),
                child_max_attempts=int(getattr(settings, "dream_carry_child_max_attempts",
                                               DREAM_CARRY_DEFAULT_CHILD_MAX_ATTEMPTS)),
                child_min_window_sec=float(getattr(settings, "dream_carry_child_min_window_sec",
                                                   DREAM_CARRY_DEFAULT_CHILD_MIN_WINDOW_SEC)),
                child_window_sec=float(getattr(settings, "dream_carry_child_window_sec",
                                               DREAM_CARRY_DEFAULT_CHILD_WINDOW_SEC)),
                child_retry_gap_sec=float(getattr(settings, "dream_carry_child_retry_gap_sec",
                                                  DREAM_CARRY_DEFAULT_CHILD_RETRY_GAP_SEC)),
                **self._carry_now_deps(),
            ), admission_deps, runner._checkpointer),
        }
        # Back-compat alias used by older tests that reach for `.graph`.
        self.graph = self.graphs[DEFAULT_WORKFLOW]
        self.active: dict[str, asyncio.Task] = {}
        self._urgent_drivers: set[str] = set()   # the runs in ``active`` driven as urgent
        self._interactive_drivers: set[str] = set()  # the runs in ``active`` driven as interactive priority
        self._system_drivers: set[str] = set()   # the runs in ``active`` driven as system priority
        self._measure_drivers: set[str] = set()   # the integration measure in ``active``
        self._wake = asyncio.Event()
        # Checkpoints whose uncommitted step this replica already resumed once (issue #4816).
        self._step_recovery_tried: dict[str, set[str]] = {}
        # Same-process non-crash exits (transient _resume_failed retries and operator pause/resume)
        # do not emit DurableRunStateV1(status="resumed", resumed_from_node=...) on the next tick
        # (issue #5335). In-memory only so a real worker restart clears both naturally. Retries are
        # keyed on the run, not its checkpoint: when a lease was held, the next tick's _recover
        # writes a new checkpoint before the check runs. All three assume ONE replica (README, "One
        # replica"): another process's pause or retry is not in this memory and would read as a restart.
        self._local_retries: set[str] = set()
        # run -> (node, reason, when noticed) of a restart whose trace is not written yet. Kept across a
        # failed tick: _recover drops the lease, so the next tick could not tell which node the dead
        # worker was in.
        self._owed_traces: dict[str, tuple[str, str, datetime]] = {}
        self._boot_at: datetime = self.now()
        self._local_paused_runs: set[str] = set()
        self._hints: set[str] = set()           # runs a pool event said something changed for
        self._checked: dict[str, float] = {}    # run -> monotonic time of its last waiting-hold read
        # Door-A: run -> {"lease": ref, "since": datetime, "beat": monotonic of last heartbeat}
        self.outreach: dict[str, dict[str, Any]] = {}
        self._outreach_loaded_at: float | None = None
        # Holds whose release RPC failed: lease_id -> (run_id, lease, reason). Retried every reconcile
        # until the pool confirms -- a retryable hold left to its TTL is re-queued and re-granted to
        # nobody (review finding, 4.5).
        self._pending_release: dict[str, tuple[str, dict | None, str]] = {}
        # reverie.visual runs that ended without completing and whose abandon thought has not
        # confirmed: run -> {"attempt_id", "visual_request", "reason", "failures", "due" (monotonic)}.
        # A cache of the store's run.abandon_pending records (reloaded every
        # DURABLE_RUNS_HOLD_STATUS_POLL_SEC, so a restart picks them up); retried from reconcile.
        self._abandons: dict[str, dict[str, Any]] = {}
        self._abandons_loaded_at: float | None = None
        self._abandoning: dict[str, asyncio.Task] = {}

    def _retries(self) -> set[str]:
        return vars(self).setdefault("_local_retries", set())

    def _owed(self) -> dict[str, tuple[str, str, datetime]]:
        return vars(self).setdefault("_owed_traces", {})

    def _paused_runs(self) -> set[str]:
        return vars(self).setdefault("_local_paused_runs", set())

    def _runtime_boot_id(self) -> str:
        boot_id = vars(self).get("_boot_id")
        if not boot_id:
            from uuid import uuid4

            boot_id = uuid4().hex[:12]
            vars(self)["_boot_id"] = boot_id
        return boot_id

    def _runtime_boot_at(self) -> datetime:
        return vars(self).setdefault("_boot_at", self.now())

    @staticmethod
    def _ckpt_id(snap) -> str:
        return str(((snap.config or {}).get("configurable") or {}).get("checkpoint_id") or "")

    def _ckpt_key(self, snap, state: dict) -> tuple[str, str]:
        """(key, source). A checkpoint without an id is not known to be the same one after another
        restart, so that key names the boot too: a later restart there keeps its own row."""
        ckpt_id = self._ckpt_id(snap)
        if ckpt_id:
            return ckpt_id, "checkpoint"
        return (f"next:{','.join(snap.next)}:{int(state.get('attempt') or 0)}:{self._runtime_boot_id()}",
                "next+attempt+boot")

    def _pr_head(self, number: int) -> str | None:
        """A pull request's head commit now, from GitHub (public, no login). Blocking; raises when GitHub does not answer."""
        from app.pr_field_note_poll import GitHubPublic

        repo = getattr(self.settings, "field_note_github_repo", "junebug-junie/Orion-Sapienform")
        return (GitHubPublic(repo).pull(number).get("head") or {}).get("sha")

    def _carry_grace_sec(self) -> float:
        return float(getattr(self.settings, "dream_carry_finish_grace_sec", DREAM_CARRY_DEFAULT_FINISH_GRACE_SEC))

    def _carry_past_deadline(self, workflow: str | None, state: dict) -> bool:
        """A dream.carry run past its deadline: the graph routes it to finish (partial), so the driver
        must wake it rather than wait on the pool or fail it. The same for an understanding run that waits
        for a seat to guess with: its picture is stored, and it ends as completed without guesses."""
        deadline = (state.get("admission") or {}).get("deadline_at")
        return (workflow == DREAM_CARRY_WORKFLOW or self._guessing(workflow, state)) and bool(deadline) and self.now() >= datetime.fromisoformat(deadline)

    @staticmethod
    def _guessing(workflow: str | None, state: dict) -> bool:
        return workflow == UNDERSTANDING_WORKFLOW and expecting_started(state)

    def _driver_deadline(self, workflow: str | None, state: dict) -> datetime | None:
        """When the driver itself fails a run that is still pending. dream.carry's graph owns its
        deadline (a partial finish, then finish retries for the grace); the driver only backstops it
        once the graph's own bound (deadline + grace) is well past."""
        deadline = (state.get("admission") or {}).get("deadline_at")
        if not deadline or self._guessing(workflow, state):  # app/expecting_step.py ends its own waiting
            return None
        at = datetime.fromisoformat(deadline)
        if workflow == DREAM_CARRY_WORKFLOW:
            at += timedelta(seconds=self._carry_grace_sec() + float(self.settings.retry_max_sec))
        return at

    def _graph_for(self, workflow: str | None):
        return self.graphs.get(workflow or DEFAULT_WORKFLOW) or self.graphs[DEFAULT_WORKFLOW]

    def _finish_detail_for(self, workflow: str | None, state: dict):
        workflow = workflow or DEFAULT_WORKFLOW
        if workflow == SELF_SENSE_WORKFLOW:
            return self_sense_finish_detail(state)
        if workflow == READING_RESONANCE_WORKFLOW:
            return resonance_finish_detail(state)
        if workflow == READING_WORKFLOW:
            return reading_finish_detail(state)
        if workflow == REVERIE_VISUAL_WORKFLOW:
            return reverie_visual_finish_detail(state)
        if workflow == CURIOSITY_COMPACTION_WORKFLOW:
            return curiosity_compaction_finish_detail(state)
        if workflow == COMPACTOR_DIGEST_WORKFLOW:
            return compactor_digest_finish_detail(state)
        if workflow == JOURNAL_COMPOSE_WORKFLOW:
            return journal_compose_finish_detail(state)
        if workflow == ORION_DAY_WORKFLOW:
            return orion_day_finish_detail(state)
        if workflow == MEMORY_EPISODE_DISTILL_WORKFLOW:
            return episode_distill_finish_detail(state)
        if workflow == DREAM_CARRY_WORKFLOW:
            return dream_carry_finish_detail(state)
        if workflow == HARNESS_ECHO_SMOKE_WORKFLOW:
            return harness_smoke_finish_detail(state)
        if workflow == CONSULT_ORION_TURN_WORKFLOW:
            return consult_turn_finish_detail(state)
        if workflow == INTENTION_CARRY_WORKFLOW:
            return intention_carry_finish_detail(state)
        if workflow == PURSUIT_TURN_WORKFLOW:
            return pursuit_turn_finish_detail(state)
        if workflow == SESSION_ROUNDUP_WORKFLOW:
            return session_roundup_finish_detail(state)
        if workflow == ORION_PR_FIX_WORKFLOW:
            return orion_pr_fix_finish_detail(state)
        if workflow == CHAT_ORION_TURN_WORKFLOW:
            return chat_turn_finish_detail(state)
        if workflow == PR_FIELD_NOTE_WORKFLOW:
            return pr_field_note_finish_detail(state)
        if workflow == PR_REVIEW_BRIEF_WORKFLOW:
            return pr_review_brief_finish_detail(state)
        if workflow == REMINISCENCE_WORKFLOW:
            return reminiscence_finish_detail(state)
        if workflow == LOOK_BACK_WORKFLOW:
            return look_back_finish_detail(state)
        if workflow == DREAM_DAY_WORKFLOW:
            return dream_day_finish_detail(state)
        if workflow == INTEGRATION_MEASURE_WORKFLOW:
            return integration_measure_finish_detail(state)
        if workflow == UNDERSTANDING_WORKFLOW:
            return understanding_finish_detail(state)
        if workflow == EXPLORATION_COMMISSION_WORKFLOW:
            return commission_finish_detail(state)
        return finish_detail(state)

    def _commission_deps(self, settings, runner):
        """Late-bound: the bus, the pool and the market are read per call."""
        deps, reads = build_commission_deps(
            settings, pool=lambda: self.pool, dsn=lambda: self.pool.conninfo, market=lambda: self._commission_market(),
            call=lambda *args, **kwargs: runner.verb_payload(*args, **kwargs), prime_no=lambda: pick_refusal_now(lambda: runner._bus.redis),
            now=lambda: self.now())
        return deps, reads

    def commissions(self) -> Commissions:
        """What main's two routes use (app/commissions.py)."""
        async def state_of(run_id: str) -> dict:
            return dict((await self._graph_for(EXPLORATION_COMMISSION_WORKFLOW).aget_state(self.config(run_id))).values or {})

        return Commissions(is_on=lambda ask: commission_is_on(self.settings, ask), share=self.settings.exploration_call_share,
                           reads=self._commission_reads, submit=self.submit, state_of=state_of, now=lambda: self.now())

    def _integration_measure_deps(self, settings) -> IntegrationMeasureDeps:
        """The pool and its DSN are read when a run needs them: tests build this runtime with stand-in pools."""
        limit = float(getattr(settings, "integration_measure_time_limit_sec", 43200.0))
        return IntegrationMeasureDeps(
            run_child=lambda window_end: run_measure_process(
                window_end, dsn=self.pool.conninfo, time_limit_sec=limit, workers=int(getattr(settings, "integration_measure_workers", 2))),
            store=lambda row: store_measure(self.pool, row), time_limit_sec=limit)

    def _understanding_deps(self, runner) -> UnderstandingDeps:
        """Late-bound: the bus and the pool are read per call. ``understanding_wake`` is the grader loop's, set in main."""
        from app import expecting_store as guesses
        from app import understanding_store as store
        from app.temporal_self_store import ExperienceStore
        from app.understanding_picture import reaches_prime, record_version_use

        async def note_use(run_id, shown, record):
            return await record_version_use(ExperienceStore(self.pool), run_id, shown, record, now=self.now())

        store.findings_on = bool(getattr(self.settings, "understanding_findings_enabled", False))
        on = bool(getattr(self.settings, "understanding_expecting_enabled", True))
        self.expecting_client = guesses.PredictionClient(lambda: getattr(self.settings, "physiology_prediction_url", ""))

        async def note_seats(run_id, shown, about_seats):
            try:
                await ExperienceStore(self.pool).record_seats(
                    shown_id=f"understanding:{run_id}", reader_organ="understanding", reader_run_ref=run_id, event_ids=shown,
                    shown_at=self.now(), about_seats=about_seats)
            except Exception as exc:  # noqa: BLE001 -- the picture is stored by then and stays
                logger.warning("understanding_seats_unstored run=%s err=%s: %s", run_id, type(exc).__name__, str(exc)[:200])

        way_round = bool(getattr(self.settings, "way_round_seats_enabled", False))
        links = {}
        if way_round:
            from app.way_round_store import WayRoundStore

            links = {"links": WayRoundStore(self.pool).linked}

        async def read_events(ids):
            async with self.pool.connection() as conn:
                return await store.read_events(conn, ids)

        # Reply outcomes (mind design step 4), off by default: ``understanding_replies`` stays None, and the gather is what it was.
        self.understanding_replies = None
        if getattr(self.settings, "understanding_reply_outcomes_enabled", False):
            from app.understanding_replies import UnderstandingReplies

            self.understanding_replies = UnderstandingReplies(self.pool, now=self.now)
        extra = {"situation": self.understanding_replies.lines} if self.understanding_replies is not None else {}

        async def lost_texts(texts):
            try:
                async with self.pool.connection() as conn:
                    return await guesses.read_lost_texts(conn, texts)
            except Exception as exc:  # noqa: BLE001 -- a record nobody can read takes nothing out
                logger.warning("understanding_records_unread err=%s: %s", type(exc).__name__, str(exc)[:200])
                return set()

        async def read_for_guesses(version_id, at):
            async with self.pool.connection() as conn:
                claims = await store.read_claims(conn, version_id)
                [turn] = await store._all(conn, guesses.LAST_TURN_SQL, {"at": at, "since": at - timedelta(days=2)})
                return claims, await guesses.read_roots(conn, claims), await guesses.open_roots(conn), turn["at"]

        return UnderstandingDeps(
            gather=lambda brief, run_id: store.gather_run(
                self.pool, lambda key: runner._bus.redis.get(key), brief, run_id, now=self.now(), expecting=on,
                reads_self=bool(getattr(self.settings, "understanding_reads_self_enabled", False)),
                feeling=bool(getattr(self.settings, "arousal_spell_understanding_enabled", False)),
                feeling_transitions=bool(getattr(self.settings, "feeling_understanding_enabled", False)),
                asks_back=bool(getattr(self.settings, "way_round_answers_enabled", False)), **extra, **links),
            answer_back=self._picture_answers(runner) if on and getattr(self.settings, "way_round_answers_enabled", False) else None,
            ask=lambda *args, **kwargs: runner._call_verb_reply(*args, **kwargs),
            read_events=read_events, read_self=lambda shown, **how: store.read_self_again(self.pool, shown, **how),
            persist=lambda run_id, record, answers: store.persist(self.pool, run_id, record, answers),
            lost_texts=lost_texts if on else None,
            expecting=ExpectingDeps(
                menu=lambda at, words: self.expecting_client.menu(at, words), read=read_for_guesses,
                ask=lambda *args, **kwargs: runner._call_verb_reply(*args, **kwargs),
                place=lambda rows: self.expecting_client.place(rows)) if on else None,
            wake_grader=lambda: getattr(self, "understanding_wake", lambda: None)(),
            note_use=note_use if reaches_prime(self.settings) else None,
            note_seats=note_seats if way_round else None)

    def _picture_answers(self, runner):
        from app.mind_answers import PictureAnswers, send_through_cortex
        from app.pursuit_store import Pursuits

        return PictureAnswers(self.pool, send_through_cortex(lambda: runner._bus, lambda: runner._source()), Pursuits(self.pool, None).turn_ended, now=self.now)

    def _dream_day_deps(self, runner) -> DreamDayDeps:
        """The day dream's reads and its write (app/dream_day_store.py). Late-bound on the runner, like the
        other graphs: the bus and the pool are read per call."""
        from app import dream_day_store as store

        self_dir = getattr(self.settings, "field_note_ledger_dir", "/mnt/orion-fcc/self")
        # The lambda below forwards **kw, so its own signature proves nothing about the store behind it. Check the
        # store here, when the service builds its graphs: drift fails the boot, not a night's run (PR #4808).
        # With the day dream switched off (DREAM_DAY_ENABLED=false, the documented rollback) the same drift is an
        # error line and a refused workflow, not a dead service: ``submit`` reads dream_day_wiring_ok.
        fatal = bool(getattr(self.settings, "dream_day_enabled", True))
        store_ok = check_persist_wiring(store.persist_dream_day, leading=1, fatal=fatal)
        deps = DreamDayDeps(
            run_turn=lambda request: runner._run_turn(request),
            gather=lambda brief, run_id: store.gather_material(
                self.pool, lambda key: runner._bus.redis.get(key), brief, run_id, now=self.now()),
            read_receipt=lambda day: store.read_receipt(self_dir, day),
            read_totals=lambda day: store.read_totals(self_dir, day),
            resolve_refs=lambda refs: store.resolve_refs(self.pool, refs),
            # The judge's read: + detail, and a reminiscence receipt reads as its saved note (the ledger dir, #3739).
            resolve_ref_texts=lambda refs: store.resolve_refs(
                self.pool, refs, full=True,
                self_dir=getattr(self.settings, "reminiscence_ledger_dir", "/mnt/orion-fcc/self")),
            known_referents=lambda: store.known_referents(self.pool),
            # Forward supersede_plan / supersede_links (dream_day_graph persist_kw); live TypeError without **kw.
            persist=lambda fields, result, route, **kw: store.persist_dream_day(
                self.pool, fields, result, route, **kw),
            record_cites=lambda shown_id, cites, ref, **kw: store.record_cites(shown_id, cites, ref, **kw),
            judge=self._dream_day_judge(runner)
            if getattr(self.settings, "dream_day_grounding_gate_enabled", True) else None,
        )
        self.dream_day_wiring_ok = store_ok and check_persist_wiring(deps.persist, fatal=fatal)
        return deps

    def _carry_now_deps(self) -> dict:
        """dream.carry reads Orion's now (#3972): the same read/close the day dream uses (app/dream_day_store.py),
        stored under reader_run_ref ``dream_carry:<run_id>``. DREAM_CARRY_NOW_ENABLED=false: neither."""
        if not getattr(self.settings, "dream_carry_now_enabled", True):
            return {}
        from app import dream_day_store as store
        from app.dream_carry_graph import NOW_LOOKBACK, now_run_ref

        async def read_now(run_id: str):
            # An explicit since= read: it never moves the dream organ's cursor, which dream.day reads from. since is
            # the later of 24 h ago and the dream organ's newest closed read (a carry's or the day dream's), so a carry
            # does not repeat what the last dream reader already saw.
            since = self.now() - NOW_LOOKBACK
            try:
                last = await store.last_dream_read(self.pool)
            except Exception:  # noqa: BLE001 -- no previous read known: the 24 h window
                last = None
            if last is not None and last > since:
                since = last
            return await store.read_now(run_id, run_ref=now_run_ref(run_id), since=since)

        return {"read_now": read_now,
                "close_now": lambda shown_id, cites, ref: store.record_cites(shown_id, cites, ref)}

    def _dream_day_judge(self, runner):
        """The grounding gate's model call: the local route the run holds (DREAM_DAY_ROUTE), tool-free, JSON only,
        temperature 0, on the run's own hold. No outside model judges (or writes) Orion's memory."""
        from types import SimpleNamespace

        from app.graph import _gpu_lease
        from orion.memory.dream_day import GROUNDING_MAX_TOKENS, GROUNDING_PURPOSE

        async def judge(prompt: str, held: dict, timeout_sec: float) -> dict:
            route = (held.get("brief") or {}).get("llm_route") or self.settings.dream_day_route
            brief = SimpleNamespace(llm_route=route, timeout_sec=float(timeout_sec), max_tokens=GROUNDING_MAX_TOKENS)
            return await runner._call_memory_distill_llm(
                prompt, brief=brief, run_id=held["run_id"], correlation_id=held.get("correlation_id") or held["run_id"],
                gpu_lease=_gpu_lease(held), purpose=GROUNDING_PURPOSE, temperature=0.0)

        return judge

    async def _load_episode(self, brief) -> dict:
        """memory.episode_distill load_episode: the turns' FULL text from chat_history_log (never a
        preview -- the validator checks quotes against exactly this), plus candidate referent keys."""
        from orion.memory.episode.distill import (
            LOAD_TURNS_SQL, ROOM_NOTES_SQL, from_a_room, turns_from_rows, turns_to_state, with_room_notes)
        from orion.memory.episode.store import candidate_referent_keys

        async with self.pool.connection() as conn:
            rows = await (await conn.execute(LOAD_TURNS_SQL, (list(brief.turn_ids),))).fetchall()
        turns = turns_from_rows([dict(r) for r in rows])
        if in_rooms := from_a_room(turns):
            async with self.pool.connection() as conn:
                notes = await (await conn.execute(ROOM_NOTES_SQL, (in_rooms,))).fetchall()
            turns = with_room_notes(turns, {r["correlation_id"]: r["note"] for r in notes})
        return {"turns": turns_to_state(turns), "candidate_referents": await candidate_referent_keys(self.pool)}

    async def _persist_episode(self, **kwargs) -> dict:
        from orion.memory.episode.store import persist_episode

        return await persist_episode(self.pool, **kwargs, referent_policy=self._referent_policy())

    async def _plan_supersede(self, result, ask, *, episode_id=None, deadline_mono=None) -> dict:
        """Issue #3587: which older live memories this episode's memories correct (checked, not applied).
        Issue #3659: never acts degraded. No meaning index, an index failure, a failed model answer,
        or no passing precision eval for this check version: the plan proposes, holds its links, and
        logs why; the persist step applies nothing. ``deadline_mono`` (PR #4553 r2) stops new asks
        when the node's wall-clock budget is spent and keeps already-decided links."""
        from datetime import datetime, timezone

        from orion.introspect.semantic_index import SearchConfig
        from orion.memory.episode.supersede import (
            eval_gate, index_dense, load_corpus, plan_for_new_rows, rows_from_validation, undone_pairs,
        )

        if not result.memories:
            return {"links": [], "asked": 0, "apply": "refused", "refused_because": ["no_memories"]}
        s = self.settings
        async with self.pool.connection() as conn:
            corpus = await load_corpus(conn)
            excluded = await undone_pairs(conn)
        try:  # its own connection: a failed read (table not there yet) must not poison the one above
            async with self.pool.connection() as conn:
                gate = await eval_gate(conn)
        except Exception as exc:  # noqa: BLE001 -- unknown is closed
            gate = (False, f"eval_unreadable:{type(exc).__name__}")
        cfg = SearchConfig(chroma_url=s.memory_supersede_chroma_url, embed_url=s.memory_supersede_embed_url,
                           collection=s.memory_supersede_collection, min_similarity=0.0)
        rows = rows_from_validation(result, now=datetime.now(timezone.utc), episode_id=episode_id)
        plan = await plan_for_new_rows(rows, corpus, ask, dense=index_dense(cfg) if cfg.enabled else None,
                                       max_checks=int(s.memory_supersede_max_checks), excluded=excluded,
                                       apply_gate=gate,
                                       # Apply-only switch (#4101/#4147): off = propose and hold, never apply.
                                       apply_switch=(bool(getattr(s, "memory_supersede_apply", False)),
                                                     "MEMORY_SUPERSEDE_APPLY"),
                                       deadline_mono=deadline_mono)
        logger.info("episode_supersede_planned episode_id=%s links=%s held=%s asked=%s check_errors=%s dense=%s "
                    "apply=%s refused_because=%s ask_ms=%s", episode_id, len(plan["links"]),
                    len(plan["held_links"]), plan["asked"], plan["check_errors"], plan["dense"], plan["apply"],
                    ",".join(plan["refused_because"]) or "-", plan.get("ask_ms"))
        return plan

    def _referent_policy(self):
        """None when MEMORY_REFERENTS_ENABLED=false (the referent step is skipped)."""
        if not getattr(self.settings, "memory_referents_enabled", False):
            return None
        from orion.memory.referents.resolve import ReferentPolicy

        return ReferentPolicy(
            grounding_auto_accept=bool(self.settings.memory_alias_grounding_auto_accept),
            cooccurrence_auto_accept=bool(self.settings.memory_cooccurrence_auto_accept),
        )

    async def _orion_day_brief(self, state) -> OrionDayRunBriefV1:
        """The full orion_day.letter brief from the accepted request row (the checkpoint keeps
        only ``slim_brief``)."""
        row = await self.store.get_run(state["run_id"])
        if row is None:
            raise KeyError(state["run_id"])
        return OrionDayRunBriefV1.model_validate(row["request"]["brief"])

    @staticmethod
    def _checkpoint_brief(workflow: str, brief: dict) -> dict:
        """What the run's checkpoint carries of its brief. orion_day.letter keeps a slim copy: its
        full brief (material + digest) stays once in durable_admission_runs.request."""
        return orion_day_slim_brief(brief) if workflow == ORION_DAY_WORKFLOW else brief

    def _reverie_step(self, request, budget_sec=None):
        return self.runner._run_reverie_visual_step(request, budget_sec)

    @staticmethod
    def _deadline_error(workflow: str | None) -> str:
        return RETRY_WINDOW_EXPIRED if workflow == REVERIE_VISUAL_WORKFLOW else "workflow_deadline"

    @staticmethod
    def _terminal_detail_for(workflow: str, status: str, state: dict) -> dict:
        """failed/cancelled detail. Only what the graph recorded -- never re-derived here, since by
        now the lease is cleared and a fresh derivation would name the run's lineage, not the turn
        that actually failed."""
        if workflow == REVERIE_VISUAL_WORKFLOW:
            return reverie_visual_terminal_detail(state, status)
        if workflow == DREAM_CARRY_WORKFLOW:
            return dream_carry_terminal_detail(state, status)
        # Urgent runs must end in a report, so their failed/cancelled facts say so (Hub keys on it).
        urgent = urgent_detail(state)
        if status == "cancelled":
            # An operator cancel carries no reason of its own (control() records only the action).
            return {"error": "cancelled", "urgent": urgent} if urgent is not None else {}
        detail = {"error": state.get("last_error")}
        corr = recorded_turn_correlation_id(state)
        if corr:
            detail["turn_correlation_id"] = corr
        if workflow == ORION_DAY_WORKFLOW:   # the day with no letter is the one whose tries matter most
            detail["letter_failures"] = list(state.get("letter_failures") or [])
        if workflow == MEMORY_EPISODE_DISTILL_WORKFLOW:   # parts that were answered and then lost with the run
            detail.update(failed_split_detail(state))
        if urgent is not None:
            detail["urgent"] = urgent
        return detail

    @staticmethod
    def config(run_id):
        return {"configurable": {"thread_id": run_id}}

    async def submit(self, request: DurableRunRequestV1) -> dict:
        if request.admission is None:
            raise ValueError("resource admission is required on this endpoint")
        if request.workflow == DREAM_CARRY_WORKFLOW and request.admission.deadline_at is None:
            # Text/finish retries never spend attempts: the deadline is the carry's only bound.
            raise ValueError("dream.carry runs require admission.deadline_at")
        if request.workflow == DREAM_DAY_WORKFLOW and not getattr(self, "dream_day_wiring_ok", True):
            # Only reachable with DREAM_DAY_ENABLED=false (with it on, the same finding stops the boot).
            raise ValueError("dream.day is refused: its persist wiring is broken (boot log: "
                             "dream_day_persist_wiring_broken)")
        if request.workflow == INTEGRATION_MEASURE_WORKFLOW:
            if not getattr(self.settings, "integration_measure_enabled", False):
                raise ValueError("integration.measure is switched off (INTEGRATION_MEASURE_ENABLED=false)")
            if request.brief.window_end > last_window_end(self.now()):
                # Its id would be spent on a window that is not over, or whose last rows are still arriving.
                raise ValueError(f"integration.measure is refused: the window that ends {request.brief.window_end} is not settled yet")
        if request.workflow == EXPLORATION_COMMISSION_WORKFLOW and not commission_is_on(self.settings, request.brief.request.ask):
            raise ValueError("exploration.commission is switched off (EXPLORATION_INVESTIGATIONS_ENABLED, EXPLORATION_REVIEWS_ENABLED)")
        payload = request.model_dump(mode="json")
        row = await self.store.submit(payload)
        self._wake.set()
        if not row.get("terminal") and (bids := getattr(self, "bids", None)) is not None:
            bids.on_submit(payload)   # background task; never raises, never delays the receipt
        return {"run_id": request.run_id, "status": row.get("terminal") or "waiting_resource",
                "workflow_kind": request.workflow, "requested_resource": request.admission.resource}

    # --- the run's hold (AdmissionDeps) ------------------------------------------------------
    async def register(self, state) -> dict:
        """resource_request: make sure the run has a live pool hold request.

        The accepted request row, not the checkpoint's copy, is the demand (a corrected row must
        not be shadowed by a stale checkpoint). Re-asking with the hold's own request id is
        idempotent at the pool; a new id (``<run_id>:<seq+1>``) only when the previous hold ended.
        """
        run_id = state["run_id"]
        row = await self.store.get_run(run_id)
        if row is None:
            raise KeyError(run_id)
        if row.get("control"):
            raise RunControlPending(row["control"])
        admission = row["request"]["admission"]
        hold = dict(state.get("hold") or {})
        seq = int(state.get("hold_seq") or 0)
        if hold.get(LISTENER_WAIT_HOLD_KEY) and not hold.get("request_id") and hold.get("retry_at") \
                and self.now() < datetime.fromisoformat(hold["retry_at"]):
            # Parked by listener_wait (a step's RPC reached nobody): no pool request until
            # retry_at. resource_wait interrupts; _hold_ready resumes the run once it passes.
            return {"status": "waiting_resource", "hold": hold, "hold_seq": seq}
        if takes_no_hold(row["request"]):
            # Nothing to ask the pool. The new number gives this replay its own turn id.
            return {"status": "waiting_resource", "hold": None, "hold_seq": seq + 1}
        if seq == 0 and not hold.get("request_id"):
            # Never asked the pool yet: a binding family's run asks the body economy first.
            held = await self._economy_gate(state, row["request"])
            if held is not None:
                return held
        if not hold.get("request_id"):
            seq += 1
        # Attention patch 3b: the run's market net rides on its hold request (the pool serves its
        # background queue by value). Only a new request carries it: re-asking is idempotent.
        value_kw = {}
        if not hold.get("request_id") and (bids := getattr(self, "bids", None)) is not None:
            value = await bids.value_for(row["request"])
            if value is not None:
                value_kw = {"value": value}
        for _ in range(HOLD_SEQ_SKIP_MAX):
            request_id = hold.get("request_id") or f"{run_id}:{seq}"
            try:
                reply = await self.holds.acquire(run_id, request_id, admission, correlation_id=state.get("correlation_id"),
                                                 **value_kw)
            except UnknownRoute as exc:
                return {"status": "failed", "last_error": f"gpu_pool_{exc}", "hold": None, "hold_seq": seq}
            except Exception as exc:  # noqa: BLE001 -- unreachable pool (RPC timeout, bus down): transient
                # Remember the id: the acquire may have landed, and re-asking with it is idempotent.
                return await self._pool_refused(state, admission, hold, request_id, seq, "unreachable",
                                                f"{type(exc).__name__}: {exc}")
            if reply.status == "ok":
                # This request id names a hold that already ended (the checkpoint predates its
                # release): never reuse it -- the pool would hand back the ended lease.
                hold, seq = {}, seq + 1
                continue
            break
        else:
            return {"status": "failed", "last_error": "gpu_pool_hold_request_ids_exhausted", "hold": None, "hold_seq": seq}
        if reply.status == "unknown_lease" or (reply.status == "unavailable" and not reply.lease_id):
            # Refused at the door: the pool created nothing. Fail the run only when the refusal is a
            # property of the run (see refusal_is_terminal); pool-side trouble -- version skew
            # (``invalid:*``, incident 2026-09-26), a config roll, an unknown answer -- waits.
            reason = reply.reason or reply.status
            work_class, _, _ = self.holds.placement(admission)
            if refusal_is_terminal(self.holds.cfg, reason, work_class):
                return {"status": "failed", "last_error": f"gpu_pool_unavailable:{reason}",
                        "hold": None, "hold_seq": seq}
            return await self._pool_refused(state, admission, hold, request_id, seq, reply.status, reason)
        if reply.status in POOL_WAITING:
            work_class, _, _ = self.holds.placement(admission)
            await self.store.record_event(run_id, "run.waiting_resource", {
                "requested_lane": admission.get("preferred_lane"), "lease_id": reply.lease_id,
                "work_class": work_class, "position": reply.position, "pool_status": reply.status},
                event_id=f"waiting:{reply.lease_id}")
        return {"status": "waiting_resource", "hold": {"request_id": request_id, "lease_id": reply.lease_id},
                "hold_seq": seq}

    async def _economy_gate(self, state, request: dict) -> dict | None:
        """Body economy Patch D: the run's binding bid. None -> ask the pool now (funded, a capacity
        deferral worth its price -- the pool's queue is the queue --, no market answer, the window's
        end, or not a binding family). Otherwise the run is HELD: ``waiting_resource`` with no pool
        request, ``hold.retry_at`` = the next bid (``_hold_ready`` wakes it then, and
        ``resource_request`` bids again). ``hold_seq`` stays 0, so only a run that never asked the pool
        is ever gated. Each verdict is a run event carrying the market's own reason."""
        bids = getattr(self, "bids", None)
        if bids is None:
            return None
        verdict = await bids.bind(request, self.now())
        if verdict is None:
            return None
        run_id = state["run_id"]
        detail = {"verdict": verdict.why, **verdict.detail}
        try:
            if verdict.admit:
                await self.store.record_event(run_id, RELEASE_EVENT, detail,
                                              event_id=f"economy_admitted:{run_id}:{verdict.detail.get('decision_id') or verdict.why}")
            else:
                detail["retry_at"] = verdict.retry_at.isoformat()
                await self.store.record_event(run_id, HOLD_EVENT, detail,
                                              event_id=f"economy_held:{run_id}:{verdict.detail.get('decision_id')}:{detail['retry_at']}")
        except Exception:  # noqa: BLE001 -- the event is evidence, never a reason to change the verdict
            logger.warning("durable_economy_event_failed run=%s verdict=%s", run_id, verdict.why, exc_info=True)
        if verdict.admit:
            return None
        return {"status": "waiting_resource", "hold_seq": 0,
                "hold": {"retry_at": verdict.retry_at.isoformat(), "economy": verdict.why}}

    async def _pool_refused(self, state, admission: dict, hold: dict, request_id: str, seq: int,
                            pool_status: str, reason: str) -> dict:
        """The pool could not take the run's hold request right now (unreachable, or a refusal that
        is about the pool, not the run). The run stays ``waiting_resource`` under the same request
        id and asks again after a bounded exponential backoff (``hold.retry_at``, read by
        ``_hold_ready``). Never silent: each refusal is a ``run.waiting_resource`` event carrying the
        pool's status and reason."""
        run_id = state["run_id"]
        refusals = int(hold.get("refusals") or 0) + 1
        delay = min(self.settings.pool_retry_max_sec,
                    self.settings.pool_retry_base_sec * 2 ** min(refusals - 1, 30))
        retry_at = (self.now() + timedelta(seconds=delay)).isoformat()
        reason = " ".join(str(reason).split())[:500]   # one line: pydantic errors are multi-line
        logger.warning("durable_hold_pool_refused run=%s request_id=%s pool_status=%s reason=%s refusals=%s "
                       "retry_in=%.1fs", run_id, request_id, pool_status, reason, refusals, delay)
        try:
            work_class = self.holds.placement(admission)[0]
        except UnknownRoute:
            work_class = None
        await self.store.record_event(run_id, "run.waiting_resource", {
            "requested_lane": admission.get("preferred_lane"), "lease_id": hold.get("lease_id"),
            "work_class": work_class, "pool_status": pool_status, "reason": reason, "transient": True,
            "refusals": refusals, "retry_at": retry_at},
            # retry_at makes each refusal unique: `refusals` restarts at 1 in a later skew episode
            # under the same request id, and a reused entry_id would be dropped (ON CONFLICT).
            event_id=f"pool_refused:{request_id}:{refusals}:{retry_at}")
        return {"status": "waiting_resource", "hold_seq": seq,
                "hold": {"request_id": request_id, "lease_id": hold.get("lease_id"),
                         "retry_at": retry_at, "refusals": refusals}}

    def _yielded_map(self) -> dict[str, str]:
        found = getattr(self, "_body_yielded", None)
        if found is None:
            found = {}
            self._body_yielded = found
        return found

    def _yield_checked(self) -> set[str]:
        found = getattr(self, "_body_yield_checked", None)
        if found is None:
            found = set()
            self._body_yield_checked = found
        return found

    async def _stored_open_yield(self, run_id: str) -> str | None:
        """The open run.yielded stamp, if a later run.yield_resumed has not closed it.

        The read asks for those two events by name. A fixed window of every event drops the
        stamp once a long run writes more rows than the window (a weekly compaction wrote 61
        in its first 15 minutes). Fake stores without ``history`` return None. A restart then
        keeps the in-memory stamp only when this process wrote it.
        """
        history = getattr(self.store, "history", None)
        if history is None:
            return None
        try:
            rows = await history(run_id, limit=20, events=("run.yielded", "run.yield_resumed"))
        except TypeError:
            # A store that predates the event filter. Still better than a 40-row window.
            try:
                rows = await history(run_id, limit=200)
            except Exception:  # noqa: BLE001 -- a stamp we cannot read is the same as none
                logger.warning("durable_yield_history_failed run=%s", run_id)
                return None
        except Exception:  # noqa: BLE001 -- a stamp we cannot read is the same as none
            logger.warning("durable_yield_history_failed run=%s", run_id)
            return None
        for payload in reversed(rows or []):
            if not isinstance(payload, dict):
                continue
            event = payload.get("event")
            if event == "run.yield_resumed":
                return None
            if event == "run.yielded":
                return (payload.get("detail") or {}).get("yielded_at")
        return None

    async def _open_yield(self, state) -> str | None:
        run_id = state["run_id"]
        stamped = (state.get("hold") or {}).get("yielded_at") or self._yielded_map().get(run_id)
        if stamped:
            return stamped
        if run_id in self._yield_checked():
            return None
        found = await self._stored_open_yield(run_id)
        if found:
            self._yielded_map()[run_id] = found
            return found
        self._yield_checked().add(run_id)
        return None

    async def _stamp_yield(self, state, lease_id: str | None) -> str:
        """First sight of body_session. Later sights keep the same instant."""
        existing = await self._open_yield(state)
        if existing:
            self._yielded_map()[state["run_id"]] = existing
            return existing
        stamped = self.now().isoformat()
        self._yielded_map()[state["run_id"]] = stamped
        try:
            await self.store.record_event(state["run_id"], "run.yielded", {
                "lease_id": lease_id, "reason": BODY_SESSION, "yielded_at": stamped,
            }, event_id=f"yielded:{lease_id}:{stamped}")
        except Exception:  # noqa: BLE001 -- the memory stamp still credits this process
            logger.warning("durable_yield_stamp_failed run=%s lease=%s", state["run_id"], lease_id)
        return stamped

    async def _clear_yield(self, state) -> dict | None:
        """On the grant after a yield, add the wait to the admission deadline and close the stamp."""
        stamped = await self._open_yield(state)
        if not stamped:
            return None
        admission = dict(state.get("admission") or {})
        deadline = admission.get("deadline_at")
        if deadline:
            admission["deadline_at"] = extend_iso_deadline(deadline, stamped, self.now())
        self._yielded_map().pop(state["run_id"], None)
        self._yield_checked().add(state["run_id"])
        try:
            await self.store.record_event(state["run_id"], "run.yield_resumed", {
                "yielded_at": stamped, "deadline_at": admission.get("deadline_at"),
            }, event_id=f"yield_resumed:{state['run_id']}:{stamped}")
        except Exception:  # noqa: BLE001
            logger.warning("durable_yield_resume_failed run=%s", state["run_id"])
        return admission if deadline else None

    async def lease(self, state) -> tuple[str, dict]:
        """resource_wait: what the pool says about the run's hold right now."""
        hold = state.get("hold") or {}
        waiting = {"status": "waiting_resource", "lease": None}
        if takes_no_hold(state):
            # A hold here is only listener_wait's park: resource_request clears it once retry_at has passed.
            return (WAITING, waiting) if hold else await self._grant_no_hold(state)
        if not hold.get("lease_id"):
            return WAITING, waiting
        try:
            reply = await self.holds.status(hold["lease_id"])
        except Exception as exc:  # noqa: BLE001 -- pool unreachable: stay in line, the tick retries
            logger.warning("durable_hold_status_failed run=%s lease=%s err=%s", state["run_id"], hold["lease_id"], exc)
            return WAITING, waiting
        if is_pool_trouble(reply):
            # The pool could not read our request (version skew): it said nothing about the hold.
            # Never end the hold on that; resource_request re-asks (idempotent) and backs off.
            logger.warning("durable_hold_status_refused run=%s lease=%s reason=%s", state["run_id"],
                           hold["lease_id"], reply.reason)
            return WAITING, waiting
        run_id = state["run_id"]
        if reply.status == "granted" and reply.grant is not None:
            ref = ref_dict(reply, durable_run_holder(run_id))
            detail = {"lease": ref, "lane": ref["role"], "lease_id": ref["lease_id"], "generation": ref["generation"],
                      "role": ref["role"], "requested_lane": (state.get("admission") or {}).get("preferred_lane")}
            granted = await self.store.record_event(run_id, "run.resource_granted", detail,
                                                    event_id=f"granted:{ref['lease_id']}:{ref['generation']}")
            await self.store.record_event(run_id, "run.lane_assigned", detail,
                                          event_id=f"assigned:{ref['lease_id']}:{ref['generation']}")
            if (acts := getattr(self, "acts", None)) is not None:   # absent on bare test runtimes
                await acts.on_grant(state, granted)
            if (bids := getattr(self, "bids", None)) is not None:
                bids.on_grant(run_id, self.now())
            resumed = await self._clear_yield(state)
            granted_update = {"status": "admitted", "lease": ref, "hold": _without_backoff(hold)}
            granted_update["hold"].pop("yielded_at", None)
            if resumed is not None:
                granted_update["admission"] = resumed
            return GRANTED, granted_update
        if reply.status in POOL_WAITING:
            self._checked[run_id] = time.monotonic()   # just read: the poll fallback starts from here
            if reply.reason == BODY_SESSION:
                stamped = await self._stamp_yield(state, hold.get("lease_id"))
                return WAITING, {**waiting, "hold": {**hold, "yielded_at": stamped}}
            return WAITING, waiting
        if reply.status == "recall":
            if _in_place(reply.reason) and await self._await_requeue(hold["lease_id"], reply):
                # Paused in place: urgent work, or a live car session. Wait for the same hold.
                if reply.reason == URGENT_PREEMPT:
                    await self._record_preempted(state, hold["lease_id"], reply.grant.generation if reply.grant else None,
                                                 reply.grant.role if reply.grant else None, reply)
                    return WAITING, waiting
                stamped = await self._stamp_yield(state, hold.get("lease_id"))
                return WAITING, {**waiting, "hold": {**hold, "yielded_at": stamped}}
            # Recalled before the run started: give the seat back now and queue afresh.
            await self._end_hold(state, hold["lease_id"], None, "recalled_before_start")
            return GONE, {**waiting, "hold": None}
        if reply.status in ("ok", "unknown_lease"):
            return GONE, {**waiting, "hold": None}
        # unavailable / dead-lettered: this hold will not be granted again. End it (the pool keeps
        # such a lease for operator replay; replaying it would grant a run that moved on).
        await self._end_hold(state, hold["lease_id"], None, f"refused:{reply.reason}")
        reason = reply.reason or reply.status
        work_class = None
        try:
            work_class = self.holds.placement(state.get("admission") or {})[0]
        except UnknownRoute:
            pass
        if not refusal_is_terminal(self.holds.cfg, reason, work_class or ""):
            # e.g. dead-lettered after repeated expiries while durable-runs was down: the run
            # resumes (spec Decision 1 rule 6) under a fresh request id. A pool-side refusal
            # (config roll) lands on the door again, where it backs off instead of failing.
            return GONE, {**waiting, "hold": None}
        error = "workflow_deadline" if reason == "deadline" else f"gpu_pool_unavailable:{reason}"
        return REFUSED, {"status": "failed", "last_error": error, "lease": None, "hold": None}

    async def _grant_no_hold(self, state) -> tuple[str, dict]:
        """The run holds no GPU (NO_HOLD), so its turn may start now; each model call waits for its own lease."""
        run_id = state["run_id"]
        lane = (state.get("admission") or {}).get("preferred_lane")
        granted = await self.store.record_event(
            run_id, "run.resource_granted", {**NO_HOLD, "lane": lane, "requested_lane": lane},
            event_id=f"granted:{run_id}:call:{int(state.get('hold_seq') or 0)}:{int(state.get('turn_fence') or 0)}")
        if (acts := getattr(self, "acts", None)) is not None:
            await acts.on_grant(state, granted)
        if (bids := getattr(self, "bids", None)) is not None:
            bids.on_grant(run_id, self.now())
        return GRANTED, {"status": "admitted", "lease": dict(NO_HOLD), "hold": None}

    async def _beat(self, lease: dict, admission: dict | None = None) -> GpuLeaseReplyV1 | None:
        """Heartbeat a granted hold: the pool's granted/recall reply (None when unanswered). Raise
        HoldLost when the pool no longer holds it at our generation (``_taken_back``). A failed RPC
        is tolerated: the TTL is at least two beats. None too for a run that holds nothing."""
        if lease == NO_HOLD:
            return None
        try:
            reply = await self.holds.heartbeat(lease["lease_id"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable_hold_heartbeat_failed lease=%s err=%s", lease["lease_id"], exc)
            return None
        if is_pool_trouble(reply):
            # Same as an unanswered beat: the pool could not read it (version skew). Like an RPC
            # failure, a skew that lasts the whole turn also hides a hold the pool expired meanwhile;
            # the next readable beat (or the tail's guard) raises HoldLost / records it lost.
            logger.warning("durable_hold_heartbeat_refused lease=%s reason=%s", lease["lease_id"], reply.reason)
            return None
        if reply.status in HELD and reply.grant is not None and reply.grant.generation == lease["generation"]:
            if reply.status == "recall":
                logger.info("durable_hold_recalled lease=%s recall_by=%s reason=%s", lease["lease_id"],
                            reply.recall_by, reply.reason)
            return reply
        raise self._taken_back(lease, reply, admission)

    def _taken_back(self, lease: dict, reply: GpuLeaseReplyV1, admission: dict | None = None) -> Exception:
        """What a mid-node pool answer that is no longer "yours at this generation" means for the node.

        * re-queued for an urgent run -> HoldPreempted;
        * re-queued for a live car session -> HoldYielded;
        * re-queued for any other reason (a recall past its grace: max_hold, owner reclaim, unlend;
          a lost heartbeat), or already re-granted at a newer generation -> HoldLost: same hold,
          the run waits for it again. Not an attempt;
        * ended by the pool (dead-lettered, released, unknown) -> HoldLost as well unless the pool's
          reason is a property of the run itself (``refusal_is_terminal``: deadline, a class nothing
          serves, ...): the run asks afresh, as ``lease`` does for the same answer before a node.
          A terminal reason is a plain error: the node's own failure handling decides.
        """
        detail = f"{reply.status}" + (f":{reply.reason}" if reply.reason else "")
        if reply.status in POOL_WAITING and reply.reason == URGENT_PREEMPT:
            return HoldPreempted(f"gpu_hold_preempted:{lease['lease_id']}")
        if reply.status in POOL_WAITING and reply.reason == BODY_SESSION:
            return HoldYielded(f"gpu_hold_yielded:{lease['lease_id']}")
        if reply.status in POOL_WAITING or reply.status in HELD:
            return HoldLost(f"gpu_hold_lost:{detail}")
        reason = str(reply.reason or reply.status)
        if reason == "deadline":
            return WorkflowDeadline("workflow_deadline")
        work_class = ""
        try:
            work_class = hold_placement(self.holds.cfg, admission or {})[0]
        except UnknownRoute:
            pass
        if refusal_is_terminal(self.holds.cfg, reason, work_class):
            return RuntimeError(f"gpu_pool_unavailable:{reason}")
        return HoldLost(f"gpu_hold_lost:{detail}")

    async def execute(self, state, node):
        lease = state.get("lease")
        if lease != NO_HOLD and not is_hold_ref(lease):
            raise RuntimeError("gpu_hold_missing")
        row = await self.store.get_run(state["run_id"])
        if row.get("control"):
            raise RunControlPending(row["control"])
        beat = await self._beat(lease, state.get("admission"))
        if beat is not None and beat.status == "recall":
            # Already being recalled: never start a long turn on it. Not a failed attempt either way.
            if _in_place(beat.reason) and await self._await_requeue(lease["lease_id"], beat):
                if beat.reason == BODY_SESSION:
                    await self._stamp_yield(state, lease["lease_id"])
                    raise HoldYielded(f"gpu_hold_yielded_before_start:{lease['lease_id']}")
                raise HoldPreempted(f"gpu_hold_preempted_before_start:{lease['lease_id']}")
            # Any other recall (or a pool that never re-queued it): give it back now, queue afresh.
            await self._end_hold(state, lease["lease_id"], lease, "recalled_before_start")
            raise HoldRecalled("gpu_hold_recalled_before_start")
        detail = {**NO_HOLD, "lane": state["admission"].get("preferred_lane")} if lease == NO_HOLD \
            else {"lease": lease, "lane": lease["role"]}
        if (state.get("workflow") or DEFAULT_WORKFLOW) in {DEFAULT_WORKFLOW, READING_WORKFLOW}:
            # Joinable to the pool's child leases (acceptance check 2: no un-attached agent lease
            # under a turn whose run holds a hold).
            detail["turn_correlation_id"] = turn_correlation_id(state)
        elif state.get("workflow") in (REVERIE_VISUAL_WORKFLOW, DREAM_CARRY_WORKFLOW, SELF_SENSE_WORKFLOW,
                                       HARNESS_ECHO_SMOKE_WORKFLOW, PR_FIELD_NOTE_WORKFLOW, REMINISCENCE_WORKFLOW, LOOK_BACK_WORKFLOW,
                                       CONSULT_ORION_TURN_WORKFLOW, INTENTION_CARRY_WORKFLOW, SESSION_ROUNDUP_WORKFLOW, ORION_PR_FIX_WORKFLOW, PURSUIT_TURN_WORKFLOW,
                                       CHAT_ORION_TURN_WORKFLOW, ORION_DAY_WORKFLOW, DREAM_DAY_WORKFLOW) \
                and state.get("step_correlation_id"):
            # The step's own turn identity, on the event log BEFORE the turn runs: a turn that hangs
            # or a worker that dies mid-step is still traceable by it (self-sense: the question's).
            detail["step_correlation_id"] = state["step_correlation_id"]
        await self.event(state, "run.started", detail)
        work = asyncio.create_task(node(state))
        # ``node_timeout_sec``: a node whose attempt is a slice of the brief's budget (self-sense:
        # one question's share), so one hung step cannot hold the GPU for the whole run's budget.
        timeout = float(state.get("node_timeout_sec") or state["brief"]["timeout_sec"])
        deadline = state["admission"].get("deadline_at")
        # The grant that moves admission.deadline_at has not happened yet. Clamping to the old
        # one turns a yielded run into an immediate WorkflowDeadline.
        yielding = await self._open_yield(state) is not None
        if deadline and not yielding:
            timeout = min(timeout, max(0, (datetime.fromisoformat(deadline)-self.now()).total_seconds()))
        # The reason the harness cancel carries (orion/harness/stop_reason.py). A lost/recalled hold,
        # an operator control or a worker shutdown stops the turn from outside; the attempt's own time
        # budget running out is the turn being too slow, so it gets its own reason and stays a failure.
        stop_reason = "durable_attempt_stopped"
        # H6 (#4491): a mid-node ``background_max_hold`` recall must release inside clawback, not
        # burn the full grace until ``recall_grace_exceeded`` (live 2026-12-06 sitting abort).
        recalled_max_hold = False
        try:
            # Timeout starts only after the hold is confirmed. Each heartbeat re-reads the operator
            # control row and asks the pool whether the hold is still ours at this generation.
            # Paused for urgent work: this run's in-flight call keeps the slot the urgent run waits for
            # until the harness is cancelled, so beat every PREEMPT_POLL_SEC to see the re-queue soon.
            # While urgent is enabled, beat within the grace so the recall is seen before the abort.
            steady = self.settings.lease_heartbeat_sec
            defaults = self.holds.cfg.defaults
            if int(defaults.urgent_max_concurrent) > 0:
                steady = min(steady, float(defaults.urgent_preempt_grace_sec))
            wait = steady
            async with asyncio.timeout(timeout):
                while True:
                    done, _ = await asyncio.wait({work}, timeout=wait)
                    if done:
                        break
                    row = await self.store.get_run(state["run_id"])
                    if row.get("control"):
                        raise RuntimeError(f"run_control:{row['control']}")
                    beat = await self._beat(lease, state.get("admission"))
                    if beat is not None:
                        if beat.status == "recall" and beat.reason == BACKGROUND_MAX_HOLD:
                            stop_reason = "durable_hold_recalled_max_hold"
                            recalled_max_hold = True
                            break
                        wait = min(PREEMPT_POLL_SEC, steady) \
                            if beat.status == "recall" and _in_place(beat.reason) \
                            else steady
        except TimeoutError as exc:
            stop_reason = "durable_attempt_timeout"
            if deadline and not yielding and self.now() >= datetime.fromisoformat(deadline):
                raise WorkflowDeadline("workflow_deadline") from exc
            raise
        finally:
            if not work.done():
                # Cancel Hub before awaiting the local task's cleanup -- self-sense clears
                # `_inflight_turn_correlation_ids` in its finally, so this must run while those ids
                # are still stamped on `state`.
                await self._cancel_harness(state, stop_reason)
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
        if recalled_max_hold:
            # Always release inside clawback. If the turn finished in the same wait window as the
            # recall beat (urgent preempt keeps working for this race), keep that result.
            await self._end_hold(state, lease["lease_id"], lease, "recalled")
            if work.done() and not work.cancelled():
                try:
                    return await self._settled(work, lease, state.get("admission"))
                except TimeoutError as exc:
                    if deadline and not yielding and self.now() >= datetime.fromisoformat(deadline):
                        raise WorkflowDeadline("workflow_deadline") from exc
                    raise
            raise HoldRecalled("gpu_hold_recalled_max_hold")
        # Outside the turn's time budget: a slow preempt check must not replace the work's own error.
        try:
            return await self._settled(work, lease, state.get("admission"))
        except TimeoutError as exc:
            if deadline and not yielding and self.now() >= datetime.fromisoformat(deadline):
                raise WorkflowDeadline("workflow_deadline") from exc
            raise

    def _requeue_wait_sec(self, recall: GpuLeaseReplyV1) -> float:
        """How long to wait for the re-queue, from first sight. recall_by is the pool's clock: it
        only shortens the local grace when it is sane (in the future, sooner than the grace)."""
        grace = float(self.holds.cfg.defaults.urgent_preempt_grace_sec)
        wait = grace
        if recall.recall_by is not None:
            left = (recall.recall_by - self.now()).total_seconds()
            if 0 < left < grace:
                wait = left
        return wait + PREEMPT_REQUEUE_MARGIN_SEC

    async def _await_requeue(self, lease_id: str, recall: GpuLeaseReplyV1) -> bool:
        """A hold recalled for urgent work before its step started: wait (bounded) for the pool's
        abort to put it back in line in its original place. True once the pool says queued; False if
        it said something else (a re-queue for another reason included) or the wait ran out -- the
        caller then releases it as before."""
        end = time.monotonic() + self._requeue_wait_sec(recall)
        while True:
            try:
                reply = await asyncio.wait_for(self.holds.status(lease_id), max(0.1, end - time.monotonic()))
            except Exception as exc:  # noqa: BLE001 -- timeout / RPC failure: not re-queued yet
                logger.warning("durable_hold_status_failed lease=%s err=%s", lease_id, exc)
                reply = None
            if reply is not None and not is_pool_trouble(reply):
                if reply.status in POOL_WAITING:
                    return _in_place(reply.reason)
                if reply.status != "recall":
                    return False
            left = end - time.monotonic()
            if left <= 0:
                logger.warning("durable_hold_urgent_requeue_timeout lease=%s", lease_id)
                return False
            await asyncio.sleep(min(PREEMPT_POLL_SEC, left))

    async def _record_preempted(self, state, lease_id: str, generation: int | None, role: str | None,
                                reply: GpuLeaseReplyV1) -> None:
        """``run.preempted``: the pool paused this run's hold for an urgent run and kept its place."""
        await self.store.record_event(state["run_id"], "run.preempted", {
            "lease_id": lease_id, "generation": generation, "lane": role, "reason": URGENT_PREEMPT,
            "pool_status": reply.status, "position": reply.position},
            event_id=f"preempted:{lease_id}:{generation}")

    async def _settled(self, work: asyncio.Task, lease: dict, admission: dict | None = None):
        """The finished work's result. A work failure is checked against the pool once: a turn whose
        hold the pool took back (urgent pause, recall past its grace) often fails on its own before
        the next heartbeat sees it (its next LLM call cannot attach to the aborted hold) -- that is
        the pool's doing, not an attempt."""
        try:
            return work.result()
        except (HoldLost, RunControlPending, WorkflowDeadline):
            raise
        except Exception as exc:
            if getattr(exc, "never_retry", False) is True:
                raise    # Orion's no is an answer: a hold the pool took back meanwhile does not ask them again
            reply = await self._requeued_reply(lease)
            if reply is not None:
                raise self._taken_back(lease, reply, admission) from exc
            raise

    async def _requeued_reply(self, lease: dict) -> GpuLeaseReplyV1 | None:
        """The pool's status reply when it re-queued this hold (still ours, but no longer granted at
        this generation); None when it still grants it, ended it, or cannot be read, or when the run holds none."""
        if lease == NO_HOLD:
            return None
        try:
            reply = await self.holds.status(lease["lease_id"])
        except Exception as exc:  # noqa: BLE001 -- cannot tell: the failure stands as it is
            logger.warning("durable_hold_status_failed lease=%s err=%s", lease["lease_id"], exc)
            return None
        if is_pool_trouble(reply):
            return None
        if reply.status in POOL_WAITING:
            return reply
        if reply.status in HELD and reply.grant is not None and reply.grant.generation != lease["generation"]:
            return reply
        return None

    async def requeued(self, state) -> str | None:
        """AdmissionDeps.requeued: for a node whose failed turn is a returned result -- the release
        reason when the pool took the hold back, else None."""
        lease = state.get("lease")
        if not is_hold_ref(lease):
            return None
        reply = await self._requeued_reply(lease)
        if reply is None:
            return None
        return getattr(self._taken_back(lease, reply, state.get("admission")), "release_reason",
                       HoldLost.release_reason)

    async def guard(self, state):
        """Node boundary: deadline and operator control, then the hold. Returns the lease while
        the pool still grants it; a recalled hold is released right here (the boundary its
        clawback grace waits for) and a lost one is ended; either way None. Never waits."""
        deadline = state["admission"].get("deadline_at")
        if deadline and self.now() >= datetime.fromisoformat(deadline) and not await self._open_yield(state):
            raise WorkflowDeadline("workflow_deadline")
        row = await self.store.get_run(state["run_id"])
        if row.get("control"):
            raise RunControlPending(row["control"])
        lease = state.get("lease")
        if not is_hold_ref(lease):
            return None
        try:
            reply = await self.holds.heartbeat(lease["lease_id"])
        except Exception as exc:  # noqa: BLE001 -- cannot tell; the tail needs no GPU, keep the ref
            logger.warning("durable_hold_heartbeat_failed lease=%s err=%s", lease["lease_id"], exc)
            return lease
        if is_pool_trouble(reply):
            logger.warning("durable_hold_heartbeat_refused lease=%s reason=%s", lease["lease_id"], reply.reason)
            return lease
        same = reply.grant is not None and reply.grant.generation == lease["generation"]
        if reply.status == "granted" and same:
            return lease
        if reply.status == "recall" and same:
            await self._end_hold(state, lease["lease_id"], lease, "recalled")
            return None
        # Also a hold re-queued for urgent work (queued, urgent_preempt): the tail needs no GPU, and a
        # kept re-queued hold would be granted to a run that no longer uses it.
        await self._record_lost(state, lease, reply.status, reply.reason)
        await self._end_hold(state, lease["lease_id"], lease, "lost")
        return None

    async def release(self, state, reason, keep_requeued: bool = False) -> dict:
        """End the run's hold (state update clears ``lease`` and ``hold``). ``keep_requeued``: a
        hold the pool already sent back to its queue (lost heartbeat, recall past grace) is kept --
        same lease_id, same place in line -- and the run waits for it again."""
        hold = dict(state.get("hold") or {})
        lease = state.get("lease") if is_hold_ref(state.get("lease")) else None
        lease_id = hold.get("lease_id") or (lease or {}).get("lease_id")
        if not lease_id and hold.get("request_id"):
            lease_id = await self._lease_for_request(state, hold["request_id"])
        if not lease_id:
            return {"lease": None, "hold": None}
        if keep_requeued:
            try:
                reply = await self.holds.status(lease_id)
            except Exception:  # noqa: BLE001 -- unknown: hand it back rather than strand a slot
                reply = None
            # Also a hold the pool already re-granted at a newer generation (re-queued and granted
            # again before this node noticed), but only on a take-back, which goes straight back to
            # resource_wait: ending it would lose the grant resource_wait is about to read. After a
            # failed attempt a backoff follows with nothing heartbeating it, so it is handed back.
            regranted = reason in TAKEBACK_RELEASE_REASONS and reply is not None \
                and reply.status in HELD and reply.grant is not None \
                and lease is not None and reply.grant.generation != lease["generation"]
            if reply is not None and (reply.status in POOL_WAITING or regranted) and not is_pool_trouble(reply):
                kept = {**_without_backoff(hold), "lease_id": lease_id}
                if lease and reply.status in POOL_WAITING and reply.reason == URGENT_PREEMPT:
                    await self._record_preempted(state, lease_id, lease["generation"], lease.get("role"), reply)
                elif reply.status in POOL_WAITING and reply.reason == BODY_SESSION:
                    kept["yielded_at"] = await self._stamp_yield(state, lease_id)
                elif lease:
                    await self._record_lost(state, lease, reply.status, reply.reason)
                return {"lease": None, "hold": kept}
        await self._end_hold(state, lease_id, lease, reason)
        return {"lease": None, "hold": None}

    async def _lease_for_request(self, state, request_id: str) -> str | None:
        """The acquire may have landed at the pool without its reply reaching us: re-asking with the
        same request id is idempotent and names the lease, so it can be ended."""
        row = await self.store.get_run(state["run_id"])
        try:
            reply = await self.holds.acquire(state["run_id"], request_id, row["request"]["admission"],
                                             correlation_id=state.get("correlation_id"))
        except Exception:  # noqa: BLE001
            return None
        return reply.lease_id

    async def _end_hold(self, state, lease_id: str, lease: dict | None, reason: str) -> bool:
        """Release (or cancel) a hold at the pool. A failed RPC is not the end of it: the hold is
        queued for retry on every reconcile until the pool confirms (``_retry_releases``)."""
        run_id = state["run_id"]
        self.outreach.pop(run_id, None)
        try:
            reply = await self.holds.release(lease_id, outcome="cancelled" if reason in ("cancel", "cancelled") else "ok",
                                             detail=reason)
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable_hold_release_failed run=%s lease=%s reason=%s err=%s (will retry)",
                           run_id, lease_id, reason, exc)
            self._pending_release[lease_id] = (run_id, lease, reason)
            return False
        if is_pool_trouble(reply):
            # The pool could not read the release (version skew): not released. Retry it.
            logger.warning("durable_hold_release_refused run=%s lease=%s reason=%s pool_reason=%s (will retry)",
                           run_id, lease_id, reason, reply.reason)
            self._pending_release[lease_id] = (run_id, lease, reason)
            return False
        self._pending_release.pop(lease_id, None)
        await self.store.record_event(run_id, "resource.lease_released", {
            "lease_id": lease_id, "generation": (lease or {}).get("generation"), "lane": (lease or {}).get("role"),
            "reason": reason, "pool_status": reply.status}, event_id=f"released:{lease_id}")
        return True

    async def _retry_releases(self) -> None:
        for lease_id, (run_id, lease, reason) in list(self._pending_release.items()):
            await self._end_hold({"run_id": run_id}, lease_id, lease, reason)

    async def _record_lost(self, state, lease: dict, status: str, reason: str | None) -> None:
        await self.store.record_event(state["run_id"], "resource.lease_expired", {
            "lease_id": lease["lease_id"], "generation": lease["generation"], "lane": lease.get("role"),
            "pool_status": status, "reason": reason}, event_id=f"expired:{lease['lease_id']}:{lease['generation']}")

    async def event(self, state, name, detail):
        await self.store.record_event(state["run_id"], name, detail)

    # --- Door-A: the hold outlives the run until Hub has composed --------------------------------
    async def keep_for_outreach(self, state) -> None:
        self.outreach[state["run_id"]] = {"lease": dict(state["lease"]), "since": self.now(), "beat": time.monotonic()}

    async def _beat_outreach(self) -> None:
        due = self._outreach_loaded_at is None or \
            time.monotonic() - self._outreach_loaded_at >= self.settings.hold_status_poll_sec
        if due:
            # A restarted process adopts the Door-A holds its predecessor left, so they are neither
            # stranded nor (after a lost heartbeat) re-queued and granted to a finished run.
            for row in await self.store.outreach_holds_pending(self.settings.outreach_hold_max_sec):
                detail = row["detail"] or {}
                if is_hold_ref(detail) and detail["lease_id"] not in self._pending_release:
                    self.outreach.setdefault(row["run_id"], {
                        "lease": {k: detail[k] for k in ("lease_id", "generation", "role", "holder")},
                        "since": row["generated_at"], "beat": 0.0})
            self._outreach_loaded_at = time.monotonic()
        for run_id, entry in list(self.outreach.items()):
            if self.outreach.get(run_id) is not entry:
                continue  # Hub released it while an earlier hold in this pass was awaited
            lease, state = entry["lease"], {"run_id": run_id}
            if (self.now() - entry["since"]).total_seconds() >= self.settings.outreach_hold_max_sec:
                logger.warning("durable_outreach_hold_timeout run=%s lease=%s", run_id, lease["lease_id"])
                await self._end_hold(state, lease["lease_id"], lease, "outreach_timeout")
                continue
            if time.monotonic() - entry["beat"] < self.settings.lease_heartbeat_sec:
                continue
            entry["beat"] = time.monotonic()
            try:
                await self._beat(lease)
            except (HoldLost, WorkflowDeadline, RuntimeError) as exc:  # a take-back or a refusal: gone either way
                if self.outreach.get(run_id) is not entry:
                    continue  # released by Hub during the beat: that release already ended it
                logger.warning("durable_outreach_hold_lost run=%s lease=%s %s", run_id, lease["lease_id"], exc)
                await self._record_lost(state, lease, type(exc).__name__, str(exc)[:200])
                # Re-queued holds would be granted to a finished run: end it.
                await self._end_hold(state, lease["lease_id"], lease, "lost")

    async def release_outreach(self, run_id: str) -> dict:
        """Hub finished composing (``/runs/{id}/release-outreach-lease``): release the Door-A hold."""
        row = await self.store.get_run(run_id)
        if row is None:
            raise KeyError(run_id)
        if row.get("terminal") != "completed":
            raise ValueError("no door-a outreach lease hold on this run")
        entry = self.outreach.get(run_id)
        lease = (entry or {}).get("lease")
        if lease is None:
            workflow = row["request"].get("workflow") or DEFAULT_WORKFLOW
            snap = await self._graph_for(workflow).aget_state(self.config(run_id))
            lease = (snap.values or {}).get("lease")
        if not is_hold_ref(lease) or any(event.get("event") == "resource.lease_released"
                                         and (event.get("detail") or {}).get("lease_id") == lease["lease_id"]
                                         for event in await self.store.history(run_id)):
            self.outreach.pop(run_id, None)
            return {"released": False, "run_id": run_id, "reason": "already_released"}
        released = await self._end_hold({"run_id": run_id}, lease["lease_id"], lease, "outreach_done")
        self._wake.set()
        if not released:
            # The pool did not confirm: the release is queued and retried on every reconcile.
            return {"released": False, "run_id": run_id, "reason": "pending_retry"}
        return {"released": True, "run_id": run_id}

    # --- pool events -----------------------------------------------------------------------------
    async def on_pool_event(self, payload: dict[str, Any]) -> None:
        """A pool lifecycle event: wake the run it names (hints only -- the graph always re-reads
        the pool's own answer, so a stale or duplicate event can never fake a grant)."""
        holder = str(payload.get("holder") or "")
        if not holder.startswith(DURABLE_RUN_HOLDER_PREFIX) or payload.get("event") not in HINT_EVENTS:
            return
        run_id = holder[len(DURABLE_RUN_HOLDER_PREFIX):]
        self._hints.add(run_id)
        if run_id in self.outreach:
            self.outreach[run_id]["beat"] = 0.0
        self._wake.set()

    async def _hold_ready(self, run_id: str, state: dict) -> bool:
        """Should a run interrupted in ``resource_wait`` be resumed now? Yes on a pool event for it;
        otherwise one ``status`` read per DURABLE_RUNS_HOLD_STATUS_POLL_SEC (the missed-event
        fallback), resuming only when the hold is no longer simply waiting in line."""
        hold = state.get("hold") or {}
        lease_id = hold.get("lease_id")
        retry_at = hold.get("retry_at")
        backing_off = bool(retry_at) and self.now() < datetime.fromisoformat(retry_at)
        if hold.get(LISTENER_WAIT_HOLD_KEY) and backing_off:
            # Parked by listener_wait: the only pool event for it is its own released hold. Wait.
            self._hints.discard(run_id)
            return False
        if run_id in self._hints:
            # The pool only publishes events for a hold it created, so a hint means the pool is
            # answering -- even mid-backoff (e.g. an acquire that timed out but landed and was
            # granted: don't leave that seat idle until retry_at).
            self._hints.discard(run_id)
            self._checked[run_id] = time.monotonic()
            return True
        if backing_off:
            return False   # the pool refused the hold request; wait out the backoff (_pool_refused)
        if retry_at:
            self._checked[run_id] = time.monotonic()
            return True    # backoff over: ask the pool again now, whatever the poll interval says
        last = self._checked.get(run_id)
        if last is not None and time.monotonic() - last < self.settings.hold_status_poll_sec:
            return False
        self._checked[run_id] = time.monotonic()
        if not lease_id:
            return True  # no hold at the pool yet (acquire never answered): ask again
        try:
            reply = await self.holds.status(lease_id)
        except Exception:  # noqa: BLE001
            return False
        return reply.status not in POOL_WAITING

    async def _cancel_harness(self, state, reason):
        # Curiosity: hold-derived turn id. Self-sense: each question is a fresh uuid4 -- cancel
        # those from answers + any still in-flight.
        if state.get("workflow") in (COMPACTOR_DIGEST_WORKFLOW, UNDERSTANDING_WORKFLOW):
            # No harness turn: each call is a plain cortex-orch verb RPC; a replay re-asks.
            return
        if state.get("workflow") in (REVERIE_VISUAL_WORKFLOW, DREAM_CARRY_WORKFLOW):
            # No harness turn: generate runs in orion-thought, whose replay is idempotent (the
            # recorded artifact, or a generate_in_flight retry).
            return
        ids: list[str] = []
        try:
            ids.append(turn_correlation_id(state))
            if (state.get("brief") or {}).get("line") == "wonder":
                # One sitting is several harness turns: whichever is running is the one to stop.
                ids.extend(wonder_turn_correlation_id(ids[0], n) for n in range(1, WONDER_MAX_TURNS + 1))
        except Exception:  # noqa: BLE001 -- state may lack lease/run_id
            pass
        meta = state.get("harness_turn_meta") if isinstance(state.get("harness_turn_meta"), dict) else {}
        if isinstance(meta.get("turn_correlation_id"), str):
            ids.append(meta["turn_correlation_id"])
        answers = state.get("answers") if isinstance(state.get("answers"), dict) else {}
        for answer in answers.values():
            if not isinstance(answer, dict):
                continue
            corr = answer.get("correlation_id")
            if isinstance(corr, str) and corr:
                ids.append(corr)
        inflight = state.get("_inflight_turn_correlation_ids")
        if isinstance(inflight, list):
            ids.extend(c for c in inflight if isinstance(c, str) and c)
        if state.get("workflow") == SELF_SENSE_WORKFLOW and isinstance(state.get("brief"), dict):
            # The question turn a dead worker left running: its id derives from the checkpoint
            # (the in-memory in-flight list above died with that worker).
            pending = next_unanswered(state)
            if pending is not None:
                ids.append(question_turn_id(state, pending[0]))
        step_key = HARNESS_STEP_WORKFLOWS.get(state.get("workflow"))
        if state.get("workflow") in HARNESS_MULTI_STEP_WORKFLOWS:
            step_key = HARNESS_MULTI_STEP_WORKFLOWS[state["workflow"]](state)
        if state.get("workflow") == ORION_DAY_WORKFLOW:
            # The letter's one unified turn (orion_day_graph.write_letter): harness_turn_meta above
            # names the issued turn; before the letter lands its id also derives from the checkpoint.
            step_key = ORION_DAY_LETTER_STEP_KEY
        if step_key and step_key not in (state.get("steps") or {}):
            # The step turn a dead worker left running: its id derives from the checkpoint.
            ids.append(harness_step_correlation_id(state, step_key))
        seen: set[str] = set()
        for correlation_id in ids:
            if not correlation_id or correlation_id in seen:
                continue
            seen.add(correlation_id)
            payload = HarnessRunCancelV1(correlation_id=correlation_id, reason=reason)
            await self.runner._publish(
                "orion:harness:run:cancel", "harness.run.cancel.v1", payload,
                self.runner._corr_for_admission(correlation_id),
            )

    @asynccontextmanager
    async def claim(self, run_id):
        # Session advisory locks serialize graph writers across service replicas.
        # Released immediately at an interrupt; no connection waits in a queue.
        # The lock's connection stays checked out for the whole drive (often a model turn), so it
        # comes from the claim-only pool: held claims never starve checkpoint and store reads.
        # No lock connection within claim_lock_wait_sec: not acquired, the next tick drives the run.
        from psycopg_pool import PoolTimeout

        pool = self.lock_pool if self.lock_pool is not None else self.pool
        wait = float(getattr(self.settings, "claim_lock_wait_sec", 5.0))
        async with AsyncExitStack() as stack:
            try:
                conn = await stack.enter_async_context(pool.connection(timeout=wait))
            except PoolTimeout:
                logger.warning("durable_claim_lock_pool_exhausted run=%s wait_sec=%.1f", run_id, wait)
                conn = None
            if conn is None:
                # Outside the except: an error later in the caller's body must not chain to this
                # PoolTimeout (listener_absence follows __context__ and would call it POOL_TIMEOUT).
                yield False
                return
            cursor = await conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired", ("orion:durable:"+run_id,))
            acquired = (await cursor.fetchone())["acquired"]
            try:
                yield acquired
            finally:
                if acquired:
                    await conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", ("orion:durable:"+run_id,))

    async def _recover(self, graph, cfg, workflow: str, state: dict, snap) -> None:
        """This driver took a fresh session lock on a run whose checkpoint still names a lease: its
        predecessor died (or was stopped) mid-run and may still have a turn running in Hub.

        A pool hold keeps its lease_id and generation across the restart (spec Decision 1 rule 6),
        so the old turn is fenced explicitly -- harness cancel for its identity, and ``turn_fence``
        gives the replay a new one -- and the work node is replayed under the same hold once the
        pool confirms it. A legacy (pre-cutover) durable lease has no pool hold: it is dropped and
        the run asks the pool afresh. A run that holds no GPU (NO_HOLD) had a turn running all the same."""
        next_node = snap.next[0]
        held = is_hold_ref(state.get("lease")) or state.get("lease") == NO_HOLD
        if next_node in WORK_NODES.get(workflow, WORK_NODES[DEFAULT_WORKFLOW]):
            if held:
                await self._cancel_harness(state, "worker_recovery")
            update = {"lease": None, "turn_fence": int(state.get("turn_fence") or 0) + (1 if held else 0)}
            if not held:
                update["hold"] = None
            if workflow == DEFAULT_WORKFLOW:
                # Record the fenced attempt's turn identity before the lease goes: Hub may still
                # finish that turn and write its harness_turn_trace row under this id.
                await graph.aupdate_state(cfg, {**update, "status": "retrying", "retry_node": None,
                                                **failed_turn_meta(state)}, as_node="retry_wait")
            else:
                await graph.aupdate_state(cfg, {**update, "status": "waiting_resource"}, as_node="resource_request")
            return
        released = await self.release(state, "worker_recovery") if held else {"lease": None, "hold": None}
        await graph.aupdate_state(cfg, released)

    async def _fail_run(self, graph, cfg, run_id: str, workflow: str, state: dict, released: dict, error: str, *,
                        row_must_end: str | None = None) -> None:
        """End a run the driver gives up on outside the graph (so the graph's ``failed`` node never runs).

        A durable chat turn holding a cut-short reply completes with it instead: Hub was told a retry remained
        and saved nothing. ``row_must_end``: log this and end the row even when the checkpoint cannot be
        written; the row then says failed, because the reply is read from the checkpoint."""
        kept = kept_cut_short(state, CHAT_ORION_TURN_STEP_KEY) if workflow == CHAT_ORION_TURN_WORKFLOW else None
        update = {**released, "status": "failed", "last_error": error, **(kept or {})}
        try:
            await graph.aupdate_state(cfg, update, as_node="failed")
        except Exception:  # noqa: BLE001 -- the durable row must still go terminal
            if row_must_end is None:
                raise
            logger.exception("%s run=%s", row_must_end, run_id)
            kept = None
        await self._terminal(run_id, "completed" if kept else "failed",
                             {**state, "last_error": error, **(kept or {})}, workflow=workflow)

    async def _drive(self, row):
        run_id = row["run_id"]
        async with self.claim(run_id) as acquired:
            if not acquired:
                return
            # Before this drive writes anything: an event of this run between the boot and this moment
            # means this process already worked on it, so a restart row would be false (restart_census.sql).
            noticed_at = self.now()
            await self.store.touch(run_id)
            row = await self.store.get_run(run_id)
            if row.get("terminal"):
                return
            request = row["request"]
            workflow = request.get("workflow") or DEFAULT_WORKFLOW
            graph = self._graph_for(workflow)
            cfg = self.config(run_id)
            snap = await graph.aget_state(cfg)
            had_checkpoint = bool(snap.values)
            if not snap.values:
                state = {
                    "run_id": run_id,
                    "correlation_id": request["correlation_id"],
                    "brief": self._checkpoint_brief(workflow, request["brief"]),
                    "admission": request["admission"],
                    "requested_at": request["requested_at"],
                    "attempt": 0,
                    "status": "queued",
                    "workflow": workflow,
                }
                # Persist initial checkpoint before dispatch. Inbox recovers a
                # death before this point; graph recovers a death after it.
                # This process created the run: if the next read fails, the next tick is a retry.
                self._retries().add(run_id)
                await graph.aupdate_state(cfg, state, as_node=START)
                snap = await graph.aget_state(cfg)
            state = dict(snap.values)
            if row.get("control") == "cancelled":
                released = await self.release(state, "cancelled")
                await graph.aupdate_state(cfg, {**released, "status": "cancelled"}, as_node="finish")
                await self._terminal(run_id, "cancelled", state, workflow=workflow)
                return
            if row.get("control") == "paused":
                await self.release(state, "paused")
                return
            same_process = run_id in self._paused_runs() or run_id in self._retries()
            if snap.next and state.get("lease"):
                if not same_process:
                    self._owed().setdefault(run_id, (snap.next[0], "worker_recovery", noticed_at))
                await self._recover(graph, cfg, workflow, state, snap)
                snap = await graph.aget_state(cfg)
                state = dict(snap.values)
            deadline = self._driver_deadline(workflow, state)
            # Open yield: admission.deadline_at is still the pre-session one. The grant extends it.
            # Self-sense publish/finish hold no GPU and finish publishing answers already in hand (#5491).
            # A step whose results are saved but not its checkpoint is off next and still in tasks (issue #5801).
            if (deadline and self.now() >= deadline
                    and not (workflow == SELF_SENSE_WORKFLOW and (snap.next or tuple(t.name for t in snap.tasks)) in (("publish",), ("finish",)))
                    and not await self._open_yield(state)):
                released = await self.release(state, "deadline")
                error = self._deadline_error(workflow)
                if workflow == DREAM_CARRY_WORKFLOW and state.get("last_error"):
                    error = f"{error}: {state['last_error']}"[:500]
                await self._fail_run(graph, cfg, run_id, workflow, state, released, error)
                return
            uncommitted = False
            if not snap.next:
                status = state.get("status", "failed")
                if status not in TERMINAL:
                    # No node left, but no end status (live 2026-12-09, issue #4816: status "retrying").
                    # The record of what the checkpoint held goes in the run's history first, so the
                    # cause stays readable after this tick rewrites it (Orion, PR #4855 r3 Q1).
                    checkpoint_id = self._ckpt_id(snap)
                    detail = {"status": status, "checkpoint_id": checkpoint_id,
                              "step_tasks": [t.name for t in snap.tasks],
                              "attempt": state.get("attempt"), "retry_at": state.get("retry_at"),
                              "last_error": str(state.get("last_error") or "")[:400]}
                    if snap.tasks and checkpoint_id not in self._step_recovery_tried.get(run_id, set()):
                        # The step's node ran and its writes were saved, but the checkpoint after the step
                        # was not (a PoolTimeout at commit). LangGraph shows such a task in tasks, not in
                        # next. Resuming applies the saved writes without re-running the node and moves on
                        # (to retry_wait, live). Tried once per checkpoint: no progress means it is failed.
                        logger.warning("durable_graph_step_uncommitted run=%s status=%s tasks=%s", run_id, status,
                                       detail["step_tasks"])
                        await self.event(state, "run.step_uncommitted_resumed", detail)
                        uncommitted = True
                    else:
                        error = f"graph_ended_nonterminal:{status}"
                        logger.error("durable_graph_ended_nonterminal run=%s status=%s", run_id, status)
                        await self.event(state, "run.graph_ended_nonterminal", detail)
                        released = await self.release(state, "graph_ended_nonterminal")
                        await self._fail_run(graph, cfg, run_id, workflow, {**state, **released}, released, error,
                                             row_must_end="durable_graph_ended_nonterminal_update_failed")
                        return
                if not uncommitted:
                    await self._terminal(run_id, status, state, workflow=workflow)
                    return
            try:
                resume = None
                has_interrupt = any(t.interrupts for t in snap.tasks)
                if has_interrupt:
                    if snap.next == ("resource_wait",) and not self._carry_past_deadline(workflow, state) \
                            and not await self._hold_ready(run_id, state):
                        return
                    if snap.next == ("retry_wait",) and self.now() < datetime.fromisoformat(state["retry_at"]):
                        return
                    if snap.next == ("image_wait",) and state.get("retry_at") \
                            and self.now() < datetime.fromisoformat(state["retry_at"]):
                        return
                    resume = Command(resume=True)
                    if snap.next != ("image_wait",) and not _economy_held(state):
                        # A child poll is not a lifecycle fact; neither is an economy re-bid (its
                        # run.economy_held / run.economy_admitted events are the record).
                        await self.event(state, "run.resumed", {"node": snap.next[0]})
                # Record a durable resume trace (issue #5335) whenever an admitted run resumes from a
                # saved checkpoint after a restart/crash (killed mid-step with a lease, killed between
                # two non-interrupt steps, or uncommitted checkpoint recovery). Routine interrupt waits
                # (resource_wait / retry_wait / image_wait), same-process _resume_failed retries, and
                # same-process operator pause/resume cycles are excluded.
                ckpt_id = self._ckpt_id(snap)
                ckpt_key, ckpt_source = self._ckpt_key(snap, state)
                if not same_process:
                    if uncommitted:
                        self._owed().setdefault(run_id, (snap.tasks[0].name, "step_uncommitted", noticed_at))
                    elif had_checkpoint and snap.next and not has_interrupt:
                        self._owed().setdefault(run_id, (snap.next[0], "checkpoint_restart", noticed_at))
                self._paused_runs().discard(run_id)
                if run_id in self._owed():
                    resumed_from_node, reason, first_noticed = self._owed()[run_id]
                    boot_id = self._runtime_boot_id()
                    await self.store.record_event(
                        run_id,
                        "run.resumed",
                        {
                            "node": resumed_from_node,
                            "resumed_from_node": resumed_from_node,
                            "checkpoint_id": ckpt_id,
                            "checkpoint_id_source": ckpt_source,
                            "boot_id": boot_id,
                            "boot_at": self._runtime_boot_at().isoformat(),
                            "noticed_at": first_noticed.isoformat(),
                            "reason": reason,
                            # Was the dead worker doing the run's model work, or only between steps?
                            "work_node": resumed_from_node in WORK_NODES.get(workflow, WORK_NODES[DEFAULT_WORKFLOW]),
                        },
                        event_id=f"{run_id}:resumed:{ckpt_key}",
                    )
                    self._owed().pop(run_id, None)
                    logger.info(
                        "durable_run_checkpoint_resumed run=%s workflow=%s resumed_from_node=%s ckpt=%s boot_id=%s",
                        run_id, workflow, resumed_from_node, ckpt_key, boot_id,
                    )
                if uncommitted:
                    # Marked only now: a failed write above must not use up the one try.
                    self._step_recovery_tried.setdefault(run_id, set()).add(ckpt_id)
                async for update in graph.astream(resume, cfg, stream_mode="updates", durability="sync"):
                    self._retries().discard(run_id)
                    snap = await graph.aget_state(cfg)
                    state = dict(snap.values)
                    for node, delta in update.items():
                        if node == "__interrupt__":
                            continue
                        status = state.get("status", "running")
                        if status in TERMINAL or node in TIMED_WAIT_NODES:
                            continue  # Atomic terminal projection owns terminal lifecycle facts.
                        if node in ("resource_request", "resource_wait") and _economy_held(state):
                            continue  # still held by the economy: one hold cycle, no status rows
                        checkpoint = self._ckpt_id(snap)
                        detail = {"node": node}
                        if status == "retrying" and state.get("waits_for"):     # a commission that a gate told "not now": one row for each no
                            detail["waits_for"] = state["waits_for"]
                        await self.store.record_event(run_id, "run."+status, detail,
                            event_id=f"{run_id}:{checkpoint}:{node}:{status}")
                    if state.get("status") in TERMINAL and not snap.next:
                        await self._terminal(run_id, state["status"], state, workflow=workflow)
            except asyncio.CancelledError:
                raise
            except RunControlPending as exc:
                if str(exc) == "paused":
                    self._paused_runs().add(run_id)
                return
            except WorkflowDeadline:
                released = await self.release(state, "workflow_deadline")
                await self._fail_run(graph, cfg, run_id, workflow, state, released, self._deadline_error(workflow))
            except Exception as exc:
                # The checkpoint retains the failing node. Reconciliation is
                # allowed to retry persistence/transport, never an empty result
                # -- and never forever: N failures at the same checkpoint (no
                # progress in between) fail the run with the error attached.
                logger.exception("durable_checkpoint_resume_failed run=%s", run_id)
                # The next tick is this process trying again, not a restart. A restart row that could
                # not be written stays in _owed_traces and goes out then.
                self._retries().add(run_id)
                await self._resume_failed(run_id, graph, cfg, snap, state, exc, workflow)

    async def _resume_failed(self, run_id, graph, cfg, snap, state, exc, workflow):
        checkpoint_id = self._ckpt_id(snap)
        error = f"{type(exc).__name__}: {exc}"[:400]
        await self.event(state, "run.checkpoint_resume_failed",
                         {"node": list(snap.next), "checkpoint_id": checkpoint_id, "error": error})
        if not snap.next:
            # The graph already finished; only its projection failed. Never
            # rewrite a finished graph -- the next tick retries the projection.
            return
        failures, first_at, now = await self.store.resume_failures_since_progress(run_id)
        if failures < self.settings.resume_max_failures or first_at is None or (
                (now - first_at).total_seconds() < self.settings.resume_min_failure_span_sec):
            return
        last_error = f"checkpoint_resume_failed: {error} (x{failures} since last progress, at node {','.join(snap.next)})"
        logger.error("durable_checkpoint_resume_abandoned run=%s failures=%s error=%s", run_id, failures, error)
        released = await self.release(state, "checkpoint_resume_failed")
        await self._fail_run(graph, cfg, run_id, workflow, state, released, last_error,
                             row_must_end="durable_checkpoint_abandon_graph_update_failed")

    async def _terminal(self, run_id, status, state, *, workflow: str | None = None):
        wf = workflow or state.get("workflow") or DEFAULT_WORKFLOW
        if status == "completed":
            detail = self._finish_detail_for(wf, state)
        else:
            detail = self._terminal_detail_for(wf, status, state)
        abandon = None
        if wf == REVERIE_VISUAL_WORKFLOW:
            if status != "completed":
                abandon = await self._record_reverie_abandon(run_id, state)
            # A cancel that wins the race against this projection still says which dispatch it was.
            actual = await self.store.finish_projection(
                run_id, status, detail, cancelled_detail=self._terminal_detail_for(wf, "cancelled", state))
        elif (cancelled := self._terminal_detail_for(wf, "cancelled", state)):
            # Urgent runs: a cancel winning the race must still name the incident.
            actual = await self.store.finish_projection(run_id, status, detail, cancelled_detail=cancelled)
        else:
            actual = await self.store.finish_projection(run_id, status, detail)
        if actual is not None and (acts := getattr(self, "acts", None)) is not None:
            # Close the run's act first, right after the terminal row commits: nothing below may
            # raise before it (a later step failing would leave the act to the ledger's expiry).
            # on_terminal never raises.
            await acts.on_terminal({**state, "run_id": run_id, "workflow": wf}, actual)
        if actual is not None and (bids := getattr(self, "bids", None)) is not None:
            bids.on_terminal(run_id)   # never raises
        if actual is not None and actual != status:
            await self._graph_for(wf).aupdate_state(self.config(run_id), {"status": actual}, as_node="finish")
        if actual is not None and actual != "completed" and run_id in self.outreach:
            # finish kept a Door-A hold, but the run did not end completed (a cancel won the race):
            # Hub will never compose for it and release_outreach refuses it -- end it here.
            entry = self.outreach[run_id]
            await self._end_hold({"run_id": run_id}, entry["lease"]["lease_id"], entry["lease"], f"terminal_{actual}")
        if actual is not None:
            self._hints.discard(run_id)
            self._checked.pop(run_id, None)
            self._retries().discard(run_id)
            self._owed().pop(run_id, None)
            self._paused_runs().discard(run_id)
        if wf == READING_RESONANCE_WORKFLOW and actual in TERMINAL:
            await self.runner._reading_resonance_lifecycle(
                ReadingResonanceRunBriefV1.model_validate(state["brief"]),
                "resonance_completed" if actual == "completed" else "resonance_failed",
                state["correlation_id"], None if actual == "completed" else state.get("last_error") or actual)
        if wf == DREAM_CARRY_WORKFLOW and actual in TERMINAL:
            # Any carry terminal, completed-partial included (a deadline stop with a picture still being
            # painted): nobody reads that child any more. _cancel_carry_child skips ended/unknown ones.
            child = state.get("child_run_id")
            made = len(state.get("hops") or [])
            if not child and made % 2:
                # A cancel can land after the child submit but before its checkpoint: the child id is
                # deterministic, so name it from the hop that was being painted.
                child = reverie_visual_run_id(
                    dream_hop_dispatch_id(run_id, made, int(state.get("child_attempt") or 0)))
            if child:
                await self._cancel_carry_child(run_id, child)
        self._wake.set()
        if abandon is not None and actual in ("failed", "cancelled"):
            # Last, after every terminal fact: the run is terminal whether or not thought answers.
            # One try now, in the background (never holds this run's claim or driver slot); a
            # failed one stays pending and reconcile retries it (_retry_abandons).
            self._abandons[run_id] = {**abandon, "failures": 0, "due": 0.0, "pending_since": time.time()}
            self._spawn_abandon(run_id)

    async def _cancel_carry_child(self, run_id: str, child_run_id: str) -> None:
        """A dream.carry run ended without completing while an image hop was in flight: nobody will
        read that painting, so the child is cancelled (its own abandon then closes thought's attempt).
        Never raises: the carry is terminal either way."""
        try:
            row = await self.store.get_run(child_run_id)
            if row is not None and not row.get("terminal"):   # never submitted, or already ended: nothing to do
                await self.control(child_run_id, "cancel")
        except Exception:  # noqa: BLE001
            logger.exception("dream_carry_child_cancel_failed run=%s child=%s", run_id, child_run_id)

    async def _record_reverie_abandon(self, run_id: str, state: dict) -> dict | None:
        """A reverie.visual run is about to end without completing (graph ``failed``, run deadline
        noticed by the driver, operator cancel, resume-failure bound). Before the terminal projection,
        durably record that thought must still be told to abandon the attempt, so a crash anywhere
        after the projection still sends it (``run.abandon_pending``, read back by reconcile).
        ``attempt_id`` may be unknown: thought resolves the attempt by dispatch_id. Skipped while
        paused (the projection will not go terminal) or once completed. Never raises: the terminal
        transition must not wait on it."""
        row = None
        try:
            row = await self.store.get_run(run_id)
        except Exception:  # noqa: BLE001
            logger.exception("reverie_visual_abandon_row_read_failed run=%s", run_id)
        if row is not None and (row.get("terminal") == "completed" or row.get("control") == "paused"):
            return None
        brief = state.get("brief") or ((row or {}).get("request") or {}).get("brief") or {}
        entry = {"attempt_id": state.get("attempt_id"), "reason": state.get("last_error") or "terminal"}
        try:
            await self.store.record_event(run_id, ABANDON_PENDING_EVENT, entry, event_id=f"abandon_pending:{run_id}")
        except Exception:  # noqa: BLE001 -- still tried (and retried) from memory; not durable
            logger.exception("reverie_visual_abandon_record_failed run=%s", run_id)
        return {**entry, "visual_request": brief.get("visual_request"), "dream_hop": brief.get("dream_hop"),
                "turn_paint": brief.get("turn_paint")}

    def _spawn_abandon(self, run_id: str) -> asyncio.Task:
        """At most one abandon RPC in flight per run, off the reconcile loop's critical path."""
        task = self._abandoning.get(run_id)
        if task is None:
            task = asyncio.create_task(self._send_reverie_abandon(run_id), name=f"abandon-{run_id}")
            self._abandoning[run_id] = task
            task.add_done_callback(lambda t, key=run_id: self._abandoning.pop(key, None))
        return task

    async def _send_reverie_abandon(self, run_id: str) -> bool:
        """One abandon try. Thought's ``done``/``terminal`` answer is recorded as ``run.abandon_acked``
        (clears the pending record); anything else backs off base * 2^(n-1), capped at
        DURABLE_RUNS_RETRY_MAX_SEC, and stays pending. Never raises."""
        entry = self._abandons.get(run_id)
        if entry is None:
            return False
        ok, req = False, None
        try:
            req = abandon_request(run_id, entry["visual_request"], entry.get("attempt_id"), entry.get("dream_hop"),
                                  turn_paint=entry.get("turn_paint"))
            ok = await send_abandon(self._reverie_step, req, reason=entry["reason"])
            if ok:
                await self.store.record_event(run_id, ABANDON_ACKED_EVENT, {
                    "attempt_id": req.attempt_id, "dispatch_id": req.visual_request.dispatch_id,
                    "reason": entry["reason"], "tries": int(entry["failures"]) + 1},
                    event_id=f"abandon_acked:{run_id}")
        except Exception:  # noqa: BLE001 -- unbuildable request or the ack write failed: retry later
            logger.exception("reverie_visual_abandon_try_failed run=%s", run_id)
            ok = False
        if ok:
            self._abandons.pop(run_id, None)
            return True
        failures = int(entry["failures"]) + 1
        if time.time() - float(entry.get("pending_since") or time.time()) > ABANDON_GIVE_UP_SEC:
            # Thought's max-age sweep has released the attempt by now; stop asking.
            self._abandons.pop(run_id, None)
            logger.error("reverie_visual_abandon_given_up run=%s dispatch=%s failures=%s", run_id,
                         req.visual_request.dispatch_id if req else None, failures)
            return False
        delay = min(self.settings.retry_max_sec, self.settings.retry_base_sec * 2 ** min(failures - 1, 30))
        entry.update(failures=failures, due=time.monotonic() + delay)
        logger.warning("reverie_visual_abandon_pending run=%s dispatch=%s failures=%s retry_in=%.1fs", run_id,
                       req.visual_request.dispatch_id if req else None, failures, delay)
        return False

    async def _retry_abandons(self) -> None:
        """Reconcile: re-send every due pending abandon. The store's pending records are re-read
        every DURABLE_RUNS_HOLD_STATUS_POLL_SEC, so a restarted process adopts its predecessor's."""
        if self._abandons_loaded_at is None or \
                time.monotonic() - self._abandons_loaded_at >= self.settings.hold_status_poll_sec:
            for row in await self.store.abandons_pending():
                detail = row.get("detail") or {}
                brief = (row.get("request") or {}).get("brief") or {}
                generated_at = row.get("generated_at")
                self._abandons.setdefault(row["run_id"], {
                    "attempt_id": detail.get("attempt_id"), "reason": detail.get("reason") or "terminal",
                    "visual_request": brief.get("visual_request"), "dream_hop": brief.get("dream_hop"),
                    "turn_paint": brief.get("turn_paint"),
                    "failures": 0, "due": 0.0,
                    "pending_since": generated_at.timestamp() if isinstance(generated_at, datetime) else time.time()})
            self._abandons_loaded_at = time.monotonic()
        now = time.monotonic()
        for run_id, entry in list(self._abandons.items()):
            if run_id not in self._abandoning and now >= entry["due"]:
                self._spawn_abandon(run_id)

    async def reconcile(self):
        try:
            await self._retry_releases()
        except Exception:  # noqa: BLE001
            logger.exception("durable_hold_release_retry_failed")
        try:
            await self._retry_abandons()
        except Exception:  # noqa: BLE001 -- abandon upkeep must not stop the run loop
            logger.exception("reverie_visual_abandon_retry_failed")
        try:
            await self._beat_outreach()
        except Exception:  # noqa: BLE001 -- Door-A upkeep must not stop the run loop
            logger.exception("durable_outreach_hold_upkeep_failed")
        rows = await self.store.list_pending()
        if (full := len(rows) >= PENDING_PAGE) != self._pending_page_full:    # logged when it changes, not every tick
            self._pending_page_full = full
            logger.warning("durable_pending_page_full full=%s limit=%s by_priority=%s", full, PENDING_PAGE,
                           dict(Counter(str(_priority(r)) for r in rows)))
        urgent = {row["run_id"] for row in rows if _priority(row) == "urgent"}
        urgent_cap = int(self.holds.cfg.defaults.urgent_max_concurrent) if urgent else 0
        if urgent_cap <= 0:
            urgent = set()   # rollback switch: the pool treats urgent as background, and so do we
        interactive = {row["run_id"] for row in rows if _priority(row) == "interactive"} - urgent
        system = {row["run_id"] for row in rows if _priority(row) == "system"} - urgent - interactive
        measure = {row["run_id"] for row in rows if (row.get("request") or {}).get("workflow") == INTEGRATION_MEASURE_WORKFLOW}
        # Urgent first, then interactive (Juniper's chat turns), then system (stable otherwise):
        # urgent, interactive and system runs are each exempt from MAX_CONCURRENT_DRIVERS so
        # ordinary chat never waits behind background curiosity or system round-ups before asking
        # the GPU pool. The integration measure has its own single place, and comes before background so a full
        # background never hides it from this loop.
        for row in sorted(
            rows,
            key=lambda r: (
                r["run_id"] not in urgent,
                r["run_id"] not in interactive,
                r["run_id"] not in system,
                r["run_id"] not in measure,
            ),
        ):
            run_id = row["run_id"]
            if run_id in self.active:
                if row.get("control"):
                    self.active[run_id].cancel()
                continue
            if row.get("control") == "paused":
                # The pausing replica released the hold (control()); re-driving a paused run every
                # tick would only repeat pool RPCs. Resume clears control and it is driven again.
                continue
            if run_id in measure:
                if len(self._measure_drivers & self.active.keys()) >= MAX_CONCURRENT_MEASURE_DRIVERS:
                    continue
            elif run_id in urgent:
                if len(self._urgent_drivers & self.active.keys()) >= urgent_cap:
                    continue
            elif run_id in interactive:
                if len(self._interactive_drivers & self.active.keys()) >= MAX_CONCURRENT_INTERACTIVE_DRIVERS:
                    continue
            elif run_id in system:
                if len(self._system_drivers & self.active.keys()) >= MAX_CONCURRENT_SYSTEM_DRIVERS:
                    continue
            elif len(
                self.active.keys() - self._urgent_drivers - self._interactive_drivers - self._system_drivers
                - self._measure_drivers
            ) >= MAX_CONCURRENT_DRIVERS:
                break
            task = asyncio.create_task(self._drive(row), name=f"admitted-{run_id}")
            self.active[run_id] = task
            if run_id in measure:
                self._measure_drivers.add(run_id)
            elif run_id in urgent:
                self._urgent_drivers.add(run_id)
            elif run_id in interactive:
                self._interactive_drivers.add(run_id)
            elif run_id in system:
                self._system_drivers.add(run_id)
            def finished(t, key=run_id):
                self.active.pop(key, None)
                self._urgent_drivers.discard(key)
                self._interactive_drivers.discard(key)
                self._system_drivers.discard(key)
                self._measure_drivers.discard(key)
                if not t.cancelled() and t.exception():
                    logger.error("durable_driver_failed run=%s error=%s", key, t.exception())
            task.add_done_callback(finished)
        await self._publish_outbox()

    async def _publish_outbox(self) -> None:
        # Preserve per-run causal order on partial publish failures: if an earlier event for a run
        # (e.g. run.resumed) fails to publish, do not overtake it with a later event (e.g. run.completed)
        # for the same run_id in the same drain pass.
        failed_runs: set[str] = set()
        for raw in await self.store.pending_outbox():
            event = ResourceEventV1.model_validate(raw)
            if event.run_id in failed_runs:
                continue
            terminal = event.event.removeprefix("run.")
            if terminal in TERMINAL_STATE_NODE and event.entry_id == f"{event.run_id}:terminal:{terminal}":
                # Every admitted terminal (completed, failed, cancelled) is also a DurableRunStateV1:
                # waiters (dispatch settlement) must see failures end the run.
                # At-least-once: acked only after both publishes; sql-writer dedupes on entry_id.
                row = await self.store.get_run(event.run_id)
                workflow = ((row or {}).get("request") or {}).get("workflow") or DEFAULT_WORKFLOW
                state_event = DurableRunStateV1(entry_id=event.entry_id+":state", run_id=event.run_id,
                    workflow=workflow, thread_id=event.thread_id, node=TERMINAL_STATE_NODE[terminal],
                    status=terminal, correlation_id=event.correlation_id, generated_at=event.generated_at,
                    detail=event.detail)
                if not await self.runner._publish(self.settings.state_channel, DURABLE_RUN_STATE_KIND, state_event,
                        self.runner._corr_for_admission(event.correlation_id)):
                    failed_runs.add(event.run_id)
                    continue
            elif event.event == "run.resumed" and event.detail.get("resumed_from_node"):
                # Issue #5335: mirror checkpoint-restart / recovery resumes onto orion:durable:run:state
                # so substrate_durable_run_state records resumed_from_node (at-least-once; sql-writer
                # dedupes on entry_id).
                row = await self.store.get_run(event.run_id)
                workflow = ((row or {}).get("request") or {}).get("workflow") or DEFAULT_WORKFLOW
                resumed_node = str(event.detail["resumed_from_node"])
                state_event = DurableRunStateV1(
                    entry_id=event.entry_id + ":state",
                    run_id=event.run_id,
                    workflow=workflow,
                    thread_id=event.thread_id,
                    node=resumed_node,
                    status="resumed",
                    resumed_from_node=resumed_node,
                    correlation_id=event.correlation_id,
                    generated_at=event.generated_at,
                    detail=event.detail,
                )
                if not await self.runner._publish(
                    self.settings.state_channel,
                    DURABLE_RUN_STATE_KIND,
                    state_event,
                    self.runner._corr_for_admission(event.correlation_id),
                ):
                    failed_runs.add(event.run_id)
                    continue
            if await self.runner._publish(RESOURCE_EVENT_CHANNEL, RESOURCE_EVENT_KIND, event,
                    self.runner._corr_for_admission(event.correlation_id)):
                await self.store.ack_outbox(event.entry_id)
            else:
                failed_runs.add(event.run_id)

    async def wakeup(self, event):
        # Another replica's lifecycle fact: a hint to look again, never a grant.
        if event.event in {"run.resource_granted", "resource.lease_released", "resource.lease_expired"}:
            self._wake.set()

    async def run(self, stop):
        while not stop.is_set():
            self._wake.clear()
            try:
                await self.reconcile()
            except Exception:
                logger.exception("durable_admission_reconcile_failed")
            try:
                await asyncio.wait_for(self._wake.wait(), self.settings.admission_tick_sec)
            except TimeoutError:
                pass

    async def control(self, run_id, action):
        row = await self.store.get_run(run_id)
        if not row:
            raise KeyError(run_id)
        if row.get("terminal") or row.get("control") == "cancelled":
            return await self.status(run_id)
        await self.store.set_control(run_id, {"pause": "paused", "cancel": "cancelled", "resume": None}[action])
        if action == "pause" or (action == "resume" and row.get("control") == "paused"):
            # On resume too: a pause taken before a restart is not in this process's memory, and the run
            # was stopped by the operator, not by the dead worker.
            self._paused_runs().add(run_id)
        elif action == "cancel":
            self._paused_runs().discard(run_id)
            self._retries().discard(run_id)
            self._owed().pop(run_id, None)
        if action in {"pause", "cancel"}:
            if run_id in self.active:
                self.active[run_id].cancel()
                await asyncio.gather(self.active[run_id], return_exceptions=True)
            workflow = row["request"].get("workflow") or DEFAULT_WORKFLOW
            snap = await self._graph_for(workflow).aget_state(self.config(run_id))
            if snap.values:
                state = {**dict(snap.values), "run_id": run_id}
                await self.release(state, action)
                if action == "cancel" and not takes_no_hold(state) and not (state.get("hold") or {}).get("request_id"):
                    # The driver may have been cancelled mid-acquire: the hold can exist at the pool
                    # under the next request id without ever reaching the checkpoint.
                    probe = f"{run_id}:{int(state.get('hold_seq') or 0) + 1}"
                    await self.release({**state, "hold": {"request_id": probe, "lease_id": None}}, action)
        await self.store.record_event(run_id, "run."+{"pause": "paused", "cancel": "cancelled", "resume": "resumed"}[action], {})
        self._wake.set()
        return await self.status(run_id)

    async def status(self, run_id):
        row = await self.store.get_run(run_id)
        if not row:
            raise KeyError(run_id)
        workflow = row["request"].get("workflow") or DEFAULT_WORKFLOW
        snap = await self._graph_for(workflow).aget_state(self.config(run_id))
        values = snap.values or {}
        lease = values.get("lease") if is_hold_ref(values.get("lease")) else None
        hold = values.get("hold") or None
        pool = None
        if (hold or {}).get("lease_id"):
            try:
                pool = (await self.holds.status(hold["lease_id"])).model_dump(mode="json")
            except Exception as exc:  # noqa: BLE001
                pool = {"status": "unreachable", "reason": f"{type(exc).__name__}: {exc}"[:200]}
        history = await self.store.history(run_id)
        first_grant = await self.store.first_event_at(run_id, "run.resource_granted")
        wait_end = first_grant or (row["updated_at"] if row.get("terminal") else self.now())
        carry_view = None
        if workflow == INTENTION_CARRY_WORKFLOW:
            brief = values.get("brief") if isinstance(values.get("brief"), dict) else None
            if not brief:
                req = row.get("request") if isinstance(row.get("request"), dict) else {}
                brief = req.get("brief") if isinstance(req.get("brief"), dict) else {}
            carry_view = intention_carry_view(brief)
        return {"run_id": run_id, "thread_id": run_id, "workflow_kind": workflow,
                "status": row.get("terminal") or row.get("control") or values.get("status", "waiting_resource"),
                "requested_resource": row["request"]["admission"]["resource"], "lease": lease, "hold": hold,
                "pool": pool, "next": list(snap.next), "created_at": row["created_at"], "history": history,
                "queue_wait_seconds": max(0, (wait_end-row["created_at"]).total_seconds()),
                **({"reading_result": values.get("result"), "error": values.get("last_error"),
                    "work_started": await self.store.first_event_at(run_id, "run.started") is not None}
                   if workflow == READING_WORKFLOW else {}),
                **({"reverie_visual": {
                    "attempt_id": values.get("attempt_id"), "chain_id": values.get("chain_id"),
                    "outcome": values.get("outcome"), "reason": values.get("reason"),
                    "retries": int(values.get("retries") or 0), "retry_at": values.get("retry_at"),
                    "retry_node": values.get("retry_node"), "artifact_sha256": values.get("artifact_sha256"),
                    "generate_elapsed_sec": values.get("generate_elapsed_sec"),
                    "visual_elapsed_sec": values.get("visual_elapsed_sec"),
                    "started_at": values.get("started_at"), "finished_at": values.get("finished_at"),
                    "deadline_at": (row["request"]["admission"] or {}).get("deadline_at"),
                    # Clock status stays without this key. Hub reads it for the notice.
                    **({"caption": values.get("caption")}
                       if ((values.get("brief") or {}).get("turn_paint")) else {})},
                    "error": values.get("last_error"),
                    "work_started": await self.store.first_event_at(run_id, "run.started") is not None}
                   if workflow == REVERIE_VISUAL_WORKFLOW else {}),
                # The step results the smoke checkpointed (full text), and the turn it is retrying.
                **({"harness_steps": dict(values.get("steps") or {}), "error": values.get("last_error"),
                    "attempt": int(values.get("attempt") or 0), "retry_at": values.get("retry_at"),
                    "harness_turn_meta": values.get("harness_turn_meta")}
                   if workflow in HARNESS_STEP_WORKFLOWS or workflow in HARNESS_MULTI_STEP_WORKFLOWS else {}),
                **({"carry": carry_view} if carry_view is not None else {}),
                **({"pr_field_note": {"pr_number": (values.get("brief") or {}).get("pr_number"),
                                      "outcome": values.get("outcome"), "note_id": values.get("note_id")}}
                   if workflow == PR_FIELD_NOTE_WORKFLOW else {}),
                **({"pr_review_brief": {"pr_number": (values.get("brief") or {}).get("pr_number"),
                                        "turn_id": (values.get("brief") or {}).get("turn_id"),
                                        "outcome": values.get("outcome"), "brief_id": values.get("brief_id")}}
                   if workflow == PR_REVIEW_BRIEF_WORKFLOW else {}),
                **({"reminiscence": {k: (values.get("brief") or {}).get(k) for k in ("episode", "period_start", "period_end")}
                    | {"outcome": values.get("outcome"), "hop_ids": values.get("hop_ids"),
                       "next_step": pending_step(values)}}
                   if workflow == REMINISCENCE_WORKFLOW else {}),
                **({"look_back": {k: (values.get("brief") or {}).get(k) for k in ("day", "items")}
                    | {"outcome": values.get("outcome"), "answer_ids": values.get("answer_ids"),
                       "next_step": look_back_pending_step(values)}}
                   if workflow == LOOK_BACK_WORKFLOW else {}),
                **({"orion_day": {
                    "letter_date": (values.get("brief") or {}).get("letter_date"),
                    "letter_ready": bool(values.get("note_md")),
                    "threads": list(values.get("threads") or [])[:ORION_DAY_MAX_THREADS],
                    "turn_correlation_id": orion_day_letter_turn_id(values)
                    or (values.get("harness_turn_meta") or {}).get("turn_correlation_id"),
                    "prime_act_id": (values.get("brief") or {}).get("prime_act_id"),
                    "persisted": bool(values.get("persisted")),
                    "persist_outcome": values.get("persist_outcome"),
                    "attempt": int(values.get("attempt") or 0),
                    "retry_at": values.get("retry_at"),
                    "deadline_at": (row["request"]["admission"] or {}).get("deadline_at")},
                    "error": values.get("last_error")}
                   if workflow == ORION_DAY_WORKFLOW else {}),
                **({"dream_carry": {
                    "hops_made": len(values.get("hops") or []),
                    "hops_planned": (values.get("brief") or {}).get("hops"),
                    "stopped_reason": values.get("stopped_reason"),
                    "child_run_id": values.get("child_run_id"),
                    "child_run_ids": list(values.get("child_run_ids") or []),
                    "dream_id": values.get("dream_id"),
                    "retry_at": values.get("retry_at"),
                    "deadline_at": (row["request"]["admission"] or {}).get("deadline_at")},
                    "error": values.get("last_error")}
                   if workflow == DREAM_CARRY_WORKFLOW else {})}

    async def close(self):
        # Pending abandons are durable (run.abandon_pending): the next process retries them.
        tasks = list(self.active.values()) + list(self._abandoning.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
