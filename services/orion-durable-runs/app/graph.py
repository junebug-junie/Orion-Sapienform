"""The curiosity run as a LangGraph state graph.

Nodes, in order (`orion.schemas.durable_run.CURIOSITY_NODES`):

    harness_turn -> read_turn_result -> publish_attention_row -> journal -> finish

Each node reads and writes named keys of `CuriosityRunState` and nothing
else; every node's result is checkpointed by the compiled graph's saver
before the next node runs, so a restart between any two nodes resumes at
the next one with the earlier results intact. `harness_turn` is the only
node whose *work* is not resumable (Hub runs an FCC subprocess; a restart
mid-turn re-issues the turn under the same run_id -- design doc MQ2).

The nodes talk to the world through `Deps`, a plain object of callables,
so the graph is testable with fakes and an in-memory saver; the real
implementations live in `runner.py`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, TypedDict

from app.pool_hold import NO_HOLD
from orion.curiosity.incident_report import NO_STRUCTURED_VERDICT
from orion.durable_runs.turn_identity import durable_turn_correlation_id
from orion.curiosity.journal import MaterialCounts, build_investigation_journal_entry
from orion.curiosity.self_inquiry import SELF_NOW_QUESTION_ID
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.thought import TURN_REFUSED_PREFIX
from orion.core.bus.async_service import RpcNoListener
from orion.schemas.wonder import WONDER_NOT_IDLE
from orion.schemas.durable_run import (
    CURIOSITY_NODES,
    CuriosityRunBriefV1,
    CuriosityTurnRequestV1,
    CuriosityTurnResultV1,
)

logger = logging.getLogger("orion-durable-runs.graph")

# Bounded copy of the finding carried on the `finish` state event for Hub's
# outreach composer. The journal holds the full text.
FINDING_TEXT_CAP = 8000


class CuriosityRunState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    # Read by the runner's workflow registry to route a checkpointed thread
    # back to its own graph on resume, before any graph-specific state is
    # known (runner.py's `_peek_workflow`). Absent on any checkpoint written
    # before 2026-09-21 -- the runner treats a missing key as
    # "curiosity.investigate", this graph's own workflow name, so old
    # in-flight threads resume exactly as before.
    workflow: str
    brief: dict[str, Any]  # CuriosityRunBriefV1.model_dump()
    attempt: int
    hold_takebacks: int   # times the pool took the hold back mid-node (never an attempt)
    listener_waits: int   # RPCs published to nobody this run waited out (listener_wait; never an attempt)
    listener_in_flight_resends: int   # wonder: turns whose Hub went away mid-sitting, run again (WONDER_IN_FLIGHT_RESENDS)
    quiet_waits: int      # wonder: times it waited for Juniper to stop talking (listener_wait; never an attempt)
    # harness_turn
    text: str
    debug: dict[str, Any]
    # What the runner itself knows about the last harness turn it issued
    # (2026-09-22): the correlation the turn actually ran under (derived
    # per lease when admitted, else the run's own) plus the runner-side
    # wall clock around the Hub RPC. Written by `harness_turn` on success
    # (`timed_turn`) and by the admitted wrapper on failure (correlation
    # only, captured before the lease is cleared). Absent on any checkpoint
    # written before this key existed -- every reader treats missing as
    # "not known", never as zero. This is the structured key that makes
    # the `harness_turn_trace` Postgres row (PK correlation_id) joinable to
    # a run without text-searching `final_text`.
    harness_turn_meta: dict[str, Any]
    # read_turn_result
    outcome: dict[str, Any] | None
    footprint: dict[str, int] | None
    hops: list[list[Any]]
    evidence_summary: str | None
    graph_readable: bool
    # self_inquiry line only: the run's `:SelfDefinition` or `:LivedAnswer`,
    # bounded, carried on the finish event for Hub to mirror into
    # self_concept_history. Lived draws write LivedAnswer (not SelfDefinition).
    self_definition: dict[str, Any] | None
    lived_answer: dict[str, Any] | None
    # Urgent runs only (brief.urgent set): the run's `:IncidentReport` as a
    # dict, or None with report_flag "no_structured_verdict". Never written
    # for ordinary runs.
    incident_report: dict[str, Any] | None
    report_flag: str | None
    # publish_attention_row / journal
    attention_row_published: bool
    journal_entry_id: str | None
    # finish
    status: str
    admission: dict[str, Any]
    # Admitted runs (stage 4.5): the granted GPU pool hold's GpuLeaseRefV1 fields
    # (lease_id, generation, role, holder) -- see app/admitted_graph.py for hold/hold_seq/turn_fence.
    lease: dict[str, Any] | None
    hold: dict[str, Any] | None
    hold_seq: int
    turn_fence: int
    retry_at: str | None
    last_error: str | None
    requested_at: str
    retry_node: str | None
    tail_attempts: dict[str, int]


class HarnessTurnFailed(RuntimeError):
    """Raised by `harness_turn` when Hub did not return a usable turn. The
    graph stops here with `harness_turn` still the next node, so the resume
    sweep re-issues it; nothing after it runs on an empty turn."""


class HarnessTurnDeclined(HarnessTurnFailed):
    """Orion chose not to do this turn. Their no is an answer: the run ends and does not ask again
    (``admitted_graph.is_deterministic`` reads ``never_retry``)."""

    never_retry = True


class HarnessTurnWaitsForQuiet(HarnessTurnFailed):
    """A wonder sitting stopped before its next turn because Juniper is talking or the body is busy. Nothing failed:
    the run waits and carries on (``admitted_graph.listener_wait`` reads ``waits_for_quiet``)."""

    waits_for_quiet = True


@dataclass
class Deps:
    run_turn: Callable[[CuriosityTurnRequestV1], Awaitable[CuriosityTurnResultV1]]
    # (run_id) for ordinary runs; (run_id, urgent=True) for urgent ones, which
    # must also return `incident_report` / `report_flag`.
    read_turn_result: Callable[..., Awaitable[dict[str, Any]]]
    publish_attention_row: Callable[[dict[str, Any]], Awaitable[bool]]
    publish_journal: Callable[[Any], Awaitable[str | None]]


def _brief(state: CuriosityRunState) -> CuriosityRunBriefV1:
    return CuriosityRunBriefV1.model_validate(state["brief"])


def is_urgent(state: dict[str, Any]) -> bool:
    """The run carries an urgent seed. Reads the checkpointed brief dict
    directly, so it never raises on a bare or pre-seed state."""
    brief = state.get("brief")
    return isinstance(brief, dict) and bool(brief.get("urgent"))


# The seed fields carried on the finish detail. The evidence bundle is left
# out: Hub already has it (it built the seed) and the event stays small.
URGENT_DETAIL_KEYS = ("incident_id", "trigger", "subject", "question", "requested_at")


def urgent_detail(state: dict[str, Any]) -> dict[str, Any] | None:
    if not is_urgent(state):
        return None
    seed = state["brief"]["urgent"]
    out: dict[str, Any] = {}
    for key in URGENT_DETAIL_KEYS:
        value = seed.get(key)
        out[key] = value.isoformat() if isinstance(value, datetime) else value
    return out


def _gpu_lease(state: dict[str, Any]) -> GpuLeaseRefV1 | None:
    lease = state.get("lease")
    if not lease or lease == NO_HOLD:
        return None
    return GpuLeaseRefV1.model_validate({key: lease[key] for key in ("lease_id", "generation", "role", "holder")})


def turn_correlation_id(state: CuriosityRunState) -> str:
    """Fence the subprocess identity while keeping run-level lineage stable.

    The governor's cancellation registry is keyed by correlation, including
    cancellations arriving before process registration. A lost generation's
    delayed cancellation must never address its successor's subprocess.
    """
    lease = state.get("lease")
    if not lease:
        return state["correlation_id"]
    # A pool hold keeps its lease_id and generation across a durable-runs restart, so a replay
    # after the restarted driver fenced the old turn needs its own identity (turn_fence).
    # The rule lives in orion/durable_runs/turn_identity.py: the act ledger re-derives it to charge
    # a reading act for its turns' leases.
    return durable_turn_correlation_id(state["run_id"], state["correlation_id"], lease["lease_id"],
                                       lease["generation"], int(state.get("turn_fence") or 0))


async def timed_turn(
    run_turn: Callable[[CuriosityTurnRequestV1], Awaitable[CuriosityTurnResultV1]],
    request: CuriosityTurnRequestV1,
) -> tuple[CuriosityTurnResultV1, dict[str, Any]]:
    """Run one Hub turn and measure it from this process: wall seconds
    around the RPC (monotonic clock, so a host clock step cannot make it
    negative) plus ISO-UTC start/finish stamps. Hub reports its own
    `debug.elapsed_sec` too; this one is the runner's, so it also covers
    bus transit and reply decode. If `run_turn` raises there is no meta --
    the caller's failure path derives the correlation instead."""
    started = datetime.now(timezone.utc)
    t0 = time.monotonic()
    result = await run_turn(request)
    elapsed = time.monotonic() - t0
    finished = datetime.now(timezone.utc)
    meta = {
        "turn_correlation_id": request.correlation_id,
        "harness_elapsed_sec": round(elapsed, 3),
        "harness_started_at": started.isoformat(),
        "harness_finished_at": finished.isoformat(),
    }
    return result, meta


def recorded_turn_correlation_id(state: dict[str, Any]) -> str | None:
    """The correlation the last issued harness turn ran under, as persisted
    by the node itself -- `harness_turn_meta` first, then the older
    `debug.turn_correlation_id` the leased path has stamped since before
    this key existed. None when nothing recorded it; never derived here."""
    meta = state.get("harness_turn_meta")
    if isinstance(meta, dict):
        value = meta.get("turn_correlation_id")
        if isinstance(value, str) and value:
            return value
    debug = state.get("debug")
    if isinstance(debug, dict):
        value = debug.get("turn_correlation_id")
        if isinstance(value, str) and value:
            return value
    return None


def failed_turn_correlation_id(state: dict[str, Any]) -> str | None:
    """For the runner's own failure path (`_drive`), where the state is the
    exact snapshot the raising node ran against: the recorded value if the
    turn completed earlier, else the identity `harness_turn` would have
    derived from this same state. None rather than a raise when the state
    is too bare to derive from."""
    recorded = recorded_turn_correlation_id(state)
    if recorded:
        return recorded
    try:
        return turn_correlation_id(state) or None  # type: ignore[arg-type]
    except (KeyError, TypeError):
        return None


def failed_turn_meta(state: dict[str, Any]) -> dict[str, Any]:
    """`{"harness_turn_meta": {"turn_correlation_id": ...}}` for a turn
    attempt that is being abandoned while its lease is still on the state --
    the admitted wrapper's failure returns and the recovery fence both clear
    the lease next, after which the fenced id can no longer be re-derived.
    Empty (not a raise) when the state cannot name one, so a malformed lease
    still reaches the caller's own failure handling."""
    try:
        corr = turn_correlation_id(state)  # type: ignore[arg-type]
    except (KeyError, TypeError):
        return {}
    return {"harness_turn_meta": {"turn_correlation_id": corr}} if corr else {}


def attempt_timeout_sec(state: dict[str, Any], timeout_sec: float, now: datetime | None = None) -> float:
    """The turn limit Hub is told: the brief's, clamped to the run's deadline -- the same clamp
    `admission_runtime.execute` applies to the attempt timer, so Hub's finalize reserve and
    reply deadline line up with when the hold is actually released."""
    deadline = (state.get("admission") or {}).get("deadline_at")
    if not deadline:
        return float(timeout_sec)
    left = (datetime.fromisoformat(deadline) - (now or datetime.now(timezone.utc))).total_seconds()
    return max(1.0, min(float(timeout_sec), left))


def make_nodes(deps: Deps) -> dict[str, Callable[[CuriosityRunState], Awaitable[dict[str, Any]]]]:
    async def harness_turn(state: CuriosityRunState) -> dict[str, Any]:
        brief = _brief(state)
        attempt = int(state.get("attempt") or 0) + 1
        request = CuriosityTurnRequestV1(
            run_id=state["run_id"],
            correlation_id=turn_correlation_id(state),
            prompt=brief.prompt,
            fcc_model_label=brief.fcc_model_label,
            timeout_sec=attempt_timeout_sec(state, brief.timeout_sec),
            source_tag=brief.source_tag,
            attempt=attempt,
            # The run's pool hold: Hub fences it with the pool and every LLM call of the turn
            # attaches to it. The hold's role is where the pool put the run, not a route, so it is
            # never sent as ``assigned_lane`` (Hub names the ``agent`` route for a held turn).
            gpu_lease=_gpu_lease(state),
            urgent=brief.urgent,
            # What recall searches for (the run's standing question). From the
            # checkpointed brief, so it survives a Hub restart.
            retrieval_query=brief.retrieval_query,
            # The focus this run took, so Hub can hand it to the governor's task anchor.
            focus=brief.focus,
        )
        result, meta = await timed_turn(deps.run_turn, request)
        if not result.ok or not result.text.strip():
            declined = not result.ok and str(result.error or "").startswith(TURN_REFUSED_PREFIX)
            if brief.line == "wonder" and not result.ok:
                if WONDER_NOT_IDLE in str(result.error or ""):
                    raise HarnessTurnWaitsForQuiet(result.error)
                if result.error == "rpc:RpcNoListener":
                    raise RpcNoListener("Hub went away during a wonder sitting")
            raise (HarnessTurnDeclined if declined else HarnessTurnFailed)(result.error or "empty_generation")
        debug = dict(result.debug)
        if state.get("lease"):
            debug.update(turn_correlation_id=request.correlation_id, parent_correlation_id=state["correlation_id"])
        return {"text": result.text, "debug": debug, "attempt": attempt, "harness_turn_meta": meta}

    async def read_turn_result(state: CuriosityRunState) -> dict[str, Any]:
        brief = _brief(state)
        if brief.line == "wonder":
            # Wonder sittings store turns/pages/stands in Postgres wonder_* tables, never FalkorDB (section 7).
            return {
                "outcome": None,
                "footprint": None,
                "hops": [],
                "evidence_summary": None,
                "graph_readable": False,
                "self_definition": None,
                "lived_answer": None,
            }
        urgent = is_urgent(state)
        if urgent:
            found = await deps.read_turn_result(state["run_id"], urgent=True)
        else:
            found = await deps.read_turn_result(state["run_id"])
        update = {
            "outcome": found.get("outcome"),
            "footprint": found.get("footprint"),
            "hops": list(found.get("hops") or []),
            "evidence_summary": found.get("evidence_summary"),
            "graph_readable": bool(found.get("graph_readable", False)),
            "self_definition": found.get("self_definition"),
            "lived_answer": found.get("lived_answer"),
        }
        if urgent:
            report = found.get("incident_report")
            update["incident_report"] = report
            update["report_flag"] = None if report else (found.get("report_flag") or NO_STRUCTURED_VERDICT)
        return update

    async def publish_attention_row(state: CuriosityRunState) -> dict[str, Any]:
        ok = await deps.publish_attention_row(
            {
                "run_id": state["run_id"],
                "correlation_id": state["correlation_id"],
                "outcome": state.get("outcome"),
                "graph_readable": state.get("graph_readable", False),
            }
        )
        return {"attention_row_published": bool(ok)}

    async def journal(state: CuriosityRunState) -> dict[str, Any]:
        brief = _brief(state)
        debug = state.get("debug") or {}
        if debug.get("draft_salvaged"):
            # An unfinalized draft (never through response repair) is not journaled as a
            # finished investigation; the urgent report carries it, marked UNFINISHED.
            return {"journal_entry_id": None}
        if brief.line == "wonder":
            # Wonder sittings keep pages in wonder_page, never in journal_entries (design sections 7 & 9).
            return {"journal_entry_id": None}
        if brief.self_question_id == SELF_NOW_QUESTION_ID:
            # Orion's answer about who they are is kept on self_now_sitting, and a draft is not theirs yet. The turn's
            # text is only a status line.
            return {"journal_entry_id": None}
        hops = [(int(n), str(note)) for n, note in (state.get("hops") or [])]
        entry = build_investigation_journal_entry(
            material=MaterialCounts(
                approved_total=brief.material.approved_total,
                approved_by_kind=brief.material.approved_by_kind,
                crystallization_count=brief.material.crystallization_count,
                relation_total=brief.material.relation_total,
                relation_count=brief.material.relation_count,
            ),
            body_text=state["text"],
            correlation_id=state["correlation_id"],
            run_id=state["run_id"],
            harness_step_count=debug.get("harness_step_count"),
            harness_grounding_status=debug.get("harness_grounding_status"),
            harness_elapsed_sec=debug.get("elapsed_sec"),
            harness_fcc_elapsed_sec=debug.get("fcc_elapsed_sec"),
            graph_footprint=state.get("footprint"),
            hop_notes=hops or None,
            line=brief.line,
        )
        entry_id = await deps.publish_journal(entry)
        return {"journal_entry_id": entry_id}

    async def finish(state: CuriosityRunState) -> dict[str, Any]:
        return {"status": "completed"}

    return {
        "harness_turn": harness_turn,
        "read_turn_result": read_turn_result,
        "publish_attention_row": publish_attention_row,
        "journal": journal,
        "finish": finish,
    }


# finish_detail keys copied from `harness_turn_meta` when present. Additive
# and optional: a run whose turn predates the key finishes without them.
HARNESS_META_DETAIL_KEYS = ("harness_elapsed_sec", "harness_started_at", "harness_finished_at")


def harness_meta_detail(state: dict[str, Any]) -> dict[str, Any]:
    """The timing/correlation slice of a finish detail, only the keys the
    runner actually has. Never raises on a bare or pre-key state."""
    out: dict[str, Any] = {}
    corr = recorded_turn_correlation_id(state)
    if corr:
        out["turn_correlation_id"] = corr
    meta = state.get("harness_turn_meta")
    if isinstance(meta, dict):
        for key in HARNESS_META_DETAIL_KEYS:
            value = meta.get(key)
            if value is not None:
                out[key] = value
    return out


def finish_detail(state: CuriosityRunState) -> dict[str, Any]:
    """What Hub needs from a completed run to decide outreach, bounded.
    Timing/correlation keys (`turn_correlation_id`, `harness_elapsed_sec`,
    `harness_started_at`, `harness_finished_at`) are present only when the
    runner recorded them -- see `harness_turn_meta`. `urgent`,
    `incident_report` and `report_flag` are present only for urgent runs;
    `incident_report` None always comes with `report_flag`
    "no_structured_verdict"."""
    outcome = state.get("outcome") or {}
    text = state.get("text") or ""
    brief = state.get("brief") or {}
    lived = state.get("lived_answer")
    family = ""
    if isinstance(lived, dict) and lived:
        family = str(lived.get("family") or "lived").strip() or "lived"
    elif str(brief.get("line") or "") == "self_inquiry":
        # Anatomy self-inquiry writes SelfDefinition; lived writes LivedAnswer.
        family = "anatomy" if state.get("self_definition") else ""
    rendered_prior = str(brief.get("rendered_prior_run_id") or "").strip()
    selfdef = state.get("self_definition")
    self_question_id = (
        str(brief.get("self_question_id") or "").strip()
        or (str(selfdef.get("question_id") or "").strip() if isinstance(selfdef, dict) else "")
    )
    return {
        "line": str(brief.get("line") or "investigate"),
        "self_definition": selfdef,
        "lived_answer": lived,
        "self_question_family": family,
        "reach_out": bool(outcome.get("reach_out")),
        "reach_out_why": str(outcome.get("reach_out_why") or "")[:1000],
        "continue_line": bool(outcome.get("continue_line")),
        # A "Who am I now?" or wonder sitting's text is Hub's status line, never a finding or sitting words.
        "finding_text": "" if (self_question_id == SELF_NOW_QUESTION_ID or str(brief.get("line") or "") == "wonder") else text[:FINDING_TEXT_CAP],
        "journal_entry_id": state.get("journal_entry_id"),
        "attempts": int(state.get("attempt") or 0),
        # Door-A: when finish kept the run's pool hold, Hub composes under it (GpuLeaseRefV1).
        **(
            {"gpu_lease": {key: state["lease"][key] for key in ("lease_id", "generation", "role", "holder")}}
            if bool(outcome.get("reach_out")) and isinstance(state.get("lease"), dict) and state["lease"].get("holder")
            else {}
        ),
        **harness_meta_detail(state),
        **_urgent_finish_detail(state),
        # Present only when the prompt showed a previous definition. Absent means
        # the run showed none, or the runner predates the brief key.
        **({"rendered_prior_run_id": rendered_prior} if rendered_prior else {}),
        # Present only when the sitting carried a self-question id (e.g. self.now vs anatomy.made_of).
        **({"self_question_id": self_question_id} if self_question_id else {}),
    }


def _urgent_finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    urgent = urgent_detail(state)
    if urgent is None:
        return {}
    report = state.get("incident_report") or None
    debug = state.get("debug") if isinstance(state.get("debug"), dict) else {}
    return {
        "urgent": urgent,
        "incident_report": report,
        "report_flag": None if report else (state.get("report_flag") or NO_STRUCTURED_VERDICT),
        # Hub handed back Orion's unfinalized draft because the turn ran out of time or
        # finalize failed (`curiosity_investigation.salvage_urgent_draft`): the report
        # says so instead of presenting it as a finished answer.
        **({"draft_salvaged": True, "salvaged_from_error": str(debug.get("salvaged_from_error") or "")[:300]}
           if debug.get("draft_salvaged") else {}),
    }


def build_curiosity_graph(deps: Deps, checkpointer: Any):
    """Compile the graph with the given saver. Imported lazily so the
    schema/contract half of this package stays importable without langgraph."""
    from langgraph.graph import END, START, StateGraph

    nodes = make_nodes(deps)
    g: StateGraph = StateGraph(CuriosityRunState)
    for name in CURIOSITY_NODES:
        g.add_node(name, nodes[name])
    g.add_edge(START, CURIOSITY_NODES[0])
    for a, b in zip(CURIOSITY_NODES, CURIOSITY_NODES[1:]):
        g.add_edge(a, b)
    g.add_edge(CURIOSITY_NODES[-1], END)
    return g.compile(checkpointer=checkpointer)
