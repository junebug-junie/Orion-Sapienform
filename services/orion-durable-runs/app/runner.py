"""DurableRunner -- owns the checkpointer, executes and resumes runs, and
publishes one `DurableRunStateV1` per node transition (plus a row on the
attention surface, so the sequencing is observable on the same table as the
processes it belongs to).

Resume rule, stated once: a thread is unfinished when the compiled graph's
state snapshot still has a `next` node, or a task whose results are saved while
the checkpoint after it is not (`pending_node`, issue #5801). That is LangGraph's
own signal, not a status we keep separately, so a crash between two nodes and a
node that raised look the same to the sweep -- both are "re-invoke with `None`
input on this thread", which continues from there with every earlier node's
result intact. A thread older than `max_age_hours` is abandoned instead
(one `abandoned` state event), never resumed into a different day's material.

Workflow registry (2026-09-21): this runner drives more than one compiled
graph. `DurableRunRequestV1.workflow` selects a `WorkflowSpec` from
`self._workflows`; an unregistered workflow name is rejected at `start_run`
rather than silently defaulting to curiosity's graph. All registered graphs
share ONE checkpointer/Postgres pool -- LangGraph's saver keys purely by
`thread_id` (run_id), not by graph identity, so this is safe as long as
run_ids stay unique across workflows (they already are: callers generate
them, same as today).

Unfinished unadmitted work is rows in ``durable_runner_open_runs`` with
``terminal IS NULL``. The sweep opens those checkpoint ids only. It does not
list ``public.checkpoints``. GPU-booked runs are found from
``durable_admission_runs`` by admission reconcile, not here.

`_peek_workflow` reads the raw checkpoint's `channel_values["workflow"]`
directly off the shared checkpointer (`aget_tuple`, langgraph's own stable
Checkpoint TypedDict field -- verified against the installed langgraph
version, not assumed) BEFORE calling any compiled graph's `aget_state`,
so a thread is never read through the wrong graph's node/edge schema. A
missing `workflow` key (any checkpoint written before this patch) reads as
`"curiosity.investigate"`, this file's own original workflow name, so every
already-in-flight run resumes exactly as it would have before this change.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import UUID, uuid4

from orion.core.bus.async_service import OrionBusAsync, RpcPublishedToNobody
from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage, ServiceRef
from orion.core.bus.resilience import publish_with_reconnect
from orion.curiosity.attention_schema import (
    read_attended_priors,
    to_attention_schema as curiosity_to_attention_schema,
)
from orion.curiosity.incident_report import NO_STRUCTURED_VERDICT, IncidentReport, read_incident_report
from orion.curiosity.self_inquiry import (
    lived_answer_to_detail,
    read_lived_answer,
    read_self_definition,
    self_definition_to_detail,
)
from orion.curiosity.worldview import (
    TurnOutcome,
    WorldviewReader,
    read_finding_connectivity,
    read_hop_notes,
    read_run_footprint,
    read_turn_outcome,
)
from orion.journaler.schemas import JournalEntryDraftV1, JournalEntryWriteV1
from orion.schemas.journal_compose_run import JournalComposeRunBriefV1
from orion.schemas.attention_schema import (
    ATTENTION_SCHEMA_CHANNEL,
    ATTENTION_SCHEMA_KIND,
    AttentionSchemaV1,
    bind_correlation,
)
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective
from orion.schemas.regulation import TEMPORAL_SELF_WORKFLOW
from orion.schemas.situation_state import SITUATION_WORKFLOW
from orion.schemas.durable_run import (
    CURIOSITY_NODES,
    CURIOSITY_TURN_REPLY_PREFIX,
    CURIOSITY_TURN_REQUEST_CHANNEL,
    CURIOSITY_TURN_REQUEST_KIND,
    CURIOSITY_TURN_RESULT_KIND,
    DURABLE_RUN_STATE_KIND,
    SELF_SENSE_EVAL_NODES,
    CuriosityTurnRequestV1,
    CuriosityTurnResultV1,
    DurableRunRequestV1,
    DurableRunStateV1,
)
from orion.schemas.self_sense import CHANNEL_SELF_SENSE_EVAL_WRITE, KIND_SELF_SENSE_EVAL_WRITE, SelfSenseEvalV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.durable_runs.open_run_store import open_run_store_for
from orion.evals.self_sense_runner import envelope_correlation_id as self_sense_envelope_correlation_id

from langgraph.graph import START

from app.graph import CuriosityRunState, Deps, build_curiosity_graph, failed_turn_correlation_id, finish_detail
from app.self_sense_graph import Deps as SelfSenseDeps
from app.self_sense_graph import build_self_sense_graph, finish_detail as self_sense_finish_detail
from app.settings import Settings
from orion.schemas.reading_turn import (
    READING_TURN_CHANNEL, READING_TURN_REPLY_PREFIX, READING_TURN_REQUEST_KIND,
    READING_TURN_RESULT_KIND, ReadingTurnRequestV1, ReadingTurnResultV1,
)
from orion.schemas.dream_carry import (
    DREAM_CARRY_STEP_CHANNEL, DREAM_CARRY_STEP_REPLY_PREFIX, DREAM_CARRY_STEP_REQUEST_KIND,
    DREAM_CARRY_STEP_RESULT_KIND, DreamCarryStepRequestV1, DreamCarryStepResultV1,
)
from orion.schemas.reverie_visual_run import (
    REVERIE_VISUAL_STEP_CHANNEL, REVERIE_VISUAL_STEP_REPLY_PREFIX, REVERIE_VISUAL_STEP_REQUEST_KIND,
    REVERIE_VISUAL_STEP_RESULT_KIND, ReverieVisualStepRequestV1, ReverieVisualStepResultV1,
)

logger = logging.getLogger("orion-durable-runs.runner")

JOURNAL_WRITE_CHANNEL = "orion:journal:write"

DEFAULT_WORKFLOW = "curiosity.investigate"
SELF_SENSE_EVAL_WORKFLOW = "self_sense_eval"


def incident_report_to_detail(report: IncidentReport | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {**asdict(report), "evidence": list(report.evidence)}


# Workflows whose threads have their own single writer and finish every step; the resume sweep
# skips them without the unknown-workflow warning.
SELF_DRIVEN_WORKFLOWS = frozenset({SITUATION_WORKFLOW, TEMPORAL_SELF_WORKFLOW})


def _corr_uuid(raw: str) -> UUID:
    try:
        return UUID(str(raw))
    except (ValueError, TypeError):
        return uuid4()


@dataclass(frozen=True)
class WorkflowSpec:
    """One registered graph. `nodes` is that graph's own node order (used for
    next-node bookkeeping in state events); `finish_detail` extracts the
    workflow-specific payload Hub/cortex-exec read off a `completed` event."""

    workflow: str
    graph: Any
    nodes: list[str]
    finish_detail: Callable[[dict[str, Any]], dict[str, Any]]
    # Optional: the correlation the workflow's harness turn ran under, read
    # off the failing thread's state for the `failed` detail. None for
    # graphs that cannot know it (self-sense mints one per question inside
    # the node; reflect has no harness turn).
    failed_turn_correlation_id: Callable[[dict[str, Any]], str | None] | None = None



def _finish_reasons(payload: dict[str, Any]) -> list[str]:
    """Every provider finish_reason reported in a cortex result's step blocks."""
    out: list[str] = []
    for step in list(payload.get("steps") or payload.get("step_results") or []):
        if not isinstance(step, dict):
            continue
        for container_key in ("result", "detail"):
            container = step.get(container_key)
            if not isinstance(container, dict):
                continue
            for block in container.values():
                if not isinstance(block, dict):
                    continue
                if isinstance(block.get("finish_reason"), str):
                    out.append(block["finish_reason"])
                raw = block.get("raw") if isinstance(block.get("raw"), dict) else {}
                for choice in raw.get("choices") or []:
                    if isinstance(choice, dict) and isinstance(choice.get("finish_reason"), str):
                        out.append(choice["finish_reason"])
    return out


def strict_final_text(payload: dict[str, Any], verb: str) -> str:
    """The model's final answer and nothing else, for a freeform (non-JSON) verb.

    Deliberately NOT ``extract_cortex_payload_text``: when ``final_text`` is empty that falls back
    to step candidates including ``reasoning_content`` / think blocks, so a reasoning model that
    spent its whole budget thinking (the retired self-study reflect incident, 2026-09-04) would hand back its
    reasoning as the answer -- a JSON verb's parser rejects that, a freeform one would store it.
    Raises (an attempt, never a success) on: empty final text, error text framed as prose
    (``looks_like_error_text``), and a completion cut off at max_tokens (finish_reason=length)."""
    from orion.cognition.cortex_payload_extract import looks_like_error_text

    text = str(payload.get("final_text") or "").strip()
    if not text:
        raise RuntimeError(f"verb_empty_final_text:{verb}")
    if looks_like_error_text(text):
        raise RuntimeError(f"verb_error_text:{verb}:{text[:120]}")
    diagnostics = (payload.get("metadata") or {}).get("runtime_response_diagnostics") or {}
    if "length" in _finish_reasons(payload) or diagnostics.get("truncation_detected") is True:
        raise RuntimeError(f"verb_truncated_at_max_tokens:{verb}")
    return text

# Options ``_call_verb_text`` owns; a caller's ``options`` can never set them (even when unset here).
_VERB_TEXT_FIXED_OPTIONS = frozenset({"policy_dispatch_only", "chat_template_kwargs", "llm_route", "gpu_lease"})


# Pool counters that only grow (psycopg_pool get_stats): their growth over one sweep is what that sweep window saw.
_SWEEP_WINDOW_COUNTERS = ("requests_num", "requests_queued", "requests_wait_ms", "requests_errors", "usage_ms")


def sweep_window(before: dict | None, after: dict | None, took_s: float,
                 previous_end: dict | None = None) -> dict[str, Any]:
    """One sweep's log fields: how long it took, the pool counters' growth over it (``*_delta``), and the pool's
    state at its start (``*_start``) and end. With ``previous_end`` (the last sweep's end snapshot), also the
    queue growth BETWEEN sweeps (``*_between``): live 2026-12-03 every queue wait was outside the sweep
    windows, so the gap needs its own number (Orion, PR #4268 r4 Q4). A negative gap (the pool was rebuilt and
    its counters restarted) is left out, never logged as a number. ``requests_queued_delta`` > 0 or ``requests_wait_ms_delta`` climbing while it ran means a call
    waited for a CONNECTION (pool starvation); a slow read with both at 0 waited on something else (a saver lock,
    Postgres itself). No counters (no pool yet): only the time."""
    out: dict[str, Any] = {"took_s": round(took_s, 1)}
    if before and after:
        # psycopg_pool keeps its counters in a Counter: a key appears only after its first event, so a counter missing
        # BEFORE the sweep was 0 (the first queue wait ever seen must show, not vanish).
        for key in _SWEEP_WINDOW_COUNTERS:
            if key in after:
                out[f"{key}_delta"] = int(after[key]) - int(before.get(key, 0))
        for key in ("pool_available", "requests_waiting"):
            if key in before:
                out[f"{key}_start"] = before[key]
        for key in ("pool_size", "pool_available", "requests_waiting"):
            if key in after:
                out[key] = after[key]
        if previous_end:
            for key in ("requests_queued", "requests_wait_ms"):
                if key in before and int(before[key]) >= int(previous_end.get(key, 0)):
                    out[f"{key}_between"] = int(before[key]) - int(previous_end.get(key, 0))
    return out




def _head_values(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """A raw checkpoint's channels. LangGraph's first checkpoint holds the whole input under ``__start__`` and nothing
    else, so a run killed right there would read as having no ``workflow`` and be driven through curiosity's graph."""
    values = checkpoint.get("channel_values") or {}
    first = values.get(START)
    return {**first, **values} if isinstance(first, dict) else values


def pending_node(snap: Any, nodes: list[str]) -> str | None:
    """The node a thread still has to get past, None when its graph has ended (or it has no checkpoint).

    ``next`` alone does not say that. LangGraph saves a node's writes first and the next checkpoint after, and between
    the two the node is off ``next`` but still in ``tasks``. A run that stopped there is not finished: resuming it
    applies the saved writes, without running the node again, and goes on (issue #5801; issue #4816 for admitted runs).
    A thread that holds only its input is at its first node."""
    if not snap:
        return None
    name = snap.next[0] if snap.next else (snap.tasks[0].name if snap.tasks else None)
    return nodes[0] if name == START else name


def _asked_at(state: dict[str, Any]) -> datetime | None:
    """When the run was asked for. None on a run saved before this was kept."""
    try:
        asked = datetime.fromisoformat(str(state.get("requested_at") or ""))
    except ValueError:
        return None
    return asked if asked.tzinfo else asked.replace(tzinfo=timezone.utc)


class DurableRunner:
    _corr_for_admission = staticmethod(_corr_uuid)
    def __init__(self, settings: Settings, *, bus: OrionBusAsync | None, checkpointer: Any,
                 sweep_checkpointer: Any = None, pool_stats: Callable[[], dict | None] | None = None,
                 open_runs: Any = None) -> None:
        self._settings = settings
        # The checkpointer pool's counters (psycopg_pool get_stats: totals since start). Each sweep logs how much
        # they grew during it (durable_run_sweep_window), so "a read waited for a connection while the sweep ran"
        # is a per-window number, not an all-time total that can never read calm (Orion, PR #4268 r1 Q2).
        self._pool_stats = pool_stats
        self._bus = bus
        self._checkpointer = checkpointer
        # Kept so older callers can still pass a second saver. Discovery no longer lists checkpoints.
        self._sweep_checkpointer = sweep_checkpointer if sweep_checkpointer is not None else checkpointer
        self._open_runs = open_run_store_for(checkpointer, open_runs)
        self._reader: WorldviewReader | None = (
            WorldviewReader(host=settings.graph_host, port=settings.graph_port, graph_name=settings.graph_own)
            if settings.graph_host
            else None
        )
        self._workflows: dict[str, WorkflowSpec] = {
            DEFAULT_WORKFLOW: WorkflowSpec(
                workflow=DEFAULT_WORKFLOW,
                graph=build_curiosity_graph(self._curiosity_deps(), checkpointer),
                nodes=list(CURIOSITY_NODES),
                finish_detail=finish_detail,
                failed_turn_correlation_id=failed_turn_correlation_id,
            ),
            SELF_SENSE_EVAL_WORKFLOW: WorkflowSpec(
                workflow=SELF_SENSE_EVAL_WORKFLOW,
                graph=build_self_sense_graph(self._self_sense_deps(), checkpointer),
                nodes=list(SELF_SENSE_EVAL_NODES),
                finish_detail=self_sense_finish_detail,
            ),
        }
        self._sweep_lock = asyncio.Lock()
        # What the last listing saw, for durable_run_sweep_window: `listed` is unfinished rows read from the
        # open-run list. Empty: the listing failed.
        self._sweep_stats: dict[str, int] = {}
        self.last_sweep: dict[str, int] = {}
        # Old runs whose last step is done, given one try in this process to save their end (`resume_unfinished`).
        self._end_tried: set[str] = set()
        # Runs reported `abandoned` by this process: one row each, even while the mark that ends them cannot be saved.
        self._abandoned_told: set[str] = set()
        # Run ids being started or picked up right now, before their task is in `_active` (see `_claimed`).
        self._claims: set[str] = set()
        # The last request for an id that came while a sweep held it.
        self._asked_again: dict[str, DurableRunRequestV1] = {}
        self._active: dict[str, asyncio.Task[None]] = {}
        # thread_id -> node the resume picked up at; consumed by the first
        # state event after a resume so `resumed_from_node` is stamped once.
        self._resumed_from: dict[str, str] = {}

    def register_workflow(self, spec: WorkflowSpec) -> None:
        """Add a workflow after construction (used by graphs whose Deps need
        a reference back to this runner, e.g. a turn-executor built from
        `self._source()`). Must be called before any run for that workflow
        is submitted -- there is no dynamic re-registration mid-run, and
        registering the same name twice (a hot-reload path, a bug) would
        swap the graph object out from under any task in `self._active`
        still holding a reference to the old spec, so it's refused (review
        finding, 2026-09-21)."""
        if spec.workflow in self._workflows:
            raise ValueError(f"workflow already registered: {spec.workflow}")
        self._workflows[spec.workflow] = spec

    def _spec_for(self, workflow: str) -> WorkflowSpec | None:
        return self._workflows.get(workflow)

    async def _peek_workflow(self, thread_id: str) -> str | None:
        """The `workflow` a checkpointed thread belongs to, or ``None`` when
        no checkpoint exists for it at all (or the read failed) -- kept
        distinct from "checkpoint exists but predates the `workflow` key"
        (which resolves to `DEFAULT_WORKFLOW`) because `start_run` needs to
        tell a genuinely new run apart from a resume; see its own docstring.
        Reads directly off the shared checkpointer -- BEFORE calling any
        compiled graph's `aget_state`, since calling the wrong graph reads
        that thread through the wrong node/edge schema."""
        try:
            tup = await self._checkpointer.aget_tuple(self._config(thread_id))
        except Exception:  # noqa: BLE001
            return None
        if tup is None or not tup.checkpoint:
            return None
        values = _head_values(tup.checkpoint)
        workflow = values.get("workflow")
        return str(workflow) if isinstance(workflow, str) and workflow else DEFAULT_WORKFLOW

    # --- deps: the real world behind each node ------------------------------

    def _curiosity_deps(self) -> Deps:
        return Deps(
            run_turn=self._run_turn,
            read_turn_result=self._read_turn_result,
            publish_attention_row=self._publish_attention_row,
            publish_journal=self._publish_journal,
        )

    def _self_sense_deps(self) -> SelfSenseDeps:
        # `run_turn` reuses the SAME Hub RPC curiosity's harness_turn uses --
        # `_run_turn` only cares about the CuriosityTurnRequestV1 it's given,
        # never which graph built it.
        return SelfSenseDeps(run_turn=self._run_turn, publish_rows=self._publish_self_sense_rows)

    async def _publish_self_sense_rows(self, rows: list[SelfSenseEvalV1]) -> tuple[int, int]:
        published = failed = 0
        for row in rows:
            ok = await self._publish(
                CHANNEL_SELF_SENSE_EVAL_WRITE, KIND_SELF_SENSE_EVAL_WRITE, row, self_sense_envelope_correlation_id(row)
            )
            if ok:
                published += 1
            else:
                failed += 1
        return published, failed

    async def _cortex_orch_rpc(self, request_payload: dict[str, Any], *, timeout_sec: float, label: str,
                               reply_name: str = "compactor-digest") -> dict[str, Any]:
        """compactor.digest (admitted): one cortex-orch request -- a digest verb call carrying the
        run's hold as ``options.gpu_lease``, or the finalize workflow request -- and its decoded
        ``CortexClientResult`` payload. Validated as a ``CortexClientRequest`` before it leaves, so
        a malformed request fails here, not as an opaque orch validation error. Raises on transport
        or decode failure; the graph decides what a non-ok payload means."""
        if self._bus is None:
            raise RuntimeError("no_bus")
        request = CortexClientRequest.model_validate(request_payload)
        rpc_correlation_id = uuid4()
        reply_channel = f"orion:cortex:result:{reply_name}:{rpc_correlation_id}"
        envelope = BaseEnvelope(kind="cortex.orch.request", source=self._source(), correlation_id=rpc_correlation_id,
                                reply_to=reply_channel, payload=request.model_dump(mode="json"))
        msg = await self._bus.rpc_request(self._settings.cortex_request_channel, envelope,
                                          reply_channel=reply_channel, timeout_sec=float(timeout_sec),
                                          require_listener=True)
        decoded = self._bus.codec.decode(msg.get("data"))
        if not decoded.ok or decoded.envelope is None:
            raise RuntimeError(f"cortex_orch_decode_failed:{decoded.error}")
        payload = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
        logger.info("%s_cortex_reply step=%s rpc=%s ok=%s status=%s", reply_name.replace("-", "_"),
                    label, rpc_correlation_id, payload.get("ok"), payload.get("status"))
        return payload

    async def _compose_journal(
        self, brief: "JournalComposeRunBriefV1", *, run_id: str, correlation_id: str, gpu_lease: GpuLeaseRefV1,
    ) -> "JournalEntryDraftV1":
        """journal.compose (admitted): the same ``journal.compose`` cortex verb orion-actions sent
        directly before (``orion.journaler.build_compose_request``), now attached to the run's GPU
        pool hold via ``options.gpu_lease``. Raises on ANY failure -- transport, non-ok result,
        empty or unparseable draft -- so the graph counts one bounded attempt; waiting for the hold
        is never one. ``llm_route`` stays the brief's route (the hold's role is never a route)."""
        from orion.journaler import append_unless_present, build_compose_request, draft_from_cortex_result

        if self._bus is None:
            raise RuntimeError("no_bus")
        request = build_compose_request(
            brief.trigger,
            session_id=brief.session_id,
            user_id=brief.user_id,
            trace_id=correlation_id,
            recall_profile=brief.recall_profile,
            options={
                "source": self._settings.service_name,
                "timeout_sec": float(brief.timeout_sec),
                **({"llm_route": brief.llm_route} if brief.llm_route else {}),
                "gpu_lease": gpu_lease.model_dump(mode="json"),
            },
        )
        rpc_correlation_id = uuid4()
        reply_channel = f"orion:cortex:result:journal-compose:{rpc_correlation_id}"
        envelope = BaseEnvelope(kind="cortex.orch.request", source=self._source(), correlation_id=rpc_correlation_id,
                                reply_to=reply_channel, payload=request.model_dump(mode="json"))
        msg = await self._bus.rpc_request(self._settings.cortex_request_channel, envelope,
                                          reply_channel=reply_channel, timeout_sec=float(brief.timeout_sec),
                                          require_listener=True)
        decoded = self._bus.codec.decode(msg.get("data"))
        if not decoded.ok or decoded.envelope is None:
            raise RuntimeError(f"cortex_orch_decode_failed:{decoded.error}")
        payload = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
        if not payload.get("ok", False):
            raise RuntimeError(f"journal_compose_failed:{payload.get('error') or payload.get('status')}")
        draft = append_unless_present(draft_from_cortex_result(payload), brief.body_appendix,
                                      brief.body_appendix_markers)
        logger.info("journal_compose_drafted run=%s trigger_kind=%s", run_id, brief.trigger.trigger_kind)
        return draft

    async def _call_frozen_evidence_llm(
        self, prompt: str, *, brief: Any, run_id: str, correlation_id: str, gpu_lease: GpuLeaseRefV1, purpose: str,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Tool-free cortex call under the supplied hold; no recall changes frozen evidence."""
        import time

        from orion.cognition.cortex_payload_extract import (
            cortex_exec_failure_detail, gateway_chat_fields_from_cortex_payload, has_gateway_chat_block,
        )
        from orion.cognition.model_output import AnswerCutAtMaxTokens
        from orion.core.bus.bus_schemas import LLMMessage

        if self._bus is None:
            raise RuntimeError("no_bus")
        timeout = float(brief.timeout_sec)
        payload = CortexClientRequest(
            mode="brain",
            route_intent="none",
            verb="durable_frozen_evidence",
            packs=[],
            options={
                "llm_route": brief.llm_route,
                "max_tokens": int(brief.max_tokens),
                "temperature": float(temperature),
                "purpose": purpose,
                "execution_lane": "background",
                "caller_messages_verbatim": True,
                "skip_brain_reply_context": True,
                "skip_unified_beliefs": True,
                "skip_autonomy_context": True,
                "skip_chat_stance_inputs": True,
                "no_write": True,
                "structured_output_method": "json_object_only",
                "chat_template_kwargs": {"enable_thinking": False},
                "skip_spark_candidate_publish": True,
                "gateway_read_timeout_sec": timeout,
                "gpu_lease": gpu_lease.model_dump(mode="json"),
            },
            recall=RecallDirective(enabled=False),
            context=CortexClientContext(
                messages=[LLMMessage(role="user", content=prompt)],
                trace_id=correlation_id,
                metadata={"purpose": purpose},
            ),
        )
        started = time.monotonic()
        result = await self._cortex_orch_rpc(
            payload.model_dump(mode="json"), timeout_sec=timeout + 30.0, label="durable_frozen_evidence",
            reply_name="frozen-evidence",
        )
        if not has_gateway_chat_block(result):
            # No finish_reason to read, so a cut answer would pass as a whole one (Orion, PR #6132 Q4).
            raise RuntimeError(f"cortex_no_gateway_reply:{str(cortex_exec_failure_detail(result) or 'no_reason')[:200]}")
        fields = gateway_chat_fields_from_cortex_payload(result)
        raw = fields.get("raw") if isinstance(fields.get("raw"), dict) else {}
        if raw.get("error"):
            # Strata and Lapilli lanes refuse JSON that ran out of tokens, so no text and no finish_reason come back.
            if "finish_reason=length" in str((raw.get("details") or {}).get("message") or ""):
                raise AnswerCutAtMaxTokens(f"answer_cut_at_max_tokens:{brief.max_tokens}")
            raise RuntimeError(f"gateway_error:{raw.get('error')}")
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        choices = raw.get("choices") if isinstance(raw.get("choices"), list) else []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        finish_reason = first.get("finish_reason") if isinstance(first.get("finish_reason"), str) else None
        text = str(fields.get("content") or "")
        if not text.strip():
            if finish_reason == "length":
                raise AnswerCutAtMaxTokens(f"answer_cut_at_max_tokens:{brief.max_tokens}")
            raise RuntimeError("gateway_empty_text")
        meta = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
        logger.info("frozen_evidence_judged purpose=%s run=%s chars=%s usage=%s finish_reason=%s",
                    purpose, run_id, len(text), usage, finish_reason)
        return {"text": text, "finish_reason": finish_reason,
                "usage": {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")},
                "model": raw.get("model") or meta.get("model"),
                "latency_ms": int((time.monotonic() - started) * 1000)}

    async def _call_memory_distill_llm(self, prompt: str, **kwargs) -> dict[str, Any]:
        # The supersede check (#3587) passes its own purpose and temperature 0.0.
        kwargs.setdefault("purpose", "memory_episode_distill")
        return await self._call_frozen_evidence_llm(prompt, **kwargs)

    async def _call_reading_resonance_llm(self, prompt: str, **kwargs) -> dict[str, Any]:
        await self._reading_resonance_lifecycle(kwargs["brief"], "resonance_started", kwargs["correlation_id"])
        return await self._call_frozen_evidence_llm(prompt, purpose="reading_resonance", **kwargs)

    async def _reading_resonance_lifecycle(self, brief, stage, correlation_id, error=None):
        from orion.schemas.reading import ReadingLifecycleV1
        if brief.reading_request is None:
            return
        await self._publish("orion:reading:lifecycle", "reading.lifecycle.v1", ReadingLifecycleV1(
            request=brief.reading_request, seed_id=brief.packet.seed_id, stage=stage,
            trace_id=correlation_id, error=error), self._corr_for_admission(correlation_id))

    async def _publish_journal_write(self, entry: JournalEntryWriteV1) -> bool:
        return await self._publish_journal(entry) is not None

    def _source(self) -> ServiceRef:
        s = self._settings
        return ServiceRef(name=s.service_name, version=s.service_version, node=s.node_name)

    async def _run_turn(self, request: CuriosityTurnRequestV1) -> CuriosityTurnResultV1:
        """RPC to Hub. Any transport failure surfaces as ok=False so the node
        raises and the thread stays resumable at `harness_turn` -- except an admitted
        turn published to nobody, which raises ``RpcPublishedToNobody`` for listener_wait."""
        if self._bus is None:
            return CuriosityTurnResultV1(run_id=request.run_id, correlation_id=request.correlation_id, ok=False, error="no_bus")
        reply_channel = f"{CURIOSITY_TURN_REPLY_PREFIX}:{request.correlation_id}"
        envelope = BaseEnvelope(
            kind=CURIOSITY_TURN_REQUEST_KIND,
            source=self._source(),
            correlation_id=_corr_uuid(request.correlation_id),
            reply_to=reply_channel,
            payload=request.model_dump(mode="json", exclude_none=True),
        )
        try:
            # The admitted graph owns the inference deadline. Its declared
            # budget may exceed the legacy Hub RPC ceiling; transport must not
            # turn that valid long attempt into an early retry. Queue waiting
            # never reaches this RPC at all.
            rpc_timeout = self._settings.turn_rpc_timeout_sec
            # A chat turn is admitted too, but its run holds no GPU.
            admitted = request.gpu_lease is not None or request.persist_as == "chat"
            if admitted:
                rpc_timeout = max(rpc_timeout, request.timeout_sec)
            raw = await self._bus.rpc_request(
                CURIOSITY_TURN_REQUEST_CHANNEL,
                envelope,
                reply_channel=reply_channel,
                timeout_sec=rpc_timeout,
                # A turn published to nobody, or whose Hub restarted mid-turn, fails now instead of
                # holding the GPU lane until rpc_timeout (2.5 h); the failed node releases and retries.
                require_listener=True,
            )
        except RpcPublishedToNobody:
            if admitted:
                # Nobody received it (Hub restarting): the admitted graph waits it out and replays
                # without spending an attempt (admitted_graph.listener_wait). Typed, so it must raise.
                raise
            logger.warning("durable_run_turn_rpc_failed run=%s attempt=%s err=published_to_nobody",
                           request.run_id, request.attempt)
            return CuriosityTurnResultV1(run_id=request.run_id, correlation_id=request.correlation_id, ok=False,
                                         error="rpc:RpcNoListener")
        except Exception as exc:  # noqa: BLE001 -- surfaced as a failed node, retried by the sweep
            logger.warning("durable_run_turn_rpc_failed run=%s attempt=%s err=%s", request.run_id, request.attempt, exc)
            return CuriosityTurnResultV1(run_id=request.run_id, correlation_id=request.correlation_id, ok=False, error=f"rpc:{type(exc).__name__}")
        # rpc_request hands back the raw pubsub message; the envelope is in
        # `data` and must be decoded (live finding 2026-09-06: reading a
        # `payload` key off the raw message reads nothing).
        try:
            decoded = self._bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
            payload = decoded.envelope.payload if decoded.ok else None
            result = CuriosityTurnResultV1.model_validate(payload or {})
            if admitted:
                if decoded.envelope.kind != CURIOSITY_TURN_RESULT_KIND:
                    raise ValueError("unexpected admitted turn reply kind")
                if (decoded.envelope.correlation_id != envelope.correlation_id
                        or result.run_id != request.run_id
                        or result.correlation_id != request.correlation_id):
                    raise ValueError("admitted turn reply identity mismatch")
            return result
        except Exception as exc:  # noqa: BLE001
            return CuriosityTurnResultV1(run_id=request.run_id, correlation_id=request.correlation_id, ok=False, error=f"bad_reply:{exc}")

    async def _run_reading_turn(self, request: ReadingTurnRequestV1) -> ReadingTurnResultV1:
        reply = f"{READING_TURN_REPLY_PREFIX}:{request.correlation_id}"
        envelope = BaseEnvelope(kind=READING_TURN_REQUEST_KIND, source=self._source(),
            correlation_id=_corr_uuid(request.correlation_id), reply_to=reply,
            payload=request.model_dump(mode="json"))
        raw = await self._bus.rpc_request(READING_TURN_CHANNEL, envelope,
            reply_channel=reply, timeout_sec=max(self._settings.turn_rpc_timeout_sec, request.brief.timeout_sec),
            require_listener=True)
        decoded = self._bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
        if not decoded.ok or decoded.envelope is None:
            raise ValueError("invalid reading turn reply envelope")
        if decoded.envelope.kind != READING_TURN_RESULT_KIND or decoded.envelope.correlation_id != envelope.correlation_id:
            raise ValueError("reading turn reply identity mismatch")
        result = ReadingTurnResultV1.model_validate(decoded.envelope.payload)
        if result.run_id != request.run_id or result.correlation_id != request.correlation_id:
            raise ValueError("reading turn result identity mismatch")
        return result

    async def _run_reverie_visual_step(
        self, request: ReverieVisualStepRequestV1, budget_sec: float | None = None,
    ) -> ReverieVisualStepResultV1:
        """One reverie.visual stage, executed by orion-thought. Raises on transport or identity
        trouble; the graph treats that as a retry, never a failed attempt. ``budget_sec`` is the
        run's brief.timeout_sec, passed for the held generate step (permit wait + diffusion)."""
        if self._bus is None:
            raise RuntimeError("no_bus")
        reply = f"{REVERIE_VISUAL_STEP_REPLY_PREFIX}:{request.correlation_id}"
        # A step omits ``dream_hop`` and ``turn_paint`` when they are unset. A clock step stays
        # byte-identical to the pre-carry payload (no dream_hop) and also omits turn_paint, so an
        # orion-thought still on the older (extra="forbid") schema keeps accepting clock steps
        # during a rolling deploy. Hub is the only sender of turn_paint, and it deploys last.
        omit = set()
        if request.dream_hop is None:
            omit.add("dream_hop")
        if request.turn_paint is None:
            omit.add("turn_paint")
        payload = request.model_dump(mode="json", exclude=omit or None)
        envelope = BaseEnvelope(kind=REVERIE_VISUAL_STEP_REQUEST_KIND, source=self._source(),
            correlation_id=_corr_uuid(request.correlation_id), reply_to=reply, payload=payload)
        timeout = self._settings.reverie_visual_step_timeout_sec
        if request.step == "generate" and budget_sec:
            timeout = max(timeout, float(budget_sec))
        elif request.step == "abandon":
            timeout = min(timeout, 30.0)
        raw = await self._bus.rpc_request(REVERIE_VISUAL_STEP_CHANNEL, envelope, reply_channel=reply, timeout_sec=timeout,
                                          require_listener=True)
        decoded = self._bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
        if not decoded.ok or decoded.envelope is None:
            raise ValueError("invalid reverie visual step reply envelope")
        if (decoded.envelope.kind != REVERIE_VISUAL_STEP_RESULT_KIND
                or decoded.envelope.correlation_id != envelope.correlation_id):
            raise ValueError("reverie visual step reply identity mismatch")
        result = ReverieVisualStepResultV1.model_validate(decoded.envelope.payload)
        if (result.run_id != request.run_id or result.correlation_id != request.correlation_id
                or result.step != request.step):
            raise ValueError("reverie visual step result identity mismatch")
        return result

    async def _run_dream_carry_step(
        self, request: DreamCarryStepRequestV1, budget_sec: float | None = None,
    ) -> DreamCarryStepResultV1:
        """One dream.carry step (text hop or finish), executed by orion-dream. Raises on transport or
        identity trouble; the graph treats that as a retry, never a failed attempt. ``budget_sec`` is
        the carry brief's timeout_sec (a text hop's LLM call under the run's hold)."""
        if self._bus is None:
            raise RuntimeError("no_bus")
        reply = f"{DREAM_CARRY_STEP_REPLY_PREFIX}:{request.correlation_id}"
        envelope = BaseEnvelope(kind=DREAM_CARRY_STEP_REQUEST_KIND, source=self._source(),
            correlation_id=_corr_uuid(request.correlation_id), reply_to=reply,
            payload=request.model_dump(mode="json"))
        timeout = float(budget_sec or request.brief.timeout_sec)
        raw = await self._bus.rpc_request(DREAM_CARRY_STEP_CHANNEL, envelope, reply_channel=reply, timeout_sec=timeout,
                                          require_listener=True)
        decoded = self._bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
        if not decoded.ok or decoded.envelope is None:
            raise ValueError("invalid dream carry step reply envelope")
        if (decoded.envelope.kind != DREAM_CARRY_STEP_RESULT_KIND
                or decoded.envelope.correlation_id != envelope.correlation_id):
            raise ValueError("dream carry step reply identity mismatch")
        result = DreamCarryStepResultV1.model_validate(decoded.envelope.payload)
        if (result.run_id != request.run_id or result.correlation_id != request.correlation_id
                or result.step != request.step):
            raise ValueError("dream carry step result identity mismatch")
        return result

    async def _read_turn_result(self, run_id: str, *, urgent: bool = False) -> dict[str, Any]:
        """Never raises. Urgent runs also get `incident_report` (dict or None)
        and `report_flag` ("no_structured_verdict" whenever the report is None,
        including an unreadable graph); ordinary runs never query it."""
        reader = self._reader
        empty: dict[str, Any] = {
            "outcome": None,
            "footprint": None,
            "hops": [],
            "evidence_summary": None,
            "graph_readable": False,
            "self_definition": None,
            "lived_answer": None,
        }
        if urgent:
            empty.update(incident_report=None, report_flag=NO_STRUCTURED_VERDICT)
        if reader is None:
            return empty

        def _read() -> dict[str, Any]:
            outcome = read_turn_outcome(reader, run_id)
            footprint = read_run_footprint(reader, run_id)
            hops = read_hop_notes(reader, run_id)
            evidence = read_finding_connectivity(reader, run_id)
            # Read for every run, not only self_inquiry: an investigation run
            # that also wrote a definition is still a definition Orion wrote.
            # Hub decides whether to mirror it, keyed on the run's line.
            # Lived self-inquiry writes `:LivedAnswer` instead of `:SelfDefinition`.
            self_definition = read_self_definition(reader, run_id)
            lived_answer = read_lived_answer(reader, run_id)
            urgent_found: dict[str, Any] = {}
            if urgent:
                report, flag = read_incident_report(reader, run_id)
                urgent_found = {
                    "incident_report": incident_report_to_detail(report),
                    "report_flag": flag if report is None else None,
                }
            return {
                "outcome": (
                    {
                        "run_id": outcome.run_id,
                        "continue_line": outcome.continue_line,
                        "continue_note": outcome.continue_note,
                        "reach_out": outcome.reach_out,
                        "reach_out_why": outcome.reach_out_why,
                    }
                    if outcome is not None
                    else None
                ),
                "footprint": footprint,
                "hops": [[n, note] for n, note in hops],
                "evidence_summary": evidence.summary() if evidence is not None else None,
                "graph_readable": footprint is not None,
                "self_definition": self_definition_to_detail(self_definition),
                "lived_answer": lived_answer_to_detail(lived_answer),
                **urgent_found,
            }

        try:
            return await asyncio.wait_for(asyncio.to_thread(_read), timeout=30.0)
        except Exception as exc:  # noqa: BLE001 -- unreadable graph is a state, not a crash
            logger.warning("durable_run_graph_read_failed run=%s err=%s", run_id, exc)
            return empty

    async def _publish_attention_row(self, facts: dict[str, Any]) -> bool:
        """The same curiosity-lane row Hub used to publish, from the same
        adapter (orion/curiosity/attention_schema.py)."""
        if self._bus is None:
            return False
        run_id = str(facts["run_id"])
        outcome_raw = facts.get("outcome")
        outcome = TurnOutcome(**outcome_raw) if isinstance(outcome_raw, dict) else None
        priors = None
        if self._reader is not None:
            try:
                priors = await asyncio.wait_for(asyncio.to_thread(read_attended_priors, self._reader, run_id), timeout=6.0)
            except Exception:  # noqa: BLE001
                priors = None
        row, corr = bind_correlation(
            curiosity_to_attention_schema(
                run_id=run_id,
                outcome=outcome,
                priors=priors,
                correlation_id=str(facts["correlation_id"]),
                generated_at=datetime.now(timezone.utc),
            )
        )
        return await self._publish(ATTENTION_SCHEMA_CHANNEL, ATTENTION_SCHEMA_KIND, row, corr)

    async def _publish_journal(self, entry: JournalEntryWriteV1) -> str | None:
        if self._bus is None:
            return None
        ok = await self._publish(JOURNAL_WRITE_CHANNEL, "journal.entry.write.v1", entry, _corr_uuid(entry.correlation_id or ""))
        return entry.entry_id if ok else None

    async def _call_verb_text(self, verb: str, metadata: dict[str, Any], llm_route: str, **kwargs: Any) -> str:
        """The model's final answer text of ``_verb_answer``."""
        return (await self._verb_answer(verb, metadata, llm_route, **kwargs))[0]

    async def _call_verb_reply(self, verb: str, metadata: dict[str, Any], llm_route: str, **kwargs: Any) -> dict[str, str]:
        """``_verb_answer`` as {text, model}. Raises when cortex does not name the model: a stored answer must say who wrote it."""
        text, payload = await self._verb_answer(verb, metadata, llm_route, **kwargs)
        model = str((payload.get("metadata") or {}).get("model") or "").strip()
        if not model:
            raise RuntimeError(f"verb_model_missing:{verb}")
        return {"text": text, "model": model}

    async def _verb_answer(
        self,
        verb: str,
        metadata: dict[str, Any],
        llm_route: str,
        *,
        gpu_lease: GpuLeaseRefV1 | None = None,
        timeout_sec: float,
        user_text: str,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """One cortex verb call: (the model's final answer text, no JSON parsing; cortex's whole reply), over
        ``_cortex_orch_rpc`` (shared with compactor.digest).

        Same request shape as the other cortex-orch verb calls here (``policy_dispatch_only``; the verb's prompt
        reads ``context.metadata``), but it RAISES on every failure -- RPC error/timeout,
        undecodable reply, non-ok result, and anything ``strict_final_text`` refuses -- so an
        admitted graph node counts it as an attempt instead of finishing on it. ``gpu_lease``
        attaches the call to the run's pool hold (``options.gpu_lease``); ``llm_route`` stays the
        brief's route.

        Thinking is OFF (``chat_template_kwargs.enable_thinking=False``, the repo's standard
        switch): these are prose verbs whose answer IS the output, and hidden reasoning counts
        against ``max_tokens``. Live 2026-09-30, the first orion_day note spent all 12000 tokens
        (32k chars) planning and emitted no note -> ``verb_truncated_at_max`` on every attempt.
        A future caller that needs reasoning must not reuse this helper as is.

        ``options``: extra cortex options merged in, e.g. ``structured_output_*`` (cortex-exec
        forwards them to the gateway, which builds llama.cpp's ``response_format``). They cannot
        override thinking, the route or the lease."""
        request = CortexClientRequest(
            mode="brain",
            route_intent="none",
            verb=verb,
            options={
                **{k: v for k, v in (options or {}).items() if k not in _VERB_TEXT_FIXED_OPTIONS},
                "policy_dispatch_only": True,
                "chat_template_kwargs": {"enable_thinking": False},
                **({"llm_route": llm_route} if llm_route else {}),
                **({"gpu_lease": gpu_lease.model_dump(mode="json")} if gpu_lease is not None else {}),
            },
            recall=RecallDirective(enabled=False, required=False),
            context=CortexClientContext(
                messages=[LLMMessage(role="user", content=user_text)],
                raw_user_text=user_text,
                metadata=metadata,
            ),
        )
        payload = await self._cortex_orch_rpc(request.model_dump(mode="json"), timeout_sec=timeout_sec, label=verb)
        if not payload.get("ok", False):
            raise RuntimeError(f"verb_not_ok:{verb}:{payload.get('status')}:{str(payload.get('error'))[:200]}")
        text = strict_final_text(payload, verb)
        logger.info("durable_verb_text_ok verb=%s chars=%d", verb, len(text))
        return text, payload

    async def verb_payload(self, verb: str, metadata: dict[str, Any], llm_route: str, *, seat_wait_sec: float, timeout_sec: float,
                           options: dict[str, Any]) -> dict[str, Any]:
        """One cortex verb call returning cortex's whole reply, also when the verb failed: a caller that counts its calls
        needs the gateway's own outcome, which ``_call_verb_text`` drops. Thinking off, no recall, no hold, no chat
        stance. Raises when no reply came, and ``RpcPublishedToNobody`` when no worker got the request.

        It runs on the background cortex worker, not on the one that answers Juniper. ``llm_lane=chat`` only makes the
        gateway keep ``llm_route``: a background llm_lane would send metacog_background instead."""
        if self._bus is None:
            raise RpcPublishedToNobody("no bus: the request was not sent")
        request = CortexClientRequest(
            mode="brain",
            route_intent="none",
            verb=verb,
            gateway_pool_wait_sec=seat_wait_sec,
            options={**{k: v for k, v in options.items() if k not in _VERB_TEXT_FIXED_OPTIONS},
                     "policy_dispatch_only": True, "chat_template_kwargs": {"enable_thinking": False}, "llm_route": llm_route,
                     "execution_lane": "background", "llm_lane": "chat", "skip_brain_reply_context": True},
            recall=RecallDirective(enabled=False, required=False),
            context=CortexClientContext(messages=[LLMMessage(role="user", content=verb)], raw_user_text=verb, metadata=metadata),
        )
        return await self._cortex_orch_rpc(request.model_dump(mode="json"), timeout_sec=timeout_sec, label=verb)

    async def _publish(self, channel: str, kind: str, model: Any, corr: UUID) -> bool:
        try:
            await publish_with_reconnect(
                self._bus,
                channel,
                BaseEnvelope(kind=kind, source=self._source(), correlation_id=corr, payload=model.model_dump(mode="json")),
                log_label="durable_runs_publish",
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable_run_publish_failed channel=%s err=%s", channel, exc)
            return False

    # --- state events -------------------------------------------------------

    async def _emit_state(
        self,
        state: CuriosityRunState,
        *,
        spec: WorkflowSpec,
        node: str,
        status: str,
        detail: dict[str, Any] | None = None,
        resumed_from: str | None = None,
        terminal: bool = False,
    ) -> None:
        """``terminal``: the graph reached END and reported its own failure -- nothing to resume
        (a ``failed`` without it means a node raised and the thread resumes at ``node``)."""
        run_id = state["run_id"]
        nodes = spec.nodes
        idx = nodes.index(node) if node in nodes else -1
        next_node = nodes[idx + 1] if 0 <= idx < len(nodes) - 1 else None
        if status in ("completed", "failed", "abandoned"):
            next_node = None if status != "failed" or terminal else node
        event = DurableRunStateV1(
            run_id=run_id,
            workflow=spec.workflow,
            thread_id=run_id,
            node=node,
            next_node=next_node,
            status=status,  # type: ignore[arg-type]
            # The immediate `resumed` receipt passes resumed_from explicitly and
            # leaves the marker in place, so the first node that completes
            # after the resume carries it too; that completion pops it.
            resumed_from_node=resumed_from if resumed_from is not None else self._resumed_from.pop(run_id, None),
            correlation_id=state["correlation_id"],
            detail=detail or {},
        )
        if self._bus is not None:
            await self._publish(self._settings.state_channel, DURABLE_RUN_STATE_KIND, event, _corr_uuid(event.correlation_id))
        # The surface sees the sequencing: one row per transition, this lane's
        # own vocabulary is the node name.
        # `generated_at` (microsecond precision, one per call) keeps this
        # unique across repeats of the same node+status -- a run that fails
        # and resumes at `harness_turn` several times hits `resumed`/`failed`
        # at that node every time. Without it every retry after the first
        # collided on the same entry_id and sql-writer's PK dedup silently
        # dropped the row -- confirmed live 2026-09-07: a run with 8
        # `harness_turn` attempts left only one `resumed` surface row.
        ts_suffix = event.generated_at.strftime("%Y%m%dT%H%M%S%f")
        row, corr = bind_correlation(
            AttentionSchemaV1(
                entry_id=f"durable-{run_id}-{node}-{status}-{ts_suffix}",
                process="durable_run",
                correlation_id=event.correlation_id,
                attended_id=run_id,
                attended_label=spec.workflow,
                attention_reason=f"{node}:{status}",
                reason_narrative=f"durable run {run_id} {status} at {node}" + (f", next {next_node}" if next_node else ""),
                narrative_kind="computed",
                predicted_next=next_node,
            )
        )
        if self._bus is not None:
            await self._publish(ATTENTION_SCHEMA_CHANNEL, ATTENTION_SCHEMA_KIND, row, corr)
        logger.info("durable_run_state run=%s node=%s status=%s next=%s resumed_from=%s", run_id, node, status, next_node, event.resumed_from_node)

    # --- execution ----------------------------------------------------------

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    async def start_run(self, request: DurableRunRequestV1) -> None:
        """New run: seed the thread and drive it. Idempotent on run_id -- a
        duplicate request for a thread that already exists is a resume,
        matched against the CHECKPOINT's own workflow (`_peek_workflow`),
        never the new request's declared one -- a request naming a
        different workflow than the thread was actually created under is
        refused outright rather than silently resumed through the wrong
        graph's node/edge schema (review finding, 2026-09-21)."""
        run_id = request.run_id
        if self._claimed(run_id):
            logger.info("durable_run_already_active run=%s", run_id)
            if run_id not in self._active:
                self._asked_again[run_id] = request      # a sweep holds it, and may be ending it: see `resume_unfinished`
            return
        # Claimed before the first await: a sweep that lists this id between the insert and the drive leaves it alone.
        self._claims.add(run_id)
        try:
            await self._start_claimed(request)
        finally:
            self._claims.discard(run_id)
            self._asked_again.pop(run_id, None)      # the same request twice at once is one start

    def _claimed(self, run_id: str) -> bool:
        """Someone in this process drives the run, or is deciding to: one driver per run id."""
        return run_id in self._active or run_id in self._claims

    async def _start_claimed(self, request: DurableRunRequestV1) -> None:
        run_id = request.run_id
        existing_workflow = await self._peek_workflow(run_id)
        if existing_workflow is not None and existing_workflow != request.workflow:
            logger.error(
                "durable_run_workflow_mismatch run=%s checkpoint_workflow=%s request_workflow=%s -- refusing",
                run_id, existing_workflow, request.workflow,
            )
            return
        spec = self._spec_for(request.workflow)
        if spec is None:
            logger.error("durable_run_unknown_workflow run=%s workflow=%s", run_id, request.workflow)
            return
        initial: CuriosityRunState = {
            "run_id": run_id,
            "correlation_id": request.correlation_id,
            "workflow": spec.workflow,
            "brief": request.brief.model_dump(mode="json"),
            "attempt": 0,
            "requested_at": request.requested_at.isoformat(),
        }
        try:
            snapshot = await spec.graph.aget_state(self._config(run_id))
        except Exception as exc:  # noqa: BLE001
            # Not terminal: an earlier start of this id may be saved and listed, and then a sweep still resumes it.
            await self._refused(spec, initial, spec.nodes[0], "run_state_not_read", exc, terminal=False)
            return
        if snapshot and snapshot.values:
            node = pending_node(snapshot, spec.nodes)
            if node is None or snapshot.values.get("admission"):
                return
            logger.info("durable_run_request_for_existing_thread run=%s -> resume", run_id)
            if await self._listed(spec, request, dict(snapshot.values), node, terminal=False):
                self._spawn(spec, run_id, None, resumed_from=node)
            return
        # Insert before the drive: a crash between two saves still leaves this id on the list.
        if await self._listed(spec, request, initial, spec.nodes[0], terminal=True):
            self._spawn(spec, run_id, initial, resumed_from=None)

    async def _listed(self, spec: WorkflowSpec, request: DurableRunRequestV1, state: CuriosityRunState, node: str,
                      *, terminal: bool) -> bool:
        """Put the run on the open-run list. When that fails the run is refused, with a `failed` event: a run nobody
        can find after a restart must not start, and the asker was already told `accepted`."""
        try:
            await self._open_runs.record_start(request.run_id, spec.workflow, request.requested_at)
        except Exception as exc:  # noqa: BLE001
            await self._refused(spec, state, node, "open_run_not_recorded", exc, terminal=terminal)
            return False
        self._abandoned_told.discard(request.run_id)      # a new try: if it is abandoned too, that is said again
        return True

    async def _refused(self, spec: WorkflowSpec, state: CuriosityRunState, node: str, why: str, exc: Exception,
                       *, terminal: bool) -> None:
        logger.error("durable_run_refused run=%s why=%s err=%s", state["run_id"], why, exc)
        await self._emit_state(state, spec=spec, node=node, status="failed", terminal=terminal,
                               detail={"error": f"{why}: {type(exc).__name__}: {exc}"[:500], "node": node})

    async def _mark_if_ended(self, spec: WorkflowSpec, run_id: str) -> None:
        """After the last step was reported. That is not the end while the checkpoint after it is missing (issue #5801):
        the run then stays listed. Never raises: the end was already reported, and an error would report it again."""
        try:
            snap = await spec.graph.aget_state(self._config(run_id))
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable_run_end_not_read run=%s err=%s -- the next sweep retries", run_id, exc)
            return
        if snap and snap.values and pending_node(snap, spec.nodes) is None:
            await self._mark_ended(run_id, snap.values)

    async def _mark_ended(self, run_id: str, values: dict[str, Any]) -> None:
        """Take an ended run off the list. A failed write never raises: the end is in the checkpoint, so the next sweep
        reads it there and marks the row. Raising here reported the end twice and stopped the sweep for every other run."""
        status = values.get("status") if values.get("status") in ("failed", "abandoned") else "completed"
        try:
            await self._open_runs.mark_terminal(run_id, status)
        except Exception as exc:  # noqa: BLE001
            logger.warning("durable_run_end_not_recorded run=%s status=%s err=%s -- the next sweep retries",
                           run_id, status, exc)

    def _spawn(
        self, spec: WorkflowSpec, run_id: str, initial: CuriosityRunState | None, *, resumed_from: str | None
    ) -> None:
        if run_id in self._active:
            # Both callers await something after their own check, so the other one can get here first.
            logger.info("durable_run_already_active run=%s", run_id)
            return
        if resumed_from:
            self._resumed_from[run_id] = resumed_from
        task = asyncio.create_task(self._drive(spec, run_id, initial), name=f"durable-run-{run_id}")
        self._active[run_id] = task
        task.add_done_callback(lambda _t: self._active.pop(run_id, None))

    async def _drive(self, spec: WorkflowSpec, run_id: str, initial: CuriosityRunState | None) -> None:
        config = self._config(run_id)
        graph = spec.graph
        nodes = spec.nodes
        last_state: CuriosityRunState = initial or {}
        ended = False
        try:
            # astream with stream_mode="updates" yields one item per completed
            # node: {node_name: {returned keys}}. The checkpoint for that node
            # is written by the compiled graph before the next node starts: durability="sync". LangGraph's default saves
            # in the background, so after a refused save the later steps still ran, and ran again on the resume.
            async for update in graph.astream(initial, config, stream_mode="updates", durability="sync"):
                for node, delta in (update or {}).items():
                    if node.startswith("__"):
                        continue   # LangGraph's own note, e.g. __metadata__ beside a step applied from saved writes
                    snap = await graph.aget_state(config)
                    last_state = dict(snap.values) if snap and snap.values else last_state
                    if node == nodes[-1]:
                        await self._emit_end(spec, last_state)
                        ended = True
                    else:
                        status = "resumed" if run_id in self._resumed_from else "running"
                        await self._emit_state(last_state, spec=spec, node=node, status=status)
            if not ended:
                snap = await graph.aget_state(config)
                if snap and snap.values and pending_node(snap, nodes) is None:
                    await self._emit_end(spec, dict(snap.values))
            else:
                await self._mark_if_ended(spec, run_id)
        except Exception as exc:  # noqa: BLE001 -- the thread stays resumable at its next node
            snap = None
            try:
                snap = await graph.aget_state(config)
            except Exception:  # noqa: BLE001
                pass
            node = pending_node(snap, nodes)
            if node is None and snap and snap.values:
                # The graph ended and the read after it raised, so the end was not reported yet. Nothing is left to
                # resume; stamping a new attempt here would run a finished run again from its first node.
                logger.warning("durable_run_error_after_end run=%s err=%s", run_id, exc)
                await self._emit_end(spec, dict(snap.values))
                return
            # Only a first node that is still to run gets a new attempt. Not one whose results are saved (it is off
            # `next`), and not a thread that could not be read: "unknown" is not "at the first node".
            stamp = bool(snap and snap.values and snap.next and node == nodes[0])
            node = node or nodes[0]
            state = dict(snap.values) if snap and snap.values else (initial or {"run_id": run_id, "correlation_id": ""})
            if stamp:
                # A failed harness turn cannot record its own attempt (the node
                # raised before returning), so stamp it on the thread as if
                # START had written it: `next` stays harness_turn, the sweep
                # re-issues the turn as attempt+1. Verified against the saver.
                try:
                    attempt = int(state.get("attempt") or 0) + 1
                    await graph.aupdate_state(config, {"attempt": attempt}, as_node=START)
                    state["attempt"] = attempt
                except Exception:  # noqa: BLE001
                    logger.warning("durable_run_attempt_stamp_failed run=%s", run_id, exc_info=True)
            logger.warning("durable_run_node_failed run=%s node=%s err=%s -- resumable", run_id, node, exc)
            await self._emit_state(state, spec=spec, node=node, status="failed", detail=self._failed_detail(spec, node, state, exc))

    async def _emit_end(self, spec: WorkflowSpec, state: CuriosityRunState) -> None:
        """A graph whose last node says it failed (self_sense_eval with no answers) is reported failed; every other
        graph's finish returns "completed"."""
        final = "failed" if state.get("status") == "failed" else "completed"
        await self._emit_state(state, spec=spec, node=spec.nodes[-1], status=final, detail=spec.finish_detail(state),
                               terminal=True)
        await self._mark_if_ended(spec, state["run_id"])

    @staticmethod
    def _failed_detail(spec: WorkflowSpec, node: str, state: dict[str, Any], exc: BaseException) -> dict[str, Any]:
        """`{"error", "node"}` plus `turn_correlation_id` when the workflow
        can name it. A helper that itself raises must not turn a resumable
        failure into a lost state event, so it degrades to the bare shape."""
        detail: dict[str, Any] = {"error": f"{type(exc).__name__}: {exc}"[:500], "node": node}
        if spec.failed_turn_correlation_id is not None:
            try:
                corr = spec.failed_turn_correlation_id(state)
            except Exception:  # noqa: BLE001
                corr = None
            if corr:
                detail["turn_correlation_id"] = corr
        return detail

    # --- resume -------------------------------------------------------------

    async def unfinished_threads(self) -> list[tuple[str, str, datetime | None, str]]:
        """Unfinished unadmitted runs from the short list. Checkpoints open by run id only."""
        async with self._sweep_lock:
            return await self._unfinished_threads()

    async def _unfinished_threads(self) -> list[tuple[str, str, datetime | None, str]]:
        """(thread_id, next_node, checkpoint_ts, workflow) for every open-run row with ``terminal IS NULL``
        whose graph still has a node to get past (``pending_node``)."""
        stats = self._sweep_stats = {"listed": 0, "unfinished": 0}
        started = time.monotonic()
        rows = await self._open_runs.list_unfinished()
        stats["list_ms"] = round((time.monotonic() - started) * 1000)
        stats["listed"] = len(rows)
        out: list[tuple[str, str, datetime | None, str]] = []
        for row in rows:
            thread_id = str(row["run_id"])
            workflow = str(row["workflow"])
            spec = self._spec_for(workflow)
            if spec is None:
                logger.warning("durable_run_resume_unknown_workflow thread=%s workflow=%s -- skipped",
                               thread_id, workflow)
                continue
            snap = await spec.graph.aget_state(self._config(thread_id))
            if snap and snap.values.get("admission"):
                continue  # admission runtime owns these graph interrupts
            node = pending_node(snap, spec.nodes)
            started_at = row.get("started_at")
            ts = started_at if isinstance(started_at, datetime) else None
            if node is None:
                if snap and snap.values:
                    await self._mark_ended(thread_id, snap.values)
                else:
                    # start_run inserted, first save not written yet: still unfinished, at the first node.
                    out.append((thread_id, spec.nodes[0], ts, workflow))
                continue
            out.append((thread_id, node, ts, workflow))
        stats["unfinished"] = len(out)
        return out

    async def _input_of(self, thread_id: str) -> dict[str, Any]:
        """What a run that holds only its input was asked for, so its rows carry its own correlation id."""
        tup = await self._checkpointer.aget_tuple(self._config(thread_id))
        return {"run_id": thread_id, "correlation_id": "", **(_head_values(tup.checkpoint) if tup else {})}

    async def resume_unfinished(self) -> dict[str, int]:
        counts = {"resumed": 0, "abandoned": 0, "active": 0}
        now = datetime.now(timezone.utc)
        self.last_sweep = {}
        threads = await self.unfinished_threads()
        self.last_sweep = dict(self._sweep_stats)   # this sweep's own; a later GET /runs/unfinished starts new ones
        for thread_id, _listed_node, ts, workflow in threads:
            if self._claimed(thread_id):
                counts["active"] += 1
                continue
            # A request for this id that lands while it is picked up waits for the claim. It is started below: a no-op
            # when the run was resumed, and the only way it can run when this sweep ended it.
            self._claims.add(thread_id)
            try:
                outcome = await self._resume_one(thread_id, ts, workflow, now)
            finally:
                self._claims.discard(thread_id)
            if outcome is not None:
                counts[outcome] += 1
            again = self._asked_again.pop(thread_id, None)
            if again is not None:
                await self.start_run(again)
        return counts

    async def _resume_one(self, thread_id: str, ts: datetime | None, workflow: str, now: datetime) -> str | None:
        """Pick up or abandon one claimed run. What it did, as `resume_unfinished` counts it; None: nothing to do."""
        # unfinished_threads() already filters to registered workflows
        # only -- an unresolvable spec here would be a real invariant
        # break, not a routine skip, so it fails loudly rather than a
        # silent `continue` (review finding, 2026-09-21).
        spec = self._spec_for(workflow)
        assert spec is not None, f"unfinished_threads returned an unregistered workflow: {workflow}"
        # Read again: the listing can be minutes old, and a run that ended since has nothing to resume or abandon.
        snap = await spec.graph.aget_state(self._config(thread_id))
        next_node = pending_node(snap, spec.nodes)
        if next_node is None and not (snap and snap.values):
            return await self._abandon_never_saved(spec, thread_id, ts, now)
        if next_node is None:
            await self._mark_ended(thread_id, snap.values)
            return None
        # Issue #5801's shape, named wherever this run is reported: an ordinary resume looks the same otherwise.
        in_the_gap = not (snap and snap.next)
        gap = {"checkpoint_missing": True} if in_the_gap else {}
        only_the_end_unsaved = next_node == spec.nodes[-1] and in_the_gap
        state = dict(snap.values) if snap and snap.values else await self._input_of(thread_id)
        # An unparseable/missing checkpoint timestamp is UNKNOWN age, not
        # zero age -- treating it as brand new disabled the one guard that
        # stops a stale checkpoint from resuming into a different day's
        # material. Unknown is the unsafe case, so it fails toward
        # abandonment (bounded by max_age_hours), never toward a silent
        # immediate resume.
        # A run is as old as its request: every failed first step writes a new checkpoint, so the checkpoint's
        # own time alone would let a first step that always fails be retried with no end.
        asked = _asked_at(state)
        born = min(ts, asked) if ts is not None and asked is not None else ts
        age_h = ((now - born).total_seconds() / 3600.0) if born is not None else float("inf")
        # A run whose last step is done has no work left to do on the wrong day: let it end as what it is. Once
        # per process: an end that still cannot be saved is abandoned like any other old run.
        too_old = age_h > self._settings.max_age_hours
        if too_old and only_the_end_unsaved and thread_id not in self._end_tried:
            self._end_tried.add(thread_id)
            too_old = False
        if too_old:
            if thread_id not in self._abandoned_told:
                await self._emit_state(
                    state, spec=spec, node=next_node, status="abandoned",
                    detail={"age_hours": round(age_h, 1), **gap},
                )
                self._abandoned_told.add(thread_id)
            # Mark terminal so the sweep stops seeing it: drive the thread
            # to END by updating state to a terminal status and clearing next.
            try:
                await spec.graph.aupdate_state(
                    self._config(thread_id), {"status": "abandoned"}, as_node=spec.nodes[-1])
            except Exception as exc:  # noqa: BLE001 -- one run that cannot be marked must not end the sweep for the rest
                logger.warning("durable_run_abandon_unsaved run=%s err=%s", thread_id, exc)
                return None
            self._abandoned_told.discard(thread_id)
            await self._mark_ended(thread_id, {"status": "abandoned"})
            return "abandoned"
        logger.info("durable_run_resume run=%s from=%s age_h=%.1f checkpoint_missing=%s",
                    thread_id, next_node, age_h, in_the_gap)
        # Receipt at the moment of pickup -- a resumed harness_turn takes
        # 10-40 minutes to complete, and the table should say "resumed"
        # before then, not after.
        await self._emit_state(state, spec=spec, node=next_node, status="resumed", resumed_from=next_node,
                               detail=gap)
        self._spawn(spec, thread_id, None, resumed_from=next_node)
        return "resumed"

    async def _abandon_never_saved(self, spec: WorkflowSpec, run_id: str, ts: datetime | None, now: datetime) -> str:
        """Listed, but the process died before the first save. The list holds no brief, so there is nothing to run again:
        driving it raised "no input" at every sweep. It ends here, with a receipt. The asker may send it again."""
        if run_id not in self._abandoned_told:
            age = {"age_hours": round((now - ts).total_seconds() / 3600.0, 1)} if ts is not None else {}
            await self._emit_state({"run_id": run_id, "correlation_id": ""}, spec=spec, node=spec.nodes[0],
                                   status="abandoned", detail={"never_saved": True, **age})
            self._abandoned_told.add(run_id)
        await self._mark_ended(run_id, {"status": "abandoned"})
        return "abandoned"

    async def sweep_forever(self, stop: asyncio.Event) -> None:
        previous_end: dict | None = None
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._settings.resume_sweep_sec)
                break
            except asyncio.TimeoutError:
                pass
            before = self._pool_snapshot()
            started = time.monotonic()
            try:
                counts = await self.resume_unfinished()
                if counts["resumed"] or counts["abandoned"]:
                    logger.info("durable_run_sweep %s", counts)
            except Exception:  # noqa: BLE001
                logger.exception("durable_run_sweep_failed")
            after = self._pool_snapshot()
            logger.info("durable_run_sweep_window %s", {
                **sweep_window(before, after, time.monotonic() - started, previous_end), **self.last_sweep})
            previous_end = after

    def _pool_snapshot(self) -> dict | None:
        if self._pool_stats is None:
            return None
        try:
            return self._pool_stats()
        except Exception:  # noqa: BLE001 -- a counter never fails the sweep
            return None

    @property
    def active_run_ids(self) -> list[str]:
        return sorted(self._active)
