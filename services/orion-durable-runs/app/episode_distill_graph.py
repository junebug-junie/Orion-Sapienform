"""memory.episode_distill: one closed conversation episode -> Orion-voiced memories (SHADOW).

    load_episode -> resource_request -> resource_wait -> distill -> persist -> finish
                                                         distill (failed attempt) -> retry_wait -> resource_request

Spec: docs/superpowers/specs/2026-09-30-memory-episode-redesign-design.md, section 1 (Stage 1).

* ``load_episode`` (no GPU): reads the episode's turns, FULL text, from chat_history_log and the
  candidate referent keys; both are checkpointed, so a resumed run distills exactly what it read.
* ``distill`` runs under ``AdmissionRuntime.execute`` (the hold is heartbeated while the model
  answers) and calls the LLM gateway DIRECTLY on route ``memory_distill`` with the hold's ref
  (``options.gpu_lease``): no cortex-orch hop, because orch's recall step would mix retrieved
  memories into the evidence. An unparseable answer is a failed attempt (bounded, backed off);
  waiting for the hold never is. An answer cut at max_tokens is not retried whole: the conversation is
  split at a turn boundary and each part is asked on its own, on the same hold (``distill_parts``).
  Finished parts are checkpointed when an attempt fails, so the next one asks only for the rest.
* ``supersede_check`` (when a ``link`` step is given; issue #3587) runs after ``distill`` on the same hold,
  with its own time budget: candidates among older live memories, then strict yes/no calls on the
  same route. Its plan is checkpointed in ``supersede``. Any failure there (timeout, lost hold,
  model or index fault) links nothing and never fails the run or spends an attempt. ``persist``
  applies a plan's links only when it says ``apply == "on"`` (issue #3659: no degraded apply, and
  only while the precision eval passes).
* ``persist`` lets the hold go first (no GPU needed), then validates deterministically
  (orion.memory.episode.validate) and writes the shadow tables in one idempotent transaction.
  A crash after the write resumes at ``persist`` and re-writes nothing (deterministic ids).

Nothing here changes live behavior: the tables are read by no consumer except the report.
"""
from __future__ import annotations

import asyncio
import copy
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Iterable, TypedDict

from app.admitted_graph import (
    AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, listener_wait, replay_if_requeued,
    resource_nodes, taken_back,
)
from orion.cognition.model_output import AnswerCutAtMaxTokens
from orion.memory.episode.distill import (
    UNMARKED_TEMPLATE_VERSION,
    merge_answers,
    parse_distillation,
    render_prompt,
    can_split,
    split_point,
    template_prompt_version,
    turns_from_state,
)
from orion.memory.episode.validate import coverage, date_undated, normalize_referent_key, validate_distillation
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.memory_episode import CLOSE_MISSED_TURN, EpisodeDistillBriefV1

LoadFn = Callable[[EpisodeDistillBriefV1], Awaitable[dict[str, Any]]]
"""brief -> {"turns": [turn state dicts], "candidate_referents": [keys]}."""
CallLlmFn = Callable[..., Awaitable[dict[str, Any]]]
"""(prompt, *, brief, run_id, correlation_id, gpu_lease) -> {"text", "usage", "model", "latency_ms"}.
Raises on transport / non-ok / empty text: each is a bounded attempt."""
PersistFn = Callable[..., Awaitable[dict[str, int]]]
"""(**kwargs of orion.memory.episode.store.persist_episode minus pool) -> counts."""

LinkFn = Callable[..., Awaitable[dict[str, Any]]]
"""(ValidationResult, ask, *, episode_id) -> orion.memory.episode.supersede.plan_for_new_rows' dict; ``ask`` is
an async prompt -> answer text on the run's own hold."""

logger = logging.getLogger(__name__)

EPISODE_DISTILL_MIN_ATTEMPTS = 4
# The supersede check: short JSON votes per pair (no thinking, up to supersede.VOTES each), on its
# own node budget. The answer limit is the one the eval gate checks (orion.memory.episode.supersede).
from orion.memory.episode.supersede import CHECK_MAX_TOKENS as SUPERSEDE_CHECK_MAX_TOKENS  # noqa: E402
SUPERSEDE_CHECK_TIMEOUT_SEC = 120.0
SUPERSEDE_NODE_BUDGET_SEC = 300.0
# Cooperative deadline fires this far before the hard net so an in-flight vote can finish and
# plan_for_new_rows can return a partial (Orion PR #4553 r3).
SUPERSEDE_COOPERATIVE_MARGIN_SEC = SUPERSEDE_CHECK_TIMEOUT_SEC + 5.0
# Admission sits above the inner hard net so TimeoutError lands inside plan_for_new_rows.
SUPERSEDE_ADMISSION_GRACE_SEC = 15.0
SUPERSEDE_CHECK_PURPOSE = "memory_supersede_check"


class EpisodeDistillState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict[str, Any]
    admission: dict[str, Any]
    requested_at: str
    attempt: int
    hold_takebacks: int
    listener_waits: int   # RPCs published to nobody this run waited out (listener_wait; never an attempt)
    lease: dict[str, Any] | None
    hold: dict[str, Any] | None
    hold_seq: int
    turn_fence: int
    retry_at: str | None
    retry_node: str | None
    tail_attempts: dict[str, int]
    status: str
    last_error: str | None
    turns: list[dict[str, Any]]
    candidate_referents: list[str]
    loaded_at: str | None
    distill_started_at: str | None
    answer_text: str | None
    # While an answer is being gathered: {"version", "parts": [{"start", "end", "text"?, "usage"?, ...}]}, turn
    # indexes in order, without gaps. None once answer_text holds the whole answer.
    distill_parts: dict[str, Any] | None
    distill_split_at: list[str] | None  # the turn label each later part begins with; empty when it was asked whole
    distill_cut_answers: int | None  # their tokens are in no total: the gateway reports none for a refused answer
    # The version of the template the answer was generated from (stamped at render time). Absent on
    # checkpoints written before this field existed: those were rendered from the unmarked v2 template.
    rendered_prompt_version: str | None
    usage: dict[str, Any]
    model: str | None
    llm_latency_ms: int | None
    persisted: dict[str, int] | None
    # The supersede check's plan (links + counts). Absent on checkpoints from before #3587: no links.
    supersede: dict[str, Any] | None


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    brief = state.get("brief") or {}
    persisted = state.get("persisted") or {}
    return {
        "line": "memory",
        "episode_id": brief.get("episode_id"),
        "turns": len(state.get("turns") or []),
        "memories": persisted.get("memories"),
        "rejections": persisted.get("rejections"),
        "questions": persisted.get("questions"),
        "downgrades": persisted.get("downgrades"),
        **({"superseded": persisted["superseded"]} if "superseded" in persisted else {}),
        "attempts": int(state.get("attempt") or 0),
        # Orion reads this row (substrate_durable_run_state.detail): it is where a split memory can be told from a whole one.
        **({"parts": len(state["distill_split_at"]) + 1, "split_at": state["distill_split_at"],
            "cut_answers": state.get("distill_cut_answers")} if state.get("distill_split_at") else {}),
    }


def failed_split_detail(state: dict[str, Any]) -> dict[str, Any]:
    """For a run that failed after a split: what was answered and then lost with it. {} when it was never split."""
    progress = state.get("distill_parts") or {}
    parts = progress.get("parts") or []
    if len(parts) < 2:
        return {}
    labels = [t["label"] for t in state.get("turns") or []]
    return {"parts": len(parts), "parts_answered": sum("text" in p for p in parts),
            "split_at": [labels[p["start"]] for p in parts[1:]],
            "turns_unanswered": [label for p in parts if "text" not in p for label in labels[p["start"]:p["end"]]],
            "cut_answers": progress.get("cut_answers", 0)}


def _hold_wait_ms(state: dict[str, Any]) -> int | None:
    """Time from the episode loading (just before the hold request) to the distill call starting."""
    try:
        start = datetime.fromisoformat(str(state["loaded_at"]))
        end = datetime.fromisoformat(str(state["distill_started_at"]))
    except (KeyError, TypeError, ValueError):
        return None
    return max(0, int((end - start).total_seconds() * 1000))


def _steps_done(progress: dict[str, Any]) -> int:
    """Splits made plus parts answered: it only grows, up to twice the number of turns, so it bounds the retries."""
    parts = progress.get("parts") or [{}]
    return len(parts) - 1 + sum("text" in p for p in parts)


def _keys_in_use(state: dict[str, Any], parts: list[dict[str, Any]]) -> list[str]:
    """The candidate referent keys, plus the ones the finished parts used: one thing keeps one key across parts."""
    keys = list(state.get("candidate_referents") or [])
    for part in parts:
        answer = parse_distillation(part["text"]) if "text" in part else None
        for item in [*answer.memories, *answer.questions] if answer else []:
            keys.extend(k for k in (normalize_referent_key(r.key) for r in item.referents) if k and k not in keys)
    return keys


def _total(values: Iterable[int | None]) -> int | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def rendered_prompt_version(state: dict[str, Any]) -> str:
    """The template version the stored answer came from. A checkpoint written before the graph
    stamped it was rendered by the unmarked (v2) template; the brief's version is not used, because
    the brief comes from memory-consolidation's image, not the one that rendered the prompt."""
    return str(state.get("rendered_prompt_version") or UNMARKED_TEMPLATE_VERSION)


def validated(state: dict[str, Any]):
    """The deterministic validation of the stored answer (the same call persist makes)."""
    brief = EpisodeDistillBriefV1.model_validate(state["brief"])
    return validate_distillation(parse_distillation(state["answer_text"] or ""), turns_from_state(state["turns"]),
                                 episode_id=brief.episode_id, prompt_version=rendered_prompt_version(state),
                                 known_referents=state.get("candidate_referents") or [])


def build_episode_distill_graph(load: LoadFn, call_llm: CallLlmFn, persist: PersistFn, admission: AdmissionDeps,
                                checkpointer: Any, link: LinkFn | None = None):
    from langgraph.graph import END, START, StateGraph

    resource_request, resource_wait, after_wait = resource_nodes(admission)

    async def load_episode(state: EpisodeDistillState) -> dict:
        brief = EpisodeDistillBriefV1.model_validate(state["brief"])
        loaded = await load(brief)
        turns = list(loaded.get("turns") or [])
        if not turns:
            return {"status": "failed", "last_error": "episode_turns_missing", "turns": []}
        return {"turns": turns, "candidate_referents": list(loaded.get("candidate_referents") or []),
                "loaded_at": admission.now().isoformat(), "status": "running"}

    async def operation(state: dict[str, Any], progress: dict[str, Any]) -> dict[str, Any]:
        """Asks for each part that has no answer yet. ``progress`` is changed in place, so what finished
        survives a failure, a timeout or a lost hold."""
        lease = state["lease"]
        ref = GpuLeaseRefV1.model_validate({k: lease[k] for k in ("lease_id", "generation", "role", "holder")})
        brief = EpisodeDistillBriefV1.model_validate(state["brief"])
        started = admission.now().isoformat()
        rendered_version = template_prompt_version()
        turns = turns_from_state(state["turns"])
        if progress.get("version") != rendered_version:  # new, or the template changed under a waiting run
            progress.clear()
            progress.update(version=rendered_version, parts=[{"start": 0, "end": len(turns)}])
        parts = progress["parts"]
        while (i := next((n for n, p in enumerate(parts) if "text" not in p), None)) is not None:
            start, end = parts[i]["start"], parts[i]["end"]
            prompt = render_prompt(episode_id=brief.episode_id, turns=turns[start:end], whole=turns,
                                   candidate_referents=_keys_in_use(state, parts))
            try:
                answer = await call_llm(prompt, brief=brief, run_id=state["run_id"],
                                        correlation_id=state["correlation_id"], gpu_lease=ref)
                if answer.get("finish_reason") == "length":
                    # The JSON is unfinished, and parsing it would report a misleading
                    # "distill_json_invalid:Expecting ',' delimiter" (12 of 12 calls on one episode, 2026-10-31).
                    raise AnswerCutAtMaxTokens(f"distill_truncated_at_max_tokens:{brief.max_tokens}")
            except AnswerCutAtMaxTokens:
                if not can_split(turns[start:end]):
                    raise  # one message, with what it brought, can not be split: a bounded attempt
                mid = start + split_point(turns[start:end])
                parts[i:i + 1] = [{"start": start, "end": mid}, {"start": mid, "end": end}]
                progress["cut_answers"] = progress.get("cut_answers", 0) + 1
                logger.info("episode_distill_split run=%s turns=%s-%s at=%s parts=%s", state["run_id"], start + 1, end,
                            mid + 1, len(parts))
                continue
            text = str(answer.get("text") or "")
            if not text.strip():
                raise ValueError("empty_generation")
            parse_distillation(text)  # raises -> a bounded attempt; the text is re-parsed in persist
            parts[i] = {"start": start, "end": end, "text": text, "usage": dict(answer.get("usage") or {}),
                        "model": answer.get("model"), "latency_ms": answer.get("latency_ms")}
        return {"answer_text": merge_answers([p["text"] for p in parts]), "rendered_prompt_version": rendered_version,
                "usage": {k: _total(p["usage"].get(k) for p in parts) for k in {k for p in parts for k in p["usage"]}},
                "model": parts[-1]["model"], "llm_latency_ms": _total(p["latency_ms"] for p in parts),
                "distill_started_at": started, "distill_parts": None, "distill_split_at": [turns[p["start"]].label for p in parts[1:]],
                "distill_cut_answers": progress.get("cut_answers", 0),
                "attempt": int(state.get("attempt") or 0) + 1}

    async def check_operation(state: dict[str, Any]) -> dict[str, Any]:
        lease = state["lease"]
        ref = GpuLeaseRefV1.model_validate({k: lease[k] for k in ("lease_id", "generation", "role", "holder")})
        brief = EpisodeDistillBriefV1.model_validate(state["brief"])
        check_brief = brief.model_copy(update={
            "max_tokens": SUPERSEDE_CHECK_MAX_TOKENS,
            "timeout_sec": min(float(brief.timeout_sec), SUPERSEDE_CHECK_TIMEOUT_SEC)})

        async def ask(prompt: str, *, temperature: float = 0.0) -> str:
            # The classifier samples several votes above temperature 0 (self-consistency, #3659).
            answer = await call_llm(prompt, brief=check_brief, run_id=state["run_id"],
                                    correlation_id=state["correlation_id"], gpu_lease=ref,
                                    purpose=SUPERSEDE_CHECK_PURPOSE, temperature=float(temperature))
            return str(answer.get("text") or "")

        # Three clocks (Orion PR #4553 r3): cooperative < hard net < admission.
        coop = max(0.0, SUPERSEDE_NODE_BUDGET_SEC - SUPERSEDE_COOPERATIVE_MARGIN_SEC)
        deadline = time.monotonic() + coop
        async with asyncio.timeout(SUPERSEDE_NODE_BUDGET_SEC):
            return {"supersede": await link(validated(state), ask, episode_id=brief.episode_id,
                                            deadline_mono=deadline)}

    async def distill_node(state: EpisodeDistillState) -> dict:
        # A copy: LangGraph's own state is never changed in place.
        progress = copy.deepcopy(state.get("distill_parts") or {})
        out = await distill_attempt(state, progress)
        return out if "distill_parts" in out else {**out, "distill_parts": progress or None}

    async def distill_attempt(state: EpisodeDistillState, progress: dict[str, Any]) -> dict:
        try:
            result = await admission.execute(dict(state), lambda held: operation(held, progress))
            return {**result, "status": "running", "last_error": None}
        except WorkflowDeadline:
            released = await admission.release(dict(state), "workflow_deadline")
            return {**released, "status": "failed", "last_error": "workflow_deadline"}
        except RunControlPending:
            raise
        except HoldRecalled:
            return {"status": "waiting_resource", "lease": None, "hold": None}
        except HoldLost as exc:
            return await taken_back(admission, dict(state), exc.release_reason, f"{type(exc).__name__}: {exc}",
                                    {"status": "waiting_resource"})
        except Exception as exc:  # noqa: BLE001 -- a real distill attempt failed: bounded re-try
            # The answering service restarting: the call reached nobody. Wait it out, replay, no attempt.
            parked = await listener_wait(admission, dict(state), exc,
                                         waiting={"status": "retrying", "retry_node": None})
            if parked is not None:
                return parked
            replay = await replay_if_requeued(admission, dict(state), {"status": "waiting_resource"})
            if replay is not None:
                return replay
            # All parts share one time budget, so a long conversation can run out of it while getting parts done.
            # Only an attempt that got nowhere counts.
            moved = _steps_done(progress) > _steps_done(state.get("distill_parts") or {})
            attempt = int(state.get("attempt") or 0) + (0 if moved else 1)
            error = f"{type(exc).__name__}: {exc}"[:500]
            if attempt >= max(admission.max_attempts, EPISODE_DISTILL_MIN_ATTEMPTS):
                released = await admission.release(dict(state), "attempt_failed")
                return {**released, "status": "failed", "attempt": attempt, "last_error": error}
            released = await admission.release(dict(state), "attempt_failed", keep_requeued=True)
            delay = min(admission.retry_max_seconds, admission.retry_base_seconds * 2 ** max(0, attempt - 1))
            return {**released, "status": "retrying", "attempt": attempt, "last_error": error,
                    "retry_node": None, "retry_at": (admission.now() + timedelta(seconds=delay)).isoformat()}

    async def supersede_node(state: EpisodeDistillState) -> dict:
        """The supersede check (issue #3587), its own node so the distill answer is already
        checkpointed: a slow, failed, recalled or timed-out check links nothing and never costs an
        attempt or a re-distill. An operator control still stops the run as usual."""
        if link is None or state.get("supersede") is not None:
            return {}
        from orion.memory.episode.supersede import skipped_supersede_plan

        if (state.get("brief") or {}).get("close_reason") == CLOSE_MISSED_TURN:
            return {"supersede": skipped_supersede_plan("late_missed_turn")}
        try:
            return await admission.execute(
                {**dict(state),
                 "node_timeout_sec": SUPERSEDE_NODE_BUDGET_SEC + SUPERSEDE_ADMISSION_GRACE_SEC},
                check_operation)
        except RunControlPending:
            raise
        except Exception as exc:  # noqa: BLE001 -- timeout, lost/recalled hold, model or index fault
            logger.warning("episode_supersede_check_skipped episode_id=%s error=%s",
                           (state.get("brief") or {}).get("episode_id"), type(exc).__name__)
            return {"supersede": skipped_supersede_plan(type(exc).__name__)}

    async def retry_wait(state: EpisodeDistillState) -> dict:
        from langgraph.types import interrupt

        if admission.now() < datetime.fromisoformat(state["retry_at"]):
            interrupt({"reason": "retrying", "until": state["retry_at"]})
        return {"status": "retrying"}

    async def persist_node(state: EpisodeDistillState) -> dict:
        # Neutral reason: GPU work is done; persist outcome is not known yet (Orion PR #4553 r2).
        released = await admission.release(dict(state), "persist")
        brief = EpisodeDistillBriefV1.model_validate(state["brief"])
        turns = turns_from_state(state["turns"])
        prompt_version = rendered_prompt_version(dict(state))
        result = validated(dict(state))
        if brief.close_reason == CLOSE_MISSED_TURN:
            date_undated(result.memories, brief.ended_at)
        # Issue #3659: only a plan that says apply == "on" (clean index, clean answers, passing eval)
        # applies anything; a degraded or pre-#3659 checkpoint applies nothing.
        from orion.memory.episode.supersede import links_to_apply

        plan = state.get("supersede")
        links = links_to_apply(plan)
        counts = await persist(
            episode_id=brief.episode_id, run_id=state["run_id"], result=result, model_route=brief.llm_route,
            model=state.get("model"), prompt_version=prompt_version, usage=state.get("usage") or {},
            llm_latency_ms=state.get("llm_latency_ms"), hold_wait_ms=_hold_wait_ms(dict(state)),
            coverage=coverage(result, turns)["coverage"],
            **({"supersede_links": links} if links else {}),
            **({"supersede_plan": plan} if plan else {}),
        )
        return {**released, "persisted": dict(counts), "status": "running"}

    async def finish(state: EpisodeDistillState) -> dict:
        if state.get("lease") is not None or state.get("hold") is not None:
            released = await admission.release(dict(state), "completed")
            return {**released, "status": "completed"}
        return {"status": "completed"}

    async def failed(state: EpisodeDistillState) -> dict:
        if state.get("lease") is not None or state.get("hold") is not None:
            released = await admission.release(dict(state), "failed")
            return {**released, "status": "failed"}
        return {"status": "failed"}

    g = StateGraph(EpisodeDistillState)
    for name, node in {"load_episode": load_episode, "resource_request": resource_request,
                       "resource_wait": resource_wait, "distill": distill_node, "supersede_check": supersede_node,
                       "retry_wait": retry_wait,
                       "persist": persist_node, "finish": finish, "failed": failed}.items():
        g.add_node(name, node)
    g.add_edge(START, "load_episode")
    g.add_conditional_edges("load_episode", lambda s: "failed" if s.get("status") == "failed" else "resource_request")
    g.add_conditional_edges("resource_request", lambda s: "failed" if s.get("status") == "failed" else "resource_wait")
    g.add_conditional_edges("resource_wait", after_wait,
                            {"granted": "distill", "request": "resource_request", "failed": "failed"})
    g.add_conditional_edges("distill", lambda s: (
        "resource_request" if s.get("status") == "waiting_resource"
        else "retry_wait" if s.get("status") == "retrying"
        else "failed" if s.get("status") == "failed" else "supersede_check"))
    g.add_edge("supersede_check", "persist")
    g.add_edge("retry_wait", "resource_request")
    g.add_edge("persist", "finish")
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)


def base_run_id(episode_id: str) -> str:
    return f"memdistill-{episode_id}"


def request_from_closed_event(event: dict[str, Any], *, settings: Any, now: datetime | None = None,
                              run_id: str | None = None):
    """``memory.episode.closed.v1`` -> the DurableRunRequestV1 that distills it, or None to skip.

    run_id is deterministic per episode, so a re-delivered close event is a duplicate submit the
    admission store refuses, never a second distillation. Skipped (command-only) episodes and
    episodes from a non-direct platform get no run.
    """
    from orion.schemas.durable_run import DurableRunRequestV1
    from orion.schemas.memory_episode import MEMORY_EPISODE_DISTILL_WORKFLOW, MemoryEpisodeClosedV1
    from orion.schemas.resource_admission import ResourceRequirementV1

    closed = MemoryEpisodeClosedV1.model_validate(event)
    if closed.episode_status != "closed" or closed.source_platform or not closed.turn_ids:
        return None
    now = now or datetime.now(timezone.utc)
    route = str(settings.memory_episode_distill_route)
    brief = EpisodeDistillBriefV1(
        episode_id=closed.episode_id,
        source_platform=closed.source_platform,
        turn_ids=list(closed.turn_ids),
        started_at=closed.started_at,
        ended_at=closed.ended_at,
        close_reason=closed.close_reason,
        llm_route=route,
        timeout_sec=float(settings.memory_episode_distill_timeout_sec),
        max_tokens=int(settings.memory_episode_distill_max_tokens),
    )
    return DurableRunRequestV1(
        run_id=run_id or base_run_id(closed.episode_id),
        workflow=MEMORY_EPISODE_DISTILL_WORKFLOW,
        correlation_id=closed.episode_id,
        brief=brief,
        admission=ResourceRequirementV1(
            resource=f"llm.route.{route}",
            preferred_lane=route,
            priority="system",
            # Under DURABLE_RUNS_MAX_AGE_HOURS (24 h): the spec's bound on a distill run.
            deadline_at=now + timedelta(hours=float(settings.memory_episode_distill_deadline_hours)),
        ),
    )
