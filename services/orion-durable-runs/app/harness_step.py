"""One durable-run step run as one harness turn: the seam multi-step harness workflows sit on.

Why this module exists: curiosity.investigate and self_sense_eval already run harness turns from a
durable run, over the existing Hub turn RPC (``Runner._run_turn`` -> ``orion:curiosity:turn:request``
-> Hub ``execute_unified_turn`` -> orion-harness-governor's FCC motor). But each graph handles the
turn's outcome its own way: curiosity reads the result back in later nodes, and self_sense_eval
records an empty answer as a valid (empty) measurement. A workflow whose steps are *work* (the
planned ``reminiscence.episode``: five hops, each a harness turn) needs the opposite contract,
written once:

* the step's final text is checkpointed as the step's result (``state["steps"][step_key]``), with
  the turn's correlation id, so the turn is findable in ``cockpit_turn_sighting`` /
  ``harness_turn_trace``;
* a refusal, a timeout, an empty reply or a reply for another turn raises ``HarnessStepFailed``
  (retryable), so the graph's ``failed_attempt`` policy retries it. A step never succeeds with
  ``final_len=0``.

No new channel and no Hub change: the request is the same ``CuriosityTurnRequestV1`` self_sense_eval
sends (explicit ``session_id``, its own ``source_tag``), carrying the run's GPU pool hold, so Hub
fences the hold and the governor dispatches the turn exactly as it does a self_sense_eval question.

HARD CONSTRAINTS of the Hub path today (read before building a workflow on this seam):

* **Lookup gate.** Hub's ``_generate`` defaults ``require_lookup=True`` and ``_turn_result_for``
  never overrides it: a turn with fewer than ``MIN_HARNESS_STEPS`` (3) harness stream steps comes
  back ``no_lookup`` -- a step failure here, retried until the budget is spent. A pure writing step
  (no tool use) will therefore FAIL on this seam. Before such a step uses it, add an optional
  ``require_lookup`` to ``CuriosityTurnRequestV1`` and pass it through Hub (consumer-first: Hub
  deploys before any runner sends it).
* **One claude session per (run, source_tag).** Hub sets ``resume_key=f"{run_id}:{source_tag}"``,
  so a retry resumes the failed attempt's session (intended), and two different steps of one run
  with the same ``source_tag`` share one resumed session too. A multi-step workflow that wants
  separate sessions per step must put the step key in its ``source_tag``.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Awaitable, Callable, Literal

from app.graph import HARNESS_META_DETAIL_KEYS, _gpu_lease, timed_turn
from orion.core.bus.async_service import RpcNoListener
from orion.hub.chat_turn_path import (
    CHAT_PATH_UNREADABLE,
    REFUSED_CLOSED,
    REFUSED_EXPIRED,
    REFUSED_LIVE,
    REFUSED_NO_RUN,
    REFUSED_SESSION,
    REFUSED_UNKNOWN,
    refused_for_no_gpu,
)
from orion.schemas.durable_run import CuriosityTurnRequestV1, CuriosityTurnResultV1
from orion.schemas.thought import TURN_REFUSED_PREFIX

RunTurn = Callable[[CuriosityTurnRequestV1], Awaitable[CuriosityTurnResultV1]]

# Hub is told a turn limit this much shorter than the node's own timer, so a slow turn comes back as
# Hub's timeout result (a step failure, retried) before the durable timer cancels it. Same value
# and reason as self_sense_graph.TURN_REPLY_GRACE_SEC.
TURN_REPLY_GRACE_SEC = 30.0
# What a step result keeps of Hub's success debug dict (``CuriosityInvestigation._generate``).
DEBUG_KEYS = ("elapsed_sec", "fcc_elapsed_sec", "harness_step_count", "harness_grounding_status", "fcc_model_label")
# How much of the step text a state row's detail carries (the checkpoint keeps all of it).
DETAIL_TEXT_CAP = 2000
# The most of a failed turn's unfinished draft kept for the retry (Hub caps it at 8000 already).
PARTIAL_DRAFT_MAX_CHARS = 8000


class HarnessStepFailed(RuntimeError):
    """The harness turn came back without usable text (refusal, timeout, empty, wrong turn).

    A RuntimeError on purpose: ``admitted_graph.is_deterministic`` treats it as retryable, so the
    graph's ``failed_attempt`` policy spends one attempt and retries after backoff.

    ``partial_draft``: Orion's unfinished draft when the harness sent one back with the failed turn
    (Hub's ``debug.partial_draft``), else "". A graph that carries cut-short work hands it to the retry."""

    def __init__(self, message: str, *, partial_draft: str = "") -> None:
        super().__init__(message)
        self.partial_draft = partial_draft


# Turn errors for a turn that never ran. The runner writes the first three when the turn never reached Hub or
# lost it to a restart (runner.py run_turn: "no_bus", and "rpc:<exception class>" for the bus's no-listener
# errors). Hub writes the rest when it refuses a durable chat turn before running it.
TURN_NOT_RUN_ERRORS = frozenset({
    "no_bus", "rpc:RpcNoListener", "rpc:RpcPublishedToNobody",
    CHAT_PATH_UNREADABLE,
})
# Hub's refusals that no retry can change (issue #5683): the message is not this run's to answer, it is closed
# (she pressed Stop, or Orion chose not to answer), or durable chat was switched off.
TURN_REFUSED_FOR_GOOD = frozenset({REFUSED_UNKNOWN, REFUSED_LIVE, REFUSED_SESSION, REFUSED_EXPIRED, REFUSED_CLOSED,
                                    REFUSED_NO_RUN, "chat_durable_disabled"})


class HarnessTurnNotRun(HarnessStepFailed):
    """A HarnessStepFailed whose turn never ran: the error code says the request reached no Hub, or Hub
    refused it before running it (TURN_NOT_RUN_ERRORS). Same retry policy as its base; the class name is
    what run_acts reads to close the run's act with ran=False (#4125). A turn that ran and came back empty, refused, cut short
    or without its receipt stays a plain HarnessStepFailed: that is a real miss."""


class HarnessStepDeclined(HarnessStepFailed):
    """Orion chose not to do this turn. It was asked and answered, so it is not ``HarnessTurnRefused`` (never ran), and
    their no is not asked again (``never_retry``)."""

    never_retry = True


class HarnessTurnNoGpu(HarnessStepFailed):
    """The GPU pool gave a chat turn's model call no card. ``admitted_graph.listener_wait`` reads ``waits_for_gpu``: the
    run waits and runs the turn again without spending an attempt. Only chat turns hold no GPU, so only they get here."""

    waits_for_gpu = True


class HarnessTurnRefused(HarnessTurnNotRun):
    """Hub refused the turn and always will (TURN_REFUSED_FOR_GOOD). ``admitted_graph.is_deterministic`` reads
    ``never_retry``, so the run fails at once instead of taking a GPU again to be refused again."""

    never_retry = True


def harness_step_correlation_id(state: dict[str, Any], step_key: str) -> str:
    """The turn id for ``step_key`` from THIS checkpointed state: a uuid5 over the run, the step,
    and every counter that changes when the turn is replayed (failed attempt, restart fence, a
    fresh hold, a pool take-back). Derivable from the checkpoint alone, so a restarted worker can
    cancel the turn its predecessor left running (``AdmissionRuntime._cancel_harness``); fresh per
    replay, so Hub's ``(run_id, correlation_id)`` result cache never hands a retry a stale answer.
    Same construction as ``self_sense_graph.question_turn_id``."""
    parts = (state.get("run_id"), step_key, int(state.get("attempt") or 0), int(state.get("turn_fence") or 0),
             int(state.get("hold_seq") or 0), int(state.get("hold_takebacks") or 0))
    workflow = str(state.get("workflow") or "durable")
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:harness_step:{workflow}:" + ":".join(map(str, parts))))


async def run_harness_step(
    run_turn: RunTurn,
    state: dict[str, Any],
    *,
    step_key: str,
    prompt: str,
    correlation_id: str,
    timeout_sec: float,
    source_tag: str,
    session_id: str,
    fcc_model_label: str | None = None,
    retrieval_query: str | None = None,
    require_lookup: bool | None = None,
    workdir: str | None = None,
    persist_as: Literal["chat"] | None = None,
    chat_correlation_id: str | None = None,
    chat_mode: Literal["orion", "agent"] | None = None,
    chat_client_meta: dict[str, Any] | None = None,
    chat_attachments: list[Any] | None = None,
    chat_user_id: str | None = None,
    chat_surface_context: dict[str, Any] | None = None,
    chat_utterance_origin: Literal["juniper", "orion"] | None = None,
    chat_turn_origin: str | None = None,
    chat_history_source: str | None = None,
    chat_caller_outside_docker: bool | None = None,
    chat_user_message: str | None = None,
    chat_retry_remains: bool | None = None,
    chat_sent_at: datetime | None = None,
    chat_max_attempts: int | None = None,
) -> dict[str, Any]:
    """Run one harness turn under the run's hold; the step's result record.

    Raises ``HarnessStepFailed`` when the turn has no usable text. Transport exceptions from
    ``run_turn`` propagate unchanged (also retryable)."""
    request = CuriosityTurnRequestV1(
        run_id=state["run_id"],
        correlation_id=correlation_id,
        prompt=prompt,
        fcc_model_label=fcc_model_label,
        timeout_sec=max(1.0, float(timeout_sec)),
        source_tag=source_tag,
        attempt=int(state.get("attempt") or 0) + 1,
        gpu_lease=_gpu_lease(state),
        session_id=session_id,
        retrieval_query=retrieval_query,
        require_lookup=require_lookup,
        workdir=workdir,
        persist_as=persist_as,
        chat_correlation_id=chat_correlation_id,
        chat_mode=chat_mode,
        chat_client_meta=chat_client_meta,
        chat_attachments=chat_attachments,
        chat_user_id=chat_user_id,
        chat_surface_context=chat_surface_context,
        chat_utterance_origin=chat_utterance_origin,
        chat_turn_origin=chat_turn_origin,
        chat_history_source=chat_history_source,
        chat_caller_outside_docker=chat_caller_outside_docker,
        chat_user_message=chat_user_message,
        chat_retry_remains=chat_retry_remains,
        chat_sent_at=chat_sent_at,
        chat_max_attempts=chat_max_attempts,
    )
    result, meta = await timed_turn(run_turn, request)
    if result.run_id != request.run_id or result.correlation_id != request.correlation_id:
        raise HarnessStepFailed(f"harness_step_identity_mismatch:{step_key}")
    text = result.text or ""
    debug = result.debug if isinstance(result.debug, dict) else {}
    if not result.ok or not text.strip():
        failed = HarnessStepFailed
        if not result.ok and result.error in TURN_REFUSED_FOR_GOOD:
            failed = HarnessTurnRefused
        elif not result.ok and str(result.error or "").startswith(TURN_REFUSED_PREFIX):
            failed = HarnessStepDeclined
        elif not result.ok and result.error in TURN_NOT_RUN_ERRORS:
            failed = HarnessTurnNotRun
        elif not result.ok and persist_as == "chat" and refused_for_no_gpu(
                result.error, model_answered=debug.get("model_answered")):
            failed = HarnessTurnNoGpu
        # The runner turns a Hub that vanished mid-reply into this error string. Put the type back on the
        # chain so ``listener_wait`` can re-send it for graphs that opted in; others spend an attempt as before.
        lost = RpcNoListener(result.error) if not result.ok and result.error == "rpc:RpcNoListener" else None
        raise failed(f"harness_step_failed:{step_key}:{str(result.error or 'empty_generation')[:300]}",
                     partial_draft=str(debug.get("partial_draft") or "")[:PARTIAL_DRAFT_MAX_CHARS]) from lost
    return {
        "step_key": step_key,
        "text": text,
        "final_len": len(text),
        "turn_correlation_id": correlation_id,
        "debug": {k: debug[k] for k in DEBUG_KEYS if k in debug},
        **{k: meta[k] for k in HARNESS_META_DETAIL_KEYS if meta.get(k) is not None},
    }


def step_detail(record: dict[str, Any] | None) -> dict[str, Any] | None:
    """A step record bounded for a state row's ``detail`` (the checkpoint keeps the whole text)."""
    if not isinstance(record, dict):
        return None
    text = str(record.get("text") or "")
    return {
        **{k: v for k, v in record.items() if k not in ("text", "debug")},
        "text": text[:DETAIL_TEXT_CAP],
        "text_truncated": len(text) > DETAIL_TEXT_CAP,
    }
