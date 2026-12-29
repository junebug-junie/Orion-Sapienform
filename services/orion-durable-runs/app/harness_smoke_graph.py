"""harness.echo_smoke: one admitted durable run whose one step is one harness turn.

    resource_request -> resource_wait -> harness_step -> finish
                                         harness_step (failed attempt) -> retry_wait -> resource_request
                         harness_step (cut short; consult, intention, round-up) -> retry_wait -> resource_request

The smoke for the durable-run -> harness step seam (``app/harness_step.py``). It proves, on the live
rail, that a durable run can wait for a GPU pool hold, run a step as a harness turn under it, and
checkpoint the turn's final text as the step's result -- with retry/resume intact:

* waiting for the hold is ``resource_wait``'s job and never an attempt;
* a refusal / timeout / empty reply raises ``HarnessStepFailed`` and goes through the shared
  ``failed_attempt`` policy (backoff in ``retry_wait``, then a fresh hold); past
  ``DURABLE_RUNS_RETRY_MAX_ATTEMPTS`` the run fails with the turn's error, never an empty success;
* a pool take-back replays the step without spending an attempt;
* a checkpointed step is never re-run (a restart after it resumes at ``finish``);
* ``retry_cut_short`` (consult.orion_turn, intention.carry, session_roundup.orion_turn): a turn the FCC motor stopped mid-work
  (``orion.harness.cut_short.CUT_SHORT_CODES``) is a failed attempt while a retry will still run. The
  retry does NOT get the cut session back: the motor records its own stop as a finished session
  (``fcc_motor._record_session_end`` -> ``completed``; a context ceiling -> ``ceiling``), so the retry
  starts fresh. What the cut attempt found (its cut-short draft lists it) is kept in ``cut_short_text``
  and handed to the retry in its prompt. The last attempt keeps the honest cut-short text rather than
  failing.

Nothing is persisted beyond the durable-run checkpoint, the admission row and its state rows: no
journal, no memory card, no recall write (the turn runs with Hub's ``no_write``).

Contract: orion/schemas/harness_step_run.py.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, TypedDict

from app.admitted_graph import (
    LOST_IN_FLIGHT, listener_absence,
    AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, failed_attempt, listener_wait,
    replay_if_requeued, resource_nodes, retry_wait_node, retry_would_run, taken_back,
)
from app.graph import attempt_timeout_sec
from app.harness_step import (
    TURN_REPLY_GRACE_SEC, HarnessStepFailed, RunTurn, harness_step_correlation_id, run_harness_step, step_detail,
)
from orion.harness.cut_short import CUT_SHORT_CODES
from orion.hub.chat_turn_path import REFUSED_CLOSED, REFUSED_LIVE
from orion.schemas.consult_turn_run import (
    CONSULT_ORION_TURN_STEP_KEY, CONSULT_ORION_TURN_TAG, ConsultOrionTurnBriefV1,
)
from orion.schemas.intention import (
    INTENTION_CARRY_STEP_KEY, INTENTION_CARRY_TAG, INTENTION_SESSION_ID, IntentionCarryBriefV1,
)
from orion.schemas.orion_pursuit import PURSUIT_SESSION_ID, PURSUIT_TURN_STEP_KEY, PURSUIT_TURN_TAG, PursuitTurnBriefV1
from orion.schemas.session_roundup_run import (
    SESSION_ROUNDUP_STEP_KEY, SESSION_ROUNDUP_TAG, SessionRoundupBriefV1,
)
from orion.schemas.orion_pr_fix_run import (
    ORION_PR_FIX_STEP_KEY, ORION_PR_FIX_TAG, OrionPrFixBriefV1,
)
from orion.schemas.chat_turn_run import (
    CHAT_ORION_TURN_STEP_KEY, CHAT_ORION_TURN_TAG, ChatOrionTurnBriefV1,
)
from orion.schemas.harness_step_run import (
    HARNESS_ECHO_SMOKE_SESSION_ID, HARNESS_ECHO_SMOKE_STEP_KEY, HARNESS_ECHO_SMOKE_TAG, HarnessEchoSmokeBriefV1,
)

logger = logging.getLogger(__name__)


# ``last_error`` of a cut-short attempt starts with this (after the exception type).
CUT_SHORT_ERROR = "harness_step_cut_short"
# The retry starts a fresh session, so the earlier attempts' findings go in its prompt, newest kept
# when they are long.
CUT_SHORT_CARRY_MAX_CHARS = 16000
# A step kept from a failed turn's unfinished draft (carry_drafts, last attempt): Hub reads ``cut_short`` and the label.
CUT_SHORT_LABEL = "[Cut short - not a finished answer.]"
UNFINISHED_DRAFT_CODE = "unfinished_draft"
# chat.orion_turn: a cut-short reply was held back for a retry, and no later attempt's answer came back. This
# record may be the only copy. Not certain: a later attempt's reply can be saved by a Hub that dies before it
# answers. Whoever delivers the run checks for a saved reply first, and saves this one only when there is none.
CUT_SHORT_UNSAVED_CODE = "cut_short_unsaved"
# session_roundup.orion_turn: a turn whose Hub vanished mid-reply (a Hub redeploy) is re-sent at most this many
# times, no attempt spent (admitted_graph.listener_wait, LOST_IN_FLIGHT). Duplicate-safe: nothing leaves Hub
# until Hub applies a COMPLETED run (PR comments are posted only in session_roundup_loop._apply), and the turn
# itself cannot write to GitHub: its Bash hook refuses every GitHub write in round-up turns
# (orion/fcc/mesh_edge_hook.py --gh-read-only, set by orion/harness/runner.py). Issue #4127.
SESSION_ROUNDUP_IN_FLIGHT_RESENDS = 2
# chat.orion_turn: Hub's persist_as="chat" writes are idempotent on chat_correlation_id, so a Hub
# restart mid-reply re-sends the RPC without spending an attempt.
CHAT_IN_FLIGHT_RESENDS = 2
# Slack past the attempt window when a chat step decides, before the turn, whether a cut-short reply
# will be retried: the retry must still fit the deadline when the verdict lands.
CHAT_RETRY_DECISION_SLACK_SEC = 60.0
CUT_SHORT_CONTINUE_NOTE = (
    "Your earlier attempt at this turn was cut short before you finished (time ran out). This is a new "
    "session: you do not have that attempt's tool results. What it found is below. Do not redo checks it "
    "already made; continue from there, and write your finished reply."
)


def carry_cut_short(previous: str | None, text: str, attempt: int, *, how: str = "cut short") -> str:
    """The findings carried to the next attempt: every cut attempt's text, newest last, capped to
    CUT_SHORT_CARRY_MAX_CHARS keeping the start and the newest end. ``how`` names how the attempt ended (a cut-short reply, or an unfinished draft
    the harness sent back with a failed turn)."""
    joined = "\n\n".join(x for x in (previous or "", f"--- Attempt {attempt} ({how}) ---\n{text.strip()}") if x)
    from orion.session_threads.core import keep_ends

    # The start (where the work began, what was planned) and the newest end both survive; the middle goes.
    return keep_ends(joined, CUT_SHORT_CARRY_MAX_CHARS)


def continue_prompt(carried: str, prompt: str) -> str:
    return f"{CUT_SHORT_CONTINUE_NOTE}\n\n{carried}\n\n--- The turn ---\n{prompt}"


def chat_continue_prompt(carried: str, prompt: str) -> str:
    """Hub saved nothing for the cut attempt and Juniper never saw it, so the reply must not lean on it."""
    return (f"{CUT_SHORT_CONTINUE_NOTE} Juniper has not seen any of it: your reply must make sense on its own."
            f"\n\n{carried}\n\n--- The turn ---\n{prompt}")


def roundup_continue_prompt(carried: str, prompt: str) -> str:
    """A round-up retry: the round's prompt as Hub built it, then the earlier attempts' findings INSIDE the round's
    data fence (read back from the prompt), quoted -- Orion's drafts quote session text, which must never read as
    an instruction -- and capped so the prompt stays within the brief's limit."""
    from orion.schemas.session_roundup_run import SESSION_ROUNDUP_PROMPT_MAX_CHARS
    from orion.session_threads import core

    m = core.FENCE_NONCE_RE.search(prompt)
    room = min(CUT_SHORT_CARRY_MAX_CHARS, SESSION_ROUNDUP_PROMPT_MAX_CHARS - len(prompt) - 2000)
    block = core.carried_block([("this round, earlier attempts", carried)], nonce=m.group(1) if m else "",
                               note=core.ATTEMPT_CARRY_NOTE, max_chars=room)
    return f"{prompt}\n{block}" if block else prompt


def cut_short_status(record: dict[str, Any]) -> str | None:
    """The motor's cut-short code for a landed step, else None."""
    status = (record.get("debug") or {}).get("harness_grounding_status")
    return status if status in CUT_SHORT_CODES else None


def kept_cut_short(state: dict[str, Any], step_key: str) -> dict[str, Any] | None:
    """The update that ends a run as completed with its held-back cut-short reply, or None with nothing to keep.
    Used by the graph's ``failed`` node and by the driver's own failure exits, which skip that node."""
    carried = str(state.get("cut_short_text") or "").strip()
    steps = state.get("steps") or {}
    if not carried or step_key in steps:
        return None
    if any(code in str(state.get("last_error") or "") for code in (REFUSED_LIVE, REFUSED_CLOSED)):
        return None    # another reply is saved for this message (issue #5683), or it was stopped or declined: nothing to add
    text = f"{CUT_SHORT_LABEL}\n{carried}"
    record = {"step_key": step_key, "text": text, "final_len": len(text), "debug": {},
              "turn_correlation_id": (state.get("harness_turn_meta") or {}).get("turn_correlation_id"),
              "attempts": int(state.get("attempt") or 0), "cut_short": CUT_SHORT_UNSAVED_CODE}
    return {"steps": {**steps, step_key: record}, "status": "completed"}


class HarnessSmokeState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict[str, Any]
    admission: dict[str, Any]
    requested_at: str
    attempt: int            # failed attempts of the current step; reset when the step lands
    hold_takebacks: int
    no_gpu_waits: int     # chat: turns the GPU pool gave no card, waited out (listener_wait; never an attempt)
    listener_waits: int   # RPCs published to nobody this run waited out (listener_wait; never an attempt)
    lease: dict[str, Any] | None
    hold: dict[str, Any] | None
    hold_seq: int
    turn_fence: int
    status: str
    retry_at: str | None
    retry_node: str | None
    last_error: str | None
    steps: dict[str, dict[str, Any]]    # step_key -> the step's result record (harness_step.py)
    harness_turn_meta: dict[str, Any]   # the last issued turn's identity (failed-run detail, cancel)
    cut_short_text: str | None          # retry_cut_short: what the cut attempts found, for the next prompt
    produced: bool          # graded runs (orion_pr_fix): did the run make its thing? run_acts closes the act on this
    produced_note: str
    head_after: str | None  # orion_pr_fix: the pull request's head commit after the turn
    listener_in_flight_resends: int     # session_roundup: turns whose Hub vanished mid-reply, re-sent (#4127)


def _finish_detail(state: dict[str, Any], *, line: str, step_key: str) -> dict[str, Any]:
    steps = state.get("steps") or {}
    step = steps.get(step_key) or {}
    return {
        "line": line,
        "turn_correlation_id": step.get("turn_correlation_id"),
        "steps": {key: step_detail(record) for key, record in steps.items()},
    }


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    return _finish_detail(state, line="harness_smoke", step_key=HARNESS_ECHO_SMOKE_STEP_KEY)


def consult_turn_finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """consult.orion_turn's finish detail. Hub reads the full text from ``GET /runs/{run_id}``."""
    return _finish_detail(state, line="consult_orion_turn", step_key=CONSULT_ORION_TURN_STEP_KEY)


def intention_carry_finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """intention.carry's finish detail. Hub reads the full reply from ``GET /runs/{run_id}`` (harness_steps)."""
    out = _finish_detail(state, line="intention_carry", step_key=INTENTION_CARRY_STEP_KEY)
    brief = state.get("brief") or {}
    out.update({k: brief.get(k) for k in ("concern_id", "source", "prime_act_id", "route")})
    return out


def pursuit_turn_finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    out = _finish_detail(state, line="pursuit_turn", step_key=PURSUIT_TURN_STEP_KEY)
    brief = state.get("brief") or {}
    out.update({k: brief.get(k) for k in ("pursuit_id", "claim_no")})
    return out


# Slim facts Hub needs to close a project_step without the carry prompt (GET /runs ``carry``).
_CARRY_VIEW_KEYS = (
    "source", "route", "workdir", "quote_ref", "head_before", "head_before_ok", "concern_id", "route_target", "horizon_at",
)


def intention_carry_view(brief: Any) -> dict[str, Any]:
    """The carry brief fields Hub reads: for its notes_only close, and to answer a re-sent order with the run's own route
    and deadline. The prompt stays off this view."""
    if not isinstance(brief, dict):
        return {}
    out: dict[str, Any] = {}
    for key in _CARRY_VIEW_KEYS:
        value = brief.get(key)
        if value not in (None, ""):
            out[key] = value
    return out


def session_roundup_finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """session_roundup.orion_turn's finish detail. Hub reads the full text from ``GET /runs/{run_id}``."""
    out = _finish_detail(state, line="session_roundup", step_key=SESSION_ROUNDUP_STEP_KEY)
    brief = state.get("brief") or {}
    out.update({k: brief.get(k) for k in ("roundup_id", "thread_ids")})
    return out


def orion_pr_fix_finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """orion_pr_fix.orion_turn's finish detail. Hub reads the full text from ``GET /runs/{run_id}``."""
    out = _finish_detail(state, line="orion_pr_fix", step_key=ORION_PR_FIX_STEP_KEY)
    brief = state.get("brief") or {}
    out.update({k: brief.get(k) for k in ("run_id", "thread_id", "pr_number", "branch", "head_before")})
    out.update({k: state.get(k) for k in ("head_after", "produced", "produced_note")})
    return out


def pr_fix_grade(head_of: Any):
    """The grade of a finished fix turn: 1 only when the pull request's head commit moved while it ran. The summary's
    word is never enough (Orion, PR #6041 r1 Q2). ``head_of(pr_number)`` reads GitHub and may block or raise; a head
    nobody could read grades 0, and the note says so. It proves that a commit landed, not who pushed it or that it is right."""
    async def grade(state: dict[str, Any]) -> dict[str, Any]:
        brief = state.get("brief") or {}
        before, after = str(brief.get("head_before") or ""), ""
        try:
            after = str(await asyncio.to_thread(head_of, int(brief["pr_number"])) or "")
        except Exception as exc:  # noqa: BLE001 -- the turn is done; an unread head only leaves the fix unproven
            logger.warning("orion_pr_fix_head_unread run=%s err=%s", state.get("run_id"), type(exc).__name__)
        if not before or not after:
            note = "no proof of a fix: the pull request's head could not be read " + ("after" if before else "before") + " the turn"
        elif before == after:
            note = f"no commit pushed: the pull request's head is still {after[:12]}"
        else:
            note = f"the pull request's head moved {before[:12]} -> {after[:12]}"
        return {"produced": bool(before and after and before != after), "produced_note": note, "head_after": after or None}
    return grade


def chat_turn_finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """chat.orion_turn's finish detail. Carries chat_correlation_id and session_id for Hub delivery."""
    out = _finish_detail(state, line="chat_orion_turn", step_key=CHAT_ORION_TURN_STEP_KEY)
    brief = state.get("brief") or {}
    out.update({k: brief.get(k) for k in ("chat_correlation_id", "session_id")})
    return out


def _smoke_step(brief: HarnessEchoSmokeBriefV1) -> dict[str, Any]:
    return {"prompt": brief.prompt, "source_tag": HARNESS_ECHO_SMOKE_TAG, "session_id": HARNESS_ECHO_SMOKE_SESSION_ID}


def _consult_step(brief: ConsultOrionTurnBriefV1) -> dict[str, Any]:
    # require_lookup=False: Orion may reply to Claude without tool use. The source tag carries the
    # turn so each consult turn has its own resumed session key (harness_step.py constraints).
    return {"prompt": brief.prompt, "source_tag": f"{CONSULT_ORION_TURN_TAG}:t{brief.turn_no}",
            "session_id": brief.session_id, "retrieval_query": brief.retrieval_query, "require_lookup": False}


def _intention_step(brief: IntentionCarryBriefV1) -> dict[str, Any]:
    # Session orion_intention: Prime's hand-back reads it as "intention" and its promises open no concern (loop
    # guard). require_lookup=False: a promise may be kept by writing alone. The prompt already starts with
    # prime_concern:<id> (Hub builds it), so the hand-back settles the concern when the turn completes.
    return {"prompt": brief.prompt, "source_tag": f"{INTENTION_CARRY_TAG}:{brief.concern_id}",
            "session_id": INTENTION_SESSION_ID, "retrieval_query": brief.retrieval_query, "require_lookup": False,
            "workdir": brief.workdir}


def _pursuit_step(brief: PursuitTurnBriefV1) -> dict[str, Any]:
    # The trail goes into the prompt, and the tag says whether it is marked, when the turn has its seat (app/pursuit_turns.py PursuitTurnRunner).
    return {"prompt": brief.prompt, "source_tag": f"{PURSUIT_TURN_TAG}:{brief.pursuit_id}", "session_id": PURSUIT_SESSION_ID,
            "retrieval_query": brief.retrieval_query, "require_lookup": False}


def _session_roundup_step(brief: SessionRoundupBriefV1) -> dict[str, Any]:
    # require_lookup=False: Orion may answer from the specs in the prompt alone (an unmerged spec is not in
    # Orion's checkout, so the prompt carries its text). One session per round, named by Hub.
    return {"prompt": brief.prompt, "source_tag": f"{SESSION_ROUNDUP_TAG}:{brief.roundup_id}",
            "session_id": brief.session_id, "retrieval_query": brief.retrieval_query, "require_lookup": False}


def _orion_pr_fix_step(brief: OrionPrFixBriefV1) -> dict[str, Any]:
    # Fresh session per fix turn (no context rot). source_tag starts with ORION_PR_FIX_TAG, NOT
    # SESSION_ROUNDUP_TAG, so the governor runs with gh_read_only=False behind the safe sandbox wall.
    return {"prompt": brief.prompt, "source_tag": f"{ORION_PR_FIX_TAG}:{brief.run_id}",
            "session_id": brief.session_id, "retrieval_query": brief.retrieval_query, "require_lookup": False}


def _chat_step(brief: ChatOrionTurnBriefV1) -> dict[str, Any]:
    # source_tag="chat" -> Hub sets resume_key=f"{run_id}:chat" = f"chat-{chat_correlation_id}:chat".
    # require_lookup=False: ordinary chat does not require tool lookups. persist_as="chat" runs
    # Hub's full chat persistence keyed on brief.chat_correlation_id (never the per-attempt id).
    return {
        "prompt": brief.message,
        "source_tag": CHAT_ORION_TURN_TAG,
        "session_id": brief.session_id,
        "fcc_model_label": brief.fcc_model_label,
        "require_lookup": False,
        "persist_as": "chat",
        "chat_correlation_id": brief.chat_correlation_id,
        "chat_sent_at": brief.sent_at,
        "chat_mode": brief.mode,
        "chat_client_meta": brief.client_meta,
        "chat_attachments": list(brief.attachments) if brief.attachments else None,
        "chat_user_id": brief.user_id,
        "chat_surface_context": brief.surface_context,
        "chat_utterance_origin": brief.utterance_origin,
        "chat_turn_origin": brief.turn_origin,
        "chat_history_source": brief.chat_history_source,
        "chat_caller_outside_docker": brief.caller_outside_docker,
    }


def build_chat_turn_graph(run_turn: RunTurn, admission: AdmissionDeps, checkpointer: Any):
    """chat.orion_turn: one Juniper Hub chat turn on the shared single-step harness graph.
    Retries failed and cut-short attempts (carrying findings forward while preserving Juniper's
    original message for persistence); re-sends without spending an attempt if Hub restarts mid-reply."""
    return build_single_step_harness_graph(run_turn, admission, checkpointer, step_key=CHAT_ORION_TURN_STEP_KEY,
                                           brief_model=ChatOrionTurnBriefV1, step_args=_chat_step,
                                           retry_cut_short=True, in_flight_resends=CHAT_IN_FLIGHT_RESENDS,
                                           carry_prompt=chat_continue_prompt, keep_cut_on_failure=True)


def build_session_roundup_graph(run_turn: RunTurn, admission: AdmissionDeps, checkpointer: Any):
    """session_roundup.orion_turn: the same one-step graph; the step is Orion's read of the messages coding
    sessions sent (a round every 5 min). A cut-short attempt is retried WITH its findings, as for consults
    (2026-12-01, Juniper: cut-short work is carried forward, never thrown away), and so is a failed attempt
    whose harness sent back an unfinished draft. The last attempt keeps the honest cut-short text; Hub never
    posts it, and points the threads' next round at this run so that round starts from it. A turn whose Hub
    vanished mid-reply (a redeploy) is re-sent without spending an attempt (#4127)."""
    return build_single_step_harness_graph(run_turn, admission, checkpointer, step_key=SESSION_ROUNDUP_STEP_KEY,
                                           brief_model=SessionRoundupBriefV1, step_args=_session_roundup_step,
                                           retry_cut_short=True, in_flight_resends=SESSION_ROUNDUP_IN_FLIGHT_RESENDS,
                                           carry_prompt=roundup_continue_prompt, carry_drafts=True)


def build_orion_pr_fix_graph(run_turn: RunTurn, admission: AdmissionDeps, checkpointer: Any, *, head_of: Any):
    """orion_pr_fix.orion_turn: fresh single-PR turn where Orion fixes their own PR after review.
    Writable turn (git commit/push inside the safe sandbox), so a turn lost mid-reply ends the run (``fail_when_lost``);
    Orion's next review starts the next one. A turn that did not run, or that came back failed, is retried."""
    return build_single_step_harness_graph(run_turn, admission, checkpointer, step_key=ORION_PR_FIX_STEP_KEY,
                                           brief_model=OrionPrFixBriefV1, step_args=_orion_pr_fix_step,
                                           retry_cut_short=False, in_flight_resends=0, grade=pr_fix_grade(head_of),
                                           fail_when_lost=True)


def build_harness_smoke_graph(run_turn: RunTurn, admission: AdmissionDeps, checkpointer: Any):
    return build_single_step_harness_graph(run_turn, admission, checkpointer, step_key=HARNESS_ECHO_SMOKE_STEP_KEY,
                                           brief_model=HarnessEchoSmokeBriefV1, step_args=_smoke_step)


def build_consult_turn_graph(run_turn: RunTurn, admission: AdmissionDeps, checkpointer: Any):
    """consult.orion_turn: the same one-step graph; the step is Orion's consult turn."""
    return build_single_step_harness_graph(run_turn, admission, checkpointer, step_key=CONSULT_ORION_TURN_STEP_KEY,
                                           brief_model=ConsultOrionTurnBriefV1, step_args=_consult_step,
                                           retry_cut_short=True)


def build_intention_carry_graph(run_turn: RunTurn, admission: AdmissionDeps, checkpointer: Any):
    """intention.carry: the same one-step graph; the step is the carry turn of a concern Prime took on.
    A cut-short attempt is retried with its findings, as for consults (a promise is a long-ish piece of work)."""
    return build_single_step_harness_graph(run_turn, admission, checkpointer, step_key=INTENTION_CARRY_STEP_KEY,
                                           brief_model=IntentionCarryBriefV1, step_args=_intention_step,
                                           retry_cut_short=True)


def build_pursuit_turn_graph(run_turn: RunTurn, admission: AdmissionDeps, checkpointer: Any):
    """pursuit.turn: the same one-step graph; the step is the next turn of a pursuit. ``run_turn`` is a PursuitTurnRunner."""
    return build_single_step_harness_graph(run_turn, admission, checkpointer, step_key=PURSUIT_TURN_STEP_KEY, brief_model=PursuitTurnBriefV1,
                                           step_args=_pursuit_step, retry_cut_short=True)


def build_single_step_harness_graph(run_turn: RunTurn, admission: AdmissionDeps, checkpointer: Any, *,
                                    step_key: str, brief_model: Any, step_args: Any, retry_cut_short: bool = False,
                                    in_flight_resends: int = 0, carry_prompt: Any = continue_prompt,
                                    carry_drafts: bool = False, keep_cut_on_failure: bool = False,
                                    grade: Any = None, fail_when_lost: bool = False):
    """One admitted run, one harness turn: the graph harness.echo_smoke and consult.orion_turn share.
    ``step_args(brief)`` gives the turn's prompt, source_tag, session_id and optional
    retrieval_query / require_lookup / workdir. ``retry_cut_short``: see the module docstring.
    ``in_flight_resends`` > 0: the step is duplicate-safe, so a turn whose listener vanished mid-reply is
    re-sent that many times per run without spending an attempt (``admitted_graph.listener_wait``).
    ``carry_prompt(carried, prompt)``: how a retry's prompt carries the earlier attempts' findings.
    ``carry_drafts`` (round-ups): a failed turn's unfinished draft is carried like a cut-short reply, and on the
    last attempt it is kept as the step's cut-short text, so it is carried on to the threads' next round.
    ``keep_cut_on_failure`` (chat): a run that would fail while holding a cut-short reply completes with that
    labelled text instead (attempts spent, take-back limit). The driver's own failure exits (deadline while
    waiting, resume failures) skip the ``failed`` node: ``AdmissionRuntime._fail_run`` does the same there.
    ``grade(state)`` (orion_pr_fix): after the GPU is given back, what a finished run really made, as state fields.
    ``fail_when_lost`` (orion_pr_fix): a turn whose listener vanished mid-reply ends the run. Its harness may still be
    writing, so a retry would be a second writer on the same branch."""
    from langgraph.graph import END, START, StateGraph

    resource_request, resource_wait, after_wait = resource_nodes(admission)
    retry_wait = retry_wait_node(admission)

    async def harness_step(state: HarnessSmokeState) -> dict:
        state = dict(state)
        if step_key in (state.get("steps") or {}):
            return {"status": "running"}    # resumed after the step's checkpoint: never re-run it
        brief = brief_model.model_validate(state["brief"])
        window = attempt_timeout_sec(state, brief.timeout_sec, admission.now())   # the node timer, deadline-clamped
        turn_timeout = max(1.0, window - TURN_REPLY_GRACE_SEC)
        correlation_id = harness_step_correlation_id(state, step_key)
        turn_meta = {"turn_correlation_id": correlation_id, "step_key": step_key}
        args = dict(step_args(brief))
        if retry_cut_short and state.get("cut_short_text"):
            if args.get("persist_as") == "chat" and not args.get("chat_user_message"):
                # Keep Juniper's original message separate so Hub persists what she said rather than
                # the cut-short continuation preamble.
                args["chat_user_message"] = args["prompt"]
            args["prompt"] = carry_prompt(state["cut_short_text"], args["prompt"])

        chat_persist = args.get("persist_as") == "chat"
        if chat_persist:
            # Decided BEFORE the turn and sent with it: Hub saves the reply inside the turn, so it must
            # know then whether a cut-short one is final. The verdict below uses this same answer.
            args["chat_retry_remains"] = retry_cut_short and retry_would_run(
                admission, state, attempt_sec=brief.timeout_sec, after_sec=window + CHAT_RETRY_DECISION_SLACK_SEC)
            args["chat_max_attempts"] = admission.max_attempts

        async def operation(held: dict[str, Any]) -> dict[str, Any]:
            return await run_harness_step(
                run_turn, held, step_key=step_key, correlation_id=correlation_id,
                timeout_sec=turn_timeout, **args)

        try:
            record = await admission.execute({**state, "step_correlation_id": correlation_id}, operation)
        except WorkflowDeadline:
            released = await admission.release(state, "workflow_deadline")
            return {**released, "status": "failed", "last_error": "workflow_deadline", "harness_turn_meta": turn_meta}
        except RunControlPending:
            raise
        except HoldRecalled:
            return {"status": "waiting_resource", "lease": None, "hold": None}
        except HoldLost as exc:   # HoldPreempted too: the pool keeps its place, no attempt spent
            update = await taken_back(admission, state, exc.release_reason, f"{type(exc).__name__}: {exc}",
                                      {"status": "waiting_resource"})
            return {**update, "harness_turn_meta": turn_meta}
        except Exception as exc:  # noqa: BLE001 -- refusal, timeout, empty turn, transport: the shared policy
            if fail_when_lost and (listener_absence(exc) or (None,))[0] == LOST_IN_FLIGHT:
                released = await admission.release(state, "attempt_failed")
                return {**released, "status": "failed", "attempt": int(state.get("attempt") or 0) + 1,
                        "last_error": f"{LOST_IN_FLIGHT}: {type(exc).__name__}: {exc}"[:500], "harness_turn_meta": turn_meta}
            # A failed turn may be the pool's (it took the hold back mid-turn): replay, no attempt.
            replay = await replay_if_requeued(admission, state, {"status": "waiting_resource"}, exc)
            if replay is not None:
                return {**replay, "harness_turn_meta": turn_meta}
            if in_flight_resends > 0:
                parked = await listener_wait(admission, state, exc, waiting={"status": "retrying", "retry_node": None},
                                             extra={"harness_turn_meta": turn_meta}, attempt_sec=brief.timeout_sec,
                                             in_flight_resends=in_flight_resends)
                if parked is not None:
                    return parked
            extra: dict[str, Any] = {"harness_turn_meta": turn_meta}
            draft = str(getattr(exc, "partial_draft", "") or "").strip()
            if carry_drafts and draft:
                # The harness ran out of time and sent its unfinished draft back: carried, never thrown away.
                attempts = int(state.get("attempt") or 0) + 1
                carried = carry_cut_short(state.get("cut_short_text"), draft, attempts, how="unfinished draft")
                if not retry_would_run(admission, state, attempt_sec=brief.timeout_sec):
                    # No retry left: keep it as the step's labelled cut-short text (never an answer; Hub never
                    # posts it and carries it to the threads' next round), rather than a failure that drops it.
                    text = f"{CUT_SHORT_LABEL}\n{carried}"
                    record = {"step_key": step_key, "text": text, "final_len": len(text),
                              "turn_correlation_id": correlation_id, "debug": {}, "attempts": attempts,
                              "cut_short": UNFINISHED_DRAFT_CODE}
                    return {"steps": {**(state.get("steps") or {}), step_key: record}, "harness_turn_meta": turn_meta,
                            "status": "running", "attempt": 0, "retry_at": None, "last_error": None}
                extra["cut_short_text"] = carried
            return await failed_attempt(admission, state, exc, waiting={"status": "retrying", "retry_node": None},
                                        extra=extra, attempt_sec=brief.timeout_sec)
        cut = cut_short_status(record) if retry_cut_short else None
        if cut and (args["chat_retry_remains"] if chat_persist
                    else retry_would_run(admission, state, attempt_sec=brief.timeout_sec)):
            carried = carry_cut_short(state.get("cut_short_text"), record["text"], int(state.get("attempt") or 0) + 1)
            # The pool took the hold back mid-turn: replay, no attempt spent (as on the exception path).
            replay = await replay_if_requeued(admission, state, {"status": "waiting_resource"})
            if replay is not None:
                return {**replay, "harness_turn_meta": turn_meta}
            return await failed_attempt(admission, state, HarnessStepFailed(f"{CUT_SHORT_ERROR}:{step_key}:{cut}"),
                                        waiting={"status": "retrying", "retry_node": None},
                                        extra={"harness_turn_meta": turn_meta, "cut_short_text": carried},
                                        attempt_sec=brief.timeout_sec)
        record["attempts"] = int(state.get("attempt") or 0) + 1
        if cut:
            record["cut_short"] = cut    # the last attempt: kept, labelled, never an empty failure
        return {"steps": {**(state.get("steps") or {}), step_key: record}, "harness_turn_meta": turn_meta,
                "status": "running", "attempt": 0, "retry_at": None, "last_error": None}

    async def finish(state: HarnessSmokeState) -> dict:
        released = await admission.release(dict(state), "completed")
        graded = await grade(dict(state)) if grade is not None else {}
        return {**released, **graded, "status": "completed"}

    async def failed(state: HarnessSmokeState) -> dict:
        released = await admission.release(dict(state), "failed")
        kept = kept_cut_short(dict(state), step_key) if keep_cut_on_failure else None
        return {**released, **(kept or {"status": "failed"})}

    def after_step(state: HarnessSmokeState) -> str:
        status = state.get("status")
        if status == "waiting_resource":
            return "resource_request"
        if status == "retrying":
            return "retry_wait"
        if status == "failed":
            return "failed"
        return "finish"

    g = StateGraph(HarnessSmokeState)
    for name, node in {"resource_request": resource_request, "resource_wait": resource_wait,
                       "harness_step": harness_step, "retry_wait": retry_wait,
                       "finish": finish, "failed": failed}.items():
        g.add_node(name, node)
    g.add_edge(START, "resource_request")
    g.add_conditional_edges("resource_request", lambda s: "failed" if s.get("status") == "failed" else "resource_wait")
    g.add_conditional_edges("resource_wait", after_wait,
                            {"granted": "harness_step", "request": "resource_request", "failed": "failed"})
    g.add_conditional_edges("harness_step", after_step)
    g.add_edge("retry_wait", "resource_request")
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)
