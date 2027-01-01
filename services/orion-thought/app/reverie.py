"""Reveries that ask: in a quiet stretch, one piece of real material, one question for curiosity.

Spec: docs/superpowers/specs/2026-11-18-reverie-questions-design.md (Patch 1 + Patch 2). Replaces the old
coalition-narration reverie (reverie_narrate, the 4-step chain, refractory, EMA, resonance monitor,
room-camera expectations), which is retired: a loud gauge no longer starts a reverie.

One poll (every ORION_REVERIE_INTERVAL_SEC):

1. **Quiet gate** (``reverie_seeds.quiet_gate``, pure): arousal ``idle`` AND no attention winner for
   ORION_REVERIE_QUIET_MIN_CALM_SEC, one reverie per quiet stretch, ORION_REVERIE_MAX_PER_DAY a day.
   When threads are on and the focus-kind ``offer_status=waiting`` count is at or above
   ORION_REVERIE_WAITING_BACKLOG_MAX, only focus-bound seeds pause (``backlog_waiting``; no model
   call). Pool-bound kinds still mint. Waiting re-offers still run first. With threads off the pause
   does not apply: leftover waiting rows would otherwise block focus-bound questions for good.
2. **Seed** (pure builders over read rows): least recently used kind with material among absence,
   lost bet, far memory, rehearse, body change, contradiction. No material -> no reverie.
3. **Question**: one ``reverie_question`` call on the agent lane (curiosity's lane). The model sees the
   seed and Orion's now (#3499) and nothing else.
4. **Check** (``check_question``, pure): refs must be the seed's; no near-duplicate of an open focus, an
   open self-question or a reverie question of the lapse window; no machinery words. A refusal is stored
   with its reason and routed nowhere.
5. **Persist** one ``reverie_question`` row (this spends the stretch), then **route** an accepted question:
   rehearse/absence/lost_bet/far_memory -> curiosity focus slot; body_change/contradiction -> self-question
   pool (INSERT_HELD_SQL, door held). Then post the question's cites of the now.

The chronicle reads the table as the ``reverie_question`` experience (orion-durable-runs
temporal_self_sources.py); nothing is published on the bus but the focus request.

A refused lane (``ReverieLlmUnavailable``: shed, deadline, outage, timeout) writes no row; the next poll in
the same stretch tries again, and after 3 refusals the stretch is given up (``lane_refused_stretch``).

Patch 3 (app/reverie_threads.py), before the quiet gate on every poll, off with
ORION_REVERIE_THREADS_ENABLED=false:

0a. **Read-back**: fill ``outcome`` for sent questions whose curiosity run ended; record thread statuses.
0b. **Waiting**: a question turned away because the focus slot was full, or because the 24 h focus cap
    was reached, waits; when the slot is free and the cap has room the oldest waiting question is
    offered again. No model call, and the quiet stretch is not spent. A waiting question older than
    the lapse window lapses. An unreadable 24 h count does not route and does not wait.
2'. **Thread first**: when a dig said continue, that thread is the seed (its earlier question, what the dig
    found, what is still open), before the picker rotates kinds.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Sequence
from uuid import uuid4

from orion.cognition.plan_loader import build_plan_for_verb
from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import ServiceRef
from orion.gpu_pool.shed import is_gpu_pool_refusal, shed_reason_from_error
from orion.regulation.arousal_read import read_arousal_async
from orion.reverie.semantic_lift import infra_vocabulary_hit
from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest
from orion.schemas.temporal_self import SEED_CITE_MARK, seed_citing_ref  # noqa: F401 -- SEED_CITE_MARK re-exported
from orion.schemas.reverie import (
    MAX_EXPERIENCE_CITES,
    MAX_REVERIE_NONE_REASON_CHARS,
    MAX_REVERIE_QUESTION_CHARS,
    MAX_REVERIE_WHY_CHARS,
    FOCUS_SEED_KINDS,
    REVERIE_SEED_KINDS,
    SELF_QUESTION_SEED_KINDS,
    ReverieQuestionV1,
    ReverieSeedV1,
)

from .bus_listener import exec_failure_reason, extract_stance_react_payload
from .cortex_client import CortexExecClient
from .reverie_seeds import (
    BODY_CHANGE_LOOKBACK_DAYS,
    FAR_MEMORY_ANCHOR_REST_DAYS,
    MAX_LANE_REFUSALS,
    LivedDoc,
    QuietGateInputs,
    absence_seeds,
    agenda_thread_seeds,
    body_change_seeds,
    contradiction_seeds,
    far_memory_seed,
    is_near_duplicate,
    kinds_by_least_recent,
    lost_bet_seeds,
    open_agenda_threads,
    quiet_gate,
    rehearse_seeds,
)
from .reverie_threads import (
    OFFER_DROPPED,
    OFFER_LAPSED,
    OFFER_SENT,
    OFFER_WAITING,
    ThreadBook,
    ThreadContinuation,
    _aware,
    build_outcome,
    cap_waiting_note,
    is_cap_refusal,
    is_queued_earlier_refusal,
    is_slot_full_refusal,
    pick_reoffer,
    thread_book,
    waiting_note,
)
from .reverie_dice import KIND_WORDS, deal_hand, dice_due, load_nudges, usable_moments
from .rpc_health import fold_bus
from .settings import settings

logger = logging.getLogger("orion-thought.reverie")

VERB = "reverie_question"
# The lane curiosity's runs use (services/orion-hub/scripts/curiosity_investigation.py: route "agent").
REVERIE_LLM_ROUTE = "agent"
# Answer budget for one question (JSON: question <= 300 chars, why <= 200, refs, cites). Live 2026-11-24:
# with the gateway's default 512 and the agent lane thinking by default, all 28 calls ended at exactly 512
# completion tokens, the reasoning ate the budget, and 7 of 8 reveries were stored as `unparseable` (the one
# that worked used 474). Thinking is turned off below, as stance does; this leaves headroom for the JSON.
REVERIE_QUESTION_MAX_TOKENS = 1024
# A dice hand thinks first (trial of 2026-12-25, same model): without thinking the questions were look-ups, or moods
# the card did not show. One call a day, about 40 s. The budget holds the reasoning and the JSON.
REVERIE_DICE_MAX_TOKENS = 8000
FOCUS_RPC_TIMEOUT_SEC = 10.0
FOCUS_INVOCATION_CONTEXT = "reverie"
LIVED_MEMORY_COLLECTION = "orion_lived_memory"
# A code-written cite's citing_ref is "reverie_question:<id>|seed:<seed ref>" (experience_use; the mark and its helpers
# live in orion/schemas/temporal_self.py); a model-made cite's is "reverie_question:<id>".


class ReverieLlmUnavailable(RuntimeError):
    """The question call got no answer: a pool refusal, any non-success plan, a thrown exec RPC error, or a timeout.

    The model was never asked (or never answered), so this says nothing about the seed: no row is written
    and the stretch is not spent (spec "A refused lane does not spend the stretch")."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.shed_reason = shed_reason_from_error(reason)


def _source() -> ServiceRef:
    return ServiceRef(name=settings.service_name, node=settings.node_name, version=settings.service_version)


# Why a poll wrote nothing, counted per process and logged with each skip so the rate is readable from
# the log alone (the retired chain's pattern; Orion checks lane_refused_stretch live).
REVERIE_SKIP_COUNTS: Counter[str] = Counter()


def _count_skip(reason: str, **fields: Any) -> None:
    REVERIE_SKIP_COUNTS[reason] += 1
    extra = " ".join(f"{k}={v}" for k, v in fields.items())
    logger.info("reverie_skipped reason=%s count=%d%s", reason, REVERIE_SKIP_COUNTS[reason],
                f" {extra}" if extra else "")


# Per stretch (keyed by its start): lane refusals so far, and "no seed had material" (so a stretch with
# nothing to think about is not re-read every poll). Bounded: only the last few stretches are kept.
# In memory on purpose: a restart of orion-thought gives the current stretch 3 more tries (and one more
# material read). That is acceptable: restarts are rare and a stretch still writes at most one row.
_STRETCH_REFUSALS: dict[str, int] = {}
_STRETCH_NO_MATERIAL: dict[str, bool] = {}
_STRETCH_NO_HAND: dict[str, bool] = {}  # the dice were due and no hand could be dealt: do not read the deck again
_STRETCH_MEMORY = 8


def _remember(mapping: dict[str, Any], key: str, value: Any) -> None:
    mapping[key] = value
    while len(mapping) > _STRETCH_MEMORY:
        mapping.pop(next(iter(mapping)))


# --- Orion's now (#3499 read-back) -------------------------------------------------------------------


@dataclass(frozen=True)
class NowCue:
    now_block: str = ""
    shown_id: str | None = None
    shown_event_ids: tuple[str, ...] = ()
    reason: str | None = None
    # Shown event id -> the seed refs that row is about, by the server's exact id match (``held_refs``, #3783),
    # mapped back through seed_held_refs. Only these rows can become a seed-grounded cite (check_question).
    seed_refs_by_event: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def seed_held_refs(seed_refs: Sequence[str]) -> dict[str, str]:
    """The refs reverie holds when it reads the now (``held=``), each mapped to the seed ref it stands for. Pure.

    Every seed ref holds itself, and only itself: the server matches it exactly against a row's own ids (event id,
    source ref, correlation id, subject ref, related refs), and its long tail id too (``episode_memory:<uuid>`` matches
    the ``memory_episode`` row of that memory and a dream day that names it). No derived refs: a lost bet's faculty
    (``faculty:<faculty>``) is NOT held, because a status change of that faculty carries no link to the bet's own
    bin and would match any change of the faculty in the server's 24 h window (Orion's review of #4090). No text,
    no word list."""
    out: dict[str, str] = {}
    for raw in seed_refs:
        ref = str(raw or "").strip()
        if ref:
            out.setdefault(ref, ref)
    return out


def seed_refs_by_event(items: Sequence[Any], held_map: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    """Shown event id -> the seed refs it is about, from each item's server-written ``held_refs``, in shown order."""
    out: dict[str, tuple[str, ...]] = {}
    for item in items:
        refs = tuple(dict.fromkeys(held_map[h] for h in (getattr(item, "held_refs", None) or []) if h in held_map))
        if refs:
            out[str(item.event_id)] = refs
    return out


async def build_reverie_now_cue(correlation_id: str, *, run_ref: str, seed_refs: Sequence[str] = ()) -> NowCue:
    """GET /temporal-self/now?organ=reverie (holding the seed's refs, ORION_REVERIE_NOW_HELD_ENABLED), rendered.
    Off, unreachable or slow -> the seed alone, logged ``reverie_now_unavailable``. Never raises."""
    if not settings.reverie_now_enabled:
        return NowCue(reason="disabled")
    try:
        from .temporal_self_cue import REVERIE_ORGAN, fetch_now_bounded, render_now_block

        held_map = seed_held_refs(seed_refs) if settings.reverie_now_held_enabled else {}
        read = await fetch_now_bounded(settings.reverie_now_fetch_timeout_sec, organ=REVERIE_ORGAN,
                                       run_ref=run_ref, correlation_id=correlation_id, held=list(held_map))
        if read.ok and read.now is not None:
            cue = NowCue(now_block=render_now_block(read.now), shown_id=read.now.shown_id,
                         shown_event_ids=tuple(i.event_id for i in read.now.items),
                         seed_refs_by_event=seed_refs_by_event(read.now.items, held_map))
            # One line per read: held=off (ORION_REVERIE_NOW_HELD_ENABLED=false) vs held=<n refs>, and about_seed=0
            # is a held read the server matched nothing for (a miss, readable).
            logger.info("reverie_now corr=%s shown_id=%s items=%d held=%s about_seed=%d", correlation_id,
                        cue.shown_id, len(cue.shown_event_ids), len(held_map) if held_map else "off",
                        len(cue.seed_refs_by_event))
            return cue
        reason = read.reason
    except ImportError as exc:  # this image cannot import the read's own module: a build fault
        reason = f"import_error:{getattr(exc, 'name', None) or type(exc).__name__}"
    except Exception as exc:  # noqa: BLE001 -- a reverie must never fail on this read
        reason = f"error:{type(exc).__name__}"
    # reason: disabled (ORION_REVERIE_NOW_ENABLED=false) | not_found (the server's now is off) | unreachable:<err> /
    # timeout / http_<n> / invalid (the server) | import_error:<module> (this image) | error:<type> (anything else).
    logger.info("reverie_now_unavailable corr=%s reason=%s", correlation_id, reason)
    return NowCue(reason=reason)


async def record_reverie_now_use(cue: NowCue, question: ReverieQuestionV1) -> None:
    """Close the read once the model answered: post the question's cites (possibly none) against the now it was
    shown. Closing moves reverie's cursor past that now (#3498); a read whose model call never ran (a refusal, a
    timeout) is never closed, so the next reverie is offered the same experiences. Never raises."""
    if not cue.shown_id:
        return
    base_ref = f"reverie_question:{question.question_id}"
    model_cites = [c for c in question.cites if c not in question.seed_cites]
    stored = 0
    try:
        from .temporal_self_cue import post_now_use

        # The model's own cites (possibly none) first: this post closes the read.
        result = await post_now_use(cue.shown_id, model_cites, base_ref, settings.reverie_now_fetch_timeout_sec,
                                    correlation_id=question.correlation_id or "")
        if result is None:
            logger.warning("reverie_now_use_failed q=%s err=post_returned_none", question.question_id)
            return
        stored += len(result.get("uses") or [])
        # Code-written cites, one post per seed ref, citing_ref "<ref>|seed:<seed ref>" (the arc-use convention of
        # #4097), so every reader of experience_use can tell them from a cite the model made.
        by_ref: dict[str, list[str]] = {}
        unmapped = 0
        for c in question.seed_cites:
            ref = next((r for r in cue.seed_refs_by_event.get(c, ()) if r in question.refs), None)
            if ref:
                by_ref.setdefault(ref, []).append(c)
            else:
                unmapped += 1
        if unmapped:
            logger.warning("reverie_seed_cites_unmapped q=%s n=%d", question.question_id, unmapped)
        for ref, cites in by_ref.items():
            seeded = await post_now_use(cue.shown_id, cites, seed_citing_ref(base_ref, ref)[:300],
                                        settings.reverie_now_fetch_timeout_sec,
                                        correlation_id=question.correlation_id or "")
            stored += len((seeded or {}).get("uses") or [])
    except Exception as exc:  # noqa: BLE001
        logger.warning("reverie_now_use_failed q=%s err=%s", question.question_id, type(exc).__name__)
        return
    logger.info("reverie_now_use q=%s shown_id=%s cited=%d seed_cites_posted=%d stored=%d", question.question_id,
                cue.shown_id, len(question.cites), sum(len(v) for v in by_ref.values()), stored)


# --- the question call --------------------------------------------------------------------------------


THREAD_PROMPT_CHARS = 600


def build_question_plan_request(
    seed: ReverieSeedV1, *, correlation_id: str, orion_now: str = "", thread: ThreadContinuation | None = None,
) -> PlanExecutionRequest:
    """One ``reverie_question`` call on the agent lane. The context is the seed and the now, and, for a
    continuing thread (Patch 3), the earlier question, what the dig found and what is still open."""
    plan = build_plan_for_verb(VERB, mode="brain")
    context: dict[str, Any] = {
        "seed_kind": seed.kind,
        "seed_material": seed.material,
        "seed_refs": list(seed.refs),
        "seed_evidence": seed.evidence,
        "user_message": None,
        "mode": "reverie",
        # cortex-exec's executor forwards both to the gateway (see bus_listener.build_stance_react_context).
        "chat_template_kwargs": {"enable_thinking": seed.kind == "dice"},
        "max_tokens": REVERIE_DICE_MAX_TOKENS if seed.kind == "dice" else REVERIE_QUESTION_MAX_TOKENS,
    }
    if seed.kind != "dice":   # the dice canary (reverie_dice.py, 14 days) keeps the request it was tried with
        context["structured_output_method"] = "json_object_only"
    if orion_now:
        context["orion_now"] = orion_now
    if thread is not None:
        context["thread_earlier_question"] = thread.earlier_question[:THREAD_PROMPT_CHARS]
        context["thread_dig_found"] = thread.dig_found[:THREAD_PROMPT_CHARS]
        context["thread_still_open"] = thread.still_open[:THREAD_PROMPT_CHARS]
    return PlanExecutionRequest(
        plan=plan,
        args=PlanExecutionArgs(
            request_id=correlation_id,
            trigger_source=settings.service_name,
            extra={"llm_route": REVERIE_LLM_ROUTE, "execution_lane": "agent", "mode": "reverie"},
        ),
        context=context,
    )


def parse_model_answer(raw: Any) -> dict[str, Any] | None:
    """The model's JSON object, or None when it is not one (text around the object is ignored)."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    s = " ".join(value.split())
    return s if s and s.lower() not in {"null", "none", "n/a"} else None


def check_question(
    answer: Mapping[str, Any] | None,
    *,
    seed: ReverieSeedV1,
    now_event_ids: Sequence[str] = (),
    open_texts: Sequence[str] | None,
    now_seed_refs: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Code's check of the model's answer (pure). Returns the ReverieQuestionV1 fields it decides:
    question, why, refs, cites, seed_cites, none_reason, refused_reason, refused_detail.

    ``open_texts`` is required: the open questions the duplicate check compares against (an empty list means
    "read, none open"); None means they could not be read, and a question is refused ``open_texts_unreadable``.

    Cites are of two grounded kinds, both only ever ids the now showed: ids the model named, and (for an ACCEPTED
    question only) the shown rows the server matched to one of the question's refs by exact id (``now_seed_refs``:
    shown event id -> seed refs, NowCue.seed_refs_by_event). The question grew from that material, so it grew from
    the experience the material is. A seed ref the question does not name cites nothing; no accepted question, no
    seed-grounded cite. The model's own cites first, then code's, at most MAX_EXPERIENCE_CITES: a cite the model
    made is never pushed out by one code wrote (#4090 review round 2); a code cite the cap drops is logged.
    ``seed_cites`` names the cites code wrote that the model did not name itself (stored on the row and posted with a
    ``|seed:`` citing_ref).

    Refusals, in order: unparseable; too_long; no_refs / ref_not_in_seed; machinery_words (the structural
    vocabulary check orion/reverie/semantic_lift.py infra_vocabulary_hit); near_duplicate (word-set Jaccard
    >= 0.6 against any open text). A refused question keeps its (clipped) text so the refusal is readable."""
    out: dict[str, Any] = {"question": None, "why": None, "refs": [], "cites": [], "seed_cites": [],
                           "none_reason": None, "refused_reason": None, "refused_detail": None}
    if answer is None:
        out["refused_reason"] = "unparseable"
        return out
    from .temporal_self_cue import shown_cites

    raw_cites = answer.get("cites")
    out["cites"] = shown_cites([str(c) for c in raw_cites] if isinstance(raw_cites, list) else [],
                               list(now_event_ids), cap=MAX_EXPERIENCE_CITES) if now_event_ids else []
    question, why = _text(answer.get("question")), _text(answer.get("why"))
    none_reason = _text(answer.get("none_reason"))
    if question is None:
        if none_reason is None:
            out["refused_reason"], out["refused_detail"] = "unparseable", "neither a question nor a none_reason"
        else:
            out["none_reason"] = none_reason[:MAX_REVERIE_NONE_REASON_CHARS]
        return out
    out["question"] = question[:MAX_REVERIE_QUESTION_CHARS]
    out["why"] = why[:MAX_REVERIE_WHY_CHARS] if why else None
    raw_refs = answer.get("refs")
    refs = [str(r).strip() for r in raw_refs if str(r).strip()] if isinstance(raw_refs, list) else []
    if len(question) > MAX_REVERIE_QUESTION_CHARS or (why and len(why) > MAX_REVERIE_WHY_CHARS):
        out["refused_reason"] = "too_long"
        out["refused_detail"] = f"question {len(question)} chars, why {len(why or '')} chars"
        return out
    if not refs:
        out["refused_reason"] = "no_refs"
        return out
    stray = [r for r in refs if r not in seed.refs]
    if stray:
        out["refused_reason"], out["refused_detail"] = "ref_not_in_seed", ", ".join(stray)[:300]
        return out
    out["refs"] = list(dict.fromkeys(refs))
    if infra_vocabulary_hit(f"{question} {why or ''}"):
        out["refused_reason"] = "machinery_words"
        return out
    if open_texts is None:
        out["refused_reason"], out["refused_detail"] = "open_texts_unreadable", "duplicate check could not run"
        return out
    dup = next((t for t in open_texts if is_near_duplicate(question, t)), None)
    if dup is not None:
        out["refused_reason"], out["refused_detail"] = "near_duplicate", dup[:300]
        return out
    # Accepted: the question grew from its named refs, so it cites the shown rows about them.
    model_cites = list(out["cites"])
    grounded = [c for c in seed_grounded_cites(out["refs"], now_seed_refs or {}, now_event_ids) if c not in model_cites]
    out["cites"] = merge_cites(model_cites, grounded)
    out["seed_cites"] = [c for c in out["cites"] if c not in model_cites]
    dropped = [c for c in grounded if c not in out["cites"]]
    if dropped:
        logger.info("reverie_seed_cites_capped kept_model=%d kept_seed=%d dropped_seed=%s", len(model_cites),
                    len(out["seed_cites"]), ",".join(dropped)[:300])
    return out


def seed_grounded_cites(question_refs: Sequence[str], now_seed_refs: Mapping[str, Sequence[str]],
                        shown_event_ids: Sequence[str]) -> list[str]:
    """Shown event ids the server matched to a seed ref the question names, in shown order. Pure."""
    named = set(question_refs)
    shown = set(shown_event_ids)
    return [eid for eid, srefs in now_seed_refs.items() if eid in shown and named.intersection(srefs)]


def merge_cites(first: Sequence[str], then: Sequence[str]) -> list[str]:
    return list(dict.fromkeys([*first, *then]))[:MAX_EXPERIENCE_CITES]


async def ask_model(
    bus: OrionBusAsync, seed: ReverieSeedV1, *, correlation_id: str, orion_now: str,
    client: CortexExecClient | None = None, thread: ThreadContinuation | None = None,
) -> tuple[Any, str | None]:
    """(raw payload, model_id). Raises ReverieLlmUnavailable on a lane refusal or a timeout."""
    client = client or CortexExecClient(bus, request_channel=settings.channel_cortex_exec_request)
    request = build_question_plan_request(seed, correlation_id=correlation_id, orion_now=orion_now, thread=thread)
    try:
        result = await client.execute_plan(source=_source(), req=request, correlation_id=correlation_id,
                                           timeout_sec=settings.stance_react_timeout_sec)
    except asyncio.TimeoutError as exc:
        raise ReverieLlmUnavailable("timeout") from exc
    except RuntimeError as exc:  # cortex_client: "Exec RPC failed: ..." / non-dict payload
        raise ReverieLlmUnavailable(f"exec_rpc:{str(exc)[:160]}") from exc
    ok = isinstance(result, dict) and result.get("status") == "success"
    if not ok:
        # Any plan that did not succeed is "the model never answered", not an answer: a pool refusal, a
        # gateway capacity reject, an upstream 500, a failed step. None of them spends the stretch; each
        # counts toward the 3 refusals (review of #3814). Pool refusals keep their shed reason.
        failure = exec_failure_reason(result) if isinstance(result, dict) else None
        reason = failure or f"exec_status:{(result or {}).get('status') if isinstance(result, dict) else 'none'}"
        raise ReverieLlmUnavailable(reason if is_gpu_pool_refusal(reason) or reason.startswith("exec_") else
                                    f"exec_failed:{reason}"[:300])
    payload = extract_stance_react_payload(result)
    model_id = None
    if isinstance(payload, dict) and payload.get("model_id"):
        model_id = str(payload["model_id"])
    return payload, model_id


# --- routing ------------------------------------------------------------------------------------------


def focus_why(question: ReverieQuestionV1) -> str:
    """The focus row's why: the reverie's own why plus when and where the question came from (seed and refs),
    so the run can see its age and open the material. Depends only on stored fields (including created_at), so
    a fresh offer and every re-offer send identical words. Bounded by the focus tool's text cap."""
    from orion.schemas.introspect import FOCUS_TEXT_CAP

    base = question.why or "a question from a quiet reverie"
    asked = _aware(question.created_at)
    asked_part = f"asked {asked.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC; " if asked is not None else ""
    tail = (
        f" (reverie {question.seed_kind}; {asked_part}"
        f"reverie_question:{question.question_id}; refs: {', '.join(question.refs)})"
    )
    return (base + tail)[:FOCUS_TEXT_CAP]


async def route_to_focus(bus: OrionBusAsync, question: ReverieQuestionV1) -> tuple[str, str]:
    """Ask Hub to queue the question as a curiosity focus: origin self, keep_pending (never replaces a
    pending focus), Hub's own daily cap. Returns (routed_to, note). Never raises."""
    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.introspect.transport import (
        QUEUE_CURIOSITY_FOCUS_REQUEST_CHANNEL,
        REQUEST_KIND,
        RESULT_KIND,
        RESULT_PREFIX,
    )
    from orion.schemas.introspect import (
        IntrospectRequestV1,
        IntrospectResultV1,
        IntrospectToolBindingV1,
        QueueCuriosityFocusArguments,
    )

    corr = uuid4()
    reply = f"{RESULT_PREFIX}{corr}"
    try:
        args = QueueCuriosityFocusArguments(question=question.question or "", why=focus_why(question),
                                            origin="self").model_dump(mode="json")
        args.pop("refs", None)  # reverie refs are not orion/refs.py kinds; they ride in the why
        request = IntrospectRequestV1(
            operation="queue_curiosity_focus",
            binding=IntrospectToolBindingV1(invocation_context=FOCUS_INVOCATION_CONTEXT,
                                            parent_run_id=question.question_id,
                                            parent_trace_id=f"reverie:{question.question_id}",
                                            memory_allowed=False),
            args=args,
        )
        raw = await bus.rpc_request(
            QUEUE_CURIOSITY_FOCUS_REQUEST_CHANNEL,
            BaseEnvelope(kind=REQUEST_KIND, correlation_id=corr, reply_to=reply, source=_source(),
                         payload=request.model_dump(mode="json")),
            reply_channel=reply, timeout_sec=FOCUS_RPC_TIMEOUT_SEC,
        )
        decoded = bus.codec.decode(raw.get("data"))
        if not decoded.ok or decoded.envelope.kind != RESULT_KIND:
            return "none", "focus: malformed reply (answer unknown)"
        result = IntrospectResultV1.model_validate(decoded.envelope.payload)
    except Exception as exc:  # noqa: BLE001
        return "none", f"focus: no answer ({type(exc).__name__}; answer unknown)"
    if result.ok and result.items:
        return f"focus:{result.items[0].id}", "queued"
    return "none", f"focus refused: {(result.error or 'refused')[:240]}"


def self_question_id_for(question: ReverieQuestionV1) -> str:
    """Deterministic pool id per reverie question (door INSERT ignores conflicts). Cap 120 chars."""
    import hashlib
    import re

    kind = question.seed_kind
    family = "anatomy" if kind == "body_change" else "lived"
    slug = re.sub(r"[^A-Za-z0-9_.:-]+", "_", (question.refs[0] if question.refs else question.question_id))[:60]
    qid = f"{family}.reverie.{kind}.{slug}"
    if len(qid) <= 120:
        return qid
    digest = hashlib.sha1(qid.encode("utf-8")).hexdigest()[:12]
    return f"{qid[:107]}.{digest}"


async def route_to_self_question(question: ReverieQuestionV1) -> tuple[str, str]:
    """Mint into curiosity_self_questions (held at the door). Returns (routed_to, note). Never raises.

    ``minted`` -> ``self_question:<id>`` and the caller may stamp ``offer_status=sent``.
    ``already`` / ``failed`` -> ``none`` so a duplicate does not re-stamp sent or the day letter.
    """
    from . import store

    qid = self_question_id_for(question)
    family = "anatomy" if question.seed_kind == "body_change" else "lived"
    text = (question.question or "").strip()
    if not text:
        return "none", "self_question: empty text"
    outcome = await asyncio.to_thread(store.mint_reverie_self_question, qid, text, family)
    if outcome == "minted":
        return f"self_question:{qid}", "minted"
    if outcome == "already":
        return "none", f"self_question: already ({qid})"
    return "none", "self_question: mint failed"


# --- one poll -----------------------------------------------------------------------------------------

SeedReader = Callable[[set[str]], Awaitable[list[ReverieSeedV1]]]


@dataclass
class ReverieDeps:
    """Every read and write a poll makes, injectable for tests."""

    read_arousal: Callable[[], Awaitable[str | None]]
    gate_rows: Callable[[], Awaitable[dict[str, Any]]]
    seed_state: Callable[[], Awaitable[dict[str, Any]]]
    seed_readers: Mapping[str, SeedReader]
    open_texts: Callable[[], Awaitable[list[str]]]
    now_cue: Callable[[str, str, Sequence[str]], Awaitable[NowCue]]
    # (correlation_id, run_ref, seed refs) -> the now read, holding the seed's refs
    # (seed, correlation_id, now_block, thread continuation or None)
    ask: Callable[[ReverieSeedV1, str, str, ThreadContinuation | None], Awaitable[tuple[Any, str | None]]]
    persist: Callable[[ReverieQuestionV1], Awaitable[bool]]
    focus_routes_24h: Callable[[], Awaitable[int]]
    route: Callable[[ReverieQuestionV1], Awaitable[tuple[str, str]]]
    # (question_id, routed_to, route_note, offer_status)
    update_route: Callable[[str, str, str | None, str | None], Awaitable[bool]]
    record_use: Callable[[NowCue, ReverieQuestionV1], Awaitable[None]]
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    # Patch 3 (app/reverie_threads.py). The defaults read and write nothing: Patch 3 off.
    sweep_waiting: Callable[[], Awaitable[dict[str, int]]] = lambda: _const({})
    waiting: Callable[[], Awaitable[list[dict[str, Any]]]] = lambda: _const([])
    slot_pending: Callable[[], Awaitable[bool]] = lambda: _const(True)
    reoffer_open_texts: Callable[[str], Awaitable[list[str]]] = lambda qid: _const([])
    reconcile_rows: Callable[[], Awaitable[list[dict[str, Any]]]] = lambda: _const([])
    write_outcome: Callable[[str, dict[str, Any]], Awaitable[bool]] = lambda qid, o: _const(False)
    thread_rows: Callable[[], Awaitable[tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]]] = (
        lambda: _const(([], {})))
    write_threads: Callable[[list[Any]], Awaitable[int]] = lambda statuses: _const(0)
    last_was_continuation: Callable[[], Awaitable[bool]] = lambda: _const(False)
    threads_enabled: bool = False
    # The dice canary's own history (app/reverie_dice.py). The default deals nothing.
    dice_state: Callable[[], Awaitable[dict[str, Any]]] = lambda: _const({})


async def _const(value: Any) -> Any:
    return value


async def pick_seed_lazily(
    order: Sequence[str], readers: Mapping[str, SeedReader], spent_refs: set[str],
) -> ReverieSeedV1 | None:
    """The first seed of the first kind in ``order`` with material. A kind's reader runs only when every kind
    before it came back empty (far memory reads the whole Chroma index). A reader that fails is a
    kind with no material this time, logged."""
    for kind in order:
        reader = readers.get(kind)
        if reader is None:
            continue
        try:
            seeds = await reader(spent_refs)
        except Exception as exc:  # noqa: BLE001 -- one unreadable source never blocks the others
            logger.warning("reverie_seed_read_failed kind=%s err=%s: %s", kind, type(exc).__name__, exc)
            continue
        if seeds:
            return seeds[0]
    return None


async def run_reverie_once(deps: ReverieDeps) -> ReverieQuestionV1 | None:
    """One poll of the quiet gate and, when it is open, one reverie. Returns the stored question row (a
    question, a none_reason or a refusal), or None when nothing was written. Never raises."""
    try:
        return await _run(deps)
    except Exception:
        logger.exception("reverie poll failed")
        return None


# --- Patch 3: read-back, waiting questions, threads ----------------------------------------------------

# A waiting question Hub refused again for any reason but a full slot is not retried for this long.
REOFFER_RETRY_SEC = 900.0
_REOFFER_TRIED: dict[str, datetime] = {}
# The adopt sweep (rows Hub refused before Patch 3) runs once per process start, not every poll.
_SWEEP_DONE: list[bool] = [False]


async def reconcile_outcomes(deps: ReverieDeps) -> int:
    """Fill ``outcome`` for every sent question whose curiosity run ended. Returns how many. Never raises."""
    try:
        rows = await deps.reconcile_rows()
    except Exception as exc:  # noqa: BLE001
        _count_skip("reconcile_unreadable", err=type(exc).__name__)
        return 0
    now, written = deps.now(), 0
    for row in rows:
        outcome = build_outcome(row, now=now)
        if outcome is None:
            continue
        if await deps.write_outcome(str(row["question_id"]), outcome):
            written += 1
            logger.info("reverie_outcome q=%s dug=%s focus=%s run=%s continue_line=%s register=%s",
                        row["question_id"], outcome.get("dug"), outcome.get("focus_status"),
                        outcome.get("run_id"), outcome.get("continue_line"), outcome.get("finding"))
    return written


async def read_threads(deps: ReverieDeps) -> ThreadBook:
    """Thread statuses (changed ones written) and the continuation to offer first. Never raises."""
    try:
        rows, stored = await deps.thread_rows()
        book = thread_book(rows, stored, now=deps.now(),
                           lapse=timedelta(days=float(settings.reverie_thread_lapse_days)),
                           max_digs=int(settings.reverie_thread_max_digs))
    except Exception as exc:  # noqa: BLE001
        _count_skip("threads_unreadable", err=type(exc).__name__)
        return ThreadBook()
    if book.statuses:
        try:
            await deps.write_threads(book.statuses)
            for t in book.statuses:
                logger.info("reverie_thread thread=%s status=%s reason=%s last_q=%s", t.thread_id, t.status,
                            t.reason or "-", t.last_question_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("reverie_thread_write_failed err=%s", type(exc).__name__)
    return book


def _question_from_row(row: Mapping[str, Any]) -> ReverieQuestionV1:
    """A waiting row (store.WAITING_SQL) as the question the focus route sends."""
    return ReverieQuestionV1(
        question_id=str(row["question_id"]), thread_id=str(row["thread_id"]), thread_key=str(row["thread_key"]),
        seed_kind=row["seed_kind"], seed_refs=list(row.get("seed_refs") or []),
        seed_material=str(row.get("seed_material") or ""), question=row.get("question"), why=row.get("why"),
        refs=list(row.get("refs") or []), cites=list(row.get("cites") or []),
        correlation_id=row.get("correlation_id"), model_id=row.get("model_id"),
        created_at=_aware(row.get("created_at")) or datetime.now(timezone.utc),
    )


async def reoffer_waiting(deps: ReverieDeps) -> ReverieQuestionV1 | None:
    """Offer the oldest waiting question again when the focus slot is free. No model call; the quiet
    stretch is not spent. Returns the question when it reached the slot (or was dropped), else None."""
    try:
        if not _SWEEP_DONE[0]:
            swept = await deps.sweep_waiting()
            _SWEEP_DONE[0] = True
            if swept.get("adopted"):
                logger.info("reverie_waiting_adopted n=%d", swept["adopted"])
        waiting = await deps.waiting()
    except Exception as exc:  # noqa: BLE001
        _count_skip("waiting_unreadable", err=type(exc).__name__)
        return None
    now = deps.now()
    lapse_days = float(settings.reverie_thread_lapse_days)
    fresh = []
    for w in waiting:
        created = _aware(w.get("created_at"))
        if created is not None and now - created > timedelta(days=lapse_days):
            note = f"lapsed: waited {lapse_days:g} days to be offered again"
            await deps.update_route(str(w["question_id"]), "none", note, OFFER_LAPSED)
            logger.info("reverie_waiting_lapsed q=%s", w["question_id"])
        else:
            fresh.append(w)
    waiting = fresh
    if not waiting:
        return None
    ready = [w for w in waiting if (now - _REOFFER_TRIED.get(str(w["question_id"]), datetime.min.replace(
        tzinfo=timezone.utc))).total_seconds() >= REOFFER_RETRY_SEC]
    cap = int(settings.reverie_focus_max_per_day)
    try:
        slot_pending = await deps.slot_pending() if ready else True
        routed = await deps.focus_routes_24h() if ready and not slot_pending else 0
    except Exception as exc:  # noqa: BLE001 -- an unknown slot or count does not route: the cap must hold
        _count_skip("reoffer_unreadable", err=type(exc).__name__)
        return None
    decision = pick_reoffer(ready, slot_pending=slot_pending, routed_24h=routed, cap=cap)
    if decision.question_id is None:
        if ready:
            _count_skip(f"reoffer_{decision.reason}", waiting=len(waiting))
        return None
    row = next(w for w in ready if str(w["question_id"]) == decision.question_id)
    question = _question_from_row(row)
    try:
        open_texts = await deps.reoffer_open_texts(question.question_id)
    except Exception as exc:  # noqa: BLE001 -- unchecked is not offered
        _count_skip("reoffer_open_texts_unreadable", err=type(exc).__name__)
        return None
    dup = next((t for t in open_texts if is_near_duplicate(question.question or "", t)), None)
    if dup is not None:
        note = f"re-offer refused: near_duplicate of an open question: {dup[:200]}"
        await deps.update_route(question.question_id, "none", note, OFFER_DROPPED)
        logger.info("reverie_reoffer q=%s dropped=near_duplicate", question.question_id)
        return question.model_copy(update={"routed_to": "none", "route_note": note})
    _remember(_REOFFER_TRIED, question.question_id, now)
    routed_to, note = await deps.route(question)
    if routed_to.startswith("focus:"):
        note = f"queued (re-offered; waited since {question.created_at.astimezone(timezone.utc):%Y-%m-%d %H:%M}Z)"
        await deps.update_route(question.question_id, routed_to, note, OFFER_SENT)
        _REOFFER_TRIED.pop(question.question_id, None)
    elif is_slot_full_refusal(note):
        await deps.update_route(question.question_id, "none", waiting_note(question.created_at), OFFER_WAITING)
    elif is_queued_earlier_refusal(note):
        # These words were queued before and that focus is gone: a re-offer can never succeed.
        await deps.update_route(question.question_id, "none", f"lapsed: {note}"[:300], OFFER_LAPSED)
        _REOFFER_TRIED.pop(question.question_id, None)
    else:
        # Refused for another reason (the cap at Hub, routing off, no answer): it keeps waiting and is
        # tried again after REOFFER_RETRY_SEC. The note says what happened.
        await deps.update_route(question.question_id, "none", f"waiting; last re-offer: {note}"[:300], OFFER_WAITING)
    logger.info("reverie_reoffer q=%s routed=%s note=%s", question.question_id, routed_to, note)
    return question.model_copy(update={"routed_to": routed_to, "route_note": note})


async def _pick_new_seed(
    deps: ReverieDeps, key: str, *, remember_empty: bool = True,
) -> tuple[ReverieSeedV1, str] | None:
    """The picker's seed (least recently used kind with material) and its thread_id, or None (logged).

    ``remember_empty=False`` when the reader set is artificially narrowed (focus backlog pause): an
    empty pool must not poison the stretch as ``no_material`` for when focus unpauses.
    """
    if _STRETCH_NO_MATERIAL.get(key):
        _count_skip("no_material_this_stretch")
        return None
    try:
        state = await deps.seed_state()
    except Exception as exc:  # noqa: BLE001
        _count_skip("seed_state_unreadable", err=type(exc).__name__)
        return None
    seed = await pick_seed_lazily(kinds_by_least_recent(state.get("last_used") or {}), deps.seed_readers, set(state.get("spent_refs") or ()))
    if seed is None:
        if remember_empty:
            _remember(_STRETCH_NO_MATERIAL, key, True)
            _count_skip("no_material")
        return None
    thread_id = (state.get("threads") or {}).get(seed.thread_key) or str(uuid4())
    return seed.model_copy(update={"thread_id": thread_id}), thread_id


async def _room_for_focus(deps: ReverieDeps) -> bool:
    """Can one more question be sent today? An unknown count is "no": the cap must hold."""
    try:
        return await deps.focus_routes_24h() < int(settings.reverie_focus_max_per_day)
    except Exception as exc:  # noqa: BLE001
        logger.warning("reverie_focus_count_unreadable err=%s", type(exc).__name__)
        return False


async def _dice_turn(deps: ReverieDeps, now: datetime) -> bool:
    """Is a hand of cards due, and can its question still be sent today? An unreadable history deals nothing."""
    if not settings.reverie_dice_enabled or not await _room_for_focus(deps):
        return False
    try:
        return dice_due(await deps.dice_state(), enabled=True, now=now)
    except Exception as exc:  # noqa: BLE001
        logger.warning("reverie_dice_state_unreadable err=%s", type(exc).__name__)
        return False


async def _run(deps: ReverieDeps) -> ReverieQuestionV1 | None:
    book = ThreadBook()
    if deps.threads_enabled:
        await reconcile_outcomes(deps)
        book = await read_threads(deps)
        reoffered = await reoffer_waiting(deps)
        if reoffered is not None:
            return reoffered  # one act per poll; the stretch is not spent
    level = await deps.read_arousal()
    try:
        rows = await deps.gate_rows()
    except Exception as exc:  # noqa: BLE001 -- an unreadable gate is a shut gate
        _count_skip("gate_unreadable", err=type(exc).__name__)
        return None
    # The gate's clock. The row is stamped with it (not with the clock after the model call), so a winner
    # that lands during a slow call starts a NEW stretch the row does not spend (review of #3814).
    gate_now = deps.now()
    inputs = QuietGateInputs(now=gate_now, arousal_level=level, last_winner_at=rows.get("last_winner_at"),
                             latest_tick_at=rows.get("latest_tick_at"),
                             oldest_tick_at=rows.get("oldest_tick_at"),
                             rows_since_stretch=int(rows.get("rows_since_stretch") or 0),
                             rows_last_24h=int(rows.get("rows_last_24h") or 0),
                             waiting_count=int(rows.get("waiting_count") or 0))
    gate = dict(min_calm_sec=settings.reverie_quiet_min_calm_sec, max_per_day=settings.reverie_max_per_day,
                max_waiting=0)  # focus backlog is seed-scoped below, not a whole-mint kill switch
    probe = quiet_gate(inputs, **gate)
    key = probe.stretch_start.isoformat() if probe.stretch_start else "-"
    decision = quiet_gate(replace(inputs, lane_refusals_this_stretch=_STRETCH_REFUSALS.get(key, 0)), **gate)
    if not decision.open:
        _count_skip(decision.reason, calm_sec=int(decision.calm_sec), arousal=level or "unknown")
        return None

    # Focus backlog pause: waiting rows are focus-bound only, and only active while threads are on
    # (with threads off nothing re-offers or lapses them). When the list is full, skip focus seeds/threads
    # but still let pool kinds (body_change, contradiction) mint and continue.
    max_waiting = int(settings.reverie_waiting_backlog_max)
    waiting_count = int(rows.get("waiting_count") or 0)
    focus_paused = deps.threads_enabled and max_waiting > 0 and waiting_count >= max_waiting
    pick_deps = deps
    if focus_paused:
        pool_readers = {k: r for k, r in deps.seed_readers.items() if k in SELF_QUESTION_SEED_KINDS}
        pick_deps = replace(deps, seed_readers=pool_readers)

    # The dice have one turn a day while a question can still be sent. Everything else takes turns. A dice thread
    # never goes on by itself, because the canary needs new hands (each run may still continue its own line).
    dice = not focus_paused and not _STRETCH_NO_HAND.get(key) and await _dice_turn(deps, gate_now)
    may_continue = set(REVERIE_SEED_KINDS) - {"dice"}
    if focus_paused:  # only focus-kind threads yield to the backlog pause
        may_continue = set(SELF_QUESTION_SEED_KINDS)
    # The hand is dealt before a thread is set aside: with no hand (too few moments, a failed read) this poll goes
    # on as if there were no dice.
    seed: ReverieSeedV1 | None = await pick_seed_lazily(["dice"], pick_deps.seed_readers, set()) if dice else None
    if dice and seed is None:
        _remember(_STRETCH_NO_HAND, key, True)
    if seed is not None:
        thread_id = str(uuid4())
        seed = seed.model_copy(update={"thread_id": thread_id})
    thread = book.next_of(may_continue) if seed is None else None
    if thread is not None:
        # At most every other stretch (review of #3997): when the last stretch went to a thread, this one
        # goes to the picker first; the thread waits unless the picker has no material.
        try:
            alternate = await deps.last_was_continuation()
        except Exception as exc:  # noqa: BLE001 -- unknown: give the picker its turn
            logger.warning("reverie_last_continuation_unreadable err=%s", type(exc).__name__)
            alternate = True
        if alternate:
            picked = await _pick_new_seed(pick_deps, key, remember_empty=not focus_paused)
            if picked is not None:
                logger.info("reverie_thread_deferred thread=%s reason=alternate", thread.thread_id)
                thread = None
                seed, thread_id = picked
    if thread is not None:
        # Thread first (Patch 3): the dig said continue; the next question is asked on the same thread,
        # from the same material, before the picker rotates kinds.
        try:
            seed = ReverieSeedV1(kind=thread.seed_kind, material=thread.seed_material, refs=list(thread.seed_refs),
                                 thread_key=thread.thread_key or f"thread:{thread.thread_id}",
                                 thread_id=thread.thread_id)
        except ValueError as exc:  # a stored row that no longer fits the seed contract: use the picker
            logger.warning("reverie_thread_seed_invalid thread=%s err=%s", thread.thread_id, exc)
            thread = None
    if thread is not None and seed is not None:
        thread_id = thread.thread_id
        logger.info("reverie_thread_continue thread=%s after_q=%s", thread_id, thread.dug_question_id)
    elif seed is None:
        picked = await _pick_new_seed(pick_deps, key, remember_empty=not focus_paused)
        if picked is None:
            if focus_paused:
                _count_skip("backlog_waiting", waiting=waiting_count)
            return None
        seed, thread_id = picked

    question_id, correlation_id = str(uuid4()), str(uuid4())
    cue = await deps.now_cue(correlation_id, f"reverie_question:{question_id}", tuple(seed.refs))
    try:
        raw, model_id = await deps.ask(seed, correlation_id, cue.now_block, thread)
    except ReverieLlmUnavailable as exc:
        refusals = _STRETCH_REFUSALS.get(key, 0) + 1
        _remember(_STRETCH_REFUSALS, key, refusals)
        reason = "lane_refused_stretch" if refusals >= MAX_LANE_REFUSALS else "llm_unavailable"
        _count_skip(reason, shed=exc.shed_reason or "-", refusals=refusals, detail=exc.reason[:120])
        return None

    try:
        open_texts: list[str] | None = await deps.open_texts()
    except Exception as exc:  # noqa: BLE001 -- without the open questions, duplicates cannot be checked
        logger.warning("reverie_open_texts_unreadable err=%s; question refused as unchecked", type(exc).__name__)
        open_texts = None
    fields = check_question(parse_model_answer(raw), seed=seed, now_event_ids=cue.shown_event_ids,
                            open_texts=open_texts, now_seed_refs=cue.seed_refs_by_event)
    question = ReverieQuestionV1(
        question_id=question_id, thread_id=thread_id, thread_key=seed.thread_key, seed_kind=seed.kind,
        seed_refs=list(seed.refs), seed_material=seed.material, correlation_id=correlation_id,
        model_id=model_id, created_at=gate_now, **fields,
    )
    if not await deps.persist(question):
        # The model did answer: the now was read (#3498), even though the row could not be stored. Only the model's
        # own cites are posted: a code cite must point at a stored reverie_question row.
        await deps.record_use(cue, question.model_copy(update={
            "cites": [c for c in question.cites if c not in question.seed_cites], "seed_cites": []}))
        _count_skip("persist_failed", q=question_id)
        return None

    if question.accepted:
        offer_status: str | None = None
        if question.seed_kind in SELF_QUESTION_SEED_KINDS:
            # Patch 2: body_change / contradiction go to the self-question pool, not the focus slot.
            # Pool mints skip ORION_REVERIE_FOCUS_MAX_PER_DAY; the only mint bound is MAX_PER_DAY.
            # Stamp sent only on a fresh mint — duplicates must not rewrite offer_status.
            routed_to, note = await route_to_self_question(question)
            if routed_to.startswith("self_question:") and note == "minted":
                offer_status = OFFER_SENT
        elif question.seed_kind in FOCUS_SEED_KINDS:
            cap = int(settings.reverie_focus_max_per_day)
            if cap <= 0:
                routed_to, note = "none", "focus routing off (ORION_REVERIE_FOCUS_MAX_PER_DAY=0)"
            else:
                try:
                    routed: int | None = await deps.focus_routes_24h()
                except Exception:  # noqa: BLE001 -- an unknown count does not route and does not wait
                    routed = None
                if routed is None:
                    routed_to, note = "none", "focus count unreadable, not routed"
                elif routed >= cap:
                    if deps.threads_enabled:
                        routed_to, note, offer_status = "none", cap_waiting_note(), OFFER_WAITING
                    else:
                        routed_to, note = "none", f"focus cap reached ({routed} of {cap} in 24 h)"
                else:
                    routed_to, note = await deps.route(question)
                    if routed_to.startswith("focus:"):
                        offer_status = OFFER_SENT
                    elif deps.threads_enabled and is_slot_full_refusal(note):
                        # Turned away because the slot is full: it waits and is offered again (Patch 3).
                        offer_status, note = OFFER_WAITING, waiting_note(gate_now)
                    elif deps.threads_enabled and is_cap_refusal(note):
                        # Turned away by Hub for the daily cap: it waits and is offered again.
                        offer_status, note = OFFER_WAITING, cap_waiting_note()
        else:
            routed_to, note = "none", f"unknown seed_kind={question.seed_kind!r} (not in FOCUS/SELF sets)"
        await deps.update_route(question_id, routed_to, note, offer_status)
        question = question.model_copy(update={"routed_to": routed_to, "route_note": note})
    await deps.record_use(cue, question)
    logger.info(
        "reverie_question q=%s kind=%s thread=%s accepted=%s refused=%s none=%s routed=%s",
        question_id, seed.kind, thread_id, question.accepted, question.refused_reason,
        bool(question.none_reason), question.routed_to,
    )
    return question


# --- live deps ----------------------------------------------------------------------------------------


async def far_memory_reader(spent: set[str]) -> list[ReverieSeedV1]:
    """Live lived-memory records (the serving gate) + every vector in orion_lived_memory -> one seed."""
    import httpx

    from orion.introspect.semantic_index import SearchConfig, all_vectors

    from .store import load_far_memory_anchors, load_live_lived_memory

    rested = await asyncio.to_thread(load_far_memory_anchors, FAR_MEMORY_ANCHOR_REST_DAYS)
    records = await load_live_lived_memory()
    docs = {r.doc_id: LivedDoc(r.doc_id, r.text, r.occurred_at, r.created_at) for r in records}
    cfg = SearchConfig(chroma_url=settings.reverie_far_memory_chroma_url, embed_url="-",
                       collection=LIVED_MEMORY_COLLECTION, min_similarity=0.0)
    async with httpx.AsyncClient(timeout=30.0) as client:
        vectors = dict(await all_vectors(client, cfg))
    seed = await asyncio.to_thread(far_memory_seed, docs, vectors, band=settings.reverie_far_memory_band_ranks,
                                   spent_refs=spent, rested_anchors=rested)
    return [seed] if seed is not None else []


async def dice_reader(spent: set[str]) -> list[ReverieSeedV1]:
    """One hand of three real moments. ``spent`` is not used: a moment another reverie touched can still be dealt;
    the dice's own 30-day rest is in store.load_dice_moments."""
    from .store import load_dice_moments

    moments, used = await asyncio.to_thread(load_dice_moments)
    nudges, now = load_nudges(), datetime.now(timezone.utc)
    hand = deal_hand(moments, used=used, nudges=nudges, now=now)
    if hand is None:  # counts only, never the words; "unread" = the table could not be read
        fit = {k: len(usable_moments(moments[k], used=used, now=now)) if k in moments else "unread" for k in KIND_WORDS}
        logger.warning("reverie_dice_no_hand nudges=%d %s", len(nudges), " ".join(f"{k}={n}" for k, n in fit.items()))
    return [hand] if hand is not None else []


async def absence_reader(spent: set[str]) -> list[ReverieSeedV1]:
    from .store import load_absence_rows

    rows = await asyncio.to_thread(load_absence_rows)
    return absence_seeds(rows, tz_name=settings.reverie_timezone, spent_refs=spent)


async def lost_bet_reader(spent: set[str]) -> list[ReverieSeedV1]:
    from .store import load_lost_bet_rows

    rows = await asyncio.to_thread(load_lost_bet_rows)
    return lost_bet_seeds(rows, spent_refs=spent)


async def rehearse_reader(spent: set[str]) -> list[ReverieSeedV1]:
    """Juniper's last turn -> one rehearse seed. Does not load open promises (issue #4598)."""
    from .store import load_rehearse_last_turn

    if not settings.reverie_rehearse_enabled:
        return []
    turn = await asyncio.to_thread(load_rehearse_last_turn)
    return rehearse_seeds(turn, spent_refs=spent)


async def body_change_reader(spent: set[str]) -> list[ReverieSeedV1]:
    from .store import load_body_change_commits

    if not settings.reverie_body_change_enabled:
        return []
    commits = await asyncio.to_thread(
        load_body_change_commits, settings.reverie_sandbox_repo, days=BODY_CHANGE_LOOKBACK_DAYS,
    )
    return body_change_seeds(commits, spent_refs=spent)


async def contradiction_reader(spent: set[str]) -> list[ReverieSeedV1]:
    from .self_track_record_cue import build_self_track_record_cue
    from .store import load_contradiction_definition

    if not settings.reverie_contradiction_enabled:
        return []
    definition = await asyncio.to_thread(load_contradiction_definition)
    cue = await build_self_track_record_cue("reverie:contradiction", purpose="reverie_contradiction")
    return contradiction_seeds(definition, cue.text or None, spent_refs=spent)


async def agenda_thread_reader(bus: OrionBusAsync, spent: set[str]) -> list[ReverieSeedV1]:
    """Prime's open agenda threads (mind design step 5). An agenda that is missing or cannot be parsed raises, and
    pick_seed_lazily logs it: that is not the same as an agenda with nothing open."""
    from orion.schemas.agenda import PRIME_AGENDA_KEY, PrimeAgendaV1

    from .store import load_thread_words

    raw = await bus.redis.get(PRIME_AGENDA_KEY)
    if not raw:
        raise LookupError("no agenda is stored")
    threads = open_agenda_threads(PrimeAgendaV1.model_validate_json(raw))
    refs = sorted({r for _, about in threads for r in about})
    words = await asyncio.to_thread(load_thread_words, refs) if refs else {}
    return agenda_thread_seeds(threads, words, spent_refs=spent)


def seed_readers(bus: OrionBusAsync) -> dict[str, SeedReader]:
    """With ORION_REVERIE_AGENDA_THREADS_ENABLED off, agenda_thread has no reader, so pick_seed_lazily steps over it."""
    if not settings.reverie_agenda_threads_enabled:
        return SEED_READERS
    return {**SEED_READERS, "agenda_thread": lambda spent: agenda_thread_reader(bus, spent)}


SEED_READERS: dict[str, SeedReader] = {
    "absence": absence_reader,
    "lost_bet": lost_bet_reader,
    "far_memory": far_memory_reader,
    "rehearse": rehearse_reader,
    "body_change": body_change_reader,
    "contradiction": contradiction_reader,
    "dice": dice_reader,
}


def live_deps(bus: OrionBusAsync) -> ReverieDeps:
    from . import store

    async def arousal() -> str | None:
        view = await read_arousal_async(bus, enabled=True, reader="reverie_quiet_gate",
                                        max_age_sec=float(settings.regulation_reader_max_age_sec))
        return view.level if view.known else None

    async def ask(seed: ReverieSeedV1, corr: str, now_block: str,
                  thread: ThreadContinuation | None = None) -> tuple[Any, str | None]:
        return await ask_model(bus, seed, correlation_id=corr, orion_now=now_block, thread=thread)

    lapse = float(settings.reverie_thread_lapse_days)
    return ReverieDeps(
        read_arousal=arousal,
        gate_rows=lambda: asyncio.to_thread(store.load_quiet_gate_rows, None),
        seed_state=lambda: asyncio.to_thread(store.load_reverie_seed_state, lapse),
        seed_readers=seed_readers(bus),
        open_texts=lambda: asyncio.to_thread(store.load_open_question_texts, lapse),
        now_cue=lambda corr, run_ref, refs: build_reverie_now_cue(corr, run_ref=run_ref, seed_refs=refs),
        ask=ask,
        persist=lambda q: asyncio.to_thread(store.persist_reverie_question, q),
        focus_routes_24h=lambda: asyncio.to_thread(store.count_reverie_focus_routes_24h),
        route=lambda q: route_to_focus(bus, q),
        update_route=lambda qid, r, n, s: asyncio.to_thread(store.update_reverie_question_route, qid, r, n, s),
        record_use=record_reverie_now_use,
        sweep_waiting=lambda: asyncio.to_thread(store.sweep_waiting_reverie_questions),
        waiting=lambda: asyncio.to_thread(store.load_waiting_reverie_questions),
        slot_pending=lambda: asyncio.to_thread(store.focus_slot_pending),
        reoffer_open_texts=lambda qid: asyncio.to_thread(store.load_reoffer_open_texts, qid, lapse),
        reconcile_rows=lambda: asyncio.to_thread(store.load_reverie_reconcile_rows),
        write_outcome=lambda qid, o: asyncio.to_thread(store.write_reverie_outcome, qid, o),
        thread_rows=lambda: asyncio.to_thread(store.load_reverie_thread_rows),
        write_threads=lambda statuses: asyncio.to_thread(store.upsert_reverie_threads, statuses),
        last_was_continuation=lambda: asyncio.to_thread(store.last_reverie_was_continuation),
        threads_enabled=bool(settings.reverie_threads_enabled),
        dice_state=lambda: asyncio.to_thread(store.load_dice_state),
    )


async def run_reverie_worker(stop_event: asyncio.Event | None = None) -> None:
    """The reverie loop: polls the quiet gate every ORION_REVERIE_INTERVAL_SEC. Off with ORION_REVERIE_ENABLED=false."""
    if not settings.reverie_enabled:
        logger.info("reverie disabled; worker not started")
        return
    if not settings.orion_bus_enabled:
        logger.info("bus disabled; reverie worker not started")
        return
    bus = OrionBusAsync(url=settings.orion_bus_url)
    await bus.connect()
    deps = live_deps(bus)
    logger.info("reverie worker started interval=%ss quiet_min_calm=%ss max_per_day=%s focus_max_per_day=%s",
                settings.reverie_interval_sec, settings.reverie_quiet_min_calm_sec, settings.reverie_max_per_day,
                settings.reverie_focus_max_per_day)
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                await run_reverie_once(deps)
            except Exception:  # noqa: BLE001 -- run_reverie_once never raises; defense in depth
                logger.exception("unhandled reverie poll error")
            fold_bus(bus)  # per poll: this worker bus lives for the process (app/rpc_health.py)
            try:
                if stop_event is not None:
                    await asyncio.wait_for(stop_event.wait(), timeout=settings.reverie_interval_sec)
                    break
                await asyncio.sleep(settings.reverie_interval_sec)
            except asyncio.TimeoutError:
                continue
    except asyncio.CancelledError:
        raise
    finally:
        with suppress(Exception):
            await bus.close()
