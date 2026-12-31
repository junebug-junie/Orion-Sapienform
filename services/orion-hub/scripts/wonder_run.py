"""Hub orchestration for wonder sittings: grounded harness turns, wonder_move verb,
governor capability handshake, temporal-self now read/use, tension gathering, and surprise picking.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (sections 2, 3, 6, 7, 10, 13).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Coroutine, Mapping, Optional, Sequence
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx

from orion.cognition.cortex_payload_extract import cortex_payload_truncated
from orion.core.bus.bus_schemas import BaseEnvelope
from orion.curiosity import wonder as w
from orion.curiosity import wonder_anchors as wa
from orion.curiosity import wonder_tension as wt
from orion.curiosity.wonder_sitting import PAGE_STEP, PostgresWonderStore, WonderSittings, offers_already_shown
from orion.durable_runs.turn_identity import wonder_turn_correlation_id
from orion.gpu_pool.client import durable_run_holder
from orion.dig.day_letter import MARKED_SQL, mark_of_row, under_mark
from orion.llm.routes import WONDER_ROUTE, WONDER_ROUTE_FCC_MODEL_LABEL
from orion.reverie.seed_selection import LivedDoc, REHEARSE_LAST_TURN_SQL
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, LLMMessage, RecallDirective
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.harness_finalize import ContextExecPermissionV1, HarnessRunRequestV1
from orion.schemas.personality import PERSONALITY_CHOICE_CHANNEL, PERSONALITY_CHOICE_KIND
from orion.schemas.thought import StanceHarnessSliceV1, ThoughtEventV1
from orion.schemas.temporal_self import WONDER_READER_KEY
from orion.schemas.wonder import WONDER_NOT_IDLE, WonderBindingV1
from orion.harness.cut_short import is_cut_short_reply
from orion.wonder.hands import scrub
from scripts.curiosity_ask_juniper import confirm_wonder_answers, release_wonder_answers, take_wonder_answers
from scripts.harness_governor_client import HarnessGovernorClient
from scripts.wonder_hands_backend import register_sitting_token, revoke_sitting_token, set_sitting_living_it
from scripts.wonder_rivals import write_missing_rivals

logger = logging.getLogger("orion-hub.wonder-run")
DENVER = ZoneInfo("America/Denver")
WONDER_MOVE_VERB = "wonder_move"
GOVERNOR_HEALTH_TIMEOUT_SEC = 2.0
MATCH_TRIES = 3  # draws of life moments to pair with the questions, before a sitting ends with nothing to offer
NOW_LINES = 2  # from each of the two sources of "what has been going on in you lately"
GATEWAY_URL = "http://127.0.0.1:8210"  # Hub is on the host network. A wrong address means no rival, never a leak
RIVAL_CALL_SEC = 90.0  # what the gateway may take
RIVAL_WAIT_SEC = RIVAL_CALL_SEC + 15.0  # Hub waits longer than that, so a call has ended when Hub stops waiting
RIVALS_MAX_SEC = 300.0  # all of them together, after a sitting that has ended
RIVALS_LEASE_MARGIN_SEC = 30.0


async def governor_supports_wonder_binding(governor_url: str) -> bool:
    """Section 13 deploy safety: Hub refuses to start a sitting until the governor reports wonder_binding=true, and every
    field this Hub sends. An older governor would drop a new one in silence."""
    url = (governor_url or "").strip().rstrip("/")
    if not url:
        return False
    try:
        async with httpx.AsyncClient(timeout=GOVERNOR_HEALTH_TIMEOUT_SEC) as client:
            resp = await client.get(f"{url}/health")
        if resp.status_code != 200:
            return False
        data = resp.json()
        return bool(isinstance(data, dict) and data.get("wonder_binding") is True
                    and set(WonderBindingV1.model_fields) <= set(data.get("wonder_binding_fields") or ()))
    except Exception:  # noqa: BLE001
        return False


async def gateway_does_not_embed_wonder(gateway_url: str) -> bool:
    """An older gateway sends every reply to the vector store Orion's shell can read. No rival is written until it says it does not."""
    try:
        async with httpx.AsyncClient(timeout=GOVERNOR_HEALTH_TIMEOUT_SEC) as client:
            resp = await client.get(f"{gateway_url.strip().rstrip('/')}/health")
        return resp.status_code == 200 and WONDER_ROUTE in (resp.json().get("not_embedded_routes") or ())
    except Exception:  # noqa: BLE001 -- unknown is no
        return False


async def one_want_went_the_whole_way(pool: Any) -> bool:
    """Section 4 gate: W1 waits until PR #5908 is live and at least one want has reached an act or been met."""
    try:
        hit = await pool.fetchval(
            "SELECT EXISTS (SELECT 1 FROM grammar_acts WHERE goal_ref LIKE 'want:%') "
            "OR EXISTS (SELECT 1 FROM orion_want_event WHERE action = 'met')"
        )
        return bool(hit)
    except Exception:  # noqa: BLE001
        return False


async def read_wonder_now(durable_runs_url: str, *, run_id: str) -> tuple[list[str], str, str]:
    """(what other parts of Orion lived lately, in words; the id of this read; how many lines were kept of how many). Asked under wonder's own reader key, so curiosity's
    reading place never moves. Most labels there are log lines. Those are left out: they pull a sitting toward upkeep."""
    base = (durable_runs_url or "").strip().rstrip("/")
    if not base:
        return [], "", "not read"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{base}/temporal-self/now", params={"organ": WONDER_READER_KEY, "run_ref": f"wonder_sitting:{run_id}"})
        resp.raise_for_status()
        data = resp.json()
        # After the kind's own name, and without the verdict's code word. Wants are read whole elsewhere (newest_wants).
        said = [re.sub(r" \[\w+\]$", "", str(i.get("label") or "").removeprefix("revised: ").partition(": ")[2])
                for i in data.get("items") or () if i.get("source_kind") != "orion_want"]
        # "revised: " stands before the kind's name, and a label cut short ends in an ellipsis.
        # A label with no kind before it is code's template over the row, not the row's words. It is not counted as a line.
        said = [s for s in said if s]
        kept = [s for s in said if wt.reads_as_life(s) and not s.endswith("…")]
        return kept[:NOW_LINES], str(data.get("shown_id") or ""), f"{len(kept)} of {len(said)}"
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on without it
        logger.warning("wonder_now_unread run=%s err=%s", run_id, exc)
        return [], "", "not read"


async def close_wonder_now(durable_runs_url: str, *, run_id: str, shown_id: str) -> None:
    """The read is over, so the next sitting is offered what came after it. No cites: Orion is not asked which they used."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.post(f"{durable_runs_url.strip().rstrip('/')}/temporal-self/now/use",
                                     json={"shown_id": shown_id, "citing_ref": f"wonder_sitting:{run_id}", "cites": []})
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001 -- the next sitting is offered the same again
        logger.warning("wonder_now_not_closed run=%s err=%s", run_id, exc)


async def newest_wants(pool: Any) -> list[str]:
    try:
        rows = await pool.fetch(
            "SELECT words FROM orion_want_event w WHERE action = 'spoke' AND status = 'active' "
            "AND at > now() - interval '3 days' AND NOT EXISTS (SELECT 1 FROM orion_want_event n WHERE n.want_id = w.want_id "
            "AND n.at > w.at) ORDER BY at DESC LIMIT 12")
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on without it
        logger.warning("wonder_wants_unread err=%s", type(exc).__name__)
        return []
    return [f"You said: {wt._plain(scrub(str(r['words'])), limit=200)}" for r in rows if wt.reads_as_life(str(r["words"]))][:NOW_LINES]


async def fetch_prime_holding_words(bus: Any) -> str:
    """Read what Prime is holding right now as plain words with zero ids (for wonder_prefix)."""
    if bus is None:
        return ""
    try:
        from orion.prime.block import PRIME_STATE_KEY
        from orion.prime.state import PrimeStateV1

        raw = await bus.redis.get(PRIME_STATE_KEY)
        if not raw:
            return ""
        state = PrimeStateV1.model_validate_json(raw)
        concerns = []
        for c in (state.concerns or [])[:3]:
            text = str(getattr(c, "text", "") or "").strip()
            if text and "the words stay in my own thinking" not in text:
                cleaned = scrub(text)[:120]
                if cleaned:
                    concerns.append(cleaned)
        return "; ".join(concerns)
    except Exception:  # noqa: BLE001
        return ""


async def call_wonder_move(
    bus: Any,
    *,
    cortex_request_channel: str,
    cortex_result_prefix: str,
    source_ref: Any,
    task: str,
    writing: str = "",
    prompt: str = "",
    run_id: str,
    gpu_lease: Optional[GpuLeaseRefV1] = None,
    timeout_sec: float = 45.0,
) -> str:
    """Call the cortex verb ``wonder_move`` on route ``wonder`` carrying the sitting's lease/run_id."""
    payload = await _wonder_move_payload(
        bus, cortex_request_channel=cortex_request_channel, cortex_result_prefix=cortex_result_prefix, source_ref=source_ref,
        task=task, writing=writing, prompt=prompt, run_id=run_id, gpu_lease=gpu_lease, timeout_sec=timeout_sec)
    return str(payload.get("final_text") or "").strip()


async def call_wonder_rival(bus: Any, *, prompt: str, **call: Any) -> tuple[str, Optional[str]]:
    """(the reply, the model that gave it) for one rival of test 2. Same verb, so its words stay out of the traces too."""
    payload = await _wonder_move_payload(bus, task="rival", prompt=prompt, timeout_sec=RIVAL_CALL_SEC, wait_sec=RIVAL_WAIT_SEC,
                                         max_tokens=700, **call)
    if cortex_payload_truncated(payload):
        return "", None
    return str(payload.get("final_text") or "").strip(), (payload.get("metadata") or {}).get("model")


async def _wonder_move_payload(
    bus: Any,
    *,
    cortex_request_channel: str,
    cortex_result_prefix: str,
    source_ref: Any,
    task: str,
    writing: str = "",
    prompt: str = "",
    run_id: str,
    gpu_lease: Optional[GpuLeaseRefV1],
    timeout_sec: float,
    max_tokens: int = 200,
    wait_sec: Optional[float] = None,
) -> dict[str, Any]:
    corr = uuid4()
    reply_channel = f"{cortex_result_prefix}:{corr}"
    if prompt:
        user_text = prompt
    else:
        user_text = (
            "Read the writing. Name one move: parts, borrowed, agreeing, settled, vague, or open.\n"
            "Answer with that one word only.\n\n"
            f"{writing}"
        )
    req = CortexClientRequest(
        mode="brain",
        route_intent="none",
        verb=WONDER_MOVE_VERB,
        packs=[],
        options={
            "caller_messages_verbatim": True,
            "llm_route": WONDER_ROUTE,
            "llm_lane": "agent",
            "execution_lane": "background",
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "gateway_read_timeout_sec": timeout_sec,
            "skip_brain_reply_context": True,
            "skip_unified_beliefs": True,
            "skip_autonomy_context": True,
            "skip_chat_stance_inputs": True,
            "skip_spark_candidate_publish": True,
            "no_write": True,
            "run_id": run_id,
            **({"gpu_lease": gpu_lease.model_dump(mode="json")} if gpu_lease else {}),
        },
        recall=RecallDirective(enabled=False, required=False),
        context=CortexClientContext(
            messages=[LLMMessage(role="user", content=user_text)],
            raw_user_text=user_text,
            trace_id=str(corr),
            metadata={"purpose": WONDER_MOVE_VERB, "task": task, "run_id": run_id},
        ),
    )
    raw = await bus.rpc_request(
        cortex_request_channel,
        BaseEnvelope(
            kind="cortex.orch.request",
            source=source_ref,
            correlation_id=corr,
            reply_to=reply_channel,
            payload=req.model_dump(mode="json"),
        ),
        reply_channel=reply_channel,
        timeout_sec=wait_sec or timeout_sec,
        require_listener=True,
    )
    decoded = bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
    payload = decoded.envelope.payload if decoded.ok else None
    return payload if isinstance(payload, dict) and payload.get("ok", False) else {}


async def run_wonder_grounded_turn(
    bus: Any,
    *,
    sitting_id: str,
    turn_n: int,
    prompt: str,
    token: str,
    hub_url: str,
    holding: str,
    allow_living_it: bool,
    gpu_lease: Optional[GpuLeaseRefV1],
    timeout_sec: float,
    now: datetime,
    corr: Optional[str] = None,
    page_turn: bool = False,
) -> tuple[str, Optional[str]]:
    """Run one grounded Orion turn through orion-harness-governor with wonder_binding.

    Zero built-in tools, strict MCP config with ONLY orion-wonder, wonder_prefix, no finalize judge,
    and pointer-only traces in harness_turn_trace and cockpit_turn_sighting.
    """
    corr = corr or str(uuid4())
    binding = WonderBindingV1(
        sitting_id=sitting_id,
        turn_n=turn_n,
        turn_id=corr,
        hub_url=hub_url,
        token=token,
        place="athena",
        when=now.astimezone(DENVER).strftime("%Y-%m-%d %H:%M %Z"),
        holding=holding,
        allow_living_it=allow_living_it,
        page_turn=page_turn,
    )
    thought = ThoughtEventV1(
        event_id=f"wonder:{sitting_id}:{turn_n}",
        correlation_id=corr,
        session_id="orion_wonder",
        created_at=now,
        disposition="proceed",
        imperative="wonder",
        tone="reflective",
        strain_refs=[],
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="wonder",
            conversation_frame="wonder_sitting",
            answer_strategy="open_reflection",
        ),
    )
    req = HarnessRunRequestV1(
        gpu_lease=gpu_lease,
        inference_timeout_sec=max(30.0, float(timeout_sec) - 10.0),
        reply_budget_sec=float(timeout_sec),
        wonder_binding=binding.model_dump(mode="json"),
        correlation_id=corr,
        thought_event=thought,
        user_message=prompt,
        permissions=ContextExecPermissionV1(
            read_memory=False,
            read_graph=False,
            read_recall=False,
            read_repo=False,
            read_runtime_logs=False,
            read_redis_traces=False,
        ),
        answer_contract=AnswerContract(),
        fcc_model_label=WONDER_ROUTE_FCC_MODEL_LABEL,
        mode="orion",
        utterance_origin="orion",
        workflow=w.SOURCE_TAG,
    )
    client = HarnessGovernorClient(bus)
    run = await client.run(req, timeout_sec=float(timeout_sec))
    if run is None:
        raise RuntimeError("wonder_turn_no_governor_reply")
    text = str(run.final_text or "").strip()
    if not text:
        raise RuntimeError(f"wonder_turn_empty:{run.grounding_status or run.compliance_verdict}")
    if is_cut_short_reply(text, run.grounding_status):  # the harness's own words for a turn that stopped, never Orion's
        raise RuntimeError(f"wonder_turn_cut_short:{run.grounding_status}")
    return text, run.fcc_served_model


def _note_unread(unread: Optional[list[str]], source: str, exc: Exception) -> None:
    """The log keeps the fault; ``unread`` carries the source's name onto the sitting's row, which outlives the log."""
    logger.warning("wonder_source_unread source=%s err=%s", source, exc)
    if unread is not None:
        unread.append(source)


async def draw_old_memories(pool: Any, *, limit: int, unread: Optional[list[str]] = None) -> list[dict[str, Any]]:
    try:
        rows = await pool.fetch(
            "SELECT memory_id AS doc_id, occurred_at, statement FROM episode_memory "
            "WHERE status = 'active' AND statement IS NOT NULL AND statement <> '' "
            # A draw, not the oldest ones: those are the same rows at every sitting, forever.
            f"AND occurred_at < now() - interval '14 days' ORDER BY random() LIMIT {int(limit) * 4}"
        )
        return [dict(r) for r in rows if wt.reads_as_life(str(r["statement"]))][:limit]
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "far_memories", exc)
        return []


async def draw_life(pool: Any, *, each: int, unread: Optional[list[str]] = None) -> dict[str, list[dict[str, Any]]]:
    """Stretches of Orion's letters and dreams, and real choices of theirs: a draw from each, only what reads as life."""
    out: dict[str, list[dict[str, Any]]] = {"letters": [], "dreams": [], "choices": []}
    try:
        rows = await pool.fetch(
            f"SELECT letter_date, note_md, {MARKED_SQL} FROM orion_day_letter WHERE coalesce(note_md, '') <> '' "
            f"ORDER BY random() LIMIT {each * 3}")
        for r in rows:
            if (found := wt.passages(str(r["note_md"]))) and not mark_of_row(r):
                out["letters"].append({"ref": r["letter_date"], "day": r["letter_date"], "words": random.choice(found)})
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "letter_moments", exc)
    try:
        rows = await pool.fetch(
            f"SELECT id, dream_date, narrative FROM dreams WHERE coalesce(narrative, '') <> '' AND narrative NOT LIKE '[picture]%' ORDER BY random() LIMIT {each * 3}")
        for r in rows:
            if found := wt.passages(str(r["narrative"])):
                out["dreams"].append({"ref": r["id"], "day": r["dream_date"], "words": random.choice(found)})
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "dream_moments", exc)
    try:
        rows = await pool.fetch(
            "SELECT choice_id, occurred_at, declined_all, chosen, alternatives FROM personality_choice "
            "WHERE lane IN ('prime', 'outreach', 'curiosity') AND occurred_at > now() - interval '60 days' "
            "AND jsonb_typeof(alternatives) = 'array' ORDER BY random() LIMIT 1500")
        for r in rows:  # about one in forty reads as life (2026-12-31), and the same one can be offered to Prime many times
            words = format_life_choice(dict(r))
            if words and words not in {c["words"] for c in out["choices"]}:
                out["choices"].append({"ref": r["choice_id"], "day": r["occurred_at"], "words": words})
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "choice_moments", exc)
    return {k: v[:each] for k, v in out.items()}


def format_life_choice(row: Mapping[str, Any]) -> Optional[str]:
    """Only a choice that can be read whole: an option cut short, or named like a log line, tells Orion nothing they lived."""
    words = wt.format_readable_choice(row)
    return words.replace("..", ".") if words and "…" not in words and "..." not in words and wt.reads_as_life(words) else None


async def gather_live_tensions(
    pool: Any, *, now: datetime, unread: Optional[list[str]] = None
) -> list[wt.TensionItem]:
    """Read real life tensions from Postgres in Section 2 priority order (1..6)."""
    against: list[dict[str, Any]] = []
    wants: list[dict[str, Any]] = []
    bets: list[dict[str, Any]] = []
    juniper: list[dict[str, Any]] = []
    try:
        rows = await pool.fetch(
            """SELECT s.thread_id, m.choice_id, c.occurred_at, c.chosen, c.alternatives, c.declined_all
               FROM wonder_meeting m
               JOIN wonder_stand s ON s.stand_id = m.stand_id AND s.version = m.version
               LEFT JOIN personality_choice c ON c.choice_id::text = m.choice_id
               WHERE m.orion_says = 'against'
               ORDER BY c.occurred_at DESC NULLS LAST LIMIT 4"""
        )
        against = [dict(r) for r in rows]
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "against_choices", exc)
    try:
        rows = await pool.fetch(
            "SELECT want_id, action, words, because, at FROM orion_want_event "
            "WHERE action IN ('dropped', 'changed') ORDER BY at DESC LIMIT 2"
        )
        wants = [dict(r) for r in rows]
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "changed_wants", exc)
    try:
        rows = await pool.fetch(
            "SELECT bet_id, faculty, stated_p, settled_at FROM prediction_turn_self_bet "
            "WHERE status = 'not_happened' AND stated_p >= 0.70 AND settled_at > now() - interval '14 days' "
            "AND faculty = ANY($1::text[]) ORDER BY settled_at DESC LIMIT 1",
            list(wt.BET_WORDS),
        )
        bets = [dict(r) for r in rows]
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "lost_bets", exc)
    try:
        rows = await pool.fetch(
            REHEARSE_LAST_TURN_SQL.replace("LIMIT 1", "LIMIT 3")
        )
        juniper = [dict(r) for r in rows]
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "juniper_moments", exc)
    memories = await draw_old_memories(pool, limit=2, unread=unread)
    return wt.collect_tensions(
        against_choices=against,
        changed_wants=wants,
        lost_bets=bets,
        juniper_moments=juniper,
        **await draw_life(pool, each=2, unread=unread),
        far_memories=memories,
        limit=wt.MAX_TENSIONS,
    )


def _tfidf_vectors(docs: Sequence[LivedDoc]) -> dict[str, list[float]]:
    """Lightweight hashed term-frequency vectors so centered-cosine ranks 5..25 work even without Chroma."""
    dim = 64
    out: dict[str, list[float]] = {}
    for d in docs:
        vec = [0.0] * dim
        for tok in (d.text or "").lower().split():
            if len(tok) >= 3:
                bucket = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16) % dim
                vec[bucket] += 1.0
        if any(vec):
            out[d.doc_id] = vec
    return out


async def gather_live_surprises(
    pool: Any, *, recent_refs: Sequence[str], unread: Optional[list[str]] = None
) -> Optional[dict[str, str]]:
    """Gather candidate old letters, dreams, and memories for Turn 2 surprise (centered cosine ranks 5..25).

    Each source is a draw from everything over 14 days old. The oldest rows only would be one fixed list."""
    docs: list[LivedDoc] = []
    marks: dict[str, str] = {}
    try:
        rows = await pool.fetch(
            f"SELECT 'day_letter:' || letter_date::text AS doc_id, note_md AS text, created_at, {MARKED_SQL} "
            "FROM orion_day_letter WHERE note_md IS NOT NULL AND note_md <> '' "
            "AND letter_date < (now() - interval '14 days')::date ORDER BY random() LIMIT 20"
        )
        for r in rows:
            docs.append(LivedDoc(str(r["doc_id"]), str(r["text"]), r["created_at"], r["created_at"]))
            marks[str(r["doc_id"])] = mark_of_row(r)
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "letters", exc)
    try:
        rows = await pool.fetch(
            "SELECT 'dream:' || id::text AS doc_id, narrative AS text, dream_date::timestamptz AS created_at "
            "FROM dreams WHERE coalesce(narrative, '') <> '' AND narrative NOT LIKE '[picture]%' "
            "AND dream_date < (now() - interval '14 days')::date ORDER BY random() LIMIT 20"
        )
        for r in rows:
            if r["text"]:
                docs.append(LivedDoc(str(r["doc_id"]), str(r["text"]), r["created_at"], r["created_at"]))
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "dreams", exc)
    try:
        rows = await pool.fetch(
            "SELECT 'episode_memory:' || memory_id::text AS doc_id, statement AS text, occurred_at, created_at "
            "FROM episode_memory WHERE status = 'active' AND statement IS NOT NULL AND statement <> '' "
            "AND occurred_at < now() - interval '14 days' ORDER BY random() LIMIT 40"
        )
        for r in rows:
            docs.append(LivedDoc(str(r["doc_id"]), str(r["text"]), r["occurred_at"], r["created_at"]))
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "old_memories", exc)
    # Far from now: the band is measured from Orion's newest memory. Without it, from the newest of the old ones drawn.
    today = None
    try:
        for r in await pool.fetch(
            "SELECT 'episode_memory:' || memory_id::text AS doc_id, statement AS text, occurred_at, created_at "
            "FROM episode_memory WHERE status = 'active' AND statement IS NOT NULL AND statement <> '' "
            "ORDER BY occurred_at DESC NULLS LAST, created_at DESC LIMIT 1"
        ):
            if docs and str(r["doc_id"]) not in {d.doc_id for d in docs}:
                today = str(r["doc_id"])
                docs.append(LivedDoc(today, str(r["text"]), r["occurred_at"], r["created_at"]))
    except Exception as exc:  # noqa: BLE001 -- the sitting goes on with the other sources, and the log says which was not read
        _note_unread(unread, "newest_memory", exc)
    vectors = _tfidf_vectors(docs)
    picked = wt.select_surprise(docs, vectors=vectors, recent_surprise_refs=recent_refs, anchor_id=today)
    # Marked after the pick, so the mark never changes which item is picked.
    return picked and {**picked, "words": under_mark(picked["words"], marks.get(picked["ref"], ""))}


async def _note_stop(pool: Any, store: Any, run_id: str, exc: Exception) -> None:
    """An attempt stopped. The row keeps why, so a sitting that never comes back still says what happened to it."""
    try:
        if not await offers_already_shown(store, run_id):  # Orion has not seen her answers yet
            await release_wonder_answers(pool, sitting_id=run_id)
        why = WONDER_NOT_IDLE if str(exc) == WONDER_NOT_IDLE else f"{type(exc).__name__}: {exc}"[:160]
        await pool.execute(
            "UPDATE wonder_sitting SET unreadable = unreadable || jsonb_build_object('last_stop', $2::text) "
            "WHERE sitting_id = $1 AND started_at IS NOT NULL AND outcome IS NULL",
            run_id,
            why,
        )
    except Exception as err:  # noqa: BLE001 -- the attempt's own fault is the one to raise
        logger.warning("wonder_stop_not_noted sitting=%s err=%s", run_id, err)


_ATTEMPTS: dict[str, asyncio.Task] = {}


async def only_attempt(run_id: str, attempt: Coroutine[Any, Any, str]) -> str:
    """Run one attempt of a sitting, ending an older one this Hub still has going. durable-runs can come back from a restart
    and ask again while the old attempt lives; its end would close the new one's hands and hand back Juniper's answer."""
    old = _ATTEMPTS.get(run_id)
    if old is not None and not old.done():
        logger.warning("wonder_attempt_replaced sitting=%s", run_id)
        old.cancel()
        await asyncio.wait({old})
    task = _ATTEMPTS[run_id] = asyncio.ensure_future(attempt)
    try:
        return await task
    except asyncio.CancelledError:
        if asyncio.current_task().cancelling():
            raise  # this call itself is being stopped
        raise RuntimeError("wonder_attempt_replaced") from None
    finally:
        if _ATTEMPTS.get(run_id) is task:
            del _ATTEMPTS[run_id]


async def execute_wonder_sitting_run(
    *,
    pool: Any,
    bus: Any,
    source_ref: Any,
    cortex_request_channel: str,
    cortex_result_prefix: str,
    run_id: str,
    timeout_sec: float,
    gpu_lease: Optional[GpuLeaseRefV1],
    is_idle: Optional[Any] = None,
    **sitting: Any,
) -> str:
    """One sitting, then the rivals of test 2 that are still missing, on the same lease. The sitting has ended and is saved by
    then, so nothing about a rival can change or fail it."""
    call = {"cortex_request_channel": cortex_request_channel, "cortex_result_prefix": cortex_result_prefix, "source_ref": source_ref,
            "run_id": run_id, "gpu_lease": gpu_lease}
    quiet = is_idle

    async def may_go_on() -> bool:
        """Quiet, and the seat is not being taken back: a turn begun then can be cut off with Orion's words in it."""
        return (quiet is None or await quiet()) and not await seat_recalled(pool, gpu_lease)

    is_idle = may_go_on
    started = time.monotonic()
    ended = await _run_sitting(pool=pool, bus=bus, timeout_sec=timeout_sec, is_idle=is_idle, **call, **sitting)
    deadline = min(time.monotonic() + RIVALS_MAX_SEC, started + timeout_sec - RIVALS_LEASE_MARGIN_SEC)

    async def may_ask() -> bool:
        if is_idle is not None and not await is_idle():
            why = "not_idle"
        elif not await gateway_does_not_embed_wonder(GATEWAY_URL):
            why = "gateway_embeds_wonder"
        elif time.monotonic() + RIVAL_WAIT_SEC > deadline:  # last: the two reads above take time too
            why = "no_time_left"
        else:
            return True
        logger.info("wonder_rivals_wait sitting=%s reason=%s", run_id, why)
        return False

    async def ask_rival(prompt: str) -> tuple[str, Optional[str]]:
        reply, reported = await call_wonder_rival(bus, prompt=prompt, **call)
        return reply, await model_named(pool, gpu_lease, reported)

    left = deadline - time.monotonic()
    if bus is not None and left > RIVAL_WAIT_SEC:
        try:
            # The limit can only cut a database read: no call starts that could still be running then.
            await asyncio.wait_for(
                write_missing_rivals(pool, ask=ask_rival, may_ask=may_ask), left)
        except Exception as exc:  # noqa: BLE001 -- the next sitting tries again. The type only: a fault can quote what it was given
            logger.warning("wonder_rivals_stopped sitting=%s err=%s", run_id, type(exc).__name__)
    return ended


SEAT_LAST_SQL = """
SELECT event FROM gpu_pool_events WHERE lease_id = $1 AND event IN ('granted', 'recalled') ORDER BY generated_at DESC LIMIT 1
"""
SEAT_CAME_SQL = """
SELECT EXISTS (SELECT 1 FROM gpu_pool_events WHERE work_class = 'wonder' AND generated_at > now() - interval '1 day'
               AND holder = $1 AND event = 'granted')
"""
SEAT_MODEL_SQL = """
SELECT detail->'grant'->>'model_file' FROM gpu_pool_events WHERE lease_id = $1 AND event = 'granted' ORDER BY generated_at DESC LIMIT 1
"""


async def seat_came(pool: Any, run_id: str) -> str:
    """`came`, `never` or `unknown`: did the pool give this sitting's run a seat? Read from the pool's own events."""
    try:
        return "came" if await pool.fetchval(SEAT_CAME_SQL, durable_run_holder(run_id), timeout=5) else "never"
    except Exception as exc:  # noqa: BLE001 -- not knowing is its own answer
        logger.warning("wonder_seat_state_unread err=%s", type(exc).__name__)
        return "unknown"


async def seat_recalled(pool: Any, gpu_lease: Optional[GpuLeaseRefV1]) -> bool:
    """The pool has asked for this sitting's seat back (Juniper unlent the card, or its owner waits). Unknown is no."""
    if gpu_lease is None:
        return False
    try:
        return await pool.fetchval(SEAT_LAST_SQL, gpu_lease.lease_id, timeout=5) == "recalled"
    except Exception as exc:  # noqa: BLE001 -- the pool still enforces its own recall
        logger.warning("wonder_seat_state_unread err=%s", type(exc).__name__)
        return False


async def model_named(pool: Any, gpu_lease: Optional[GpuLeaseRefV1], reported: Optional[str]) -> Optional[str]:
    """The model file on the seat, so a position and its rivals are named by one source. The roads name one model differently:
    Orion's turns report the route ("wonder"), the bus reports the file. Stored now, because the pool's events are kept 30 days."""
    try:
        name = await pool.fetchval(SEAT_MODEL_SQL, gpu_lease.lease_id, timeout=5) if gpu_lease is not None else None
    except Exception as exc:  # noqa: BLE001 -- a name never stops a sitting; the row then says where its name came from
        logger.warning("wonder_seat_model_unread err=%s", type(exc).__name__)
        name = None
    return str(name) if name else (f"reported:{reported}" if reported else None)


async def _run_sitting(
    *,
    pool: Any,
    bus: Any,
    source_ref: Any,
    cortex_request_channel: str,
    cortex_result_prefix: str,
    durable_runs_url: str,
    hub_url: str,
    run_id: str,
    timeout_sec: float,
    gpu_lease: Optional[GpuLeaseRefV1],
    is_idle: Optional[Any] = None,
    now: Optional[datetime] = None,
    turn_corr: Optional[str] = None,
) -> str:
    """Run one complete opening OR closing wonder sitting from Hub under the durable run's lease. Safe to run again: a
    finished sitting gives back how it ended, and an open one carries on from its saved turns."""
    now = now or datetime.now(timezone.utc)
    saved = await PostgresWonderStore(pool).get_sitting(run_id) or {}
    if saved.get("outcome"):
        return str(saved["outcome"])
    # Asked first: a sitting that waited for the GPU while Juniper began to talk has not started, and costs nothing.
    if is_idle is not None and not await is_idle():
        raise RuntimeError(WONDER_NOT_IDLE)

    async def publish_choice(payload: Mapping[str, Any]) -> None:
        if bus is None or source_ref is None:
            return
        await bus.publish(
            PERSONALITY_CHOICE_CHANNEL,
            BaseEnvelope(
                kind=PERSONALITY_CHOICE_KIND,
                source=source_ref,
                correlation_id=uuid4(),
                payload=dict(payload),
            ),
        )

    store = PostgresWonderStore(pool, publish_choice=publish_choice)
    await store.seed_threads()

    holding = await fetch_prime_holding_words(bus)
    # A retry after turn 1 is the same sitting on the same thread, whatever has become due since: its own new page can make
    # its thread due. Orion's PICK counts into the list they were shown, so that list is kept too, never drawn again.
    shown_offers = await offers_already_shown(store, run_id)
    if shown_offers:
        due_thread = None
    elif saved.get("kind") == "take_a_stand" and await store.get_turn(run_id, 1):
        due_thread = next(t for t in await store.list_threads() if t["thread_id"] == saved["thread_id"])
    else:
        due_thread = await store.find_thread_due_for_closing()

    token = register_sitting_token(run_id, allow_living_it=False)
    served_model_holder: dict[str, Optional[str]] = {"model": None}

    async def ask(step: str, prompt: str, turn_n: int = 1, allow_living_it: bool = False) -> str:
        set_sitting_living_it(run_id, allow_living_it)
        text, model = await run_wonder_grounded_turn(
            bus,
            sitting_id=run_id,
            turn_n=turn_n,
            prompt=prompt,
            token=token,
            hub_url=hub_url,
            holding=holding,
            allow_living_it=allow_living_it,
            gpu_lease=gpu_lease,
            timeout_sec=min(float(timeout_sec), 580.0),
            now=datetime.now(timezone.utc),
            page_turn=step == PAGE_STEP,
            corr=wonder_turn_correlation_id(turn_corr, turn_n) if turn_corr else None,
        )
        served_model_holder["model"] = await model_named(pool, gpu_lease, model) or served_model_holder["model"]
        return text

    async def classify_move(writing: str) -> str:
        return await call_wonder_move(
            bus,
            cortex_request_channel=cortex_request_channel,
            cortex_result_prefix=cortex_result_prefix,
            source_ref=source_ref,
            task="move",
            writing=writing,
            run_id=run_id,
            gpu_lease=gpu_lease,
        )

    async def second_reading(holds: str, so: str, choice_words: str) -> Optional[str]:
        p = wa.second_reading_prompt(holds=holds, so=so, choice_words=choice_words)
        return await call_wonder_move(
            bus,
            cortex_request_channel=cortex_request_channel,
            cortex_result_prefix=cortex_result_prefix,
            source_ref=source_ref,
            task="second_reading",
            prompt=p,
            run_id=run_id,
            gpu_lease=gpu_lease,
        )

    sittings = WonderSittings(
        store=store,
        ask=ask,
        classify_move=classify_move,
        second_reading=second_reading,
        is_idle=is_idle,
        confirm_answers=lambda sid: confirm_wonder_answers(pool, sitting_id=sid),
        release_answers=lambda sid: release_wonder_answers(pool, sitting_id=sid),
        close_now=lambda shown_id: close_wonder_now(durable_runs_url, run_id=run_id, shown_id=shown_id),
    )

    try:
        if due_thread is not None:
            return await sittings.sit_close(
                run_id,
                thread=due_thread,
                get_served_model=lambda: served_model_holder["model"],
            )

        # An answer that came after turn 1 waits for the next sitting: this one has no turn left to show it in.
        ended_cards = [] if shown_offers else await take_wonder_answers(pool, sitting_id=run_id)
        answered_card = next(
            (c for c in ended_cards if str(c.get("status") or "").lower() == "answered" and c.get("answer")),
            None,
        )
        threads = await store.list_threads()
        quiet_due = await store.find_quiet_due_threads(now)
        asked: dict[str, tuple[str, str]] = {}
        try:
            asked = {} if shown_offers else await store.asked_threads()
        except Exception as exc:  # noqa: BLE001 -- they wait for the next sitting
            logger.warning("wonder_asked_unread sitting=%s err=%s", run_id, type(exc).__name__)
        tensions_unread: list[str] = []
        tensions = [] if shown_offers else await gather_live_tensions(pool, now=now, unread=tensions_unread)
        matched: dict[str, wt.TensionItem] = {}
        # Priority 1 tensions already know their thread; pair the rest via wonder_move (task=match).
        for item in tensions:
            if item.thread_id and item.thread_id not in matched:
                matched[item.thread_id] = item
        open_threads = [t for t in threads if t.get("status") == "open"]
        last_tid = await store.last_sitting_thread_id()
        recent_times = await store.recent_thread_times()
        tries: list[str] = []
        draw = tensions
        while True:
            if open_threads and draw:
                pairs: dict[str, wt.TensionItem] = {}
                try:
                    m_reply = await call_wonder_move(
                        bus,
                        cortex_request_channel=cortex_request_channel,
                        cortex_result_prefix=cortex_result_prefix,
                        source_ref=source_ref,
                        task="match",
                        prompt=wt.match_tensions_prompt(open_threads, draw),
                        run_id=run_id,
                        gpu_lease=gpu_lease,
                    )
                    pairs = wt.parse_tension_matches(m_reply, open_threads, draw)
                    tries.append("some" if pairs else wt.why_no_match(m_reply))
                except Exception as exc:  # noqa: BLE001 -- raised, it would give back a seat that took hours to come
                    logger.warning("wonder_pairing_failed sitting=%s err=%s", run_id, type(exc).__name__)
                    tries.append(f"failed:{type(exc).__name__}")
                for tid, item in pairs.items():
                    matched.setdefault(tid, item)
            offered, closed_answer = wt.select_offers(
                threads,
                matched,
                now=now,
                last_sitting_thread_id=last_tid,
                recent_thread_times=recent_times,
                answered_card=answered_card,
                quiet_due_threads=quiet_due,
                asked_threads=asked,
            )
            # The seat can take hours to come and a pairing takes seconds. So a draw that gives no thread to offer is not the
            # end: other letters, dreams, choices and old memories are drawn. A sitting that was already asked something keeps that list (below).
            # A question somebody asked for needs no pairing, so it alone is not enough: Orion would have one thing to pick.
            if any(o.get("tension_kind") != "asked" for o in offered) or shown_offers or saved.get("offered") not in (None, "", "[]", []) or not tries or len(tries) >= MATCH_TRIES:
                break
            seen = {t.ref for t in tensions}
            draw = [t for t in wt.collect_tensions(
                **await draw_life(pool, each=4, unread=tensions_unread),
                far_memories=await draw_old_memories(pool, limit=4, unread=tensions_unread)) if t.ref not in seen]
            if not draw:
                break
            tensions = [*tensions, *draw]
        # A new draw can come back empty (the small model pairs them). The list Orion was already asked about still stands.
        earlier = saved.get("offered") or []
        offered = shown_offers or offered or (json.loads(earlier) if isinstance(earlier, str) else list(earlier))
        if not offered:
            why = "sources_unread" if tensions_unread else "no_tension"
            await release_wonder_answers(pool, sitting_id=run_id)
            await store.save_sitting(
                {
                    "sitting_id": run_id,
                    "kind": "open_out",
                    "offered": [],
                    "finished_at": datetime.now(timezone.utc),
                    "outcome": "gave_up_waiting",
                    "outcome_reason": why,
                    # The seat did come. `gave_up_waiting` alone reads as if it had not.
                    "unreadable": {"offers": tensions_unread, "pairing": tries, "seat": await seat_came(pool, run_id)},
                }
            )
            await store.set_line_state(why, now)
            return why

        if tries:
            await store.save_sitting({"sitting_id": run_id, "kind": "open_out", "unreadable": {"pairing": tries}})
        # Once turn 2 is saved its surprise is the one Orion saw: nothing is drawn again.
        surprise_unread: list[str] = []
        surprise = None
        if not await store.get_turn(run_id, 2):
            recent_surprises = await store.recent_surprise_refs(days=wt.SURPRISE_NO_REPEAT_DAYS, now=now)
            surprise = await gather_live_surprises(pool, recent_refs=recent_surprises, unread=surprise_unread)
        # Integration gate (section 10): the opening reads the now, under wonder's own reader key.
        alive, shown_id, now_kept = ([], "", "") if shown_offers else await read_wonder_now(durable_runs_url, run_id=run_id)
        if not shown_offers:
            alive = [*await newest_wants(pool), *alive]
        return await sittings.sit(
            run_id,
            alive_today=alive,
            now_read=shown_id,
            now_kept=now_kept,
            offered=offered,
            ended_cards=ended_cards,
            closed_answer=closed_answer,
            surprise=surprise,
            offers_unread=tensions_unread,
            surprise_unread=surprise_unread,
            get_served_model=lambda: served_model_holder["model"],
        )
    except Exception as exc:
        await _note_stop(pool, store, run_id, exc)
        raise
    finally:
        revoke_sitting_token(run_id)
