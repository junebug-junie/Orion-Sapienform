"""Relevance pick: at most one of Orion's full lived answers on a turn Juniper typed.

Spec: docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, section 6.

What happens, in order:

1. Gate on who wrote the message (`human_chat_turn_reason`). A workflow turn (curiosity, reading,
   round-ups) gets the gists only, never a full answer, and makes no embed call.
2. Each pinned answer has one candidate text: its question text plus Orion's gist. Candidate
   vectors are never embedded on a turn. A background task embeds them, cached by content hash.
3. One embed of Juniper's message per turn, with a 1.0 s timeout.
4. Both vectors are centered on the mean of Juniper's newest 600 Hub messages and renormalized
   (`orion/world_pulse_read/resonance_similarity.py`, Mu and Viswanath 2018). Raw bge cosine has
   no low value for unrelated text; centered cosine rests near 0.09 (live probe, 2026-12-02).
5. The best candidate at or above LIVED_RELEVANCE_MIN_SCORE goes in full. Otherwise none. The
   trace also names the runner-up and the margin between the two.

An answer whose gist is ``retired`` (Orion withdrew it) is never a candidate. An answer whose gist
is ``stale`` (the answer was rewritten after its gist) or ``missing`` stays eligible and scores on
question text alone — the same fallback ``candidate_text`` already uses for missing — so a fresh
rewrite can still be the full answer until the next gist catch-up.

A band check guards the pick. At every center build, and whenever a candidate text changes, the
share of the 600 build messages that would fire must sit between 1 and 15 percent. Outside that
band the full-answer pick switches off (gists still render) and every turn's trace says
`center_out_of_band`. Every human turn past the gate also carries ``band_ok``, ``fire_rate`` and
``center_age_h``, so the off state shows on the turn itself; scripts/check_lived_block_health.py
fails on it.

A center older than CENTER_MAX_AGE_SEC is never used: the turn says ``center_stale`` until a
rebuild lands. A failed background step (candidate embeds or the center build) waits
BUILD_RETRY_AFTER_SEC before the next try, and the turn trace says which step failed
(``warm_failed``).

Privacy: message text is embedded and discarded. The 600 message vectors stay in this process.
Only their mean, a count and the band result go to Redis. Logs and traces hold question ids,
scores and counts, never text.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Dict, Optional, Sequence
from uuid import uuid4

from orion.curiosity.self_question_pool import is_voice_question
from orion.schemas.said import words_are_junipers_sql
from orion.text_fit import fit_to_budget
from orion.world_pulse_read.resonance_similarity import center, dot, mean_vector

from .current_turn_llm_signals import human_chat_turn_reason

logger = logging.getLogger("orion.cortex.exec.lived_relevance")

# Re-fit 2026-12-03 after the first four gists landed (spec §6 step 6 / acceptance "before
# merge"): question-only 0.30 failed pick (themed 16/21, avoiding 7/14). With question+gist
# candidates the unrelated-probe p95 is 0.145 and the related-avoiding right-answer p10 is
# 0.241; 0.22 sits between them and passes pick + the 1–15% fire band (in-sample and
# forward out-of-sample). Juniper kept the pre-gist 0.30 on 2026-12-02 (ticket #4301 Q2).
# Re-run the pick+fire eval again when the remaining gists land.
LIVED_RELEVANCE_MIN_SCORE = 0.22
CENTER_N = 600
MESSAGE_MAX_CHARS = 3000
EMBED_TIMEOUT_SEC = 1.0
# Center build: each of the 600 embeds gets this long; fewer than half succeeding aborts the build.
BUILD_EMBED_TIMEOUT_SEC = 15.0
# Two at a time: the build shares vector-host's CPU with recall's per-turn embeds.
BUILD_CONCURRENCY = 2
# After a failed build, no new attempt for this long (a Juniper turn would otherwise restart it).
BUILD_RETRY_AFTER_SEC = 600
BAND_MIN = 0.01
BAND_MAX = 0.15
# One Redis entry per candidate signature, so two processes holding different candidate snapshots
# (a gist landed and one lane's reader has not refreshed yet) never overwrite each other's band.
CENTER_REDIS_KEY_PREFIX = "orion:lived_relevance:center:v2:"
CENTER_LOCK_KEY = "orion:lived_relevance:build_lock:v2"
CENTER_TTL_SEC = 7 * 86400
# A center past its TTL is rebuilt in the background but still used for one more day; after that
# the pick is off (`center_stale`) until a rebuild lands.
CENTER_MAX_AGE_SEC = CENTER_TTL_SEC + 86400
CENTER_LOCK_TTL_SEC = 1800
FULL_TEXT_CAP = 1200
CENTER_SQL = (
    "SELECT prompt FROM chat_history_log "
    "WHERE source = 'hub_orion' AND prompt IS NOT NULL AND length(prompt) BETWEEN 10 AND 3000 "
    f"AND {words_are_junipers_sql()} "
    "ORDER BY created_at DESC LIMIT :n"
)

Vector = Sequence[float]
Embedder = Callable[[str, float], Awaitable[list[float]]]
MessageLoader = Callable[[], Awaitable[list[str]]]


def candidate_text(answer: Dict[str, Any]) -> str:
    """Question text plus Orion's gist (question text alone while the gist is missing). The probe
    found the question text matched best and the full answer worst."""
    question = str(answer.get("question_text") or "").strip()
    gist = str(answer.get("gist") or "").strip() if answer.get("gist_state") in (None, "current") else ""
    return f"{question}\n{gist}".strip() if gist else question


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


# Retired = Orion withdrew the gist. Stale stays eligible (question-text score) so a rewrite is
# not locked out of the full-answer lane until the next catch-up (Orion's PR #4348 round 2, Q4).
INELIGIBLE_GIST_STATES = ("retired",)


def center_redis_key(signature: str) -> str:
    return f"{CENTER_REDIS_KEY_PREFIX}{signature}"


def candidates_from_ctx(ctx: Dict[str, Any]) -> list[Dict[str, Any]]:
    """The pinned answers the pick may choose from: never the voice question (its note renders
    whole every turn), never blank, never one whose gist Orion retired."""
    raw = ctx.get("orion_lived_answers")
    out = []
    for answer in raw if isinstance(raw, list) else []:
        if not isinstance(answer, dict):
            continue
        qid = str(answer.get("question_id") or "").strip()
        if not qid or is_voice_question(qid) or not str(answer.get("content") or "").strip():
            continue
        if answer.get("gist_state") in INELIGIBLE_GIST_STATES:
            continue
        text = candidate_text(answer)
        if not text:
            continue
        out.append({**answer, "_candidate": text, "_hash": content_hash(text)})
    return out


def _signature(candidates: Sequence[Dict[str, Any]]) -> str:
    return content_hash("|".join(sorted(c["_hash"] for c in candidates)))


@dataclass
class CenterState:
    mean: list[float]
    model: str = ""
    n: int = 0
    built_at: float = 0.0  # epoch seconds
    fire_rate: Optional[float] = None
    band_ok: Optional[bool] = None
    signature: str = ""

    def to_redis(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_redis(cls, raw: Any) -> Optional["CenterState"]:
        if not raw:
            return None
        try:
            data = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            return cls(**{k: data[k] for k in data if k in cls.__dataclass_fields__})
        except (TypeError, ValueError, KeyError):
            return None


def _cos(a: Vector, b: Vector) -> float:
    na = math.sqrt(dot(a, a))
    nb = math.sqrt(dot(b, b))
    return dot(a, b) / (na * nb) if na > 0 and nb > 0 else 0.0


@dataclass
class LivedRelevance:
    """One per process. ``embed(text, timeout)`` returns a vector or raises; ``load_messages()``
    returns Juniper's newest Hub messages (read-only); ``redis`` is optional."""

    embed: Embedder
    load_messages: MessageLoader
    redis: Any = None
    threshold: float = LIVED_RELEVANCE_MIN_SCORE
    model: str = ""
    wall_clock: Callable[[], float] = time.time
    _center: Optional[CenterState] = None
    _build_vecs: list[list[float]] = field(default_factory=list)
    _cand: dict[str, list[float]] = field(default_factory=dict)
    _task: Optional[asyncio.Task] = None
    _failed_at: Optional[float] = None
    _failed_step: str = ""  # "candidate_embed" or "center_build" while a failure is unresolved

    # --- the turn ------------------------------------------------------------------------------

    async def pick(self, ctx: Dict[str, Any], *, enabled: bool = True) -> Dict[str, Any]:
        """Run the pick for one turn. Sets ``ctx["orion_lived_full"]`` when an answer is chosen.
        Returns the trace fields (spec section 7). Never raises."""
        trace: Dict[str, Any] = {"threshold": self.threshold, "full": None, "full_cut": False,
                                 "score": None, "best": None, "message_embed_ms": None}
        candidates = candidates_from_ctx(ctx)
        trace["candidates_cached"] = sum(1 for c in candidates if c["_hash"] in self._cand)
        if not candidates:
            hydrated = ctx.get("orion_lived_answers")
            if isinstance(hydrated, list) and hydrated:
                return {**trace, "reason": "no_answers"}  # answers, but none can be a candidate
            return {**trace, "reason": None}  # keep the lane's own reason (no_answers / read_failed)
        if not enabled:
            return {**trace, "reason": "disabled"}
        human, _evidence = human_chat_turn_reason(ctx)
        if not human:
            return {**trace, "reason": "not_human_turn"}
        if self._failed_step:
            trace["warm_failed"] = self._failed_step
        state = self._center
        if state is not None:
            trace.update(center_age_h=round((self.wall_clock() - state.built_at) / 3600, 1),
                         band_ok=state.band_ok, fire_rate=state.fire_rate)
        if state is None or self._stale(state):
            self.warm(candidates)
            if state is None:
                return {**trace, "reason": "center_warming"}
            if self.wall_clock() - state.built_at > CENTER_MAX_AGE_SEC:
                return {**trace, "reason": "center_stale"}
        missing = [c for c in candidates if c["_hash"] not in self._cand]
        if missing:
            self.warm(candidates)
            return {**trace, "reason": "candidates_warming"}
        if state.signature != _signature(candidates) or state.band_ok is None:
            self.warm(candidates)
            return {**trace, "reason": "center_warming"}
        if not state.band_ok:
            return {**trace, "reason": "center_out_of_band"}
        message = str(ctx.get("user_message") or "").strip()[:MESSAGE_MAX_CHARS]
        if not message:
            return {**trace, "reason": "embed_unavailable"}
        started = time.monotonic()
        try:
            vec = await asyncio.wait_for(self.embed(message, EMBED_TIMEOUT_SEC), timeout=EMBED_TIMEOUT_SEC)
        except Exception as exc:  # noqa: BLE001 -- timeout or embedder down: no full answer
            trace["message_embed_ms"] = round((time.monotonic() - started) * 1000)
            logger.warning("lived_relevance_embed_unavailable err=%s", type(exc).__name__)
            return {**trace, "reason": "embed_unavailable"}
        trace["message_embed_ms"] = round((time.monotonic() - started) * 1000)
        if len(vec) != len(state.mean) or any(len(self._cand[c["_hash"]]) != len(vec) for c in candidates):
            # The embedder changed under us (new model, new length): every cached vector is void.
            logger.warning("lived_relevance_dimension_changed message=%s center=%s", len(vec), len(state.mean))
            self._center, self._cand, self._build_vecs = None, {}, []
            self.warm(candidates)
            return {**trace, "reason": "center_warming"}
        ranked = self.ranked(vec, candidates, state.mean)
        best, score = ranked[0]
        margin = round(score - ranked[1][1], 4) if len(ranked) > 1 else None
        runner_up = ranked[1][0]["question_id"] if len(ranked) > 1 else None
        trace.update(score=round(score, 4), best=best["question_id"])
        if runner_up is not None:
            trace.update(runner_up=runner_up, margin=margin)
        if score < self.threshold:
            return {**trace, "reason": "below_threshold"}
        content = str(best.get("content") or "").strip()
        text = fit_to_budget(content, FULL_TEXT_CAP)
        full_cut = text != content
        ctx["orion_lived_full"] = {
            "question_id": best["question_id"],
            "text": text,
            "written_at": best.get("created_at") or best.get("written_at"),
            "score": round(score, 4),
            "threshold": self.threshold,
            "full_cut": full_cut,
            "margin": margin,
            "runner_up": runner_up,
        }
        return {**trace, "reason": "chosen", "full": best["question_id"], "full_cut": full_cut}

    def ranked(self, vec: Vector, candidates: Sequence[Dict[str, Any]], mean: Vector) -> list[tuple[Dict[str, Any], float]]:
        """Every candidate with its centered score, best first."""
        m = center(vec, mean)
        scored = [(c, dot(m, center(self._cand[c["_hash"]], mean))) for c in candidates]
        return sorted(scored, key=lambda item: item[1], reverse=True)

    def best(self, vec: Vector, candidates: Sequence[Dict[str, Any]], mean: Vector) -> tuple[Dict[str, Any], float]:
        return self.ranked(vec, candidates, mean)[0]

    def _stale(self, state: CenterState) -> bool:
        return self.wall_clock() - state.built_at > CENTER_TTL_SEC

    # --- the background ----------------------------------------------------------------------

    def warm(self, candidates: Sequence[Dict[str, Any]]) -> None:
        """Start the one background task (center, candidate vectors, band) unless it is running."""
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.get_running_loop().create_task(self._warm(list(candidates)))
        self._task.add_done_callback(_log_task_failure)

    def _backing_off(self) -> bool:
        return self._failed_at is not None and self.wall_clock() - self._failed_at < BUILD_RETRY_AFTER_SEC

    def _fail(self, step: str) -> None:
        self._failed_at, self._failed_step = self.wall_clock(), step

    async def _warm(self, candidates: list[Dict[str, Any]]) -> None:
        # One backoff for every step: when vector-host is down, a Juniper turn must not restart
        # candidate embeds or the 600-message build each time.
        if self._backing_off():
            return
        for c in candidates:
            if c["_hash"] not in self._cand:
                try:
                    self._cand[c["_hash"]] = await self.embed(c["_candidate"], BUILD_EMBED_TIMEOUT_SEC)
                except Exception as exc:  # noqa: BLE001
                    self._fail("candidate_embed")
                    logger.warning("lived_relevance_candidate_embed_failed question_id=%s err=%s",
                                   c.get("question_id"), type(exc).__name__)
                    return
        signature = _signature(candidates)
        dim = len(next(iter(self._cand.values()), []))
        # Another process may have built a fresh center for these exact candidates: adopt it.
        shared = await self._load_shared(signature)
        if (shared is not None and not self._stale(shared) and shared.signature == signature
                and shared.band_ok is not None and len(shared.mean) == dim):
            self._center = shared
            self._failed_at, self._failed_step = None, ""
            return
        state = self._center
        usable = (state is not None and not self._stale(state) and self._build_vecs
                  and len(state.mean) == dim)
        if not usable:
            # A fresh build: none in memory, the one here is stale, or it came from Redis without
            # the 600 vectors the band needs (they never leave the process that embedded them).
            built = await self._build(previous=state or shared)
            if built is None:
                return
            state = built
        assert state is not None
        rate = await asyncio.to_thread(self.fire_rate, candidates, state.mean)
        state.fire_rate = round(rate, 4)
        state.band_ok = BAND_MIN <= rate <= BAND_MAX
        state.signature = signature
        self._center = state
        self._failed_at, self._failed_step = None, ""
        await self._store_shared(state)
        if state.band_ok:
            logger.info("lived_relevance_band ok fire_rate=%.4f n=%s", rate, state.n)
        else:
            logger.warning("lived_relevance_out_of_band fire_rate=%.4f n=%s band=%.2f-%.2f",
                           rate, state.n, BAND_MIN, BAND_MAX)

    def fire_rate(self, candidates: Sequence[Dict[str, Any]], mean: Vector) -> float:
        """Share of the build messages whose best centered score is at or above the threshold."""
        if not self._build_vecs:
            return 0.0
        cands = [center(self._cand[c["_hash"]], mean) for c in candidates]
        fired = 0
        for v in self._build_vecs:
            m = center(v, mean)
            if max(dot(m, c) for c in cands) >= self.threshold:
                fired += 1
        return fired / len(self._build_vecs)

    async def _build(self, *, previous: Optional[CenterState]) -> Optional[CenterState]:
        token = await self._take_lock()
        if token is None:
            logger.info("lived_relevance_center_build_skipped reason=locked")
            return None
        try:
            messages = await self.load_messages()
            sem = asyncio.Semaphore(BUILD_CONCURRENCY)

            async def one(text: str) -> Optional[list[float]]:
                async with sem:
                    try:
                        return await self.embed(text[:MESSAGE_MAX_CHARS], BUILD_EMBED_TIMEOUT_SEC)
                    except Exception:  # noqa: BLE001
                        return None

            vecs = [v for v in await asyncio.gather(*(one(m) for m in messages)) if v]
            if len(vecs) < max(1, len(messages) // 2):
                self._fail("center_build")
                logger.warning("lived_relevance_center_build_failed messages=%s embedded=%s", len(messages), len(vecs))
                return None
            mean = await asyncio.to_thread(mean_vector, vecs)
            self._build_vecs = vecs
            state = CenterState(mean=mean, model=self.model, n=len(vecs), built_at=self.wall_clock())
            if previous is not None and len(previous.mean) == len(mean):
                logger.info("lived_relevance_center_rebuilt drift_cos=%.4f n=%s", _cos(previous.mean, mean), len(vecs))
            else:
                logger.info("lived_relevance_center_rebuilt drift_cos=- n=%s", len(vecs))
            return state
        except Exception:
            self._fail("center_build")
            raise
        finally:
            await self._drop_lock(token)

    async def _load_shared(self, signature: str) -> Optional[CenterState]:
        if self.redis is None:
            return None
        try:
            return CenterState.from_redis(await self.redis.get(center_redis_key(signature)))
        except Exception:  # noqa: BLE001
            return None

    async def _store_shared(self, state: CenterState) -> None:
        if self.redis is None:
            return
        try:
            await self.redis.set(center_redis_key(state.signature), state.to_redis(), ex=CENTER_TTL_SEC)
        except Exception:  # noqa: BLE001
            logger.info("lived_relevance_center_store_failed")

    async def _take_lock(self) -> Optional[str]:
        """A token when this process may build, else None. The token makes the release safe: a
        build that outlives the lock never deletes another process's lock."""
        token = uuid4().hex
        if self.redis is None:
            return token
        try:
            ok = await self.redis.set(CENTER_LOCK_KEY, token, nx=True, ex=CENTER_LOCK_TTL_SEC)
            return token if ok else None
        except Exception:  # noqa: BLE001
            return token  # Redis down: build in-process rather than never

    async def _drop_lock(self, token: str) -> None:
        if self.redis is None:
            return
        try:
            held = await self.redis.get(CENTER_LOCK_KEY)
            if (held.decode() if isinstance(held, bytes) else held) == token:
                await self.redis.delete(CENTER_LOCK_KEY)
        except Exception:  # noqa: BLE001
            pass


def _log_task_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("lived_relevance_warm_failed err=%s", type(task.exception()).__name__)


# --- wiring ------------------------------------------------------------------------------------


def http_embedder(url: str) -> Embedder:
    """vector-host `/embedding` (bge-large on CPU), the endpoint recall's lived memory uses."""
    import httpx

    from orion.schemas.vector.schemas import EmbeddingGenerateV1, EmbeddingResultV1

    async def embed(text: str, timeout: float) -> list[float]:
        req = EmbeddingGenerateV1(doc_id=f"lived-relevance-{uuid4()}", text=text)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=req.model_dump(mode="json"))
            resp.raise_for_status()
            result = EmbeddingResultV1.model_validate(resp.json())
        if not result.embedding:
            raise ValueError("embedder returned no vector")
        return list(result.embedding)

    return embed


def sql_message_loader(n: int = CENTER_N) -> MessageLoader:
    """Juniper's newest ``n`` Hub messages, read-only, through the felt-state database URL."""

    async def load() -> list[str]:
        from sqlalchemy import text

        from orion.substrate.felt_state_reader import _database_url, _shared_engine

        def _read() -> list[str]:
            with _shared_engine(_database_url()).connect() as conn:
                return [str(r[0]) for r in conn.execute(text(CENTER_SQL), {"n": n}).all() if r[0]]

        return await asyncio.to_thread(_read)

    return load


_SINGLETON: Optional[LivedRelevance] = None


def get_lived_relevance(*, embed_url: str, redis: Any = None) -> LivedRelevance:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = LivedRelevance(
            embed=http_embedder(embed_url), load_messages=sql_message_loader(), redis=redis,
            model="BAAI/bge-large-en-v1.5",
        )
    elif redis is not None:
        _SINGLETON.redis = redis  # the bus may have reconnected and made a new client
    return _SINGLETON


async def run_lived_relevance(ctx: Dict[str, Any], *, enabled: bool, embed_url: str, redis: Any = None) -> None:
    """The pick for one turn, merged into ``ctx["orion_lived_trace"]``. Never raises. When the lane
    never ran (no trace on ctx) nothing is added: the capsule reports ``lane_absent``."""
    trace = ctx.get("orion_lived_trace")
    if not isinstance(trace, dict):
        return
    try:
        if enabled and embed_url:
            fields = await get_lived_relevance(embed_url=embed_url, redis=redis).pick(ctx, enabled=True)
        else:
            fields = await LivedRelevance(embed=_never, load_messages=_nothing).pick(ctx, enabled=False)
    except Exception:  # noqa: BLE001 -- a pick is never worth a failed turn
        logger.warning("lived_relevance_pick_failed", exc_info=True)
        fields = {"reason": "embed_unavailable"}
    reason = fields.pop("reason", None)
    trace.update(fields)
    if reason:
        trace["reason"] = reason


async def _never(text: str, timeout: float) -> list[float]:
    raise RuntimeError("disabled")


async def _nothing() -> list[str]:
    return []
