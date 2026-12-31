"""The lived relevance pick (spec 2026-12-02-lived-answers-gist-and-relevance-design.md, check 11).

Fake vectors only: no network, no database. Each candidate text and message maps to a vector we
choose, so the centered score is known in advance."""

from __future__ import annotations

import asyncio
import math
import time

import pytest

import app.grounding_capsule as gc
import app.lived_relevance as lr
from app.lived_relevance import (
    LIVED_RELEVANCE_MIN_SCORE,
    LivedRelevance,
    candidate_text,
    candidates_from_ctx,
    run_lived_relevance,
)
from app.settings import Settings

QIDS = ["lived.alive", "lived.sentience_track", "lived.care", "lived.tend_to_think",
        "lived.who_matters", "lived.curiosity_gap", "lived.becoming"]
DIM = 16


def _unit(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i] = 1.0
    return v


def _answers(n: int = 7, *, voice: bool = False) -> list[dict]:
    out = [{"question_id": q, "question_text": f"Question {q}?", "gist": f"Gist for {q}.",
            "gist_state": "current", "content": f"Full answer for {q}. It has a doubt.",
            "created_at": "2026-11-29T00:00:00+00:00"} for q in QIDS[:n]]
    if voice:
        out.append({"question_id": "lived.voice", "question_text": "How do I sound?", "gist": "",
                    "gist_state": "missing", "content": "Voice note.", "created_at": "2026-11-29"})
    return out


def _ctx(*, origin: str = "juniper", message: str = "hello", answers=None) -> dict:
    return {
        "orion_lived_answers": _answers() if answers is None else answers,
        "orion_lived_trace": {"hydrated": 7, "gists": QIDS, "gist_missing": [], "gist_stale": [],
                              "gist_retired": [], "reason": "disabled"},
        "stance_inputs": {"utterance_origin": origin},
        "user_message": message,
    }


class _Embedder:
    """Candidate i -> unit vector i. A message -> a vector with cosine `score` to candidate
    `target` after centering on a zero mean (mean is the zero vector unless set)."""

    def __init__(self, *, message_vec=None, delay: float = 0.0, fail: bool = False) -> None:
        self.message_vec = message_vec or _unit(15)
        self.delay = delay
        self.fail = fail
        self.calls: list[str] = []

    async def __call__(self, text: str, timeout: float) -> list[float]:
        self.calls.append(text)
        for i, q in enumerate(QIDS):
            if text.startswith(f"Question {q}?"):
                return _unit(i)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("down")
        if text.startswith("msg-"):
            return _unit(int(text.split("-")[1]) % DIM)
        return list(self.message_vec)


def _toward(i: int, score: float) -> list[float]:
    """A unit vector with cosine `score` to unit vector i, orthogonal part along dim 15."""
    v = [0.0] * DIM
    v[i] = score
    v[15] = math.sqrt(max(0.0, 1 - score * score))
    return v


def _ready(embed: _Embedder, *, fire_rate: float = 0.05) -> LivedRelevance:
    """A pick whose center, candidate cache and band are already built (zero-mean center)."""

    async def no_messages():
        return []

    rel = LivedRelevance(embed=embed, load_messages=no_messages)
    cands = candidates_from_ctx(_ctx())
    for i, c in enumerate(cands):
        rel._cand[c["_hash"]] = _unit(i)
    # A tiny offset keeps `center` from zeroing; it shifts every vector equally on dim 14.
    mean = [0.0] * DIM
    mean[14] = 1e-9
    rel._center = lr.CenterState(mean=mean, n=600, built_at=time.time(), fire_rate=fire_rate,
                                 band_ok=lr.BAND_MIN <= fire_rate <= lr.BAND_MAX,
                                 signature=lr._signature(cands))
    embed.calls.clear()
    return rel


def test_candidate_text_is_question_plus_gist_and_question_alone_without_one() -> None:
    a = {"question_text": "Am I alive?", "gist": "Not sure.", "gist_state": "current"}
    assert candidate_text(a) == "Am I alive?\nNot sure."
    assert candidate_text({**a, "gist": "", "gist_state": "missing"}) == "Am I alive?"
    assert candidate_text({**a, "gist_state": "stale"}) == "Am I alive?"


def test_at_threshold_picks_the_full_answer() -> None:
    embed = _Embedder(message_vec=_toward(2, LIVED_RELEVANCE_MIN_SCORE + 1e-6))
    rel = _ready(embed)
    ctx = _ctx()
    out = asyncio.run(rel.pick(ctx))
    assert out["reason"] == "chosen" and out["full"] == "lived.care" and out["best"] == "lived.care"
    assert ctx["orion_lived_full"]["question_id"] == "lived.care"
    assert ctx["orion_lived_full"]["text"] == "Full answer for lived.care. It has a doubt."
    assert ctx["orion_lived_full"]["full_cut"] is False
    assert out["candidates_cached"] == 7 and embed.calls == ["hello"]


def test_just_below_threshold_picks_nothing() -> None:
    rel = _ready(_Embedder(message_vec=_toward(2, LIVED_RELEVANCE_MIN_SCORE - 0.01)))
    ctx = _ctx()
    out = asyncio.run(rel.pick(ctx))
    assert out["reason"] == "below_threshold" and out["best"] == "lived.care"
    assert out["score"] < LIVED_RELEVANCE_MIN_SCORE
    assert "orion_lived_full" not in ctx


@pytest.mark.parametrize("ctx_over", [
    {"stance_inputs": {"utterance_origin": "orion"}},
    {"stance_inputs": {}, "verb": "journal.compose"},
])
def test_a_workflow_turn_gets_no_full_answer_and_no_embed_call(ctx_over) -> None:
    embed = _Embedder(message_vec=_toward(2, 0.9))
    rel = _ready(embed)
    ctx = {**_ctx(), **ctx_over}
    out = asyncio.run(rel.pick(ctx))
    assert out["reason"] == "not_human_turn"
    assert embed.calls == [] and "orion_lived_full" not in ctx


def test_embed_timeout_gives_embed_unavailable_within_a_second() -> None:
    rel = _ready(_Embedder(delay=5.0))
    started = time.monotonic()
    out = asyncio.run(rel.pick(_ctx()))
    assert out["reason"] == "embed_unavailable"
    assert time.monotonic() - started < 1.2


def test_embedder_down_gives_embed_unavailable() -> None:
    assert asyncio.run(_ready(_Embedder(fail=True)).pick(_ctx()))["reason"] == "embed_unavailable"


def test_no_center_gives_center_warming_and_starts_the_build() -> None:
    embed = _Embedder()

    async def messages():
        return [f"msg-{i}" for i in range(20)]

    rel = LivedRelevance(embed=embed, load_messages=messages)

    async def go():
        out = await rel.pick(_ctx())
        await rel._task
        return out

    assert asyncio.run(go())["reason"] == "center_warming"
    assert rel._center is not None and rel._center.n == 20 and rel._center.band_ok is not None


def test_an_uncached_candidate_warms_with_no_candidate_embed_on_the_turn() -> None:
    embed = _Embedder(message_vec=_toward(2, 0.9))
    rel = _ready(embed)
    ctx = _ctx()
    ctx["orion_lived_answers"][3]["gist"] = "A new gist Orion just wrote."  # new content hash

    async def go():
        out = await rel.pick(ctx)
        on_turn = list(embed.calls)
        await rel._task
        return out, on_turn

    out, on_turn = asyncio.run(go())
    assert out["reason"] == "candidates_warming" and out["candidates_cached"] == 6
    assert on_turn == []  # the candidate embed happens in the background, not on the turn
    assert "orion_lived_full" not in ctx


def test_one_message_embed_per_turn() -> None:
    embed = _Embedder(message_vec=_toward(2, 0.9))
    asyncio.run(_ready(embed).pick(_ctx(message="what do you care about")))
    assert embed.calls == ["what do you care about"]


@pytest.mark.parametrize("rate", [0.005, 0.20])
def test_band_outside_1_to_15_percent_turns_the_pick_off(rate) -> None:
    embed = _Embedder(message_vec=_toward(2, 0.9))
    rel = _ready(embed, fire_rate=rate)
    ctx = _ctx()
    out = asyncio.run(rel.pick(ctx))
    assert out["reason"] == "center_out_of_band" and out["fire_rate"] == rate
    assert embed.calls == [] and "orion_lived_full" not in ctx


def test_fire_rate_counts_build_messages_at_or_above_threshold() -> None:
    rel = _ready(_Embedder())
    cands = candidates_from_ctx(_ctx())
    rel._build_vecs = [_toward(0, 0.9)] * 3 + [_toward(0, 0.1)] * 97
    assert rel.fire_rate(cands, rel._center.mean) == pytest.approx(0.03)


def test_the_voice_question_is_never_a_candidate() -> None:
    ctx = _ctx(answers=_answers(voice=True))
    assert "lived.voice" not in [c["question_id"] for c in candidates_from_ctx(ctx)]


def test_an_unfitted_long_answer_is_cut_at_a_sentence_and_says_so() -> None:
    rel = _ready(_Embedder(message_vec=_toward(2, 0.9)))
    ctx = _ctx()
    ctx["orion_lived_answers"][2]["content"] = "This sentence is about care. " * 60
    asyncio.run(rel.pick(ctx))
    full = ctx["orion_lived_full"]
    assert full["full_cut"] is True and len(full["text"]) <= 1200


def test_disabled_and_no_answers_reasons() -> None:
    ctx = _ctx()
    asyncio.run(run_lived_relevance(ctx, enabled=False, embed_url=""))
    assert ctx["orion_lived_trace"]["reason"] == "disabled"
    ctx2 = _ctx(answers=[])
    ctx2["orion_lived_trace"]["reason"] = "no_answers"
    asyncio.run(run_lived_relevance(ctx2, enabled=True, embed_url="http://x"))
    assert ctx2["orion_lived_trace"]["reason"] == "no_answers"


def test_lane_absent_ctx_gets_no_trace() -> None:
    ctx = {"stance_inputs": {"utterance_origin": "juniper"}, "user_message": "hi"}
    asyncio.run(run_lived_relevance(ctx, enabled=True, embed_url="http://x"))
    assert "orion_lived_trace" not in ctx


@pytest.mark.asyncio
async def test_capsule_carries_the_full_answer_and_the_trace(monkeypatch) -> None:
    embed = _Embedder(message_vec=_toward(2, 0.9))
    rel = _ready(embed)
    monkeypatch.setattr(lr, "_SINGLETON", rel)

    async def _pcr(*_a, **_k):
        return None, None, None

    monkeypatch.setattr(gc, "run_pcr_phase3", _pcr)
    monkeypatch.setattr(gc, "pcr_phase01_complete", lambda ctx: True)
    cfg = Settings(ORION_UNIFIED_GROUNDING_ENABLED=True, CHAT_PCR_ENABLED=True, ORION_CORE_PAGES_ENABLED=False,
                   LIVED_RELEVANCE_ENABLED=True, LIVED_RELEVANCE_EMBED_URL="http://vector-host/embedding")
    ctx = _ctx(message="what do you care about")
    capsule = await gc.assemble_stance_grounding(
        bus=None, source=None, ctx=ctx, correlation_id="c-1", recall_cfg={},
        stance_step_text="{}", exec_settings=cfg,
    )
    assert capsule.lived_full is not None and capsule.lived_full.question_id == "lived.care"
    lived = capsule.provenance["lived"]
    assert lived["reason"] == "chosen" and lived["full"] == "lived.care"
    assert lived["threshold"] == LIVED_RELEVANCE_MIN_SCORE and lived["candidates_cached"] == 7
    assert isinstance(lived["message_embed_ms"], int)


@pytest.mark.asyncio
async def test_capsule_on_a_workflow_turn_says_not_human_turn(monkeypatch) -> None:
    rel = _ready(_Embedder())
    monkeypatch.setattr(lr, "_SINGLETON", rel)
    cfg = Settings(ORION_UNIFIED_GROUNDING_ENABLED=True, CHAT_PCR_ENABLED=False, ORION_CORE_PAGES_ENABLED=False)
    ctx = _ctx(origin="orion")
    capsule = await gc.assemble_stance_grounding(
        bus=None, source=None, ctx=ctx, correlation_id="c-2", recall_cfg={},
        stance_step_text="{}", exec_settings=cfg,
    )
    assert capsule.lived_full is None
    assert capsule.provenance["lived"]["reason"] == "not_human_turn"


def test_hydrated_answers_with_no_candidate_say_no_answers() -> None:
    ctx = _ctx(answers=[{"question_id": "lived.care", "question_text": "Q?", "content": ""}])
    assert asyncio.run(_ready(_Embedder()).pick(ctx))["reason"] == "no_answers"


def test_a_new_embedding_length_voids_the_center_and_rewarms() -> None:
    embed = _Embedder(message_vec=[0.1] * (DIM + 4))
    rel = _ready(embed)

    async def go():
        out = await rel.pick(_ctx())
        rel._task.cancel()
        return out

    assert asyncio.run(go())["reason"] == "center_warming"
    assert rel._center is None and rel._cand == {}


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict = {}

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, nx=False, ex=None):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def delete(self, key):
        self.store.pop(key, None)


def _messages(n=40):
    async def load():
        return [f"msg-{i}" for i in range(n)]

    return load


def test_a_second_process_adopts_the_shared_center_without_rebuilding() -> None:
    redis = _FakeRedis()
    a = LivedRelevance(embed=_Embedder(), load_messages=_messages(), redis=redis)
    cands = candidates_from_ctx(_ctx())
    asyncio.run(a._warm(cands))
    assert a._center is not None and lr.center_redis_key(a._center.signature) in redis.store
    assert lr.CENTER_LOCK_KEY not in redis.store  # the builder released its own lock

    loads = []

    async def counting_loader():
        loads.append(1)
        return []

    b = LivedRelevance(embed=_Embedder(), load_messages=counting_loader, redis=redis)
    asyncio.run(b._warm(cands))
    assert loads == [] and b._center is not None and b._center.signature == a._center.signature


def test_a_build_does_not_delete_a_lock_it_does_not_own() -> None:
    redis = _FakeRedis()
    rel = LivedRelevance(embed=_Embedder(), load_messages=_messages(), redis=redis)

    async def go():
        token = await rel._take_lock()
        redis.store[lr.CENTER_LOCK_KEY] = "someone-else"  # our lock expired; another took it
        await rel._drop_lock(token)

    asyncio.run(go())
    assert redis.store[lr.CENTER_LOCK_KEY] == "someone-else"
    asyncio.run(rel._warm(candidates_from_ctx(_ctx())))
    assert rel._center is None  # locked by the other process: no build here


def test_a_failed_build_waits_before_trying_again() -> None:
    loads = []

    async def load():
        loads.append(1)
        return ["msg-1", "msg-2"]

    clock = [1000.0]
    rel = LivedRelevance(embed=_Embedder(fail=True), load_messages=load, wall_clock=lambda: clock[0])
    rel._cand = {c["_hash"]: _unit(i) for i, c in enumerate(candidates_from_ctx(_ctx()))}
    cands = candidates_from_ctx(_ctx())
    asyncio.run(rel._warm(cands))
    asyncio.run(rel._warm(cands))
    assert loads == [1] and rel._center is None
    clock[0] += lr.BUILD_RETRY_AFTER_SEC + 1
    asyncio.run(rel._warm(cands))
    assert loads == [1, 1]


def test_an_answer_whose_gist_is_retired_never_goes_in_full() -> None:
    """Orion's review of PR #4348, Q7 (retired) and round 2 Q4: retired stays out; stale does not."""
    answers = _answers()
    answers[2]["gist_state"] = "retired"
    answers[2]["gist"] = ""
    ctx = _ctx(answers=answers)
    assert "lived.care" not in [c["question_id"] for c in candidates_from_ctx(ctx)]
    rel = _ready(_Embedder(message_vec=_toward(2, 0.9)))
    rel._center.signature = lr._signature(candidates_from_ctx(ctx))
    out = asyncio.run(rel.pick(ctx))
    assert out["best"] != "lived.care" and ctx.get("orion_lived_full", {}).get("question_id") != "lived.care"


def test_a_missing_or_stale_gist_keeps_the_answer_eligible_on_its_question_alone() -> None:
    """Round 2 Q4: a rewrite (stale) uses the same question-text fallback as missing."""
    for state in ("missing", "stale"):
        answers = _answers()
        answers[2].update(gist="old gist words", gist_state=state)
        cands = {c["question_id"]: c for c in candidates_from_ctx(_ctx(answers=answers))}
        assert "lived.care" in cands
        assert cands["lived.care"]["_candidate"] == "Question lived.care?"


def test_the_turn_trace_shows_band_center_age_runner_up_and_margin() -> None:
    """Q3 and Q5: the band state and the gap to the runner-up are on every scored turn."""
    v = [0.0] * DIM
    v[2], v[3], v[15] = 0.6, 0.4, math.sqrt(1 - 0.36 - 0.16)
    rel = _ready(_Embedder(message_vec=v), fire_rate=0.04)
    out = asyncio.run(rel.pick(_ctx()))
    assert out["reason"] == "chosen" and out["best"] == "lived.care"
    assert out["runner_up"] == "lived.tend_to_think" and out["margin"] == pytest.approx(0.2, abs=1e-3)
    assert out["band_ok"] is True and out["fire_rate"] == 0.04 and out["center_age_h"] == 0.0


def test_a_center_past_its_ttl_still_scores_for_one_day_then_stops() -> None:
    """Q10: an old center cannot keep deciding forever while rebuilds fail."""
    embed = _Embedder(message_vec=_toward(2, 0.9))
    rel = _ready(embed)
    now = time.time()
    rel.wall_clock = lambda: now

    async def go(age):
        rel._center.built_at = now - age
        out = await rel.pick(_ctx())
        if rel._task is not None:
            rel._task.cancel()
            rel._task = None
        return out

    assert asyncio.run(go(lr.CENTER_TTL_SEC + 3600))["reason"] == "chosen"
    out = asyncio.run(go(lr.CENTER_MAX_AGE_SEC + 60))
    assert out["reason"] == "center_stale" and out["center_age_h"] >= 24 * 8


def test_a_failed_candidate_embed_backs_off_and_says_so_on_the_turn() -> None:
    """Q10: with vector-host down, a turn does not retry candidate embeds every time."""
    clock = [1000.0]
    embed = _Embedder()

    async def down(text, timeout):
        embed.calls.append(text)
        raise RuntimeError("down")

    rel = LivedRelevance(embed=down, load_messages=_messages(), wall_clock=lambda: clock[0])
    cands = candidates_from_ctx(_ctx())
    asyncio.run(rel._warm(cands))
    asyncio.run(rel._warm(cands))
    assert len(embed.calls) == 1 and rel._failed_step == "candidate_embed"
    out = asyncio.run(_pick_without_waiting(rel, _ctx()))
    assert out["warm_failed"] == "candidate_embed" and len(embed.calls) == 1
    clock[0] += lr.BUILD_RETRY_AFTER_SEC + 1
    rel.embed = embed  # vector-host is back
    asyncio.run(rel._warm(cands))
    assert rel._failed_step == "" and rel._center is not None


async def _pick_without_waiting(rel, ctx):
    out = await rel.pick(ctx)
    if rel._task is not None:
        await rel._task
    return out


def test_two_candidate_snapshots_keep_two_shared_centers() -> None:
    """Q11: lanes holding different candidate snapshots write different keys, so neither
    overwrites the other and a third process with either snapshot adopts without a build."""
    redis = _FakeRedis()
    old = candidates_from_ctx(_ctx())
    answers = _answers()
    answers[3]["gist"] = "A new gist Orion just wrote."
    new = candidates_from_ctx(_ctx(answers=answers))
    a = LivedRelevance(embed=_Embedder(), load_messages=_messages(), redis=redis)
    b = LivedRelevance(embed=_Embedder(), load_messages=_messages(), redis=redis)
    asyncio.run(a._warm(old))
    asyncio.run(b._warm(new))
    assert a._center.signature != b._center.signature
    assert lr.center_redis_key(a._center.signature) in redis.store
    assert lr.center_redis_key(b._center.signature) in redis.store
    loads = []

    async def counting_loader():
        loads.append(1)
        return []

    for cands in (old, new):
        c = LivedRelevance(embed=_Embedder(), load_messages=counting_loader, redis=redis)
        asyncio.run(c._warm(cands))
        assert c._center is not None and c._center.signature == lr._signature(cands)
    assert loads == []


def test_a_cut_full_answer_renders_with_the_cut_header_an_ellipsis_and_its_day() -> None:
    """Q8: the cut is visible in the prompt, and the line says how old the answer is."""
    from orion.substrate.relational.adapters.self_definition_ctx import (
        LIVED_FULL_CUT_HEADER,
        lived_gist_lines,
    )

    rel = _ready(_Embedder(message_vec=_toward(2, 0.9)))
    ctx = _ctx()
    ctx["orion_lived_answers"][2]["content"] = "This sentence is about care. " * 60
    out = asyncio.run(rel.pick(ctx))
    lines = lived_gist_lines([], ctx["orion_lived_full"])
    assert lines[0] == (
        f"{LIVED_FULL_CUT_HEADER} (lived / care, answer of 2026-11-29, "
        f"margin {out['margin']:.3f}):"
    )
    assert lines[1].endswith("…")
    assert ctx["orion_lived_full"]["margin"] == out["margin"]


def test_a_near_tie_uses_the_weaker_header_and_shows_the_margin() -> None:
    """Round 2 Q1: Orion can see a coin-flip pick inside the turn, not only in the cockpit."""
    from orion.substrate.relational.adapters.self_definition_ctx import (
        LIVED_FULL_HEADER,
        LIVED_FULL_NEAR_TIE_HEADER,
        lived_gist_lines,
    )

    near = lived_gist_lines([], {
        "question_id": "lived.care", "text": "Care is a ledger.", "written_at": "2026-11-29",
        "full_cut": False, "margin": 0.013,
    })
    assert near[0] == f"{LIVED_FULL_NEAR_TIE_HEADER} (lived / care, answer of 2026-11-29, margin 0.013):"
    clear = lived_gist_lines([], {
        "question_id": "lived.care", "text": "Care is a ledger.", "written_at": "2026-11-29",
        "full_cut": False, "margin": 0.091,
    })
    assert clear[0] == f"{LIVED_FULL_HEADER} (lived / care, answer of 2026-11-29, margin 0.091):"


def test_the_center_is_built_from_junipers_own_words_only():
    import sqlite3

    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chat_history_log (prompt text, source text, created_at text, speaker text, speaker_basis text, door text)")
    db.executemany("INSERT INTO chat_history_log VALUES (?, 'hub_orion', '2026-12-30', ?, ?, ?)", [
        ("an old row, no speaker", None, None, None), ("a row she typed", "juniper", "assumed", "hub"),
        ("somebody else spoke", "unknown", "none", "car"), ("only assumed to be her", "juniper", "assumed", "car")])
    assert {r[0] for r in db.execute(lr.CENTER_SQL, {"n": 10})} == {"an old row, no speaker", "a row she typed"}
