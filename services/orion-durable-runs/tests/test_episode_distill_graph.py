"""memory.episode_distill: one closed episode distilled under a GPU pool hold, persisted in shadow.

Real LangGraph interrupts + checkpointer, with the fake pool from test_admitted_graph (queued until
``grant()``). Proves: the turns are read before any hold is asked for; a busy pool is a checkpointed
wait, not an attempt; the LLM call attaches to the run's hold; an unparseable answer is a bounded,
backed-off attempt; the hold is released before persisting; persist receives validated memories
(an unverifiable quote never reaches it).
"""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from test_admitted_graph import CFG, World
from app.admission_runtime import AdmissionRuntime
from app.admitted_graph import AdmissionDeps, HoldLost, HoldRecalled
from app.episode_distill_graph import (
    build_episode_distill_graph,
    finish_detail,
    rendered_prompt_version,
    request_from_closed_event,
)
from orion.cognition.model_output import AnswerCutAtMaxTokens
from orion.memory.episode.distill import split_point, turns_from_rows, turns_to_state
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.memory_episode import MEMORY_EPISODE_DISTILL_WORKFLOW, EpisodeDistillBriefV1

T0 = datetime(2026, 9, 28, 12, 26, tzinfo=timezone.utc)
BRIEF = {"episode_id": "ep-1", "turn_ids": ["c-1", "c-2"], "started_at": T0.isoformat(),
         "ended_at": (T0 + timedelta(hours=3)).isoformat(), "close_reason": "v2:phase_next_day",
         "llm_route": "memory_distill", "timeout_sec": 30.0}
# Example text: made-up messages, replies and memories.
ROWS = [
    {"correlation_id": "c-1", "prompt": "Off to Dayton now and should be home by Thursday.",
     "response": "Dayton! Safe travels.", "created_at": T0},
    {"correlation_id": "c-2", "prompt": "Run github compactor.", "response": "Workflow: GitHub Compactor",
     "created_at": T0 + timedelta(hours=3)},
]
GOOD = ('{"memories": ['
        '{"purpose": "happened", "voice": "juniper_said", "statement": "Juniper went to Dayton and returns Thursday.",'
        ' "referents": [{"key": "event:dayton-festival-2026-09", "aliases": ["dayton"]}],'
        ' "evidence": [{"turn": "t1", "field": "prompt", "quote": "Off to Dayton"}]},'
        '{"purpose": "about_juniper", "voice": "juniper_said", "statement": "Juniper said she loves singing in Dayton.",'
        ' "evidence": [{"turn": "t1", "field": "prompt", "quote": "I love singing"}]}'
        '], "questions": []}')


def initial():
    return {"run_id": "memdistill-ep-1", "correlation_id": "ep-1", "workflow": MEMORY_EPISODE_DISTILL_WORKFLOW,
            "attempt": 0, "admission": {"resource": "llm.route.memory_distill"}, "brief": dict(BRIEF)}


class Distiller:
    def __init__(self, world, answers):
        self.world, self.answers = world, list(answers)
        self.loads, self.calls, self.persisted = 0, [], []

    async def load(self, brief):
        assert isinstance(brief, EpisodeDistillBriefV1)
        self.loads += 1
        return {"turns": turns_to_state(turns_from_rows(ROWS)), "candidate_referents": ["person:juniper"]}

    async def call_llm(self, prompt, *, brief, run_id, correlation_id, gpu_lease):
        assert gpu_lease.model_dump() == self.world.ref()        # attaches to the run's hold
        assert "Off to Dayton" in prompt and "COMMAND" in prompt
        self.calls.append(correlation_id)
        answer = self.answers.pop(0)
        text, finish = answer if isinstance(answer, tuple) else (answer, "stop")
        return {"text": text, "finish_reason": finish,
                "usage": {"prompt_tokens": 900, "completion_tokens": 120},
                "model": "qwen-27b", "latency_ms": 4200}

    async def persist(self, **kw):
        assert self.world.releases[-1] == "persist"            # hold let go before the write
        self.persisted.append(kw)
        r = kw["result"]
        return {"memories": len(r.memories), "rejections": len(r.rejections), "questions": len(r.questions),
                "downgrades": r.downgrades}


def graph(world, saver, d, max_attempts=3, link=None):
    return build_episode_distill_graph(
        d.load, d.call_llm, d.persist,
        AdmissionDeps(world.register, world.lease, world.execute, world.release, world.event,
                      now=lambda: world.now, max_attempts=max_attempts),
        saver, link=link)


class CheckingDistiller(Distiller):
    """The distill answer first, then supersede-check answers on the same hold (issue #3587)."""

    def __init__(self, world, answers):
        super().__init__(world, answers)
        self.check_briefs = []

    async def call_llm(self, prompt, *, brief, run_id, correlation_id, gpu_lease, **kw):
        if prompt.startswith("CHECK:"):
            assert gpu_lease.model_dump() == self.world.ref()    # the check rides the same hold
            assert kw == {"purpose": "memory_supersede_check", "temperature": 0.0}
            self.check_briefs.append(brief)
            return {"text": "yes", "finish_reason": "stop"}
        return await super().call_llm(prompt, brief=brief, run_id=run_id, correlation_id=correlation_id,
                                      gpu_lease=gpu_lease)


def test_supersede_check_runs_on_the_hold_and_its_links_reach_persist():
    async def link(result, ask, *, episode_id, **_kw):
        assert episode_id == "ep-1"
        assert [m.statement for m in result.memories] == ["Juniper went to Dayton and returns Thursday."]
        assert await ask("CHECK: does B correct A?") == "yes"
        from orion.memory.episode.supersede import CHECK_VERSION

        return {"links": [{"old_id": "old-1", "new_id": result.memories[0].memory_id, "reason": "r",
                           "check_version": CHECK_VERSION, "relation": "correction"}],
                "asked": 1, "apply": "on", "refused_because": []}

    async def run():
        world, saver = World(), InMemorySaver()
        d = CheckingDistiller(world, [GOOD])
        await asyncio.wait_for(graph(world, saver, d, link=link).ainvoke(initial(), CFG), 1)
        world.grant()
        result = await graph(world, saver, d, link=link).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed"
        from orion.memory.episode.supersede import CHECK_MAX_TOKENS
        assert [b.max_tokens for b in d.check_briefs] == [CHECK_MAX_TOKENS] == [300]
        assert d.check_briefs[0].timeout_sec <= 120
        assert d.persisted[0]["supersede_links"][0]["old_id"] == "old-1"
        assert d.persisted[0]["supersede_plan"]["apply"] == "on"   # the whole plan reaches the audit row
        assert result["supersede"]["asked"] == 1

    asyncio.run(run())


def test_a_plan_that_does_not_say_apply_on_reaches_persist_with_no_links():
    """Issue #3659: a degraded plan (or one checkpointed before the rule) applies nothing."""
    async def link(result, ask, *, episode_id, **_kw):
        mine = result.memories[0].memory_id
        return {"links": [{"old_id": "old-1", "new_id": mine, "reason": "r"}], "asked": 1, "dense": "unavailable"}

    async def run():
        world, saver = World(), InMemorySaver()
        d = Distiller(world, [GOOD])
        await asyncio.wait_for(graph(world, saver, d, link=link).ainvoke(initial(), CFG), 1)
        world.grant()
        result = await graph(world, saver, d, link=link).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed" and "supersede_links" not in d.persisted[0]

    asyncio.run(run())


def test_an_episode_of_missed_turns_is_never_checked_for_supersede():
    """Issue #5194: it is distilled late, so its memories would look newer than things said since."""
    async def link(result, ask, **_kw):
        raise AssertionError("the check must not run")

    async def run():
        world, saver = World(), InMemorySaver()
        d = Distiller(world, [GOOD])
        start = initial()
        start["brief"] = {**start["brief"], "close_reason": "late:missed_turn"}
        await asyncio.wait_for(graph(world, saver, d, link=link).ainvoke(start, CFG), 1)
        world.grant()
        result = await graph(world, saver, d, link=link).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed" and "supersede_links" not in d.persisted[0]
        assert result["supersede"]["error"] == "late_missed_turn"
        # The distiller dated none of them: the chat's own time, not the late write time.
        ended = EpisodeDistillBriefV1.model_validate(start["brief"]).ended_at
        assert {m.occurred_at for m in d.persisted[0]["result"].memories} == {ended}

    asyncio.run(run())


def test_a_failing_supersede_check_links_nothing_and_never_fails_the_run():
    async def link(result, ask, **_kw):
        raise RuntimeError("index down")

    async def run():
        world, saver = World(), InMemorySaver()
        d = Distiller(world, [GOOD])
        await asyncio.wait_for(graph(world, saver, d, link=link).ainvoke(initial(), CFG), 1)
        world.grant()
        result = await graph(world, saver, d, link=link).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed" and len(d.calls) == 1
        assert "supersede_links" not in d.persisted[0]
        assert result["supersede"] == {"links": [], "held_links": [], "asked": 0, "check_errors": 0,
                                       "ask_ms": 0, "error": "RuntimeError"}

    asyncio.run(run())


def test_a_slow_supersede_check_times_out_without_costing_an_attempt(monkeypatch):
    import app.episode_distill_graph as g

    monkeypatch.setattr(g, "SUPERSEDE_NODE_BUDGET_SEC", 0.05)

    async def link(result, ask, **_kw):
        await asyncio.sleep(5)

    async def run():
        world, saver = World(), InMemorySaver()
        d = Distiller(world, [GOOD])
        await asyncio.wait_for(graph(world, saver, d, link=link).ainvoke(initial(), CFG), 1)
        world.grant()
        result = await asyncio.wait_for(graph(world, saver, d, link=link).ainvoke(Command(resume={}), CFG), 3)
        assert result["status"] == "completed" and result["attempt"] == 1 and len(d.calls) == 1
        assert result["supersede"]["links"] == [] and "supersede_links" not in d.persisted[0]

    asyncio.run(run())


def test_loads_first_waits_for_the_hold_then_distills_and_persists_validated_memories():
    async def run():
        world, saver = World(), InMemorySaver()
        d = Distiller(world, [GOOD])
        await asyncio.wait_for(graph(world, saver, d).ainvoke(initial(), CFG), 1)
        snap = await graph(world, saver, d).aget_state(CFG)
        assert snap.next == ("resource_wait",)
        assert d.loads == 1 and d.calls == [] and snap.values.get("attempt", 0) == 0
        world.grant()
        result = await graph(world, saver, d).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed"
        assert len(d.calls) == 1 and d.loads == 1                 # resumed: not re-read
        kw = d.persisted[0]
        assert kw["episode_id"] == "ep-1" and kw["model_route"] == "memory_distill"
        assert kw["usage"] == {"prompt_tokens": 900, "completion_tokens": 120}
        kept = kw["result"].memories
        assert [m.statement for m in kept] == ["Juniper went to Dayton and returns Thursday."]
        assert [r.reason for r in kw["result"].rejections] == ["no_verified_quote"]
        assert kw["coverage"] == 1.0                              # the only content turn is cited
        assert finish_detail(result) == {"line": "memory", "episode_id": "ep-1", "turns": 2, "memories": 1,
                                         "rejections": 1, "questions": 0, "downgrades": 0, "attempts": 1}

    asyncio.run(run())


def test_an_episode_whose_every_memory_is_rejected_finishes_after_one_answer():
    """Somebody at the car spoke and the distiller wrote it all as Juniper's: nothing to keep, nothing to try again."""
    async def run():
        world, saver = World(), InMemorySaver()
        d = Distiller(world, [GOOD])

        async def load(brief):
            said = {"speaker": "juniper", "speaker_basis": "assumed", "door": "car"}
            return {"turns": turns_to_state(turns_from_rows([{**row, **said} for row in ROWS])), "candidate_referents": []}

        d.load = load
        await asyncio.wait_for(graph(world, saver, d).ainvoke(initial(), CFG), 1)
        world.grant()
        result = await graph(world, saver, d).ainvoke(Command(resume={}), CFG)
        assert (result["status"], result["attempt"], len(d.calls), len(d.persisted)) == ("completed", 1, 1, 1)
        assert [r.reason for r in d.persisted[0]["result"].rejections] == [
            "somebody_elses_words_labelled_as_junipers", "no_verified_quote"]
        assert d.persisted[0]["coverage"] is None                 # no turn of Juniper's to cover
        assert (finish_detail(result)["memories"], finish_detail(result)["rejections"]) == (0, 2)

    asyncio.run(run())


def _regranting_release(world):
    async def release(state, reason, keep_requeued=False):
        world.releases.append(reason)
        return {"lease": None, "hold": None}
    return release


def test_unparseable_answer_is_a_backed_off_attempt():
    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        world.release = _regranting_release(world)
        d = Distiller(world, ["Sorry, I can't produce JSON right now.", GOOD])
        await graph(world, saver, d).ainvoke(initial(), CFG)
        snap = await graph(world, saver, d).aget_state(CFG)
        assert snap.next == ("retry_wait",)
        assert snap.values["attempt"] == 1 and "distill_no_json_object" in snap.values["last_error"]
        assert d.persisted == []
        world.now = datetime.fromisoformat(snap.values["retry_at"])
        result = await graph(world, saver, d).ainvoke(Command(resume=True), CFG)
        assert result["status"] == "completed" and result["attempt"] == 2 and len(d.persisted) == 1

    asyncio.run(run())


def test_missing_turns_fail_without_asking_for_a_hold():
    async def run():
        world, saver = World(), InMemorySaver()
        d = Distiller(world, [GOOD])

        async def empty(brief):
            return {"turns": [], "candidate_referents": []}

        d.load = empty
        result = await graph(world, saver, d).ainvoke(initial(), CFG)
        assert result["status"] == "failed" and result["last_error"] == "episode_turns_missing"
        assert d.calls == []

    asyncio.run(run())


SETTINGS = SimpleNamespace(memory_episode_distill_route="memory_distill", memory_episode_distill_timeout_sec=600.0,
                           memory_episode_distill_max_tokens=4096, memory_episode_distill_deadline_hours=20.0)
CLOSED = {"episode_id": "ep-9", "source_platform": None, "started_at": T0.isoformat(),
          "ended_at": T0.isoformat(), "closed_at": (T0 + timedelta(hours=9)).isoformat(),
          "turn_ids": ["c-1"], "juniper_turn_count": 1, "close_reason": "v2:phase_long_gap",
          "episode_status": "closed"}


def test_closed_event_becomes_a_system_priority_run_on_the_distill_route():
    req = request_from_closed_event(CLOSED, settings=SETTINGS, now=T0)
    assert isinstance(req, DurableRunRequestV1)
    assert req.run_id == "memdistill-ep-9" and req.workflow == MEMORY_EPISODE_DISTILL_WORKFLOW
    assert (req.admission.priority, req.admission.preferred_lane, req.admission.resource) == (
        "system", "memory_distill", "llm.route.memory_distill")
    assert req.admission.deadline_at == T0 + timedelta(hours=20)
    assert req.brief.turn_ids == ["c-1"]


def test_skipped_and_external_episodes_get_no_run():
    assert request_from_closed_event({**CLOSED, "episode_status": "skipped", "skip_reason": "command_only"},
                                     settings=SETTINGS) is None
    assert request_from_closed_event({**CLOSED, "source_platform": "aitown"}, settings=SETTINGS) is None


def test_the_hold_route_is_agent_class_at_system_priority():
    from app.pool_hold import hold_placement
    from orion.gpu_pool.config import load_pool_config

    req = request_from_closed_event(CLOSED, settings=SETTINGS, now=T0)
    work_class, priority, _ = hold_placement(load_pool_config(), req.admission.model_dump(mode="json"))
    assert (work_class, priority) == ("memory_distill", "system")


def test_stored_prompt_version_is_the_rendered_template_not_the_brief():
    """Mixed deploy: memory-consolidation still on the old image sends a v2 brief, durable-runs renders
    v3. The run must record v3 and judge stakes as a v3 answer."""
    async def run():
        world, saver = World(), InMemorySaver()
        d = Distiller(world, [GOOD])
        state = initial()
        state["brief"] = {**BRIEF, "prompt_version": "memory_episode_distill.v2"}
        await asyncio.wait_for(graph(world, saver, d).ainvoke(state, CFG), 1)
        world.grant()
        result = await graph(world, saver, d).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed"
        kw = d.persisted[0]
        assert kw["prompt_version"] == "memory_episode_distill.v9"
        assert result["rendered_prompt_version"] == "memory_episode_distill.v9"
        # GOOD names no stakes category: under v3 that is escalated and labelled, not left NULL.
        assert [(m.stakes, m.stakes_reason) for m in kw["result"].memories] == [("high", "unjudged")]

    asyncio.run(run())


def test_checkpoint_without_a_stamp_was_rendered_from_v2():
    assert rendered_prompt_version({}) == "memory_episode_distill.v2"
    assert rendered_prompt_version({"rendered_prompt_version": "memory_episode_distill.v3"}) == "memory_episode_distill.v3"


def test_candidate_referents_reach_validation_so_an_imported_name_is_asked_about():
    """The load node's candidate keys are the names the validator checks. A statement naming a
    known place Juniper never said in the episode is kept but escalated (situation-graph spec §7)."""
    imported = ('{"memories": [{"purpose": "happened", "voice": "juniper_said", "stakes": "low", "stakes_reason": "none",'
                ' "statement": "Juniper went from Seattle to Dayton and returns Thursday.",'
                ' "evidence": [{"turn": "t1", "field": "prompt", "quote": "Off to Dayton"}]}], "questions": []}')

    class WithCandidates(Distiller):
        async def load(self, brief):
            self.loads += 1
            return {"turns": turns_to_state(turns_from_rows(ROWS)), "candidate_referents": ["place:seattle"]}

    async def run():
        world, saver = World(), InMemorySaver()
        d = WithCandidates(world, [imported])
        await asyncio.wait_for(graph(world, saver, d).ainvoke(initial(), CFG), 1)
        world.grant()
        await graph(world, saver, d).ainvoke(Command(resume={}), CFG)
        (m,) = d.persisted[0]["result"].memories
        assert (m.stakes, m.stakes_reason, m.confirmation_state) == ("high", "ungrounded_name", "pending_confirmation")

    asyncio.run(run())


@pytest.mark.parametrize("brought", [False, True])
def test_answer_cut_at_max_tokens_is_named_truncation_not_invalid_json(brought):
    """Live 2026-10-31: 12 of 12 calls on one episode stopped at 4096 tokens (finish_reason=length).
    Each failed as ``distill_json_invalid:Expecting ',' delimiter``, which reads as a model that writes
    broken JSON. The attempt must say what happened: the answer was cut at the budget."""
    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        world.release = _regranting_release(world)
        d = Distiller(world, [(GOOD[: len(GOOD) // 2], "length"), GOOD])

        async def one_turn(brief):  # one turn can not be split, so the cut is still a failed attempt
            thread = {"carrier": "juniper", "parts": [{"n": 1, "speaker": "unknown", "speaker_basis": "none", "words": "own", "text": "Pears rot."}]}
            return {"turns": turns_to_state(turns_from_rows([{**ROWS[0], "carried": thread if brought else None}])), "candidate_referents": []}

        async def no_command_turn(prompt, **kw):
            return await Distiller.call_llm(d, prompt + "COMMAND", **kw)

        d.load, d.call_llm = one_turn, no_command_turn
        await graph(world, saver, d).ainvoke(initial(), CFG)
        snap = await graph(world, saver, d).aget_state(CFG)
        assert snap.next == ("retry_wait",)
        assert "distill_truncated_at_max_tokens:" in snap.values["last_error"]
        assert "distill_json_invalid" not in snap.values["last_error"]
        assert d.persisted == []

    asyncio.run(run())


# --- a conversation too long for one answer (live 2026-12-28: 29 turns, 3 runs, every answer cut at 8192) ---

LONG_ROWS = [{"correlation_id": f"c-{i}", "prompt": f"Fact number {i} is about the garden gate.", "response": "Noted.",
              "created_at": T0 + timedelta(minutes=i)} for i in range(1, 9)]


class LimitedDistiller(Distiller):
    """Answers with one memory per turn it was shown, and is cut when shown more than ``fits`` turns."""

    def __init__(self, world, *, fits, refuses=True, fail_on=()):
        super().__init__(world, [])
        self.fits, self.refuses, self.fail_on = fits, refuses, list(fail_on)
        self.asked, self.prompts = [], []

    async def load(self, brief):
        self.loads += 1
        return {"turns": turns_to_state(turns_from_rows(LONG_ROWS)), "candidate_referents": []}

    async def call_llm(self, prompt, *, brief, run_id, correlation_id, gpu_lease):
        assert gpu_lease.model_dump() == self.world.ref()
        shown = [i for i in range(1, 9) if f"Fact number {i} is" in prompt]
        self.asked.append(shown)
        self.prompts.append(prompt)
        if len(shown) > self.fits:
            if self.refuses:
                raise AnswerCutAtMaxTokens("answer_cut_at_max_tokens:8192")
            return {"text": '{"memories": [', "finish_reason": "length", "usage": {}, "model": "m", "latency_ms": 1}
        if self.fail_on and shown == self.fail_on[0][0]:
            raise self.fail_on.pop(0)[1]
        memories = [{"purpose": "happened", "voice": "juniper_said", "stakes": "low", "stakes_reason": "none",
                     "statement": f"Juniper said fact number {i} is about the garden gate.",
                     "referents": [{"key": "place:garden-gate"}],
                     "evidence": [{"turn": f"t{i}", "field": "prompt", "quote": f"Fact number {i} is"}]} for i in shown]
        return {"text": json.dumps({"memories": memories, "questions": []}), "finish_reason": "stop",
                "usage": {"prompt_tokens": 100, "completion_tokens": 10 * len(shown)}, "model": "m", "latency_ms": 5}


@pytest.mark.parametrize("refuses", [True, False], ids=["gateway_refuses_the_cut_answer", "finish_reason_length"])
def test_a_conversation_too_long_for_one_answer_is_split_and_every_turn_is_remembered(refuses):
    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        d = LimitedDistiller(world, fits=2, refuses=refuses)
        result = await graph(world, saver, d).ainvoke(initial(), CFG)
        assert result["status"] == "completed" and result["attempt"] == 1  # one attempt, one hold
        assert world.releases == ["persist"]
        assert d.asked == [list(range(1, 9)), [1, 2, 3, 4], [1, 2], [3, 4], [5, 6, 7, 8], [5, 6], [7, 8]]
        (kept,) = d.persisted
        assert kept["result"].rejections == []  # turn labels stay the conversation's own, so late quotes verify
        assert [m.statement for m in kept["result"].memories] == [
            f"Juniper said fact number {i} is about the garden gate." for i in range(1, 9)]
        assert kept["usage"] == {"prompt_tokens": 400, "completion_tokens": 80} and kept["llm_latency_ms"] == 20
        assert result["distill_parts"] is None and {k: finish_detail(result)[k] for k in ("parts", "split_at", "cut_answers")} == {
            "parts": 4, "split_at": ["t3", "t5", "t7"], "cut_answers": 3}

    asyncio.run(run())


@pytest.mark.parametrize("error", [RuntimeError("gateway_error:boom"), TimeoutError(), HoldLost("gone"), HoldRecalled("max_hold")],
                         ids=lambda e: type(e).__name__)
def test_a_failed_part_is_asked_again_without_asking_for_the_finished_ones(error):
    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        world.release = _regranting_release(world)
        d = LimitedDistiller(world, fits=4, fail_on=[([5, 6, 7, 8], error)])
        result = await graph(world, saver, d).ainvoke(initial(), CFG)
        if not isinstance(error, (HoldLost, HoldRecalled)):  # those replay at once: the fake pool grants again
            assert (await graph(world, saver, d).aget_state(CFG)).next == ("retry_wait",) and d.persisted == []
            world.now += timedelta(hours=1)
            result = await graph(world, saver, d).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed", result.get("last_error")
        assert d.asked == [list(range(1, 9)), [1, 2, 3, 4], [5, 6, 7, 8], [5, 6, 7, 8]]
        assert len(d.persisted[0]["result"].memories) == 8

    asyncio.run(run())


def test_an_attempt_that_got_parts_done_is_not_counted_against_the_run():
    """All parts share one time budget. Here it runs out after every answer: more failures than the 4 attempts."""
    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        world.release = _regranting_release(world)
        d = LimitedDistiller(world, fits=1, fail_on=[([i], TimeoutError()) for i in range(2, 9)])
        result = await graph(world, saver, d).ainvoke(initial(), CFG)
        for _ in range(7):
            world.now += timedelta(hours=1)
            result = await graph(world, saver, d).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed" and result["attempt"] == 1
        assert len(d.persisted[0]["result"].memories) == 8

    asyncio.run(run())


def test_a_part_that_never_answers_still_ends_the_run():
    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        world.release = _regranting_release(world)
        d = LimitedDistiller(world, fits=4, fail_on=[([5, 6, 7, 8], TimeoutError())] * 50)
        result = await graph(world, saver, d).ainvoke(initial(), CFG)
        for _ in range(10):
            if result["status"] == "failed":
                break
            world.now += timedelta(hours=1)
            result = await graph(world, saver, d).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "failed" and result["attempt"] == 4 and d.persisted == []
        # The row Orion reads says what was lost, not only the error.
        assert AdmissionRuntime._terminal_detail_for(MEMORY_EPISODE_DISTILL_WORKFLOW, "failed", result) == {
            "error": "TimeoutError: ", "parts": 2, "parts_answered": 1, "split_at": ["t5"],
            "turns_unanswered": ["t5", "t6", "t7", "t8"], "cut_answers": 1}
        never_split = {**result, "distill_parts": None}
        assert AdmissionRuntime._terminal_detail_for(MEMORY_EPISODE_DISTILL_WORKFLOW, "failed", never_split) == {"error": "TimeoutError: "}

    asyncio.run(run())


def test_a_later_part_is_shown_the_referent_keys_the_earlier_ones_used():
    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        d = LimitedDistiller(world, fits=4)
        await graph(world, saver, d).ainvoke(initial(), CFG)
        whole, first, second = d.prompts
        assert "- place:garden-gate" not in whole + first and "- place:garden-gate" in second

    asyncio.run(run())


def test_parts_answered_under_another_template_are_asked_again():
    """A deploy between two attempts: one stored answer must not mix two prompt versions."""
    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        d = LimitedDistiller(world, fits=8)
        state = {**initial(), "distill_parts": {"version": "memory_episode_distill.v0", "parts": [
            {"start": 0, "end": 4, "text": "{}", "usage": {}, "model": "m", "latency_ms": 1}, {"start": 4, "end": 8}]}}
        await graph(world, saver, d).ainvoke(state, CFG)
        assert d.asked == [list(range(1, 9))] and len(d.persisted[0]["result"].memories) == 8

    asyncio.run(run())


def test_a_message_and_what_it_brought_stay_in_one_piece_and_every_piece_has_the_rules(monkeypatch):
    from orion.schemas.carried import carried_from_page

    thread = carried_from_page({"parts": [{"platform": "reddit", "handle": f"a{i}", "words": "own", "text": "A long word. " * 60} for i in (1, 2)]},
                               own_words="x").model_dump(mode="json")

    class Brought(LimitedDistiller):
        async def load(self, brief):
            rows = [{**LONG_ROWS[0], "carried": thread}, *LONG_ROWS[1:4]]
            return {"turns": turns_to_state(turns_from_rows(rows)), "candidate_referents": []}

    async def run():
        world, saver = World(), InMemorySaver()
        world.grant()
        d = Brought(world, fits=1)
        await graph(world, saver, d).ainvoke(initial(), CFG)
        assert d.asked == [[1, 2, 3, 4], [1], [2, 3, 4], [2], [3, 4], [3], [4]] and "[t1.2]" in d.prompts[1]
        assert all("words of other people that Juniper brought" in x for x in d.prompts)

    asyncio.run(run())


def test_the_split_balances_length_and_never_leaves_an_empty_half():
    def turns(*sizes):
        return turns_from_rows([{"correlation_id": str(i), "prompt": "x" * n, "response": "",
                                 "created_at": T0 + timedelta(minutes=i)} for i, n in enumerate(sizes)])

    assert split_point(turns(10, 10, 10, 10)) == 2
    assert split_point(turns(900, 10, 10, 10)) == 1
    assert split_point(turns(10, 10, 10, 900)) == 3
    assert split_point(turns(0, 0)) == 1
