"""exploration.commission through the real AdmissionRuntime: real checkpoints and registry. The explorer, Hub, the body's market and the model are
fakes; the counter is the in-memory one. Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import json
import sys
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_durable_run_resume_trace_postgres import _kill, _state_rows
from test_harness_smoke_postgres import drive_until_terminal

from app import commission_graph as graph_mod
from app.commission_calls import CommissionCalls, Wait
from app.commission_graph import Final
from app.commissions import request_of
from orion.exploration.call_budget import CallBudgetConfig, InMemoryCallBudget
from orion.schemas.exploration_commission import (CommissionRequestV1, EvidencePageV1, InvestigationPageV1, InvestigationRecordV1,
                                                  commission_run_id, investigation_work_id)

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

ON = {"EXPLORATION_INVESTIGATIONS_ENABLED": True, "EXPLORATION_REVIEWS_ENABLED": True, "MODEL_CALL_EXPLORATION_SHARE": 80}
LOOK = {"claim": "The two share one source.", "would_be_false_if": "the source is older than both", "open": ["O1"]}
ENOUGH = {**LOOK, "open": []}
END = {"verdict": "not_connected", "claim": "[R3] is older than both.", "for": [], "against": ["R3"], "still_open": ["who wrote it"],
       "question_for_curiosity": "How often does this source come up?"}


def ask(rid="r1", kind="investigate", thread="th1", **kw):
    return CommissionRequestV1(request_id=rid, ask=kind, thread_id=thread, question="Do they belong together?", finding_ids=["f1"], thought_id="t1",
                               asked_at=kw.pop("at", datetime.now(timezone.utc)), **kw)


class World:
    """The explorer's five answers, Hub, the market and the model."""

    def __init__(self, *answers):
        self.answers, self.prompts, self.pages, self.steps, self.ends, self.down = list(answers), [], {}, [], [], None
        self.budget = InMemoryCallBudget(CallBudgetConfig(exploration_share=80))
        self.body, self.prime, self.lane, self.at_model = "funded", None, None, None
        self.rests_on = ["dream:1", "chat:1"]
        self.runs = {"runs": [{"run_id": "c1", "started_at": 1, "outcome_kind": "completed", "finding_text": "the source is from March"}],
                     "outcomes": {}, "outcomes_error": None}

    # the explorer
    def _need(self):
        if self.down:
            raise self.down

    async def open_work(self, req):
        self._need()
        return self.pages.setdefault(req.request_id, InvestigationPageV1.model_validate({
            "work_id": investigation_work_id(req.request_id), "state": "running", "records": [],
            "findings": [{"finding_id": "f1", "label": "A dream and a chat share a source", "evidence_refs": self.rests_on}],
            "options": [{"ref": r, "words": f"words of {r.replace(':', ' ')}"} for r in (*self.rests_on, "source:1", "note:1")]}))

    def _page(self, work_id):
        for page in self.pages.values():
            if page.work_id == work_id:
                return page
        raise Final("orion-athena-explorer refused it: no such investigation")

    async def step(self, work_id, step):
        self._need()
        page = self._page(work_id)
        assert step.n == len(page.records) + 1
        self.steps.append(step.ref)
        page.records.append(InvestigationRecordV1(ref=step.ref, status="opened", words=f"words of {step.ref}"))
        page.options[:] = [o for o in page.options if o.ref != step.ref]
        return page

    async def end_work(self, work_id, end):
        self._need()
        page = self._page(work_id)
        self.ends.append(end)
        return page.model_copy(update={"state": end.state})

    async def evidence(self, ids):
        self._need()
        return EvidencePageV1.model_validate({"findings": [{"finding_id": ids[0], "label": "A dream and a chat share a source",
                                                            "evidence_refs": ["dream:1", "chat:1"]}], "words": {"dream:1": "a dream of a dock"}})

    async def curiosity_runs(self):
        self._need()
        return self.runs

    async def want_since(self, run_id, req):
        return req.asked_at

    # the body and the model
    async def bid(self, want):
        return SimpleNamespace(outcome=self.body, reason="net_positive" if self.body == "funded" else "lane_full", net=0.1)

    def release(self, want_id):
        pass

    async def call(self, verb, metadata, route, **kw):
        self.prompts.append((verb, metadata["commission_prompt"]))
        if self.at_model is not None:
            await self.at_model()
        got = self.answers.pop(0)
        if isinstance(got, Exception):
            raise got
        text = got if isinstance(got, str) else json.dumps(got)
        return {"ok": True, "final_text": text, "steps": [{"result": {"LLMGatewayService": {"raw": {"choices": [1]}, "meta": {"served_by": "fast-1"}}}}]}


def boot(pool, saver, store, gpu, world, **settings):
    rt = runtime(pool, saver, store, gpu=gpu, **{**ON, **settings})

    async def prime_no():
        return world.prime
    # The deps the graph closed over are the runtime's own object: only its outside is replaced.
    deps = rt.commission_deps
    deps.calls = CommissionCalls(lambda: "dsn", 80, market=lambda: world, call=world.call, prime_no=prime_no,
                                 connect=lambda dsn: nullcontext(SimpleNamespace(execute=lambda sql: None)), budget=lambda conn, cfg: world.budget,
                                 lane=lambda conn: world.lane, now=lambda: rt.now())
    for name in ("open_work", "step", "end_work", "evidence", "curiosity_runs", "want_since"):
        setattr(deps, name, getattr(world, name))
        setattr(rt._commission_reads, name, getattr(world, name))
    return rt


def used(world):
    return world.budget.snapshot(datetime.now(timezone.utc)).total_used_24h


def scenario(fn):
    async def run(pool, saver, store):
        await fn(pool, saver, store, await InProcessPool().boot())
    asyncio.run(with_database(run))


def test_an_investigation_tests_its_claim_and_its_answer_is_read_back():
    async def go(pool, saver, store, gpu):
        world = World(LOOK, ENOUGH, END)
        rt = boot(pool, saver, store, gpu, world)
        desk = rt.commissions()
        assert (await desk.reports(["r1"])).unknown == ["r1"]
        assert (await desk.ask(ask())).status == "accepted"
        assert (await desk.reports(["r1"])).reports[0].state == "running"
        assert (await drive_until_terminal(rt, store, commission_run_id("r1")))["terminal"] == "completed"
        assert world.steps == ["dream:1", "chat:1", "source:1"]        # what the finding rests on, then what could break the claim
        assert [v for v, _ in world.prompts] == ["investigate_thread"] * 3
        assert "R3: words of source:1" in world.prompts[1][1] and "No more records can be opened" in world.prompts[2][1]
        [report] = (await desk.reports(["r1"])).reports
        assert report.state == "done" and report.answer.verdict == "not_connected" and report.answer.refs_against == ["source:1"]
        assert report.answer.claim == "“words of source:1” is older than both." and report.answer.curiosity_question
        [end] = world.ends
        assert end.state == "done" and end.answer == report.answer
        assert used(world) == 3 and world.budget.planned_calls(commission_run_id("r1"))[1] == []      # 4 planned, 3 made, 1 given back
        assert gpu.leases(holder="durable-runs:" + commission_run_id("r1"), kind="hold") == []
        done = (await _state_rows(rt, commission_run_id("r1")))[-1]
        assert done.detail["verdict"] == "not_connected" and "claim" not in done.detail
        await rt.close()
    scenario(go)


def test_killed_in_a_call_it_goes_on_and_does_not_start_again():
    async def go(pool, saver, store, gpu):
        world, there = World(LOOK, ENOUGH, END), asyncio.Event()

        async def dies():
            if len(world.prompts) == 2:
                there.set()
                await asyncio.Event().wait()
        world.at_model = dies
        dead, rid = boot(pool, saver, store, gpu, world), commission_run_id("r1")
        first = ask()
        await dead.commissions().ask(first)
        driver = asyncio.create_task(drive_until_terminal(dead, store, rid))
        await asyncio.wait_for(there.wait(), 20)
        await _kill(dead, driver)
        world.at_model = None

        alive = boot(pool, saver, store, gpu, world)
        assert (await alive.commissions().ask(first)).status == "accepted"      # Prime asks again: the same run
        assert (await drive_until_terminal(alive, store, rid))["terminal"] == "completed"
        assert world.steps == ["dream:1", "chat:1", "source:1"] and len(world.pages) == 1 and len(world.ends) == 1
        assert len(world.prompts) == 4 and used(world) == 4     # the call it died in is billed, and that step is asked again
        async with pool.connection() as conn:
            assert (await (await conn.execute("SELECT count(*) AS n FROM durable_admission_runs")).fetchone())["n"] == 1
        await alive.close()
    scenario(go)


@pytest.mark.parametrize("gate,value,why", [("lane", "lane_full: a agent request has waited 700 s", "lane_full"), ("body", "deferred", "body: lane_full"),
                                            ("prime", "prime: wake", "prime: wake"), ("down", Wait("orion-athena-explorer: ConnectError"), "ConnectError")])
def test_a_no_makes_it_wait_and_say_for_what_and_then_it_goes_on(monkeypatch, gate, value, why):
    monkeypatch.setattr(graph_mod, "WAIT_SEC", 0.2)

    async def go(pool, saver, store, gpu):
        world = World(ENOUGH, END | {"verdict": "unclear", "against": [], "claim": "Nothing shows it."})
        setattr(world, gate, value)
        rt, rid = boot(pool, saver, store, gpu, world), commission_run_id("r1")
        desk = rt.commissions()
        await desk.ask(ask())
        for _ in range(4):
            await rt._drive(await store.get_run(rid))
        [report] = (await desk.reports(["r1"])).reports
        assert report.state == "running" and why in report.waits_for and world.prompts == []
        assert used(world) <= 4
        async with pool.connection() as conn:       # Orion reads this table: one row for each no, with its reason (their second review, question 1)
            nos = await (await conn.execute("SELECT payload->'detail'->>'waits_for' AS why FROM durable_resource_events"
                                            " WHERE event = 'run.retrying' AND run_id LIKE 'exploration-commission-%'")).fetchall()
        assert 1 <= len(nos) <= 4 and all(why in r["why"] for r in nos)     # it was driven four times
        setattr(world, gate, {"body": "funded"}.get(gate))
        for _ in range(20):
            await asyncio.sleep(0.1)
            row = await drive_until_terminal(rt, store, rid, rounds=3)
        assert row["terminal"] == "completed" and (await desk.reports(["r1"])).reports[0].answer.verdict == "unclear"
        await rt.close()
    scenario(go)


@pytest.mark.parametrize("answers,why", [
    (["no json", "still none"], "2 tries at one step gave no usable answer. The last: it was not one JSON object"),
    ([ENOUGH, END | {"against": ["R9"]}, END | {"verdict": "connected", "for": ["R1"], "against": []}], "opened to break the claim"),
    ([LOOK, TimeoutError(), TimeoutError()], "no reply: TimeoutError"),
])
def test_an_answer_code_can_not_use_ends_it_with_the_reason(answers, why):
    async def go(pool, saver, store, gpu):
        world = World(*answers)
        rt = boot(pool, saver, store, gpu, world)
        await rt.commissions().ask(ask())
        assert (await drive_until_terminal(rt, store, commission_run_id("r1")))["terminal"] == "failed"
        [report] = (await rt.commissions().reports(["r1"])).reports
        assert report.state == "failed" and why in report.reason and report.answer is None
        assert [e.state for e in world.ends] == ["failed"] and why in world.ends[0].reason
        assert used(world) == len(world.prompts)
        await rt.close()
    scenario(go)


@pytest.mark.parametrize("opens, verdict", [("O1", "failed"), ("O2", "completed")])
def test_only_a_record_outside_the_findings_tests_the_claim(opens, verdict):
    """O1 is a fifth record the finding itself rests on. The claim was made from the finding, so that record can not break it."""
    async def go(pool, saver, store, gpu):
        yes = {**END, "verdict": "connected", "claim": "They are one matter.", "for": ["R5"], "against": []}
        world = World({**LOOK, "open": [opens]}, ENOUGH, yes, yes)
        world.rests_on = [f"dream:{n}" for n in range(1, 6)]
        rt = boot(pool, saver, store, gpu, world)
        await rt.commissions().ask(ask())
        assert (await drive_until_terminal(rt, store, commission_run_id("r1")))["terminal"] == verdict
        assert world.steps == [*world.rests_on[:4], {"O1": "dream:5", "O2": "source:1"}[opens]]
        [report] = (await rt.commissions().reports(["r1"])).reports
        assert ("opened to break the claim" in (report.reason or "")) is (verdict == "failed")
        assert ('"connected" can not be the answer' in world.prompts[2][1]) is (verdict == "failed")
        await rt.close()
    scenario(go)


@pytest.mark.parametrize("kind, answers, asked_again, said", [
    ("investigate", [{**LOOK, "claim": "...", "open": []}, ENOUGH, END | {"against": ["R1"], "claim": "They are apart."}], 1, "not_connected"),
    ("investigate", [ENOUGH, END | {"verdict": "unclear", "against": [], "claim": "at most 3 sentences: what the records show"},
                     END | {"verdict": "unclear", "against": [], "claim": "It is unclear."}], 2, "unclear"),
    ("investigate", [ENOUGH, END | {"verdict": "unclear", "against": [], "claim": "It is unclear."}], None, "unclear"),
    ("review", [{"stance": "support", "reason": "N/A"}, {"stance": "refuse", "reason": "My runs say nothing about it."}], 1, "refuse"),
    ("review", [{"stance": "refuse", "reason": "My runs say nothing about it."}], None, "refuse")])
def test_a_placeholder_is_asked_again_once_and_an_honest_unclear_or_refuse_is_not(kind, answers, asked_again, said):
    async def go(pool, saver, store, gpu):
        world = World(*answers)
        rt = boot(pool, saver, store, gpu, world)
        await rt.commissions().ask(ask(kind=kind))
        assert (await drive_until_terminal(rt, store, commission_run_id("r1")))["terminal"] == "completed"
        assert [n for n, (_, p) in enumerate(world.prompts) if "Your last answer could not be used" in p] == ([] if asked_again is None else [asked_again])
        assert len(world.prompts) == len(answers)
        [report] = (await rt.commissions().reports(["r1"])).reports
        assert (report.answer.verdict if kind == "investigate" else report.answer.stance) == said
        await rt.close()
    scenario(go)


def test_the_explorers_no_to_an_answer_wins():
    async def go(pool, saver, store, gpu):
        world = World(ENOUGH, END | {"against": ["R1"], "claim": "They are apart."})
        real = world.end_work

        async def refuses(work_id, end):
            if end.state == "done":
                raise Final("the claim cites dream:1, which this investigation did not open")
            return await real(work_id, end)
        world.end_work = refuses
        rt = boot(pool, saver, store, gpu, world)
        await rt.commissions().ask(ask())
        assert (await drive_until_terminal(rt, store, commission_run_id("r1")))["terminal"] == "failed"
        [report] = (await rt.commissions().reports(["r1"])).reports
        assert "the record refused the answer" in report.reason and [e.state for e in world.ends] == ["failed"]
        await rt.close()
    scenario(go)


def test_a_review_reads_curiositys_runs_and_gives_one_stance():
    async def go(pool, saver, store, gpu):
        world = World("not json", {"stance": "challenge", "reason": "run c1 found the source is from March"})
        rt = boot(pool, saver, store, gpu, world)
        await rt.commissions().ask(ask(kind="review"))
        assert (await drive_until_terminal(rt, store, commission_run_id("r1")))["terminal"] == "completed"
        [report] = (await rt.commissions().reports(["r1"])).reports
        assert (report.answer.stance, report.answer.by) == ("challenge", "replica:curiosity")
        assert [v for v, _ in world.prompts] == ["review_finding"] * 2
        assert "the source is from March" in world.prompts[0][1] and "- a dream of a dock" in world.prompts[0][1] and "1 more, with no words" in world.prompts[0][1]
        assert world.ends == [] and world.steps == [] and used(world) == 2       # a review opens no record and keeps no row
        await rt.close()
    scenario(go)


def test_who_may_start_and_who_is_told_why_not():
    async def go(pool, saver, store, gpu):
        world = World()
        off = boot(pool, saver, store, gpu, world, EXPLORATION_INVESTIGATIONS_ENABLED=False, EXPLORATION_REVIEWS_ENABLED=False)
        for kind, word in (("investigate", "investigations are switched off"), ("review", "reviews are switched off")):
            assert (await off.commissions().ask(ask(kind=kind))).reason == word
        none = boot(pool, saver, store, gpu, world, MODEL_CALL_EXPLORATION_SHARE=0)
        assert "exploration_share_zero" in (await none.commissions().ask(ask())).reason
        few = boot(pool, saver, store, gpu, world, MODEL_CALL_EXPLORATION_SHARE=3)
        assert "exploration_share_small" in (await few.commissions().ask(ask())).reason
        late = datetime.now(timezone.utc) - timedelta(minutes=5)
        assert "it came 300 s after" in (await few.commissions().ask(ask(kind="review", at=late))).reason
        async with pool.connection() as conn:
            assert (await (await conn.execute("SELECT count(*) AS n FROM durable_admission_runs")).fetchone())["n"] == 0

        rt = boot(pool, saver, store, gpu, world)
        desk, first = rt.commissions(), ask("a0")
        both = await asyncio.gather(desk.ask(first), desk.ask(ask("a1")))
        assert [r.reason for r in both] == [None, "another investigation is under way"]
        assert (await desk.ask(first)).status == "accepted"                                     # the same request is the same run
        assert "different request" in (await desk.ask(first.model_copy(update={"question": "Another?"}))).reason
        assert (await desk.ask(ask("v0", "review"))).status == "accepted"
        assert (await desk.ask(ask("v1", "review"))).reason == "a review of this thread is under way"
        assert (await desk.ask(ask("v2", "review", thread="th2"))).status == "accepted"
        async with pool.connection() as conn:
            for n in range(3):
                await conn.execute("UPDATE durable_admission_runs SET terminal = 'failed'")
                assert (await desk.ask(ask(f"b{n}"))).status == "accepted"
            await conn.execute("UPDATE durable_admission_runs SET terminal = 'failed'")
            assert (await desk.ask(ask("b9"))).reason == "4 investigations were started in the last 24 hours"
            await conn.execute("UPDATE durable_admission_runs SET created_at = created_at - interval '25 hours'")
            assert (await desk.ask(ask("b9"))).status == "accepted"
        await rt.close()
    scenario(go)


def test_a_row_whose_reply_was_lost_is_closed_and_the_end_waits_for_it():
    async def go(pool, saver, store, gpu):
        world = World(LOOK)
        real = world.open_work

        async def lost(req):
            await real(req)
            raise Wait("orion-athena-explorer: ReadTimeout")
        world.open_work = lost
        rt, rid = boot(pool, saver, store, gpu, world), commission_run_id("r1")
        desk = rt.commissions()
        await desk.ask(ask())
        for _ in range(3):
            await rt._drive(await store.get_run(rid))
        assert len(world.pages) == 1
        await store.set_control(rid, "cancelled")
        assert (await drive_until_terminal(rt, store, rid))["terminal"] == "cancelled"
        world.down = Wait("orion-athena-explorer: ConnectError")
        [report] = (await desk.reports(["r1"])).reports
        assert report.state == "running" and "its record is not closed yet" in report.waits_for
        world.down = None
        [report] = (await desk.reports(["r1"])).reports
        assert report.state == "failed" and [e.state for e in world.ends] == ["failed"]
        await rt.close()
    scenario(go)


def test_a_run_that_never_heard_of_its_row_still_closes_it_itself():
    async def go(pool, saver, store, gpu):
        world = World(LOOK)
        real = world.open_work

        async def lost(req):
            await real(req)
            raise Wait("orion-athena-explorer: ReadTimeout")
        world.open_work = lost
        rt, rid = boot(pool, saver, store, gpu, world), commission_run_id("r1")
        await rt.commissions().ask(ask())
        for _ in range(3):
            await rt._drive(await store.get_run(rid))
        assert len(world.pages) == 1 and world.ends == [] and (await store.get_run(rid))["terminal"] is None
        rt.settings.exploration_investigations_enabled = False
        rt.now = lambda: datetime.now(timezone.utc) + timedelta(minutes=6)       # its wait of 5 minutes is over
        assert (await drive_until_terminal(rt, store, rid))["terminal"] == "failed"
        assert [e.state for e in world.ends] == ["expired"]     # by the run: nobody has asked for a report
        await rt.close()
    scenario(go)


def test_an_explorer_that_hangs_holds_back_only_its_own_end():
    """orion-mind gives the whole answer 4 s, and one GET names other work too."""
    async def go(pool, saver, store, gpu):
        world, tries, free = World({"stance": "support", "reason": "run c1 says the same"}), [], asyncio.Event()
        real = world.end_work

        async def hangs(work_id, end):
            tries.append(work_id)
            await free.wait()
            return await real(work_id, end)
        rt = boot(pool, saver, store, gpu, world)
        desk = rt.commissions()
        await desk.ask(ask("v1", "review"))
        assert (await drive_until_terminal(rt, store, commission_run_id("v1")))["terminal"] == "completed"
        world.lane = "lane_full: a chat request has waited 900 s"
        await desk.ask(ask())
        await rt._drive(await store.get_run(commission_run_id("r1")))
        await store.set_control(commission_run_id("r1"), "cancelled")
        assert (await drive_until_terminal(rt, store, commission_run_id("r1")))["terminal"] == "cancelled"
        rt._commission_reads.end_work = hangs

        async def heard():
            begun = asyncio.get_running_loop().time()
            got = {r.request_id: r for r in (await desk.reports(["r1", "v1"])).reports}
            return got, asyncio.get_running_loop().time() - begun
        for _ in range(2):
            got, took = await heard()
            assert took < 3 and got["v1"].state == "done"
            assert got["r1"].state == "running" and "orion-explorer has not answered yet" in got["r1"].waits_for
        assert len(tries) == 1                          # the second read waits for the try under way
        desk.now = lambda: datetime.now(timezone.utc) + timedelta(hours=26)
        got, took = await heard()
        assert took < 0.9 and got["r1"].state == "failed" and got["v1"].state == "done"        # past its time the end is told at once
        assert world.ends == []
        free.set()
        await asyncio.sleep(0.05)
        assert [e.state for e in world.ends] == ["failed"] and desk._closing == {}      # and the row was closed all the same
        await rt.close()
    scenario(go)


def test_a_paused_run_stays_open_and_says_so_and_ends_at_its_time_once_it_goes_on():
    async def go(pool, saver, store, gpu):
        world = World(LOOK)
        world.lane = "lane_full: a chat request has waited 900 s"
        rt, rid = boot(pool, saver, store, gpu, world), commission_run_id("r1")
        desk = rt.commissions()
        await desk.ask(ask())
        await rt._drive(await store.get_run(rid))
        await rt.control(rid, "pause")
        rt.now = lambda: datetime.now(timezone.utc) + timedelta(hours=24, minutes=5)
        await rt.reconcile()
        [report] = (await desk.reports(["r1"])).reports
        assert (report.state, report.waits_for) == ("running", "an operator paused it")     # a pause has no end of its own
        await rt.control(rid, "resume")
        assert (await drive_until_terminal(rt, store, rid))["terminal"] == "failed"
        [report] = (await desk.reports(["r1"])).reports
        assert report.reason.startswith("its time ran out") and [e.state for e in world.ends] == ["expired"]
        await rt.close()
    scenario(go)


def test_the_last_answer_of_the_same_kind_is_what_the_body_ages_a_want_by():
    async def go(pool, saver, store, gpu):
        world = World({"stance": "support", "reason": "run c1 says the same"})
        rt = boot(pool, saver, store, gpu, world)
        reads = type(rt._commission_reads)
        mine, other = ask("r2"), ask("r3", "review")
        await rt.commissions().ask(ask("r1", "review"))
        assert (await drive_until_terminal(rt, store, commission_run_id("r1")))["terminal"] == "completed"
        assert await reads.want_since(rt._commission_reads, "x", mine) == mine.asked_at - timedelta(hours=24)      # a review is no investigation
        assert await reads.want_since(rt._commission_reads, "x", other) > other.asked_at - timedelta(minutes=1)
        await rt.close()
    scenario(go)


@pytest.mark.parametrize("how", ["switched_off", "time"])
def test_switched_off_or_out_of_time_it_ends_with_the_reason(how):
    async def go(pool, saver, store, gpu):
        world = World(LOOK)
        rt, rid = boot(pool, saver, store, gpu, world), commission_run_id("r1")
        at = datetime.now(timezone.utc) - (timedelta(hours=24, minutes=5) if how == "time" else timedelta())
        await rt.submit(request_of(ask(at=at)))
        if how == "switched_off":
            rt.settings.exploration_investigations_enabled = False
        assert (await drive_until_terminal(rt, store, rid))["terminal"] == "failed"
        [report] = (await rt.commissions().reports(["r1"])).reports
        assert report.reason.startswith("it was switched off" if how == "switched_off" else "its time ran out") and world.prompts == []
        await rt.close()
    scenario(go)


def test_a_run_an_operator_ends_leaves_no_open_row():
    async def go(pool, saver, store, gpu):
        world = World(LOOK)
        world.lane = "lane_full: a chat request has waited 900 s"
        rt, rid = boot(pool, saver, store, gpu, world), commission_run_id("r1")
        await rt.commissions().ask(ask())
        await rt._drive(await store.get_run(rid))
        await store.set_control(rid, "cancelled")
        assert (await drive_until_terminal(rt, store, rid))["terminal"] == "cancelled"
        [report] = (await rt.commissions().reports(["r1"])).reports
        assert report.state == "failed" and [e.state for e in world.ends] == ["failed"]
        await rt.close()
    scenario(go)
