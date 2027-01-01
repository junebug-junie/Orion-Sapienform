"""look_back.daily (app/look_back_graph.py) under real LangGraph checkpoints, a fake pool, fake turns and real files.

What must hold: for each act a first answer from a call with no tools, saved before the second turn can start; the second turn
sees it; a step completes only when the reply carries this number's receipt AND the ledger holds that id; the act's marks come
back right after; a retry never asks again what is saved; no word of an answer is in the run's state."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from pathlib import Path
import re

from app.admitted_graph import GRANTED, WAITING, AdmissionDeps
from app.look_back_graph import FIRST_OPTIONS, FIRST_VERB, build_look_back_graph, finish_detail, pending_step
from app.look_back_store import LookBackStore
from orion.look_back import core
from orion.look_back.draw import day_for
from orion.look_back.tests.fake import NOW, Life, act
from orion.schemas.durable_run import CuriosityTurnResultV1
from orion.schemas.look_back_run import LOOK_BACK_SESSION_ID, LOOK_BACK_WORKFLOW, look_back_steps

DAY = NOW.date()
RUN_ID = f"look-back-{DAY}"
CFG = {"configurable": {"thread_id": RUN_ID}}
REF = {"lease_id": "hold-lb", "generation": 1, "role": "agent", "holder": f"durable-runs:{RUN_ID}"}
SECRET = "The kettle sang all morning."
HUB = (Path(__file__).resolve().parents[2] / "orion-hub/scripts/curiosity_investigation.py").read_text(encoding="utf-8")
MIN_STEPS = int(re.search(r"^MIN_HARNESS_STEPS = (\d+)", HUB, re.M).group(1))


def hub_reply(req, text, *, steps=1):
    """What Hub sends back for this turn: its own rule blanks a turn with too few steps, unless the request says a lookup is not needed."""
    if req.require_lookup is not False and steps < MIN_STEPS:
        return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text="", ok=False, error="no_lookup", debug={})
    return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text=text, ok=bool(text), debug={})


class World:
    def __init__(self, tmp_path, *, max_attempts=3):
        self.dir, self.now, self.granted = tmp_path, NOW, False
        self.store = LookBackStore(tmp_path)
        self.log, self.asks, self.turns, self.releases, self.uncovered = [], [], [], [], []
        self.covered = []
        self.told, self.enabled = [], True
        self.ask_replies, self.turn_replies, self.max_attempts = [], [], max_attempts
        asyncio.run(day_for(Life([act(1), act(2, "message")]).fetch, tmp_path, day=DAY, now=NOW, cover_until=NOW, save=True))

    async def ask(self, verb, metadata, llm_route, **kw):
        self.asks.append((verb, metadata, llm_route, kw))
        self.log.append("first")
        reply = self.ask_replies.pop(0) if self.ask_replies else f"WORTH: PARTLY. {SECRET}"
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply, "model": "a-model"}

    def save(self, n, worth="YES"):
        rec, _ = core.write_answer(self.dir, DAY, n, worth=worth, why=SECRET, changed="x", rests="nothing", differently="Nothing")
        return f"look-back {n} saved {rec.answer_id}"

    async def turn(self, req):
        n = int(req.source_tag.rsplit("_", 1)[1])
        self.log.append(f"answer:{n}")
        self.turns.append(req)
        reply = self.turn_replies.pop(0) if self.turn_replies else None
        text = self.save(n) + f" {SECRET}" if reply is None else reply(n) if callable(reply) else reply
        if text.startswith("turn_refused:"):
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text="", ok=False, error=text, debug={})
        return hub_reply(req, text)

    async def chronicle(self, day):
        self.told.append(self.store.looked_back_at(day))

    async def cover(self, ids, until):
        self.covered.append((list(ids), until))

    async def uncover(self, ids):
        self.uncovered += [i for i in ids if i not in self.uncovered]

    def acts(self, *numbers):
        return [i.act_id for i in core.load_day(self.dir, DAY).items if i.n in numbers]

    async def register(self, state):
        return {"status": "waiting_resource", "hold": {"request_id": f"{RUN_ID}:1", "lease_id": "hold-lb"}, "hold_seq": 1}

    async def lease(self, state):
        if self.granted:
            return GRANTED, {"status": "admitted", "lease": dict(REF), "hold": state.get("hold")}
        return WAITING, {"status": "waiting_resource", "lease": None}

    async def execute(self, state, node):
        assert self.granted and state.get("lease") == REF
        return await node(state)

    async def release(self, state, reason, keep_requeued=False):
        if state.get("hold") or state.get("lease"):
            self.releases.append(reason)
            self.granted = False
        return {"lease": None, "hold": None}

    async def event(self, *args):
        pass

    def graph(self, saver):
        return build_look_back_graph(self.turn, self.ask, AdmissionDeps(
            self.register, self.lease, self.execute, self.release, self.event, now=lambda: self.now, max_attempts=self.max_attempts,
            retry_base_seconds=10.0), saver, store=self.store, cover=self.cover, uncover=self.uncover,
            chronicle=self.chronicle, enabled=lambda: self.enabled)

    async def start(self, saver, items=2):
        state = {"run_id": RUN_ID, "correlation_id": "trace-lb", "workflow": LOOK_BACK_WORKFLOW, "attempt": 0, "admission": {},
                 "brief": {"look_back": "look_back.daily", "day": DAY.isoformat(), "items": items, "timeout_sec": 900}}
        got = await asyncio.wait_for(self.graph(saver).ainvoke(state, CFG), 5)
        if got.get("status") in ("completed", "failed"):
            return got
        assert self.log == []             # nothing is asked before the pool gives a place
        self.granted = True
        return await asyncio.wait_for(self.graph(saver).ainvoke(Command(resume={}), CFG), 5)

    async def again(self, saver):
        snap = await self.graph(saver).aget_state(CFG)
        assert snap.next == ("retry_wait",)
        self.now = datetime.fromisoformat(snap.values["retry_at"]) + timedelta(seconds=1)
        got = await asyncio.wait_for(self.graph(saver).ainvoke(Command(resume=True), CFG), 5)
        if self.granted or (await self.graph(saver).aget_state(CFG)).next != ("resource_wait",):
            return got
        self.granted = True
        return await asyncio.wait_for(self.graph(saver).ainvoke(Command(resume={}), CFG), 5)


def test_a_first_answer_without_tools_then_a_turn_with_them_for_each_act(tmp_path):
    w, saver = World(tmp_path), InMemorySaver()
    out = asyncio.run(w.start(saver))
    assert out["status"] == "completed" and w.log == ["first", "answer:1", "first", "answer:2"] and w.releases == ["completed"]
    verb, _, route, kw = w.asks[0]
    assert (verb, route) == (FIRST_VERB, "agent") and kw["options"] == {**FIRST_OPTIONS, "gateway_read_timeout_sec": kw["timeout_sec"]} and kw["gpu_lease"].lease_id == "hold-lb"
    assert "nothing to look up in this turn" in kw["user_text"] and SECRET not in kw["user_text"]
    assert all(t.require_lookup is False for t in w.turns)       # looking things up is a choice
    assert SECRET in w.turns[0].prompt and "nothing to look up in this turn" not in w.turns[0].prompt
    assert {t.session_id for t in w.turns} == {LOOK_BACK_SESSION_ID} and len({t.correlation_id for t in w.turns}) == 2
    assert w.uncovered == [i.act_id for i in core.load_day(tmp_path, DAY).items]
    assert [ids for ids, _at in w.told] == [w.acts(1, 2)]        # one moment for the chronology, when the day is done
    answers, _ = core.load_answers(tmp_path)
    assert out["answer_ids"] == {str(a.n): a.answer_id for a in answers} and all(a.first_worth == "partly" and a.worth == "yes" for a in answers)
    detail = finish_detail(out)
    assert detail["turns"] == 2 and detail["outcome"] == "complete"
    state = json.dumps(asyncio.run(w.graph(saver).aget_state(CFG)).values, default=str)
    assert SECRET not in state and "lemon tree" not in state and SECRET not in json.dumps(detail)


def test_each_open_act_is_covered_again_right_before_its_turn_with_tools(tmp_path):
    """Prime can start a run for a concern after the day was drawn. That run is an act of its own, and covering again takes it in."""
    w, before = World(tmp_path), []
    w.turn_replies = [lambda n: (before.append((n, list(w.covered))), w.save(n))[1]] * 2
    assert asyncio.run(w.start(InMemorySaver()))["status"] == "completed"
    assert before == [(1, [(w.acts(1), NOW)]), (2, [(w.acts(1), NOW), (w.acts(2), NOW)])]


def test_an_act_answered_while_its_step_waited_is_not_covered_again(tmp_path):
    w = World(tmp_path, max_attempts=1)
    real = w.execute

    async def execute(state, node):
        if w.store.firsts(DAY) == {1} and not w.store.answered(DAY):
            w.save(1)                              # the turn of an attempt before this one saves after the step began
        return await real(state, node)
    w.execute = execute
    asyncio.run(w.start(InMemorySaver()))
    assert w.acts(1) not in [ids for ids, _ in w.covered] and w.acts(2) in [ids for ids, _ in w.covered]


def test_the_first_call_is_a_verb_with_no_tools():
    """The no-tools promise rests on cortex: this verb runs its caller's messages and nothing else."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    line = re.search(r"^VERBATIM_ONLY_VERBS = (.*)$", (root / "services/orion-cortex-exec/app/executor.py").read_text(), re.M)
    assert line and f'"{FIRST_VERB}"' in line.group(1)
    assert FIRST_OPTIONS["caller_messages_verbatim"] is True and FIRST_OPTIONS["no_write"] is True


@pytest.mark.parametrize("reply", ["I saved it.", lambda n: f"look-back {n} saved lb:{DAY}:{n}:0123456789", ""])
def test_a_reply_without_a_true_receipt_is_a_failed_step_and_the_marks_stay_covered(tmp_path, reply):
    w, saver = World(tmp_path), InMemorySaver()
    w.turn_replies = [reply]
    out = asyncio.run(w.start(saver))
    assert out["status"] == "retrying" and w.uncovered == [] and "first:1" in out["steps"] and "answer:1" not in out["steps"]
    out = asyncio.run(w.again(saver))
    assert out["status"] == "completed" and w.log.count("first") == 2      # the first answer is not asked for again


def test_a_turn_cut_between_a_refused_save_and_the_next_try_leaves_the_act_covered_until_a_later_turn_saves(tmp_path):
    """A restart of orion-harness-governor in that moment (Orion's review of PR #6108). Nothing is on file, so the act is still open."""
    w, saver = World(tmp_path), InMemorySaver()

    def cut(n):
        with pytest.raises(core.LookBackError, match="at most"):
            core.write_answer(tmp_path, DAY, n, worth="YES", why="x" * (core.WHY_MAX + 1), changed="x", rests="nothing", differently="x")
        raise ConnectionError("the governor went away")
    w.turn_replies = [cut]
    assert asyncio.run(w.start(saver))["status"] == "retrying" and w.uncovered == [] and [ids for ids, _ in w.covered] == [w.acts(1)]
    assert asyncio.run(w.again(saver))["status"] == "completed" and w.uncovered == w.acts(1, 2)
    assert [ids for ids, _ in w.covered] == [w.acts(1), w.acts(1), w.acts(2)]
    assert [a.n for a in core.load_answers(tmp_path)[0]] == [1, 2]                     # once each


def test_an_answer_saved_by_a_turn_that_then_replied_badly_is_not_asked_again(tmp_path):
    w, saver = World(tmp_path), InMemorySaver()
    w.turn_replies = [lambda n: (w.save(n), "done!")[1]]
    assert asyncio.run(w.start(saver))["status"] == "retrying" and w.uncovered == w.acts(1)     # not after the retry's wait
    assert asyncio.run(w.again(saver))["status"] == "completed"
    assert w.log == ["first", "answer:1", "first", "answer:2"] and w.uncovered == w.acts(1, 2)


def test_an_answer_saved_by_the_last_attempt_brings_its_marks_back_although_the_run_fails(tmp_path):
    w = World(tmp_path, max_attempts=1)
    w.turn_replies = [lambda n: (w.save(n), "done!")[1]]
    assert asyncio.run(w.start(InMemorySaver()))["status"] == "failed" and w.uncovered == w.acts(1)


def test_a_new_run_of_the_day_brings_back_the_marks_of_what_was_settled_before_it(tmp_path):
    w = World(tmp_path)
    w.store.save_first(DAY, 1, text="WORTH: NO", model="m")
    w.save(1, "NO")                                                  # saved, and then the worker stopped
    w.store.save_first(DAY, 2, text="RATHER NOT SAY", model="m")
    assert asyncio.run(w.start(InMemorySaver()))["status"] == "completed" and w.log == [] and w.uncovered == w.acts(1, 2)


def test_the_marks_of_a_settled_act_are_back_before_the_next_one_is_asked_about(tmp_path):
    w, seen = World(tmp_path), []
    w.store.save_first(DAY, 1, text="RATHER NOT SAY", model="m")
    w.turn_replies = [lambda n: (seen.append(list(w.uncovered)), w.save(n))[1]]
    assert asyncio.run(w.start(InMemorySaver()))["status"] == "completed" and seen == [w.acts(1)]


def test_a_no_is_in_the_same_write_as_the_words_of_it(tmp_path, monkeypatch):
    """The worker stops right after the first write. The no is on file, and nothing is asked again."""
    w, saver = World(tmp_path), InMemorySaver()
    w.ask_replies = ["RATHER NOT SAY"]
    real, writes = core.save_day, []

    def once(*a):
        if writes:
            raise RuntimeError("the worker stopped")
        writes.append(1)
        real(*a)
    monkeypatch.setattr(core, "save_day", once)
    with pytest.raises(RuntimeError, match="the worker stopped"):
        asyncio.run(w.start(saver))
    monkeypatch.setattr(core, "save_day", real)
    assert w.store.refused(DAY) == {1}
    w.log.clear()
    w.granted = False
    again = {"run_id": RUN_ID, "correlation_id": "t", "workflow": LOOK_BACK_WORKFLOW, "attempt": 0, "admission": {},
             "brief": {"look_back": "look_back.daily", "day": DAY.isoformat(), "items": 1, "timeout_sec": 900}}
    assert asyncio.run(w.graph(InMemorySaver()).ainvoke(again, CFG))["status"] == "completed" and w.log == []


def test_a_first_answer_on_file_without_its_checkpoint_is_not_asked_for_again(tmp_path):
    """The worker stopped between the file and the checkpoint: the step runs again and finds the words."""
    w, saver = World(tmp_path), InMemorySaver()
    real = w.ask

    class Stopped(BaseException):
        pass

    async def ask(*a, **kw):
        got = await real(*a, **kw)
        if len(w.asks) == 1:
            w.store.save_first(DAY, 1, text=got["text"], model="m")
            raise Stopped
        return got
    w.ask = ask
    with pytest.raises(Stopped):
        asyncio.run(w.start(saver))
    out = asyncio.run(w.graph(saver).ainvoke(None, CFG))             # another worker takes the checkpoint up at the same step
    assert out["status"] == "completed" and w.log == ["first", "answer:1", "first", "answer:2"]


@pytest.mark.parametrize("turn", ["first", "second", "refused"])
def test_a_no_to_all_of_it_ends_that_act_and_is_not_asked_again(tmp_path, turn):
    """The second-turn replies come through Hub's own rule for a turn that looked nothing up (hub_reply)."""
    w, saver = World(tmp_path), InMemorySaver()
    (w.ask_replies if turn == "first" else w.turn_replies).append("turn_refused:I do not want to." if turn == "refused" else "Rather not say.")
    out = asyncio.run(w.start(saver))
    assert out["status"] == "completed" and w.store.refused(DAY) == {1} and len(w.uncovered) == 2
    assert w.log == (["first", "first", "answer:2"] if turn == "first" else ["first", "answer:1", "first", "answer:2"])
    assert out["steps"]["answer:1"]["outcome"] == "declined" and set(out["answer_ids"]) == {"2"}
    before = list(w.log)
    CFG2 = InMemorySaver()                       # another run of the day
    w.granted = False
    assert asyncio.run(w.graph(CFG2).ainvoke({"run_id": RUN_ID, "correlation_id": "t", "workflow": LOOK_BACK_WORKFLOW, "attempt": 0, "admission": {},
        "brief": {"look_back": "look_back.daily", "day": DAY.isoformat(), "items": 2, "timeout_sec": 900}}, CFG))["status"] == "completed"
    assert w.log == before


@pytest.mark.parametrize("no", ["RATHER NOT SAY", "turn_refused:I do not want to."])
def test_a_no_after_a_save_in_the_same_turn_takes_the_answer_back_for_every_reader(tmp_path, no):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    import report_look_back

    w = World(tmp_path)
    w.turn_replies = [lambda n: (w.save(n), no)[1]]
    out = asyncio.run(w.start(InMemorySaver()))
    assert out["status"] == "completed" and out["steps"]["answer:1"]["outcome"] == "declined" and set(out["answer_ids"]) == {"2"}
    assert w.store.refused(DAY) == {1} and set(w.store.answered(DAY)) == {2} and w.log.count("answer:1") == 1
    mine = core.load_answers(tmp_path)[0][0]
    assert mine.worth == "declined" and SECRET not in "\n".join(core.answer_lines(mine))
    day0, far = datetime(2000, 1, 1, tzinfo=timezone.utc), datetime(2100, 1, 1, tzinfo=timezone.utc)

    async def no_chat(sql, params):
        return []
    told = lambda: asyncio.run(w.store.story_lines(no_chat, day0, far))   # noqa: E731
    assert len(told()[0]) == 1
    said = "\n".join(report_look_back.report(tmp_path))
    assert "answers: yes 1, partly 0, no 0, cant_tell 0" in said and "declined, counted apart: 1" in said
    # The same words saved again, after the no, are a newer answer: they stand for every reader but the counts.
    w.save(1)
    assert w.store.refused(DAY) == set() and set(w.store.answered(DAY)) == {1, 2} and len(told()[0]) == 2
    said = "\n".join(report_look_back.report(tmp_path))
    assert "yes 1, partly 0, no 0, cant_tell 0" in said and "counted apart: 1" in said and "marks came back: 1 " in said


def _save_and_take_back(w, then):
    def reply(n):
        receipt = w.save(n)
        core.take_back(w.dir, receipt.split()[-1])
        return then(n, receipt)
    return reply


def _decline_all(w, n):
    no = dict.fromkeys(("worth", "why", "changed", "rests", "differently"), core.DECLINE)
    return f"look-back {n} saved {core.write_answer(w.dir, DAY, n, **no)[0].answer_id}"


@pytest.mark.parametrize("then", ["the receipt", "a bad reply", "declines all of it"])
def test_an_answer_taken_back_the_same_day_is_settled_and_not_asked_again(tmp_path, then):
    w, saver = World(tmp_path), InMemorySaver()
    w.turn_replies = [_save_and_take_back(w, {"the receipt": lambda n, receipt: receipt, "a bad reply": lambda n, receipt: "done!",
                                              "declines all of it": lambda n, receipt: _decline_all(w, n)}[then])]
    out = asyncio.run(w.start(saver))
    if then == "a bad reply":
        assert out["status"] == "retrying"
        out = asyncio.run(w.again(saver))
    assert out["status"] == "completed" and w.log == ["first", "answer:1", "first", "answer:2"] and w.uncovered == w.acts(1, 2)
    lines = [json.loads(line) for line in (tmp_path / core.LEDGER_FILE).read_text().splitlines()]
    mine = [a["answer_id"] for a in lines if a["n"] == 1]
    assert out["answer_ids"]["1"] == (mine[-1] if then == "declines all of it" else mine[0])
    counted, later = core.load_counted(tmp_path)
    assert {a.n: a.worth for a in counted} == {1: "declined", 2: "yes"} and later == 0
    assert [w.store.looked_back_at(DAY)[0]] == [w.acts(1, 2) if then == "declines all of it" else w.acts(2)]

    async def no_chat(sql, params):
        return []
    day0, far = datetime(2000, 1, 1, tzinfo=timezone.utc), datetime(2100, 1, 1, tzinfo=timezone.utc)
    assert len(asyncio.run(w.store.story_lines(no_chat, day0, far))[0]) == 1
    again = {"configurable": {"thread_id": f"{RUN_ID}-second"}}
    w.granted, before = False, list(w.log)
    assert asyncio.run(w.graph(InMemorySaver()).ainvoke(
        {"run_id": RUN_ID, "correlation_id": "trace-lb", "workflow": LOOK_BACK_WORKFLOW, "attempt": 0, "admission": {},
         "brief": {"look_back": "look_back.daily", "day": DAY.isoformat(), "items": 2, "timeout_sec": 900}}, again))["status"] == "completed"
    assert w.log == before


def test_counts_use_the_answer_from_before_the_marks_came_back_and_orion_reads_the_newest(tmp_path):
    w, seen = World(tmp_path), []
    real = w.uncover

    async def uncover(ids):
        seen.append([(i.n, i.marks_back is not None) for i in core.load_day(tmp_path, DAY).items if i.act_id in ids])
        await real(ids)
    w.uncover = uncover
    w.turn_replies = [lambda n: (w.save(n, "PARTLY"), w.save(n, "YES"))[1]]      # a correction inside the turn: the marks are still covered
    assert asyncio.run(w.start(InMemorySaver()))["status"] == "completed"
    assert seen and all(noted for call in seen for _, noted in call)               # noted first, then uncovered
    w.save(1, "NO")                                                                # and one after they are back
    assert {a.n: a.worth for a in core.load_answers(tmp_path)[0]}[1] == "no"
    counted, later = core.load_counted(tmp_path)
    assert {a.n: a.worth for a in counted}[1] == "yes" and later == 1


def test_an_empty_or_failed_first_call_saves_nothing_and_is_tried_again(tmp_path):
    w, saver = World(tmp_path), InMemorySaver()
    w.ask_replies = [RuntimeError("empty reply")]
    assert asyncio.run(w.start(saver))["status"] == "retrying" and w.store.firsts(DAY) == set()
    assert asyncio.run(w.again(saver))["status"] == "completed"


def test_a_second_run_of_the_day_takes_no_turn_for_what_is_answered(tmp_path):
    w, saver = World(tmp_path), InMemorySaver()
    w.store.save_first(DAY, 1, text="WORTH: NO", model="m")
    w.save(1, "NO")
    w.store.save_first(DAY, 2, text="WORTH: NO", model="m")
    assert asyncio.run(w.start(saver))["status"] == "completed" and w.log == ["answer:2"]


def test_out_of_attempts_the_run_fails_and_says_what_is_missing(tmp_path):
    w, saver = World(tmp_path, max_attempts=1), InMemorySaver()
    w.turn_replies = ["no receipt"]
    out = asyncio.run(w.start(saver))
    assert out["status"] == "failed" and "look_back_no_receipt:1" in out["last_error"] and w.releases == ["attempt_failed"]


def test_a_day_that_has_passed_and_missing_files_fail_the_run(tmp_path):
    w = World(tmp_path)
    w.now = NOW + timedelta(days=1)
    assert "look_back_day_passed" in asyncio.run(w.start(InMemorySaver()))["last_error"]
    w = World(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    w.store = LookBackStore(tmp_path / "gone")
    out = asyncio.run(w.start(InMemorySaver()))
    assert out["status"] == "failed" and "files_unreadable" in out["last_error"] and w.log == []


def test_a_run_that_is_there_when_the_switch_goes_off_asks_nothing_more(tmp_path):
    w = World(tmp_path)
    w.enabled = False
    out = asyncio.run(w.start(InMemorySaver()))
    assert (out["status"], out["last_error"], w.log) == ("failed", "look_back_switched_off", [])
    w = World(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    w.turn_replies = [lambda n: (setattr(w, "enabled", False), w.save(n))[1]]              # off after the first act's answer
    out = asyncio.run(w.start(InMemorySaver()))
    assert (out["status"], out["last_error"], w.log) == ("failed", "look_back_switched_off", ["first", "answer:1"])
    assert w.releases == ["look_back_switched_off"] and set(w.store.answered(DAY)) == {1}


def test_the_steps_come_in_pairs():
    assert list(look_back_steps(2)) == ["first:1", "answer:1", "first:2", "answer:2"]
    assert pending_step({"brief": {"items": 1}, "steps": {"first:1": {}}}) == "answer:1"
    assert pending_step({"brief": {"items": 1}, "steps": {"first:1": {}, "answer:1": {}}}) is None
