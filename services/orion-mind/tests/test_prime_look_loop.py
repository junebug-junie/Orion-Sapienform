"""Prime asks a camera a question, in the running loop (app/prime_look_side.py). Each test fails if its behavior is taken out.

The real cortex verb runs, in a thread. Only orion-vision-council's answer is made up, and so is every room in it."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from app import prime_look_side as side
from app.prime_loop import PrimeRuntime
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.prime import look as lk
from orion.prime import look_verb as lv
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.prime.thought import apply_answer, build_frame, parse_answer
from orion.schemas.prime_look import ANSWER_PATH, CameraAnswerV1, PrimeLookAskV1
from test_prime_loop import SETTINGS, T0, Bus, runtime

LOOK = {"kind": "look", "camera": "office", "question": "Is there a red box on the shelf?", "why": "to know if it was moved", "expect": "yes"}
ASKS = {"reading": "quiet", "concerns": {}, "move": LOOK}
IDLE = {"reading": "quiet", "concerns": {}}
ROOM = {"shed": {"blocked": {}}, "queue_depth": {"chat": 0}}


class CameraBus(Bus):
    """``says``: what the council answers, as a function of the question it got, or an exception. ``hold``: set it to let an answer come."""

    def __init__(self, says=None):
        super().__init__()
        self.sent, self.timeouts, self.listener, self.hold = [], [], [], threading.Event()
        self.hold.set()
        self.says = says or (lambda ask: {"look_id": ask["look_id"], "status": "answered", "answer": "A red box stands on the shelf.",
                                          "picture_at": T0.isoformat()})
        self.broken_acts = False

    async def publish(self, channel, envelope):
        if self.broken_acts and channel == "orion:grammar:event" and (envelope.payload.get("act") or {}).get("verb") == "look":
            raise ConnectionError("bus down")
        await super().publish(channel, envelope)

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, require_listener=False):
        if not channel.startswith("orion:cortex:"):
            return await super().rpc_request(channel, envelope, reply_channel=reply_channel, timeout_sec=timeout_sec)
        self.sent.append(envelope)
        self.timeouts.append(timeout_sec)
        self.listener.append(require_listener)

        def post(url, body, timeout):
            assert self.hold.wait(5)
            if isinstance(self.says, BaseException):
                raise self.says
            return self.says(body)
        said = await asyncio.to_thread(lv.forward, args=envelope.payload["context"]["skill_args"],
                                       origin={"trigger_source": envelope.payload["args"]["trigger_source"]}, council_url="http://council", post=post)
        reply = BaseEnvelope(kind="x", source=ServiceRef(name="cortex-exec"), payload={
            "ok": True, "result": {"steps": [{"result": {lv.SKILL: {"metadata": {"skill_result": said}}}}]}})
        return {"data": reply.model_dump(mode="json")}


class Mind:
    """A loop with nothing else to think about, on one event loop, so that a look can be under way between ticks."""

    def __init__(self, monkeypatch, *, answer=ASKS, bus=None, pool=ROOM, stores=True, now_items=True, **settings):
        self.loop = asyncio.new_event_loop()
        self.posts, self.stores, self.pool = [], stores, pool
        self.bus = bus or CameraBus()

        def post_json(url, body):
            self.posts.append((url, body))
            if not self.stores:
                raise ConnectionError("down")
            return {"stored": True, "event_id": lk.EVENT_PREFIX + str(body.get("look_id"))}
        self.rt = rt = runtime(answer=answer, bus=self.bus, post_json=post_json)
        rt.s = SimpleNamespace(**{**vars(SETTINGS), "PRIME_LOOK_ENABLED": True, "PRIME_LOOK_DAILY_LIMIT": 6, "PRIME_LOOK_TIMEOUT_SEC": 90.0, **settings})
        rt.state = PrimeStateV1()       # a first thought is due
        plain = rt.get_json

        def get_json(url):
            if "/temporal-self/now?" in url:    # durable-runs: what is asked for by id comes back, if it was stored
                rt.urls.append(url)
                if not now_items:
                    raise ConnectionError("down")
                include = next((v for k, v in __import__("urllib.parse").parse.parse_qsl(url.split("?", 1)[1]) if k == "include"), "")
                items = [self._item(e) for e in include.split(",") if e]
                return {"shown_id": "now_1", "items": items, "since": T0.isoformat(), "generated_at": rt.clock_box["now"].isoformat()}
            return plain(url)
        rt.get_json = get_json

        async def pool_state(bus, *, source, **kw):
            return self.pool
        monkeypatch.setattr(side, "fetch_pool_state", pool_state)

    @staticmethod
    def _item(event_id):
        return {"event_id": event_id, "organ": "camera", "kind": "camera_answer", "occurred_at": T0.isoformat(), "label": "office camera"}

    def tick(self, seconds=0):
        self.rt.clock_box["now"] += timedelta(seconds=seconds)
        self.loop.run_until_complete(self.rt.tick())

    def settle(self):
        """Let the look under way end."""
        tasks = list(self.rt._look_tasks.values())
        if tasks:
            self.loop.run_until_complete(asyncio.wait(tasks, timeout=5))

    def think_again(self, answer=IDLE, seconds=600):
        self.rt.llm.answer = answer
        self.rt.state = self.rt.state.model_copy(update={"last_thought_at": None})
        self.tick(seconds)
        return self.rt.llm.calls[-1]["user_prompt"]

    @property
    def looks(self):
        raw = self.bus.redis.kv.get(lk.STATE_KEY)
        return lk.PrimeLooksStateV1.model_validate_json(raw).looks if raw else []

    @property
    def acts(self):
        return [(k, a) for k, a in self.bus.acts() if a["verb"] == "look"]

    @property
    def act_times(self):
        """[(opened or closed, when it says it happened)]"""
        return [(e.payload["event_kind"], datetime.fromisoformat(e.payload["observed_at"].replace("Z", "+00:00"))) for c, e in self.bus.published
                if c == "orion:grammar:event" and e.payload["act"]["verb"] == "look"]

    @property
    def came_back(self):
        return [c for c in self.rt.state.pending_changes if "camera came back" in c.text]

    def redis_down(self, down=True):
        """Only the record of the looks can not be saved."""
        plain = type(self.bus.redis).set.__get__(self.bus.redis)

        async def full(key, value, *a, **kw):
            if key == lk.STATE_KEY:
                raise ConnectionError("read only")
            return await plain(key, value, *a, **kw)
        self.bus.redis.set = full if down else plain

    @property
    def thought_note(self):
        return [a["outcome"]["note"] for k, a in self.bus.acts() if k == "act_closed" and a["verb"] == "infer"][-1]

    @property
    def answers(self):
        return [b for u, b in self.posts if u.endswith(ANSWER_PATH)]


@pytest.fixture
def mind(monkeypatch):
    made = []

    def make(**kw):
        m = Mind(monkeypatch, **kw)
        made.append(m)
        return m
    yield make
    for m in made:
        m.bus.hold.set()
        for t in m.rt._look_tasks.values():
            t.cancel()
        m.settle()
        m.loop.run_until_complete(m.loop.shutdown_default_executor())
        m.loop.close()


# --- the whole way ----------------------------------------------------------------------------------------------------------------------


def test_a_thought_asks_goes_on_and_the_next_one_reads_the_answer_first_and_can_cite_it(mind):
    m = mind()
    m.bus.hold.clear()
    m.tick()
    # The thought is over and the look is under way: saved, its act open, sent once.
    [k] = m.looks
    assert k.open and len(m.bus.sent) == 1 and m.bus.timeouts == [90.0] and m.bus.listener == [True] and [x for x, _ in m.acts] == ["act_opened"]
    assert "move look office: 'Is there a red box on the shelf?'" in m.thought_note and not m.answers
    m.bus.hold.set()
    m.settle()
    assert m.rt._wake.is_set()          # the answer calls the loop at once
    m.tick(20)
    [k] = m.looks
    assert k.status == "answered" and k.stored and k.act_closed
    [answer] = m.answers
    kept = CameraAnswerV1.model_validate(answer)
    assert (kept.answer, kept.stream_id, kept.expected, kept.thought_id) == ("A red box stands on the shelf.", "cam0", "yes", k.thought_id)
    closed = m.acts[-1]
    assert closed[0] == "act_closed" and closed[1]["object_ref"] == "camera:office" and closed[1]["outcome"]["value"] == 1
    assert any(c.code == "act_settled" and closed[1]["act_id"] in (c.ref or "") for c in m.rt.state.pending_changes)

    frame = m.think_again({**IDLE, "refs": [{"kind": "experience", "id": k.event_id}]})
    assert f"[experience:{k.event_id}] office camera, one still picture taken 2026-10-30 12:00:00 UTC" in frame
    assert frame.index(lk.HEADER) < frame.index("WHAT CHANGED SINCE YOUR LAST THOUGHT") and "You expected: 'yes'" in frame
    uses = [json.dumps(b) for u, b in m.posts if u.endswith("/temporal-self/now/use")]
    assert k.event_id in uses[-1]        # orion-durable-runs counts it: camera -> prime
    # Read once. The next thought is not shown it again, nothing is sent or stored a second time.
    assert f"{lk.HEADER} (one still picture" in frame and f"{lk.HEADER} (one still picture" not in m.think_again()
    assert len(m.bus.sent) == 1 and len(m.answers) == 1 and [x for x, _ in m.acts] == ["act_opened", "act_closed"]


def test_the_experience_is_asked_for_by_id_and_a_now_without_it_still_shows_the_words(mind):
    m = mind(now_items=False)
    m.tick()
    m.settle()
    m.tick(20)
    frame = m.think_again()
    assert "A red box stands on the shelf." in frame and "no id you can cite" in frame
    assert any("include=camera_answer" in u for u in m.rt.urls)


def test_the_thought_that_asked_may_name_a_concern_it_is_for(mind):
    m = mind(answer={**ASKS, "move": {**LOOK, "concern_id": "c1"}})
    m.rt.state = PrimeStateV1(concerns=[PrimeConcernV1(concern_id="c1", text="the shelf", opened_at=T0, last_evidence_at=T0)])
    m.rt.s.PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED = True
    m.rt.clock_box["now"] += timedelta(hours=1)
    m.tick()
    [k] = m.looks
    assert k.concern_id == "c1" and m.acts[0][1]["goal_ref"] == "prime_concern:c1"
    assert m.rt.state.concerns[0].last_evidence_at == T0 + timedelta(hours=1)       # a question sent about it renews it


# --- off --------------------------------------------------------------------------------------------------------------------------------


def test_off_nothing_is_offered_sent_read_or_written_and_the_words_are_the_same(mind):
    off = mind(PRIME_LOOK_ENABLED=False)
    absent = mind()
    del absent.rt.s.PRIME_LOOK_ENABLED
    reads = []
    plain = off.bus.redis.get

    async def get(key):
        reads.append(key)
        return await plain(key)
    off.bus.redis.get = get
    for m in (off, absent):
        m.tick()
        m.tick(20)
        [call] = m.rt.llm.calls
        assert "look" not in call["system_prompt"].split("choose at most one move", 1)[1].split("\n", 1)[0] and '"kind": "look"' not in call["system_prompt"]
        assert lk.HEADER not in call["user_prompt"] and lk.STATE_KEY not in m.bus.redis.kv
        assert not m.bus.sent and not m.answers and not m.acts and not m.rt._look_tasks
        answer, _ = parse_answer(ASKS)
        told = apply_answer(PrimeStateV1(), answer, now=T0, arc_ids=[], focus_pending=False).move_refusal
        assert told and f"move refused: {told}" in m.thought_note       # word for word what a move Prime does not have has always got
    assert lk.STATE_KEY not in reads
    assert [c[k] for c in off.rt.llm.calls for k in ("system_prompt", "user_prompt")] == [
        c[k] for c in absent.rt.llm.calls for k in ("system_prompt", "user_prompt")]


def test_on_only_the_move_is_new_in_the_prompt_and_the_frame_is_the_same(mind):
    off, on = mind(PRIME_LOOK_ENABLED=False, answer=IDLE), mind(answer=IDLE)
    off.tick()
    on.tick()
    assert on.rt.llm.calls[0]["system_prompt"] == lk.with_look_move(off.rt.llm.calls[0]["system_prompt"], limit=6)
    assert on.rt.llm.calls[0]["user_prompt"] == off.rt.llm.calls[0]["user_prompt"]


# --- refused ------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("move, pool, said", [
    ({**LOOK, "camera": "doorbell"}, ROOM, "there is no camera 'doorbell' you can ask"), ({**LOOK, "camera": {"x": 1}}, ROOM, "no camera was named"),
    ({**LOOK, "question": 4}, ROOM, "has no question"), ("look", ROOM, "no camera was named"),
    (LOOK, None, "did not say whether it has room"), (LOOK, {"shed": {"blocked": {"system": "strain"}}, "queue_depth": {}}, "holding back"),
    (LOOK, {"shed": {"blocked": {}}, "queue_depth": {"chat": 3}}, "is full now")])
def test_a_look_that_can_not_go_is_told_and_leaves_nothing(mind, move, pool, said):
    m = mind(answer={**ASKS, "move": move}, pool=pool)
    m.tick()
    assert said in m.thought_note and any(said in x for x in m.rt.state.recent_outcomes)
    assert not m.bus.sent and not m.looks and not m.acts


def test_one_look_at_a_time_and_a_limit_on_the_day(mind):
    m = mind(PRIME_LOOK_DAILY_LIMIT=2)
    m.bus.hold.clear()
    m.tick()
    m.think_again(ASKS, 30)
    assert "has not come back yet" in m.thought_note and len(m.bus.sent) == 1
    assert "No answer yet." in m.rt.llm.calls[-1]["user_prompt"]
    m.bus.hold.set()
    m.settle()
    m.think_again(ASKS)
    m.settle()
    m.think_again(ASKS)
    assert "the limit is 2" in m.thought_note and len(m.bus.sent) == 2
    m.think_again(ASKS, 25 * 3600)
    assert len(m.bus.sent) == 3


def test_a_look_that_can_not_be_saved_is_not_asked(mind):
    m = mind()
    plain = m.bus.redis.set

    async def full(key, value):
        if key == lk.STATE_KEY:
            raise ConnectionError("read only")
        return await plain(key, value)
    m.bus.redis.set = full
    m.tick()
    assert "could not be written down" in m.thought_note and not m.bus.sent and not m.acts and not m.rt.looks.looks


def test_a_record_that_can_not_be_read_is_not_replaced(mind):
    m = mind()
    m.bus.redis.kv[lk.STATE_KEY] = "{broken"
    m.tick()
    assert "record of your looks could not be read" in m.thought_note and m.bus.redis.kv[lk.STATE_KEY] == "{broken" and not m.bus.sent


# --- it goes wrong --------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("says, status, words", [
    (lambda a: {"look_id": a["look_id"], "status": "no_picture", "reason": "the newest picture is 5 minutes old"}, "no_picture", "no fresh picture"),
    (lambda a: {"look_id": a["look_id"], "status": "answered", "answer": "", "picture_at": T0.isoformat()}, "failed", "It failed"),
    (lambda a: {}, "failed", "It failed"), (TimeoutError(), "unknown", "this is unknown"), (ConnectionRefusedError(), "failed", "It failed")])
def test_a_failure_is_told_and_is_no_experience_and_wakes_nobody(mind, says, status, words):
    m = mind(bus=CameraBus(says))
    m.tick()
    m.settle()
    m.tick(20)
    [k] = m.looks
    closed = m.acts[-1][1]
    assert k.status == status and k.act_closed and not m.answers and not m.rt.state.pending_changes
    assert closed["outcome"]["value"] == 0 and closed["outcome"]["note"].startswith("failed:") and closed["outcome"]["ran"] is False
    assert words in m.think_again() and len(m.bus.sent) == 1


def test_cannot_tell_is_an_experience_that_produced_nothing(mind):
    m = mind(bus=CameraBus(lambda a: {"look_id": a["look_id"], "status": "cannot_tell", "answer": "the shelf is dark", "picture_at": T0.isoformat()}))
    m.tick()
    m.settle()
    m.tick(20)
    assert m.answers[0]["status"] == "cannot_tell" and m.acts[-1][1]["outcome"]["value"] == 0
    assert m.acts[-1][1]["outcome"]["note"].startswith("void:cannot_tell") and "It could not tell from this picture" in m.think_again()


def test_an_answer_that_comes_after_its_look_ended_is_dropped(mind):
    m = mind()
    m.bus.hold.clear()
    m.tick()
    [task] = m.rt._look_tasks.values()
    m.tick(125)                 # past the timeout and the grace: given up on
    m.loop.run_until_complete(asyncio.wait([task], timeout=5))
    [k] = m.looks
    assert k.status == "unknown" and k.act_closed and k.ended_at == T0 + timedelta(seconds=90) and task.cancelled()
    m.rt._look_results[k.look_id] = (lk.PrimeLookResultV1(look_id=k.look_id, status="answered", answer="Late.", picture_at=T0), T0)
    m.tick(20)
    assert m.looks[0].status == "unknown" and not m.answers and "Late." not in m.think_again() and not m.rt._look_results
    assert [x for x, _ in m.acts] == ["act_opened", "act_closed"]


def test_a_restart_while_a_look_is_out_ends_it_and_never_asks_again(mind):
    first = mind()
    first.bus.hold.clear()
    first.tick()
    assert first.looks[0].open
    second = mind(answer=IDLE)
    second.bus.redis = first.bus.redis          # a new process with the same Redis
    second.tick(30)
    [k] = second.looks
    assert k.status == "unknown" and "restart" in k.reason and k.act_closed and not second.bus.sent
    # The first process opened its act, so it is only closed here.
    assert [(x, a["act_id"]) for x, a in second.acts] == [("act_closed", first.acts[0][1]["act_id"])]
    assert second.act_times == [("act_closed", T0 + timedelta(seconds=30))]


def test_an_act_the_first_process_could_not_open_is_opened_after_a_restart_at_the_time_it_was_asked(mind):
    first = mind()
    first.bus.hold.clear()
    first.bus.broken_acts = True
    first.tick()
    assert first.looks[0].open and not first.looks[0].act_opened
    second = mind(answer=IDLE)
    second.bus.redis = first.bus.redis
    second.tick(30)
    assert second.act_times == [("act_opened", T0), ("act_closed", T0 + timedelta(seconds=30))]


def test_switched_off_during_a_look_and_on_again_days_later(mind):
    first = mind()
    first.bus.hold.clear()
    first.tick()
    second = mind(answer=IDLE)
    second.bus.redis = first.bus.redis
    second.tick(3 * 86400)
    [k] = second.looks
    assert k.status == "unknown" and k.ended_at == T0 + timedelta(seconds=90) and "switched off" in k.reason and k.act_closed
    assert not second.acts and not any("camera got no answer" in x for x in second.rt.state.recent_outcomes)   # the ledger closed it; no news
    assert "Is there a red box" not in second.think_again()
    assert second.rt.looks is not None and lk.refusal(second.rt.looks, second.rt.clock(), limit=6) is None      # and the next one can be asked


def test_an_end_that_can_not_be_saved_is_not_told_stored_or_closed_until_it_is(mind):
    m = mind()
    m.tick()
    m.settle()
    m.redis_down()
    m.tick(20)
    assert m.looks[0].open and not m.answers and not m.came_back and [x for x, _ in m.acts] == ["act_opened"]
    # A restart now knows of no answer, and nothing anywhere says there was one.
    other = mind(answer=IDLE)
    other.bus.redis.kv.update(m.bus.redis.kv)
    other.tick(40)
    assert other.looks[0].status == "unknown" and not other.answers
    m.redis_down(False)
    m.tick(20)
    [k] = m.looks
    assert k.status == "answered" and k.stored and k.act_closed and len(m.came_back) == 1 and k.ended_at == T0


def test_a_try_to_store_that_can_not_be_counted_is_not_made(mind):
    m = mind(stores=False)
    m.tick()
    m.settle()
    m.tick(20)
    m.redis_down()
    m.tick(60)
    m.tick(20)
    assert len(m.answers) == 1
    m.redis_down(False)
    m.stores = True
    m.tick(20)
    assert len(m.answers) == 2 and m.looks[0].stored


def test_an_answer_calls_the_loop_when_a_thought_can_be_shown_it_and_only_once(mind):
    m = mind(stores=False)
    m.tick()
    m.settle()
    m.tick(20)
    assert not m.came_back              # not stored, so no thought would be shown it
    m.tick(60)                          # the second try failed too: shown without an id
    assert len(m.came_back) == 1 and lk.unread(m.rt.looks, m.rt.clock())
    m.rt.state = m.rt.state.model_copy(update={"pending_changes": []})
    m.tick(20)
    m.tick(300)
    assert not m.came_back


def test_an_answer_the_other_side_does_not_take_is_offered_five_times_and_no_more(mind):
    """orion-durable-runs answers 404 while its switch is off."""
    m = mind(stores=False)
    m.tick()
    m.settle()
    for _ in range(12):
        m.tick(3600)
    first = [a for a in m.answers if a["look_id"] == m.answers[0]["look_id"]]
    assert len(first) == len(lk.STORE_AFTER_SEC) == 5


def test_the_ledger_says_when_an_answer_was_lost_and_waits_until_it_is_known(mind):
    m = mind(stores=False)
    m.tick()
    m.rt.llm.answer = IDLE
    m.settle()
    m.tick(20)
    first = m.looks[0]
    assert first.store_tries == 1 and not first.act_closed and "act_closed" not in [x for x, _ in m.acts]     # one more try is due
    for after in (70, 300, 1800):
        m.tick(after)
    assert m.looks[0].store_tries == 4 and not m.looks[0].act_closed
    m.tick(5100)        # the last try, still before the ledger's own close
    closed = next(a for x, a in m.acts if x == "act_closed")
    note = closed["outcome"]["note"]
    assert m.looks[0].store_tries == 5 and m.looks[0].act_closed and closed["outcome"]["value"] != 1
    assert note.startswith("failed: the camera answered") and first.event_id in note and "red box" not in note


def test_each_service_stops_waiting_before_the_one_that_waits_for_it(mind, tmp_path, monkeypatch):
    """The chain of time limits, with the code of all three services: orion-mind's order, the cortex verb, and orion-vision-council's look up to
    the model gateway. If one holder waited as long as the one before it, a real answer would come back to nobody."""
    root = Path(__file__).resolve().parents[3]
    app = root / "services/orion-vision-council/app"
    spec = importlib.util.spec_from_file_location("council_app", app / "__init__.py", submodule_search_locations=[str(app)])
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "council_app", package)
    spec.loader.exec_module(package)
    council = importlib.import_module("council_app.prime_look")
    ms = int(T0.timestamp() * 1000)
    (tmp_path / f"cam0_cam0_{ms}_aaaaaaaa.jpg").write_bytes(b"\xff\xd8red box\xff\xd9")
    monkeypatch.setattr(council.fp, "upload_frame_bytes", lambda data, **kw: "a" * 64)
    asked, http, whole = [], [], []

    async def gateway(bus, settings, *, timeout_sec, options, **kw):
        asked.append((timeout_sec, options["gateway_pool_wait_sec"]))
        return "ANSWER: A red box.", {"raw": {"choices": [{"finish_reason": "stop"}]}}
    monkeypatch.setattr(council.fp, "ask_gateway", gateway)
    s = SimpleNamespace(FOVEAL_FRAMES_DIR=str(tmp_path), FOVEAL_PERCEPT_STORE_URL="http://p", FOVEAL_PERCEPT_STORE_TOKEN="",
                        FOVEAL_PERCEPT_UPLOAD_TIMEOUT_SEC=5.0, PRIME_LOOK_LLM_ROUTE="prime")

    def says(body):
        ask = PrimeLookAskV1.model_validate(body)
        whole.append(ask.answer_within_sec)
        return asyncio.run(council.PrimeLooker(s, clock=lambda: T0).answer(object(), ask)).model_dump(mode="json")
    forward = lv.forward
    monkeypatch.setattr(lv, "forward", lambda *, post, **kw: forward(post=lambda url, body, t: http.append(t) or post(url, body, t), **kw))
    waits, wait_for = [], asyncio.wait_for

    async def noted(what, timeout):
        waits.append(timeout)
        return await wait_for(what, timeout)
    monkeypatch.setattr(asyncio, "wait_for", noted)
    m = mind(bus=CameraBus(says))
    m.tick()
    m.settle()
    m.tick(20)
    assert m.looks[0].status == "answered" and m.looks[0].stored
    [cortex], [post], [told], [(model, seat)] = m.bus.timeouts, http, whole, asked
    task, look = max(waits), told - council.HOP_SEC
    assert (task, cortex, post, told, look) == (95, 90, 85, 80, 75) and look in waits
    assert 74 < model <= look and seat == 20 < model
    verb = yaml.safe_load((root / "orion/cognition/verbs/skills.perception.prime_look.v1.yaml").read_text())
    assert verb["timeout_ms"] / 1000 > cortex       # not a limit of its own: it must never cut a look short
    assert m.rt._look_horizon() > task + side.GRACE_SEC + lk.STORE_AFTER_SEC[-1]


def test_an_act_waits_for_the_last_try_so_it_never_says_failed_beside_an_answer_that_exists(mind):
    m = mind(stores=False)
    m.tick()
    m.rt.llm.answer = IDLE
    m.settle()
    m.tick(20)
    for after in (60, 300, 1800):
        m.tick(after)
    assert m.looks[0].store_tries == 4 and not m.looks[0].act_closed and m.looks[0].told      # Prime was told long ago
    m.stores = True
    m.tick(5100)
    [closed] = [a for x, a in m.acts if x == "act_closed"]
    assert m.looks[0].stored and closed["outcome"]["value"] == 1 and closed["outcome"]["note"].startswith("answered: see")


def test_storing_waits_seconds_and_not_the_time_an_order_may_take(mind):
    real = PrimeRuntime(settings=runtime(answer=None).s, bus=None, llm=None)
    assert real._post_look.func.__name__ == "_post_json" and real._post_look.keywords == {"timeout": 4.0}
    m, used = mind(), []
    m.rt._post_look = lambda url, body: used.append(url) or {"event_id": lk.EVENT_PREFIX + body["look_id"]}
    m.tick()
    m.settle()
    m.tick(20)
    assert [u.endswith(ANSWER_PATH) for u in used] == [True] and not m.answers and m.looks[0].stored


def test_an_act_that_could_not_be_closed_is_tried_again(mind):
    m = mind()
    m.tick()
    m.settle()
    m.bus.broken_acts = True
    m.tick(20)
    assert m.looks[0].status == "answered" and not m.looks[0].act_closed
    m.bus.broken_acts = False
    m.tick(20)
    assert m.looks[0].act_closed and m.acts[-1][0] == "act_closed"


def test_an_answer_that_was_not_stored_is_offered_again_later(mind):
    m = mind(stores=False)
    m.tick()
    m.settle()
    m.tick(20)
    m.tick(20)
    assert len(m.answers) == 1 and not m.looks[0].stored
    m.stores = True
    m.tick(60)
    m.tick(60)
    assert len(m.answers) == 2 and m.looks[0].stored


def test_a_try_that_never_reached_the_model_leaves_the_answer_for_the_next(mind):
    m = mind()
    m.tick()
    m.settle()
    m.tick(20)
    plain = m.rt.llm.request_json
    m.rt.llm.request_json = lambda **kw: (None, "empty_llm_response", {"gateway_error": {"error": "gpu_pool_unavailable", "reason": "deadline"}})
    m.think_again()
    assert m.looks[0].read_at is None
    m.rt.llm.request_json = plain
    assert "A red box stands on the shelf." in m.think_again() and m.looks[0].read_at is not None


@pytest.mark.parametrize("cut_short", ["juniper", "unusable"])
def test_a_thought_that_is_thrown_away_leaves_the_answer_for_the_next(mind, cut_short):
    m = mind()
    m.tick()
    m.settle()
    m.tick(20)
    assert len(m.came_back) == 1
    m.rt.state = m.rt.state.model_copy(update={"pending_changes": []})
    if cut_short == "juniper":
        turn = m.rt.turns.turn()
        m.rt.llm.on_call = turn.__enter__
        m.think_again()
        m.rt.llm.on_call = None
        turn.__exit__(None, None, None)
        assert "preempted" in m.thought_note
    else:
        m.think_again({"foo": 1, "move": 5})
        assert "failed" in m.thought_note
    assert "A red box stands on the shelf." in m.rt.llm.calls[-1]["user_prompt"] and m.looks[0].read_at is None
    assert not m.came_back              # still unread, but the loop was called for it once and is not called again
    assert "A red box stands on the shelf." in m.think_again() and m.looks[0].read_at is not None


def test_one_look_that_can_not_be_read_stops_no_tick(mind, monkeypatch):
    m = mind(stores=False)
    m.tick()
    m.settle()

    def broken(look):
        raise KeyError("a camera that is gone")
    monkeypatch.setattr(side.lk, "experience_of", broken)
    m.tick(20)
    calls = len(m.rt.llm.calls)
    m.think_again()                                                     # the rest of the tick goes on
    assert len(m.rt.llm.calls) == calls + 1 and m.looks[0].status == "answered"
    for _ in range(6):
        m.tick(7300)
    assert m.looks == [] or m.looks[0].store_tries == len(lk.STORE_AFTER_SEC)      # and it does not come back for ever


def test_the_camera_list_can_change_while_an_answer_waits_to_be_stored(mind, monkeypatch):
    m = mind(stores=False)
    m.tick()
    m.settle()
    m.tick(20)
    monkeypatch.setattr(lk, "CAMERAS", {"walkway": "walkway"})
    m.stores = True
    m.tick(60)
    assert m.answers[-1]["stream_id"] == "cam0" and m.looks[0].stored


def test_the_time_of_the_answer_is_when_it_came_not_when_the_loop_got_to_it(mind):
    m = mind()
    m.tick()
    m.settle()
    m.tick(45)                          # the loop was busy for 45 seconds
    assert m.looks[0].ended_at == T0 and m.answers[0]["answered_at"].startswith("2026-10-30T12:00:00")
    assert m.act_times[:2] == [("act_opened", T0), ("act_closed", T0)]      # a second look may be open by now


def test_an_answer_that_could_not_be_stored_at_first_waits_for_one_more_try(mind):
    m = mind(stores=False)
    m.tick()
    m.settle()
    m.tick(20)
    assert "A red box" not in m.think_again(seconds=20)
    m.stores = True
    m.tick(60)
    frame = m.think_again()
    assert f"[experience:{m.looks[0].event_id}]" in frame and "A red box stands on the shelf." in frame


@pytest.mark.parametrize("move, malformed", [({**LOOK, "camera": "doorbell"}, True), ({**LOOK, "why": None}, True), (LOOK, False)])
def test_a_mistake_in_the_asking_is_no_gate_and_a_full_pool_is(mind, monkeypatch, move, malformed):
    m = mind(answer={**ASKS, "move": move}, pool=None)
    told = []
    plain = m.rt._gate_answer

    async def gate(*a, **kw):
        told.append(kw.get("refused_move"))
        return await plain(*a, **kw)
    monkeypatch.setattr(m.rt, "_gate_answer", gate)
    m.rt.s.PRIME_GATE_ENABLED = True
    m.tick()
    assert "move refused" in m.thought_note and [x is None for x in told] == [malformed]


def test_the_frame_itself_needs_no_look():
    from orion.prime.thought import FrameInputs
    assert build_frame(PrimeStateV1(), FrameInputs(now=T0)) == build_frame(PrimeStateV1(), FrameInputs(now=T0, looked=None))
