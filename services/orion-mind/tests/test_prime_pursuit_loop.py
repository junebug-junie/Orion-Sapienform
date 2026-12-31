"""Prime sees Orion's pursuits and stops one, in the running loop (app/prime_pursuit_side.py). The real cortex verb runs. Only
orion-durable-runs' answers are made up."""
from __future__ import annotations

import asyncio

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.prime import pursuits as pu
from orion.prime.state import PrimeStateV1
from orion.pursuit import verb
from test_prime_loop import T0, Bus, runtime

PID = "pursuit_0123456789ab"
STOP = {"reading": "it goes round in circles", "concerns": {}, "move": {"kind": "stop_pursuit", "pursuit_id": PID, "why": "three turns said the same"}}
ROW = {"pursuit_id": PID, "words": "find the leak", "about": "question", "why": "it drips", "opened_turn_id": "t", "opening_act_id": "act_1", "state": "open",
       "next_kind": "now", "turn_no": 2, "turns_in_row": 1, "opened_at": T0.isoformat(), "state_at": T0.isoformat()}
LIST = {"live": [ROW], "resting": [], "ended": [], "turns_start_by_themselves": True, "marked": []}
STORED = {"status": "stored", "pursuit_id": PID, "state": "stopped", "summary": "Stopped."}


class RunsBus(Bus):
    def __init__(self, says):
        super().__init__()
        self.says, self.sent, self.posts = says, [], []

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, require_listener=False):
        if not channel.startswith("orion:cortex:"):
            return await super().rpc_request(channel, envelope, reply_channel=reply_channel, timeout_sec=timeout_sec)
        self.sent.append(envelope)
        assert require_listener and timeout_sec > 8.0       # the verb's own wait for orion-durable-runs
        if isinstance(self.says, TimeoutError):
            raise self.says

        def post(url, body, timeout):
            self.posts.append(body)
            return self.says
        said = verb.forward(args=envelope.payload["context"]["skill_args"], origin={"trigger_source": envelope.payload["args"]["trigger_source"]},
                            runs_url="http://runs", timeout_sec=1, post=post)
        reply = BaseEnvelope(kind="x", source=ServiceRef(name="cortex-exec"), payload={
            "ok": True, "result": {"steps": [{"result": {verb.PURSUIT_SKILL: {"metadata": {"skill_result": said}}}}]}})
        return {"data": reply.model_dump(mode="json")}


def think(says=STORED, listed=LIST, answer=STOP, prepare=lambda rt: None):
    rt = runtime(answer=answer, bus=RunsBus(says))
    rt.state = PrimeStateV1()
    plain = rt.get_json

    def get_json(url):
        if url.endswith(pu.LIST_PATH):
            if isinstance(listed, BaseException):
                raise listed
            return listed
        return plain(url)
    rt.get_json = get_json
    prepare(rt)
    asyncio.run(rt.tick())
    note = [a["outcome"]["note"] for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"][-1]
    return rt, note


def test_prime_reads_the_pursuit_and_its_stop_reaches_durable_runs_once():
    rt, note = think()
    call = rt.llm.calls[0]
    assert f"{pu.HEADER} (" in call["user_prompt"] and "> find the leak" in call["user_prompt"]
    assert rt.bus.posts == [{**rt.bus.posts[0], "op": "stop", "stopped_by": "prime", "pursuit_id": PID, "because": "three turns said the same", "turn_id": None}]
    assert f"move stop_pursuit {PID}: 'three turns said the same'" in note
    assert [a["verb"] for k, a in rt.bus.acts() if k == "act_opened"] == ["infer"]        # orion-durable-runs files the act of the stop


@pytest.mark.parametrize("says,told", [
    ({"status": "refused", "reason": "it has ended: finished", "pursuit_id": PID, "summary": "no"}, "it has ended: finished"), (TimeoutError(), "is unknown")])
def test_a_stop_that_was_not_stored_is_told_and_never_sent_again(says, told):
    rt, note = think(says)
    assert told in note and len(rt.bus.sent) == 1 and "move stop_pursuit" not in note
    assert any(told in o and o.startswith("what came of my stop: ") for o in rt.state.recent_outcomes)


def test_one_that_was_not_shown_is_not_sent():
    rt, note = think(answer={**STOP, "move": {**STOP["move"], "pursuit_id": "pursuit_ffffffffffff"}})
    assert "there is no pursuit" in note and not rt.bus.sent


@pytest.mark.parametrize("listed", [ConnectionError("down"), {"live": "x"}])
def test_an_unread_list_says_so_and_offers_no_stop(listed):
    rt, note = think(listed=listed)
    assert "could not be read" in rt.llm.calls[0]["user_prompt"].split(pu.HEADER)[1][:160] and "is not a move you have" in note and not rt.bus.sent


def test_without_a_pursuit_nothing_is_said():
    rt, _ = think(listed={**LIST, "live": []})
    assert pu.HEADER not in rt.llm.calls[0]["user_prompt"]
