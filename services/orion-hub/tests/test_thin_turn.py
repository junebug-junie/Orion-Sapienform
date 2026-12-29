"""The thin turn: Orion's short answer first (orion/hub/thin_turn.py), and Fluid's door to it on the socket.

Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md, "Acceptance checks". Check numbers are in the
test sections. The stance, the thin_reply verb and the unified turn are stand-ins; the path decision, the lanes, the
socket, what is stored and what is spoken are the real code.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import orion.hub.thin_turn as thin
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.hub.chat_turn_idempotency import FACT_FIRST_REPLY, chat_turn_fact, keep_chat_turn_fact
from orion.hub.turn_depth import deep_parent_of, depth_meta, depth_of
from orion.schemas.thin_turn import ESCALATE, THIN_REPLY, THIN_THEN_DEEP, ThinReplyV1, TurnDepthV1
from orion.schemas.thought import StanceHarnessSliceV1, ThoughtEventV1
from test_durable_chat_delivery import _one_set_of_modules, durable, wh  # noqa: F401 -- fixtures, and Hub as they know it
from test_durable_chat_turn_patch1 import _FakeBus, _FakeRedis
from test_turn_lanes import _msg, _quiet, _until, hub  # noqa: F401 -- hub is the fixture

MESSAGE_ID = "00000000-0000-4000-8000-000000000777"


def _thought(*, needs: Any = (), disposition: str = "proceed", reasons: Any = (), **slice_fields: Any) -> ThoughtEventV1:
    return ThoughtEventV1(
        event_id="t-thin-1", correlation_id=MESSAGE_ID, session_id="s", created_at=datetime.now(timezone.utc),
        imperative="Answer directly.", tone="warm", strain_refs=[], evidence_refs=[], disposition=disposition,
        disposition_reasons=list(reasons), recorded_by_caller=True,
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="direct_response", conversation_frame="mixed", answer_strategy="direct",
            needs=None if needs is None else list(needs), **slice_fields))


class _Bus(_FakeBus):
    """The bus, with cortex-exec's thin_reply verb on it. "reply" is what the model wrote."""

    enabled = True

    def __init__(self, reply: Any = None) -> None:
        super().__init__(redis=_FakeRedis())
        self.reply = {"disposition": "speak", "text": "The short answer."} if reply is None else reply
        self.asked: list[dict] = []
        self.gate: asyncio.Event | None = None

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, **_kw):
        self.asked.append({"channel": channel, "payload": envelope.payload, "timeout_sec": timeout_sec})
        if self.gate is not None:
            await self.gate.wait()
        if isinstance(self.reply, Exception):
            raise self.reply
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        answer = BaseEnvelope(kind="cortex.exec.result", source=ServiceRef(name="cortex-exec", version="t"),
                              correlation_id=envelope.correlation_id,
                              payload={"ok": True, "result": {"status": "success", "final_text": text}})
        return {"data": self.codec.encode(answer)}

    def sent(self, kind: str) -> list[dict]:
        return [e.payload if isinstance(e.payload, dict) else e.payload.model_dump(mode="json")
                for _c, e in self.published if getattr(e, "kind", None) == kind]

    def rows(self) -> list[dict]:
        return self.sent("chat.history")

    def messages(self) -> list[dict]:
        return self.sent("chat.history.message.v1")


class _Stance:
    """orion-thought, as Hub's client sees it."""

    def __init__(self, thought: ThoughtEventV1 | None = None) -> None:
        self.thought = thought or _thought()
        self.failure: str | None = None
        self.requests: list[Any] = []
        self.gate: asyncio.Event | None = None

    async def react(self, _client, request, **_kw):
        from scripts.thought_client import ThoughtReactResult

        self.requests.append(request)
        if self.gate is not None:
            await self.gate.wait()
        return ThoughtReactResult(thought=None if self.failure else self.thought, failure_reason=self.failure)


@pytest.fixture
def stance(monkeypatch, _one_set_of_modules):  # noqa: F811
    import scripts.thought_client as thought_client

    fake = _Stance()

    async def _react(client, request, **kw):
        return await fake.react(client, request, **kw)

    async def _no_appraisal(**_kw):
        return None, {"status": "ok"}

    async def _no_situation(**kw):
        fake.situations.append(kw)
        return {"conversation_phase": {"phase_change": "same_breath"}}

    fake.situations = []
    monkeypatch.setattr(thought_client.ThoughtClient, "react", _react)
    monkeypatch.setattr(thin.unified, "_run_pre_turn_appraisal", _no_appraisal)
    monkeypatch.setattr(thin.unified, "_build_situation_prompt_fragment", _no_situation)
    monkeypatch.setattr(thin, "build_hub_association_bundle", lambda **_kw: _association())
    return fake


def _association() -> Any:
    from orion.schemas.thought import HubAssociationBundleV1

    return HubAssociationBundleV1(correlation_id=MESSAGE_ID, broadcast=None, broadcast_stale=True, read_source="felt_state_reader")


SETTINGS = SimpleNamespace(
    SERVICE_NAME="hub", SERVICE_VERSION="t", NODE_NAME="n")


def _turn(**over: Any) -> thin.ThinTurn:
    return thin.ThinTurn(**{**dict(
        message_id=MESSAGE_ID, surface="desk", user_message="which bench is it on?", session_id="s",
        sent_at="2026-12-27T00:00:00+00:00", continuity=[{"role": "user", "content": "which bench is it on?"}],
        payload={"mode": "orion"}, utterance_origin="juniper"), **over})


class _Door:
    """What a front door does, written down."""

    def __init__(self, *, deep_starts: bool = True) -> None:
        self.shown: list[tuple[list[dict], str]] = []
        self.deep: list[tuple[str, str]] = []
        self.deep_starts = deep_starts
        self.order: list[str] = []

    async def show(self, frames, text):
        self.order.append("shown")
        self.shown.append((frames, text))

    async def start_deep(self, deep_id, first_reply):
        self.order.append("deep")
        self.deep.append((deep_id, first_reply))
        return self.deep_starts

    async def run(self, turn, bus, **kw):
        return await thin.run_thin_turn(turn, bus=bus, settings=SETTINGS, show=self.show,
                                        **{"start_deep": self.start_deep, **kw})


# --- the path: typed fields, and every doubt goes to the unified turn (checks 1, 2, 9) --------------------------------


@pytest.mark.parametrize("needs,clock,expected", [
    ([], False, (THIN_REPLY, "needs_nothing")),
    (["tool"], False, (THIN_THEN_DEEP, "needs_tool")),
    (["memory"], False, (THIN_THEN_DEEP, "needs_memory")),
    (["tool", "memory"], False, (THIN_THEN_DEEP, "needs_memory_tool")),
    (["move"], False, (ESCALATE, "needs_move")),
    (["look"], False, (ESCALATE, "needs_look")),
    (["look", "tool"], False, (ESCALATE, "needs_look")),
    (None, False, (ESCALATE, "needs_unknown")),
    # The car's clock line: a turn that would move or look is not its business either way.
    (["tool"], True, (THIN_REPLY, "clock_line")),
    (["move"], True, (ESCALATE, "needs_move")),
])
def test_the_path_follows_what_the_stance_says_the_turn_needs(needs, clock, expected):
    assert thin.choose_depth(_thought(needs=needs), clock_line=clock) == expected


@pytest.mark.parametrize("thought,kw,reason", [
    (None, {}, "stance_unavailable"),
    (_thought(), {"failure": "stance_timeout"}, "stance_timeout"),
    (_thought(disposition="defer", reasons=["not_ready"]), {}, "stance_defer"),
    (_thought().model_copy(update={"boundary_register": True}), {}, None),
    (_thought(needs=["tool"]), {"can_go_deep": False}, "needs_tool"),
])
def test_a_doubt_escalates(thought, kw, reason):
    path, why = thin.choose_depth(thought, clock_line=False, **kw)
    assert path == ESCALATE and (why == reason if reason else why.startswith("sensitive_"))


def test_a_failed_stance_is_not_orions_no():
    failed = _thought().model_copy(update={"disposition": "refuse", "stance_failed": True})
    assert thin.choose_depth(failed, clock_line=False) == (ESCALATE, "stance_failed")


def test_a_chosen_refuse_stays_short_whatever_the_turn_needs():
    no = _thought(needs=["tool", "move"], disposition="refuse", reasons=["Not that one."])
    assert thin.choose_depth(no, clock_line=False) == (THIN_REPLY, "stance_refused")


def test_a_short_reply_without_words_can_not_be_built():
    for text in ("", "   "):
        with pytest.raises(ValueError):
            ThinReplyV1(disposition="speak", text=text, stance_ref="t")
    assert ThinReplyV1(disposition="escalate", text="draft", stance_ref="t").text == ""


# --- one turn -------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_short_answer_is_shown_and_stored_once(stance):
    bus, door = _Bus(), _Door()
    out = await door.run(_turn(client_meta={"in_reply_to": "outreach-1"}), bus)
    assert (out.escalates, out.text, out.depth.depth) == (False, "The short answer.", THIN_REPLY)
    [(frames, text)] = door.shown
    assert text == "The short answer."
    assert [(f["type"], f["correlation_id"], f["llm_response"], f["turn_depth"]) for f in frames] == [
        ("final", MESSAGE_ID, "The short answer.", THIN_REPLY)]
    assert door.deep == []
    [row] = bus.rows()
    assert (row["prompt"], row["response"], row["correlation_id"]) == (
        "which bench is it on?", "The short answer.", MESSAGE_ID)
    assert row["client_meta"] == {"in_reply_to": "outreach-1", "turn_depth": THIN_REPLY, "turn_depth_reason": "needs_nothing",
                                  "turn_depth_surface": "desk"}
    assert row["spark_meta"]["chat_route"] == "thin_turn" and row["spark_meta"]["unified_turn"] is False
    assert [(m["role"], m["content"]) for m in bus.messages()] == [
        ("user", "which bench is it on?"), ("assistant", "The short answer.")]
    # Her turn is counted in the conversation once.
    assert [s["record_user_turn"] for s in stance.situations] == [True]


@pytest.mark.asyncio
async def test_the_stance_is_asked_on_the_thin_route_under_its_own_id(stance):
    bus = _Bus()
    await _Door().run(_turn(), bus)
    [request] = stance.requests
    assert request.llm_route == "thin_turn"
    # An escalated turn asks again under the message id: a prepared stance context must not be handed across.
    assert request.correlation_id != MESSAGE_ID
    [asked] = bus.asked
    assert asked["channel"] == "orion:cortex:exec:request:chat"
    assert asked["payload"]["args"]["extra"]["llm_route"] == "thin_turn"
    assert asked["payload"]["plan"]["verb_name"] == "thin_reply"


@pytest.mark.asyncio
async def test_the_path_is_on_the_cockpit_record(stance):
    hops: list[dict] = []

    async def keep(frames):
        hops.extend(frames)

    await _Door().run(_turn(), _Bus(), send_hops=keep)
    stages = [h["hop"]["stage"] for h in hops if h.get("hop")]
    assert "turn_depth" in stages and "stance" in " ".join(stages)
    summary = next(h["hop"]["summary"] for h in hops if h.get("hop") and h["hop"]["stage"] == "turn_depth")
    assert summary["depth"] == THIN_REPLY and summary["reason"] == "needs_nothing" and summary["surface"] == "desk"
    assert isinstance(summary["stance_ms"], int) and isinstance(summary["reply_ms"], int)


@pytest.mark.asyncio
async def test_a_turn_that_needs_a_tool_starts_the_deep_turn_before_it_is_heard(stance):
    stance.thought = _thought(needs=["tool"])
    bus, door = _Bus(), _Door()
    out = await door.run(_turn(), bus)
    assert out.depth.depth == THIN_THEN_DEEP and door.order == ["deep", "shown"]
    [(deep_id, first_reply)] = door.deep
    assert deep_id == thin.deep_correlation_id(MESSAGE_ID) != MESSAGE_ID and first_reply == "The short answer."
    # The deeper turn can read what was said after a Hub restart too.
    assert await chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=MESSAGE_ID) == "The short answer."
    assert bus.asked[0]["payload"]["context"]["deeper_reply_follows"] is True


@pytest.mark.asyncio
async def test_a_deep_turn_that_can_not_start_is_not_promised(stance):
    stance.thought = _thought(needs=["tool"])
    bus, door = _Bus(), _Door(deep_starts=False)
    out = await door.run(_turn(), bus)
    assert out.escalates and out.depth.reason == "deep_not_started" and door.shown == [] and bus.rows() == []


@pytest.mark.parametrize("case", ["no_words", "not_json", "error_text", "escalates", "rpc_fails", "stance_fails", "no_needs",
                                  "picture"])
@pytest.mark.asyncio
async def test_what_goes_wrong_is_left_to_the_unified_turn_with_no_trace(stance, case):
    """Check 9: nothing shown, spoken, stored or counted before the unified turn answers."""
    bus, door, turn = _Bus(), _Door(), _turn()
    if case == "no_words":
        bus.reply = {"disposition": "speak", "text": " "}
    elif case == "not_json":
        bus.reply = "Sure, here it is"
    elif case == "error_text":
        bus.reply = {"disposition": "speak", "text": "[Error: llamacpp timed out after waiting]"}
    elif case == "escalates":
        bus.reply = {"disposition": "escalate", "text": ""}
    elif case == "rpc_fails":
        bus.reply = TimeoutError("no reply")
    elif case == "stance_fails":
        stance.failure = "timeout"
    elif case == "no_needs":
        stance.thought = _thought(needs=None)
    else:
        turn = _turn(payload={"mode": "orion", "attachments": [{"sha256": "x"}]})
    out = await door.run(turn, bus)
    assert out.escalates and not out.frames
    assert door.shown == [] and door.deep == [] and bus.published == [] and stance.situations == []


@pytest.mark.asyncio
async def test_a_stance_that_takes_too_long_is_not_waited_for(stance, monkeypatch):
    monkeypatch.setattr(thin, "THIN_STANCE_WAIT_SEC", 0.02)
    stance.gate, bus = asyncio.Event(), _Bus()
    out = await _Door().run(_turn(), bus)
    assert out.escalates and out.depth.reason == "stance_timeout" and bus.published == []


@pytest.mark.parametrize("who", ["stance", "reply"])
@pytest.mark.asyncio
async def test_orions_no_is_spoken_and_starts_nothing(stance, who):
    bus, door = _Bus({"disposition": "refuse", "text": "I would rather not."}), _Door()
    stance.thought = _thought(needs=["tool"])
    if who == "stance":
        stance.thought = _thought(needs=["tool"], disposition="refuse", reasons=["I would rather not."])
    out = await door.run(_turn(), bus)
    assert not out.escalates and out.text == "I would rather not." and door.deep == []
    [(frames, spoken)] = door.shown
    assert spoken == "I would rather not."
    assert (frames[0]["type"], frames[0]["disposition"], frames[0]["reason"]) == ("turn_deferred", "refuse", "I would rather not.")
    [row] = bus.rows()
    assert row["response"] == "I would rather not." and row["spark_meta"]["refused"] is True
    assert len(bus.asked) == (0 if who == "stance" else 1), "a no from the stance is not asked about again"


@pytest.mark.asyncio
async def test_a_message_she_took_back_gets_no_answer(stance):
    bus, door = _Bus(), _Door()
    out = await door.run(_turn(), bus, stopped=lambda: True)
    assert out.stopped and not out.escalates and door.shown == [] and bus.published == []


@pytest.mark.asyncio
async def test_a_stop_while_the_deep_turn_is_being_set_up_starts_nothing(stance, monkeypatch):
    """The deeper turn has its own id, so her Stop would not reach it any more."""
    stance.thought, pressed = _thought(needs=["tool"]), []

    async def keep(_bus, **_kw):
        pressed.append(True)

    monkeypatch.setattr(thin, "keep_chat_turn_fact", keep)
    bus, door = _Bus(), _Door()
    out = await door.run(_turn(), bus, stopped=lambda: bool(pressed))
    assert pressed and out.stopped and door.deep == [] and door.shown == [] and bus.rows() == []


@pytest.mark.parametrize("no,by_reply", [(None, False), ("I would rather not.", True)])
@pytest.mark.asyncio
async def test_hub_says_once_which_stance_it_answered_with(stance, no, by_reply):
    """orion-thought and cortex-exec store that stance as Orion's only then (orion/cognition/thin_turn_hold.py). The tests
    above show that nothing at all is published for one that escalated, ran out of time or was stopped."""
    bus = _Bus({"disposition": "refuse", "text": no} if by_reply else None)
    await _Door().run(_turn(), bus)
    [kept] = bus.sent("thin.turn.kept.v1")
    assert kept == {"schema_version": "thin.turn.kept.v1", "correlation_id": MESSAGE_ID,
                    "thin_correlation_id": stance.requests[0].correlation_id}
    assert [c for c, e in bus.published if e.kind == "thin.turn.kept.v1"] == ["orion:thin_turn:kept"]
    [(channel, envelope)] = [(c, e) for c, e in bus.published if e.kind == "thought.event.v1"]
    assert (channel, str(envelope.correlation_id)) == ("orion:thought:artifact", MESSAGE_ID)
    decision = ThoughtEventV1.model_validate(envelope.payload)
    assert (decision.correlation_id, decision.event_id, decision.recorded_by_caller) == (MESSAGE_ID, "t-thin-1", False)
    assert (decision.disposition, decision.disposition_reasons) == (("refuse", [no]) if by_reply else ("proceed", []))


@pytest.mark.parametrize("reasons,row", [(["I would rather not."], 1), ([], 0)])
@pytest.mark.parametrize("fails", [0, 1])
@pytest.mark.asyncio
async def test_a_no_is_recorded_before_it_is_shown_also_one_without_words(stance, reasons, row, fails):
    """Without words there is no chat row: the decision is all that is left of it."""
    stance.thought, bus, door = _thought(disposition="refuse", reasons=reasons), _Bus(), _Door()
    publish, left = bus.publish, [fails]

    async def flaky(channel, envelope):
        if envelope.kind == "thought.event.v1":
            if left[0]:
                left[0] -= 1
                raise ConnectionError("bus")
            door.order.append("recorded")
        await publish(channel, envelope)
    bus.publish = flaky
    await door.run(_turn(), bus)
    assert door.order == (["shown", "recorded"] if fails else ["recorded", "shown"])
    [decision] = bus.sent("thought.event.v1")
    assert (decision["correlation_id"], decision["disposition"], decision["disposition_reasons"]) == (MESSAGE_ID, "refuse", reasons)
    assert len(bus.rows()) == row


@pytest.mark.asyncio
async def test_a_failed_stance_is_named_as_failed_and_not_as_an_older_orion_thought(stance):
    from orion.thought.stance_react import build_stance_react_failure_thought

    stance.thought = build_stance_react_failure_thought(correlation_id="c", session_id=None, reason="gpu_unavailable")
    out = await _Door().run(_turn(), _Bus())
    assert out.escalates and out.depth.reason == "stance_failed"


@pytest.mark.parametrize("disposition", ["proceed", "refuse"])
@pytest.mark.asyncio
async def test_an_older_orion_thought_has_stored_the_stance_already_so_the_unified_turn_answers(stance, disposition):
    stance.thought = _thought(disposition=disposition).model_copy(update={"recorded_by_caller": False})
    bus, door = _Bus(), _Door()
    out = await door.run(_turn(), bus)
    assert out.escalates and out.depth.reason == "stance_worker_too_old" and door.shown == [] and bus.published == []


def test_workers_hold_a_stance_longer_than_any_short_turn_can_take():
    from orion.cognition.thin_turn_hold import HOLD_SEC
    from orion.cognition.plan_loader import build_plan_for_verb

    assert HOLD_SEC >= 2 * (thin.THIN_STANCE_WAIT_SEC + thin.THIN_REPLY_WAIT_SEC)
    [step] = build_plan_for_verb(thin.THIN_REPLY_VERB, mode="quick").steps
    assert step.timeout_ms >= thin.THIN_REPLY_WAIT_SEC * 1000    # else cortex-exec gives up before Hub does


@pytest.fixture
def mind(monkeypatch):
    """orion-mind's POST /turns/live: every mark it got, as (id, seconds)."""
    marks: list[tuple[str, float]] = []

    def answer(request):
        body = json.loads(request.content)
        assert request.url.path == "/turns/live"
        marks.append((body["correlation_id"], body["seconds"]))
        return httpx.Response(200, json={"live": True})

    monkeypatch.setattr(thin, "_mind_transport", lambda: httpx.MockTransport(answer))
    monkeypatch.setattr(SETTINGS, "HUB_MIND_URL", "http://mind.test", raising=False)
    return marks


async def _marks_sent():
    await asyncio.gather(*thin._MARKS)


@pytest.mark.parametrize("how", ["reply", "deep", "refuse", "escalate", "reply_fails", "stance_fails", "stopped", "raises", "cancelled"])
@pytest.mark.asyncio
async def test_prime_steps_back_for_her_short_turn_and_is_let_go_however_it_ends(stance, mind, how):
    """The main model has one slot and never cuts a call short, so a thought of Prime's would sit in front of her reply."""
    bus, door, kw = _Bus(), _Door(), {}
    if how == "deep":
        stance.thought = _thought(needs=["tool"])
    elif how == "refuse":
        stance.thought = _thought(disposition="refuse", reasons=["No."])
    elif how == "escalate":
        stance.thought = _thought(needs=["look"])
    elif how == "reply_fails":
        bus.reply = RuntimeError("no lane")
    elif how == "stance_fails":
        stance.failure = "timeout"
    elif how == "stopped":
        kw["stopped"] = lambda: True
    elif how == "raises":
        async def show(_frames, _text):
            raise RuntimeError("page gone")
        door.show = show
    if how == "cancelled":
        stance.gate = asyncio.Event()
        task = asyncio.create_task(door.run(_turn(), bus))
        await _until(lambda: mind)
        assert len(mind) == 1    # on while the stance is asked
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif how == "raises":
        with pytest.raises(RuntimeError):
            await door.run(_turn(), bus)
    else:
        await door.run(_turn(), bus, **kw)
    await _marks_sent()
    thin_id = thin._rpc_correlation_id(MESSAGE_ID)
    # An escalated turn is still hers: the mark covers the seconds until the full turn sets its own, under the message's id.
    left = thin.LIVE_MARK_ESCALATED_SEC if how in ("escalate", "reply_fails", "stance_fails") else 0
    assert mind == [(thin_id, thin.LIVE_MARK_SEC), (thin_id, left)] and 0 < thin.LIVE_MARK_ESCALATED_SEC <= 30
    assert thin.LIVE_MARK_SEC > thin.THIN_STANCE_WAIT_SEC + thin.THIN_REPLY_WAIT_SEC


@pytest.mark.asyncio
async def test_every_mark_is_in_the_log_with_what_it_held(stance, mind, caplog):
    with caplog.at_level("INFO", logger=thin.logger.name):
        await _Door().run(_turn(), _Bus())
        await _marks_sent()
    told = [r.getMessage() for r in caplog.records if "thin_turn_live_mark" in r.getMessage()]
    assert len(told) == 2 and told[0].startswith(f"thin_turn_live_mark_told corr={MESSAGE_ID} seconds={thin.LIVE_MARK_SEC} held_s=0.")
    assert told[1].startswith(f"thin_turn_live_mark_told corr={MESSAGE_ID} seconds=0.0 held_s=")


@pytest.mark.asyncio
async def test_a_first_mark_not_told_is_no_time_held_and_an_escalate_adds_its_seconds(stance, mind, monkeypatch, caplog):
    calls = []

    def first_down(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"live": True})

    monkeypatch.setattr(thin, "_mind_transport", lambda: httpx.MockTransport(first_down))
    stance.thought = _thought(needs=["look"])
    with caplog.at_level("INFO", logger=thin.logger.name):
        await _Door().run(_turn(), _Bus())
        await _marks_sent()
    assert caplog.text.count("thin_turn_live_mark_not_told") == 1
    assert f"thin_turn_live_mark_told corr={MESSAGE_ID} seconds=15.0 held_s=15.0" in caplog.text


@pytest.mark.asyncio
async def test_a_mind_that_does_not_answer_costs_the_turn_nothing(stance, mind, monkeypatch, caplog):
    def down(_request):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(thin, "_mind_transport", lambda: httpx.MockTransport(down))
    out = await _Door().run(_turn(), _Bus())
    await _marks_sent()
    assert out.text == "The short answer."
    assert caplog.text.count("thin_turn_live_mark_not_told") == 2 and "thin_turn_live_mark_told" not in caplog.text


@pytest.mark.asyncio
async def test_prime_does_not_step_back_for_orions_own_clock_line(stance, mind):
    await _Door().run(_turn(surface="car", turn_origin="car_clock", utterance_origin=None), _Bus())
    await _marks_sent()
    assert mind == []


@pytest.mark.asyncio
async def test_a_clock_line_is_orions_and_stores_no_words_of_hers(stance):
    """Check 5: the instruction of a clock line is nobody's message."""
    bus, door = _Bus(), _Door()
    out = await door.run(_turn(surface="car", user_message="Say one thing you noticed.", utterance_origin=None,
                               turn_origin="car_clock", mode="orion", client_meta={"audio_origin": "car"}),
                         bus, start_deep=None)
    assert not out.escalates
    [row] = bus.rows()
    assert (row["prompt"], row["turn_origin"], row["client_meta"]["turn_depth_surface"]) == ("", "car_clock", "car")
    assert [m["role"] for m in bus.messages()] == ["assistant"]
    assert stance.situations == [], "a clock line is not her turn in the conversation"


@pytest.mark.asyncio
async def test_the_short_path_never_holds_a_turn_that_may_move_the_car(stance, monkeypatch):
    """Check 7: orion/hub/live_turns.py is what lets a move through, and the short path never enters it."""
    from orion.hub import live_turns

    opened: list[Any] = []
    monkeypatch.setattr(live_turns, "opened", lambda *a, **k: opened.append((a, k)))
    stance.thought = _thought(needs=["tool"])
    await _Door().run(_turn(), _Bus())
    assert opened == []


def test_the_path_survives_the_trip_through_the_message():
    depth = TurnDepthV1(correlation_id="d", depth=THIN_THEN_DEEP, reason="behind_first_reply", surface="desk",
                        parent_correlation_id="p")
    assert depth_of(depth_meta(depth), correlation_id="d") == depth and deep_parent_of(depth_meta(depth)) == "p"
    first = depth.model_copy(update={"parent_correlation_id": None})
    assert deep_parent_of(depth_meta(first)) is None
    assert depth_of({"turn_depth": "whatever"}, correlation_id="d") is None


# --- Fluid on the socket --------------------------------------------------------------------------------------------


@pytest.fixture
def fluid(hub, stance, monkeypatch):  # noqa: F811
    """The real socket with the switch on. "spoken" is what each reply was handed to the voice with."""
    monkeypatch.setattr(wh.settings, "HUB_THIN_TURN_DESK_ENABLED", True, raising=False)
    bus = _Bus()
    monkeypatch.setattr(hub.main, "bus", bus, raising=False)
    spoken: list[dict] = []
    monkeypatch.setattr(wh, "dispatch_tts_reply", lambda **kw: bool(spoken.append(kw)))

    async def _stamp(*_a, **_kw):
        return {}

    async def _own(history, **_kw):
        return history

    monkeypatch.setattr(wh, "reply_stamp_for_session", _stamp)
    monkeypatch.setattr(wh, "blend_history_with_other_chats", _own)
    monkeypatch.setattr(wh, "_durable_chat_applies", lambda **_kw: False)
    return SimpleNamespace(run=hub, bus=bus, stance=stance, spoken=spoken, monkeypatch=monkeypatch, main=hub.main)


def _fluid(text: str, **extra: Any) -> dict:
    return _msg(text, **{"mode": "fluid", "no_write": False, "disable_tts": False, **extra})


def _finals(page) -> list[dict]:
    return [f for f in page.frames if f.get("type") == "final"]


@pytest.mark.parametrize("switch", [True, False])
def test_the_page_offers_fluid_only_while_hub_answers_it(fluid, switch):
    fluid.monkeypatch.setattr(wh.settings, "HUB_THIN_TURN_DESK_ENABLED", switch, raising=False)

    async def scenario(page, model):
        await _until(lambda: page.frames)
        assert page.frames[0]["fluid_enabled"] is switch
        page.send(_fluid("hi"))
        if switch:
            await _until(lambda: "hi" in page.closed())
            assert model.started == [] and [f["llm_response"] for f in _finals(page)] == ["The short answer."]
        else:    # a page from before the switch went off: Orion mode, as it always was
            await _until(lambda: model.started == ["hi"])
            assert fluid.stance.requests == [] and fluid.bus.asked == []
            model.finish("hi", "hello")
            await _until(lambda: "hi" in page.closed())
    fluid.run(scenario)


def test_an_orion_turn_never_takes_the_short_path(fluid):
    async def scenario(page, model):
        page.send(_fluid("hi", mode="orion"))
        await _until(lambda: model.started == ["hi"])
        assert fluid.stance.requests == []
        model.finish("hi", "hello")
        await _until(lambda: "hi" in page.closed())
    fluid.run(scenario)


def test_a_question_that_needs_a_tool_gets_two_linked_replies(fluid):
    """Check 4: one row of hers, two of Orion's, linked."""
    fluid.stance.thought = _thought(needs=["tool"])

    async def scenario(page, model):
        page.send(_fluid("which bench?"))
        await _until(lambda: "which bench?" in page.closed())
        [first] = _finals(page)
        assert first["llm_response"] == "The short answer."
        await _until(lambda: model.started == ["which bench?"])
        started = [f for f in page.frames if f.get("kind") == "turn_started" and f.get("parent_correlation_id")]
        assert [(f["correlation_id"], f["parent_correlation_id"]) for f in started] == [
            (model.corr["which bench?"], first["correlation_id"])]
        assert model.corr["which bench?"] == thin.deep_correlation_id(first["correlation_id"])
        model.finish("which bench?", "Bench two, I looked it up.")
        await _until(lambda: len(_finals(page)) == 2)
        await _quiet()
        [row] = fluid.bus.rows()    # the unified turn is a stand-in here; its own row is tested below
        assert row["prompt"] == "which bench?" and row["correlation_id"] == first["correlation_id"]
        assert [s["text"] for s in fluid.spoken] == ["The short answer.", "Bench two, I looked it up."]
        # Both replies answer her line: the next message sees them in order.
        page.send(_fluid("thanks", mode="orion"))
        await _until(lambda: "thanks" in model.started)
        assert [(m["role"], m["content"]) for m in model.saw["thanks"] if m["role"] != "system"] == [
            ("user", "which bench?"), ("assistant", "The short answer."), ("assistant", "Bench two, I looked it up."),
            ("user", "thanks")]
    fluid.run(scenario)


def test_the_deep_turn_is_told_what_it_goes_on_from_and_can_not_move_the_car(fluid):
    """Check 7: the deep turn is not her browser's turn, so no move is let through."""
    fluid.stance.thought = _thought(needs=["memory"])
    seen: dict = {}

    async def _unified(page, **kw):
        seen.update(kw)
        return []

    import orion.hub.turn_orchestrator as orch

    async def scenario(page, _model):
        fluid.monkeypatch.setattr(orch, "run_unified_turn", _unified)
        page.send(_fluid("do you remember?"))
        await _until(lambda: seen)
        first = _finals(page)[0]["correlation_id"]
        assert deep_parent_of(seen["client_meta"]) == first
        assert seen["utterance_origin"] == "juniper"    # execute_unified_turn takes the move away: test_thin_turn_deep_reply.py
    fluid.run(scenario)


@pytest.mark.parametrize("newer", [False, True])
def test_a_deeper_reply_is_only_spoken_while_she_has_said_nothing_new(fluid, newer):
    """Check 11."""
    fluid.stance.thought = _thought(needs=["tool"])

    async def scenario(page, model):
        page.send(_fluid("which bench?"))
        await _until(lambda: model.started == ["which bench?"])
        if newer:
            page.send(_fluid("never mind", mode="orion"))
            await _until(lambda: "never mind" in model.started or len(model.started) == 1)
            await _quiet()
        model.finish("which bench?", "Bench two.")
        await _until(lambda: len(_finals(page)) >= 2)
        await _until(lambda: len(fluid.spoken) >= 2)
        deep = next(s for s in fluid.spoken if s["text"] == "Bench two.")
        assert deep["still_wanted"]() is not newer
        if newer:
            model.finish("never mind", "ok")
            await _until(lambda: "never mind" in page.closed())
    fluid.run(scenario)


def test_she_can_go_on_talking_while_the_deep_turn_runs(fluid):
    """The deep turn has a place of its own: the next message does not wait for it."""
    fluid.stance.thought = _thought(needs=["tool"])

    async def scenario(page, model):
        page.send(_fluid("which bench?"))
        await _until(lambda: model.started == ["which bench?"])
        fluid.stance.thought = _thought()
        page.send(_fluid("and hello"))
        await _until(lambda: "and hello" in page.closed())
        assert model.finished == []
        model.finish("which bench?", "")
    fluid.run(scenario)


def test_no_gpu_for_the_short_path_spends_no_attempt_of_the_durable_message(durable, stance, monkeypatch):  # noqa: F811
    """The short path runs before the durable run is made. A thin stance that got no GPU leaves all its attempts."""
    from orion.thought.stance_react import build_stance_react_failure_thought

    monkeypatch.setattr(wh.settings, "HUB_THIN_TURN_DESK_ENABLED", True, raising=False)
    stance.thought = build_stance_react_failure_thought(
        correlation_id=MESSAGE_ID, session_id="s", reason="stance_react_failed: gpu_pool_unavailable").model_copy(
        update={"recorded_by_caller": True})
    stance.gate = asyncio.Event()

    async def scenario(page, world):
        page.send(_fluid("is the camera up?"))
        await _until(lambda: stance.requests)
        await _quiet()
        assert world.briefs == [] and world.turns == [], "no run exists while the short path asks for its GPU"
        stance.gate.set()
        await _until(lambda: world.briefs)
        brief = world.briefs[0]
        assert brief.client_meta["turn_depth_reason"] == "stance_failed"
        await world.attempt(1, {"type": "final", "llm_response": "It is up."})
        await _until(lambda: "is the camera up?" in page.closed())
        assert world.shown["shown_attempt"] == 1 and len(world.turns) == 1 and len(world.briefs) == 1
    durable(scenario)


@pytest.mark.parametrize("why", ["needs_move", "stance_timeout"])
def test_an_escalated_message_is_answered_by_the_unified_turn_as_before(fluid, why):
    """Checks 2 and 9 on the socket: one reply, under the message's own id, and its row says why. So a stance that ran out of
    time can be counted, and it is no decision: nothing is published for it."""
    fluid.stance.thought = _thought(needs=["move"])
    if why == "stance_timeout":
        fluid.monkeypatch.setattr(thin, "THIN_STANCE_WAIT_SEC", 0.02)
        fluid.stance.gate = asyncio.Event()
    seen: dict = {}

    async def _unified(page, **kw):
        seen.update(kw)
        frame = {"type": "final", "correlation_id": kw["correlation_id"], "llm_response": "On my way."}
        await page.send_json(frame)
        return [frame]

    import orion.hub.turn_orchestrator as orch

    async def scenario(page, _model):
        fluid.monkeypatch.setattr(orch, "run_unified_turn", _unified)
        page.send(_fluid("drive to the door"))
        await _until(lambda: "drive to the door" in page.closed())
        [final] = _finals(page)
        assert final["llm_response"] == "On my way." and final["correlation_id"] == seen["correlation_id"]
        assert (seen["client_meta"]["turn_depth"], seen["client_meta"]["turn_depth_reason"]) == (ESCALATE, why)
        assert seen["payload"]["mode"] == "orion", "nothing after this reads a mode it does not know"
        assert fluid.bus.rows() == [] and [s["text"] for s in fluid.spoken] == ["On my way."]
    fluid.run(scenario)


def test_a_no_closes_the_message_and_starts_nothing(fluid):
    fluid.stance.thought = _thought(needs=["tool"], disposition="refuse", reasons=["Not tonight."])

    async def scenario(page, model):
        page.send(_fluid("run it again"))
        await _until(lambda: "run it again" in page.closed())
        await _quiet()
        assert model.started == [] and [s["text"] for s in fluid.spoken] == ["Not tonight."]
        assert [f["reason"] for f in page.frames if f.get("type") == "turn_deferred"] == ["Not tonight."]
    fluid.run(scenario)


# --- beside durable chat ----------------------------------------------------------------------------------------------


def test_the_short_reply_is_live_and_the_deep_turn_is_a_durable_run_of_its_own(durable, stance, monkeypatch):  # noqa: F811
    stance.thought = _thought(needs=["tool"])
    monkeypatch.setattr(wh.settings, "HUB_THIN_TURN_DESK_ENABLED", True, raising=False)

    async def scenario(page, world):
        async def _rpc(channel, envelope, **kw):
            return await _Bus.rpc_request(helper, channel, envelope, **kw)
        helper, bus = _Bus(), world.ci._bus
        bus.rpc_request = _rpc
        page.send(_fluid("which bench?"))
        await _until(lambda: "which bench?" in page.closed())
        await _until(lambda: world.briefs)
        [first] = _finals(page)
        [brief] = world.briefs
        assert brief.chat_correlation_id == thin.deep_correlation_id(first["correlation_id"])
        # The link rides on the run, so another Hub can go on with it.
        assert deep_parent_of(brief.client_meta) == first["correlation_id"] and brief.message == "which bench?"
        assert brief.caller_outside_docker is True
        await world.attempt(1, {"type": "final", "llm_response": "Bench two."})
        await _until(lambda: len(_finals(page)) == 2)
        await _until(lambda: len(world.spoken) == 2)
        assert [s["text"] for s in world.spoken] == ["The short answer.", "Bench two."]
        assert world.turns[0]["client_meta"]["parent_correlation_id"] == first["correlation_id"]
        assert world.live == []
    durable(scenario)


@pytest.mark.parametrize("newer", [False, True])
def test_a_page_that_comes_back_gets_the_deep_turn_as_a_linked_one(durable, monkeypatch, newer):  # noqa: F811
    from orion.schemas.chat_turn_run import ChatOrionTurnBriefV1

    async def scenario(page, world):
        meta = depth_meta(TurnDepthV1(correlation_id="d", depth=THIN_THEN_DEEP, reason="behind_first_reply", surface="desk",
                                      parent_correlation_id=MESSAGE_ID))
        brief = wh.durable_chat_delivery.brief_for(
            {"mode": "orion", "llm_route": None}, chat_id=thin.deep_correlation_id(MESSAGE_ID), session_id="sid-lanes",
            text="which bench?", mode="orion", reply_stamp=meta, sent_at=datetime.now(timezone.utc).isoformat(),
            outside_docker=False, attempt_sec=60.0)
        assert isinstance(brief, ChatOrionTurnBriefV1)
        world.waiting, world.briefs = [brief], [brief]
        # The database has her message on the first reply's row, written when that reply was: well after she sent it.
        saved_at = (brief.sent_at + timedelta(seconds=12)).isoformat()

        async def restored(history, **_kw):
            history.extend([{"role": "user", "content": "which bench?", "ts": saved_at},
                            {"role": "assistant", "content": "The short answer.", "ts": saved_at}])
            if newer:
                history.append({"role": "user", "content": "never mind", "ts": (brief.sent_at + timedelta(seconds=30)).isoformat()})
            histories.append(history)
            return len(history)

        histories: list[list] = []
        reread: list[dict] = []

        async def continuity(**kw):
            reread.append(kw)

        monkeypatch.setattr(wh, "_rehydrate_connection_history", restored)
        monkeypatch.setattr(world.ci, "_build_chat_continuity_messages", continuity)
        await keep_chat_turn_fact(world.ci._bus, fact=FACT_FIRST_REPLY, chat_correlation_id=MESSAGE_ID, value="The short answer.")
        page.send({"type": "session_hello", "session_id": "sid-lanes"})
        await _until(lambda: any(f.get("kind") == "turns_resumed" for f in page.frames))
        [turn] = next(f for f in page.frames if f.get("kind") == "turns_resumed")["turns"]
        assert turn["parent_correlation_id"] == MESSAGE_ID
        await _quiet()
        await world.attempt(1, {"type": "final", "llm_response": "Bench two."})
        await _until(lambda: _finals(page))
        assert _finals(page)[0]["llm_response"] == "Bench two."
        assert turn["first_reply"] == "The short answer."
        assert [r["first_reply_id"] for r in reread] == [MESSAGE_ID], "her message must not be read again as an earlier one"
        # It is Orion's next line in this conversation, and it is spoken unless she has moved on.
        await _until(lambda: "Bench two." in [m["content"] for m in histories[0]])
        await _until(lambda: world.spoken)
        assert world.spoken[-1]["still_wanted"]() is not newer
    durable(scenario)
