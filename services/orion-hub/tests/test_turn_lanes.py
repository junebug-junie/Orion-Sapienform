"""One chat turn per compute lane at once, through the real websocket_endpoint (scripts/turn_lanes.py).

The model is a stub that holds each turn open until the test lets it go, so "at the same time" is a fact the
test controls and not a race it hopes to win.
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import WebSocketDisconnect
from starlette.websockets import WebSocketState

for _key, _val in {
    "CHANNEL_VOICE_TRANSCRIPT": "orion:voice:transcript",
    "CHANNEL_VOICE_LLM": "orion:voice:llm",
    "CHANNEL_VOICE_TTS": "orion:voice:tts",
    "CHANNEL_COLLAPSE_INTAKE": "orion:collapse:intake",
    "CHANNEL_COLLAPSE_TRIAGE": "orion:collapse:triage",
}.items():
    os.environ.setdefault(_key, _val)

import scripts.websocket_handler as wh  # noqa: E402

CHAT, DEEP = "chat", "deep.thinker.v1"


def _msg(text: str, route: str = CHAT, **extra: Any) -> dict:
    """What the page sends: Mode Orion for chat, Mode Agent with a Compute choice for the rest."""
    lane = {"mode": "orion"} if route == CHAT else {"mode": "agent", "llm_route": route}
    return {"text_input": text, "client_turn_id": text, "session_id": "sid-lanes", "no_write": True,
            "disable_tts": True, **lane, **extra}


class _Page:
    """A browser tab: send() when it likes, leave() when it likes."""

    def __init__(self) -> None:
        self._inbound: asyncio.Queue = asyncio.Queue()
        self.frames: list[dict] = []
        self.client_state = WebSocketState.CONNECTED
        self.headers: dict = {}
        self.client = SimpleNamespace(host="127.0.0.1", port=9000)

    async def accept(self) -> None: ...
    async def close(self, code: int = 1000) -> None: ...

    async def receive_text(self) -> str:
        raw = await self._inbound.get()
        if raw is None:
            self.client_state = WebSocketState.DISCONNECTED
            raise WebSocketDisconnect()
        return raw

    async def send_json(self, payload: dict) -> None:
        if self.client_state != WebSocketState.CONNECTED:
            raise RuntimeError('Cannot call "send" once a close message has been sent.')
        self.frames.append(payload)

    def send(self, payload: dict) -> None:
        self._inbound.put_nowait(json.dumps(payload))

    def leave(self) -> None:
        self._inbound.put_nowait(None)

    def closed(self) -> list[str]:
        return [f["client_turn_id"] for f in self.frames if f.get("kind") == "turn_closed"]

    @property
    def connection_id(self) -> str:
        return next(f["connection_id"] for f in self.frames if f.get("type") == "connection_ready")


class _Model:
    """Stands in for run_unified_turn. A turn runs until finish(); what it saw is kept."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.saw: dict[str, list[dict]] = {}
        self.finished: list[str] = []
        self.corr: dict[str, str] = {}
        self.sent_at: dict[str, str] = {}
        self.asked: dict[str, dict] = {}
        self.on_final: dict[str, dict] = {}    # what else the final frame of this message carries
        self._end: dict[str, asyncio.Future] = {}

    async def __call__(self, websocket, *, user_message, correlation_id, continuity_messages, **_kw):
        self.started.append(user_message)
        self.saw[user_message] = continuity_messages
        self.corr[user_message] = correlation_id
        self.sent_at[user_message] = _kw.get("user_sent_at")
        self.asked[user_message] = _kw
        self._end[user_message] = asyncio.get_running_loop().create_future()
        reply = await self._end[user_message]
        frames = [{"type": "final", "correlation_id": correlation_id, "llm_response": reply,
                   **self.on_final.get(user_message, {})}] if reply else []
        for frame in frames:
            await websocket.send_json(frame)
        self.finished.append(user_message)
        return frames

    def finish(self, text: str, reply: str = "") -> None:
        self._end[text].set_result(reply)

    def crash(self, text: str) -> None:
        self._end[text].set_exception(ValueError("model fell over"))


async def _until(what, timeout: float = 5.0) -> None:
    async def _poll() -> None:
        while not what():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(_poll(), timeout)


async def _quiet() -> None:
    """Long enough for anything that is going to start to have started."""
    await asyncio.sleep(0.1)


@pytest.fixture
def hub(monkeypatch):
    import orion.hub.turn_orchestrator as orch
    import scripts.main as hub_main

    for name in ("bus", "tts_client", "biometrics_cache", "notification_cache", "harness_step_relay", "rpc_bus",
                 "presence_state", "endogenous_outreach", "room_claude_relay"):
        monkeypatch.setattr(hub_main, name, None, raising=False)
    monkeypatch.setattr(hub_main, "cortex_client", object(), raising=False)
    for name, value in {"ORION_UNIFIED_TURN_ENABLED": True, "ORION_HARNESS_GOVERNOR_ENABLED": True,
                        "HUB_CONTEXT_TURNS": 10, "HUB_PARALLEL_LANE_TURNS_ENABLED": True}.items():
        monkeypatch.setattr(wh.settings, name, value, raising=False)
    monkeypatch.setattr(wh.chat_turn_affect, "fire", lambda **_k: None)
    model = _Model()
    monkeypatch.setattr(orch, "run_unified_turn", model)
    wh._ACTIVE_TURNS_BY_CONNECTION.clear()

    def run(scenario) -> None:
        async def _main() -> None:
            page = _Page()
            socket = asyncio.create_task(wh.websocket_endpoint(page))
            try:
                await scenario(page, model)
            finally:
                page.leave()  # first, so that ending the open turns cannot start a waiting one
                await _until(lambda: page.client_state == WebSocketState.DISCONNECTED)
                await asyncio.sleep(0)
                for end in model._end.values():
                    if not end.done():
                        end.set_result("")
                await asyncio.wait_for(socket, 5)
            assert wh._ACTIVE_TURNS_BY_CONNECTION == {}, "the connection is forgotten once its turns are over"
        asyncio.run(_main())

    run.main = hub_main
    return run


def _lines(messages: list[dict]) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in messages if m["role"] != "system"]


def _item(messages: list[dict], content: str) -> dict:
    return next(m for m in messages if m["content"] == content)


def test_a_chat_turn_and_a_deep_turn_run_at_once(hub):
    async def scenario(page, model):
        page.send(_msg("think hard", DEEP))
        await _until(lambda: model.started == ["think hard"])
        page.send(_msg("hi"))
        await _until(lambda: model.started == ["think hard", "hi"])
        model.finish("hi", "hello")
        await _until(lambda: page.closed() == ["hi"])
        assert model.finished == ["hi"], "the deep turn is still running"
        closed = next(f for f in page.frames if f.get("kind") == "turn_closed")
        assert closed["correlation_id"] == model.corr["hi"] and closed["stopped"] is False
        started = {f["client_turn_id"]: f["correlation_id"] for f in page.frames if f.get("kind") == "turn_started"}
        assert started == model.corr
        model.finish("think hard", "42")
        await _until(lambda: page.closed() == ["hi", "think hard"])
    hub(scenario)


def test_two_messages_on_one_lane_run_in_order_and_the_second_sees_the_first_reply(hub):
    async def scenario(page, model):
        page.send(_msg("one"))
        page.send(_msg("two"))
        await _until(lambda: model.started == ["one"])
        await _quiet()
        assert model.started == ["one"]
        # "two" was sent while "one" ran: its saved time is when it arrived, not when its turn came (issue #5797).
        still_waiting = datetime.now(timezone.utc).isoformat()
        model.finish("one", "first reply")
        await _until(lambda: model.started == ["one", "two"])
        assert _lines(model.saw["two"]) == [("user", "one"), ("assistant", "first reply"), ("user", "two")]
        assert model.sent_at["one"] <= model.sent_at["two"] < still_waiting
        assert not any(k in m for m in model.saw["two"] for k in ("still_answering", "answers"))
    hub(scenario)


def test_the_switch_off_puts_every_message_in_one_line(hub, monkeypatch):
    monkeypatch.setattr(wh.settings, "HUB_PARALLEL_LANE_TURNS_ENABLED", False, raising=False)

    async def scenario(page, model):
        page.send(_msg("think hard", DEEP))
        page.send(_msg("hi"))
        await _until(lambda: model.started == ["think hard"])
        await _quiet()
        assert model.started == ["think hard"]
    hub(scenario)


@pytest.mark.parametrize("ending", ["finish", "crash"])
def test_the_other_turn_sees_the_mark_only_while_her_message_is_open(hub, ending):
    async def scenario(page, model):
        page.send(_msg("think hard", DEEP))
        await _until(lambda: "think hard" in model.started)
        page.send(_msg("hi"))
        await _until(lambda: "hi" in model.started)
        assert _item(model.saw["hi"], "think hard")["still_answering"] is True
        assert "still_answering" not in _item(model.saw["hi"], "hi"), "her own message is not marked for its own turn"
        getattr(model, ending)("think hard")
        await _until(lambda: "think hard" in page.closed())
        model.finish("hi", "hello")
        await _until(lambda: "hi" in page.closed())
        page.send(_msg("later"))
        await _until(lambda: "later" in model.started)
        assert not any(m.get("still_answering") for m in model.saw["later"])
    hub(scenario)


def test_a_late_reply_says_which_message_it_answers(hub):
    async def scenario(page, model):
        page.send(_msg("think hard", DEEP))
        await _until(lambda: "think hard" in model.started)
        page.send(_msg("hi"))
        await _until(lambda: "hi" in model.started)
        model.finish("hi", "hello")
        await _until(lambda: page.closed() == ["hi"])
        model.finish("think hard", "42")
        await _until(lambda: page.closed() == ["hi", "think hard"])
        page.send(_msg("later"))
        await _until(lambda: "later" in model.started)
        saw = model.saw["later"]
        assert _lines(saw) == [("user", "think hard"), ("user", "hi"), ("assistant", "hello"), ("assistant", "42"),
                               ("user", "later")]
        assert _item(saw, "42")["answers"] == "think hard"
        assert "answers" not in _item(saw, "hello"), "it sits right under its own message"
    hub(scenario)


def test_a_reply_that_lands_while_her_message_is_being_prepared_does_not_double_it(hub, monkeypatch):
    """turn_orchestrator takes her message out of the recent block only when it is the LAST item."""
    waiting, go_on = [], asyncio.Event()

    async def slow_blend(history, **_kw):
        if history[-1]["content"] == "hi":
            waiting.append(1)
            await go_on.wait()
        return history

    monkeypatch.setattr(wh, "blend_history_with_other_chats", slow_blend)

    async def scenario(page, model):
        page.send(_msg("think hard", DEEP))
        await _until(lambda: "think hard" in model.started)
        page.send(_msg("hi"))
        await _until(lambda: waiting)
        model.finish("think hard", "42")
        await _until(lambda: page.closed() == ["think hard"])
        go_on.set()
        await _until(lambda: "hi" in model.started)
        assert _lines(model.saw["hi"])[-1] == ("user", "hi")
        assert [c for _r, c in _lines(model.saw["hi"])].count("hi") == 1
    hub(scenario)


def test_stop_ends_its_own_turn_and_a_waiting_message_never_starts(hub, monkeypatch):
    cancelled = []

    async def scenario(page, model):
        async def fake_cancel(*, correlation_id, **_kw):
            cancelled.append(correlation_id)
            model.finish(next(t for t, c in model.corr.items() if c == correlation_id))
        monkeypatch.setattr(wh, "cancel_in_flight_turn", fake_cancel)

        page.send(_msg("think hard", DEEP))
        page.send(_msg("hi"))
        page.send(_msg("wait for me"))
        await _until(lambda: len(model.started) == 2)
        await _until(lambda: wh._ACTIVE_TURNS_BY_CONNECTION[page.connection_id].lanes[CHAT].waiting)
        for turn in ("wait for me", "hi"):
            await wh.cancel_turns_for_connection(page.connection_id, bus=None, client_turn_id=turn)
        await _until(lambda: page.closed() == ["wait for me", "hi"])
        await _quiet()
        assert cancelled == [model.corr["hi"]]
        assert sorted(model.started) == ["hi", "think hard"] and "think hard" not in page.closed()
        # What she took back is not in the conversation.
        page.send(_msg("later"))
        await _until(lambda: "later" in model.started)
        assert "wait for me" not in [c for _r, c in _lines(model.saw["later"])]
    hub(scenario)


def test_one_turn_that_crashes_leaves_the_other_running_and_its_lane_usable(hub):
    async def scenario(page, model):
        page.send(_msg("think hard", DEEP))
        page.send(_msg("hi"))
        await _until(lambda: len(model.started) == 2)
        model.crash("hi")
        await _until(lambda: page.closed() == ["hi"])
        error = next(f for f in page.frames if f.get("type") == "turn_error")
        assert error["correlation_id"] == model.corr["hi"]
        page.send(_msg("again"))
        await _until(lambda: "again" in model.started)
        model.finish("think hard", "42")
        await _until(lambda: "think hard" in page.closed())
        assert any(f.get("llm_response") == "42" for f in page.frames)
    hub(scenario)


def test_a_page_that_leaves_lets_running_turns_finish_and_drops_waiting_ones(hub, monkeypatch, caplog):
    kept = []
    real = wh.append_live_assistant_reply
    monkeypatch.setattr(wh, "append_live_assistant_reply",
                        lambda history, text, **kw: kept.append(text) or real(history, text, **kw))

    async def no_cancel(**_kw):
        raise AssertionError("a page that leaves must not cancel a turn")
    monkeypatch.setattr(wh, "cancel_in_flight_turn", no_cancel)

    async def scenario(page, model):
        page.send(_msg("think hard", DEEP))
        page.send(_msg("hi"))
        page.send(_msg("wait for me"))
        await _until(lambda: len(model.started) == 2)
        page.leave()
        await _until(lambda: page.client_state == WebSocketState.DISCONNECTED)
        await _quiet()
        model.finish("hi", "hello")
        model.finish("think hard", "42")
        await _until(lambda: len(kept) == 2)
        assert sorted(kept) == ["42", "hello"]
        assert sorted(model.finished) == ["hi", "think hard"]
        dropped = [r.getMessage() for r in caplog.records if "hub_lane_message_dropped" in r.getMessage()]
        assert len(dropped) == 1 and "wait for me" in dropped[0], "the only trace of a dropped message"
    hub(scenario)


def test_a_reader_cut_off_without_a_close_still_logs_what_it_dropped(caplog):
    """Hub going down cancels the reader, so close() never runs. cancel() leaves the same line, once."""
    from scripts import turn_lanes

    async def scenario() -> None:
        started = asyncio.Event()

        async def run_lane(lane) -> None:
            async for _message in lanes.messages(lane):
                started.set()
                await asyncio.Event().wait()

        async def nothing(*_a) -> None: ...

        lanes = turn_lanes.ConnectionLanes(run_lane=run_lane, send=nothing, on_crash=nothing, on_idle=lambda: None)
        lanes.submit("chat", {"text_input": "running", "session_id": "sid"})
        lanes.submit("chat", {"text_input": "never started", "session_id": "sid"})
        await asyncio.wait_for(started.wait(), 5)
        lanes.cancel()
        lanes.cancel()
        await asyncio.gather(*(lane.task for lane in lanes.lanes.values()), return_exceptions=True)

    asyncio.run(scenario())
    dropped = [r.getMessage() for r in caplog.records if "hub_lane_message_dropped" in r.getMessage()]
    assert len(dropped) == 1 and "never started" in dropped[0]


def test_hub_tells_the_page_that_it_sends_closing_frames(hub):
    """The page is served from the checkout and can be newer than Hub. It ends a turn on turn_closed
    only when Hub says here that it sends one; otherwise it falls back to the idle frame."""
    async def scenario(page, model):
        await _until(lambda: any(f.get("type") == "connection_ready" for f in page.frames))
        ready = next(f for f in page.frames if f.get("type") == "connection_ready")
        assert ready["turn_closed_frames"] is True
    hub(scenario)


def test_outreach_stays_quiet_until_every_lane_is_done(hub, monkeypatch):
    busy = []

    class _Outreach:
        def register_connection(self, _cid, _queue, active_turn): self.active_turn = active_turn
        def unregister_connection(self, _cid): ...
        def note_session(self, _cid, _sid): ...
        def note_busy(self, _cid): busy.append(True)
        def note_idle(self, _cid): busy.append(False)

    outreach = _Outreach()
    monkeypatch.setattr(hub.main, "endogenous_outreach", outreach, raising=False)

    async def scenario(page, model):
        page.send(_msg("think hard", DEEP))
        page.send(_msg("hi"))
        await _until(lambda: len(model.started) == 2)
        assert outreach.active_turn.get("correlation_id") in model.corr.values()
        model.finish("hi", "hello")
        await _until(lambda: page.closed() == ["hi"])
        assert busy[-1] is True, "the deep turn is still running"
        page.send({"type": "session_hello", "session_id": "sid-lanes"})
        await _quiet()
        assert busy[-1] is True, "a frame that starts no turn does not mark a busy socket idle"
        assert outreach.active_turn.get("correlation_id") == model.corr["think hard"]
        model.finish("think hard", "42")
        await _until(lambda: len(page.closed()) == 2)
        assert busy[-1] is False
        assert outreach.active_turn.get("correlation_id") is None
    hub(scenario)


def test_two_spoken_replies_do_not_mix(monkeypatch):
    async def fake_synth(chunk, _client, **_kw):
        await asyncio.sleep(0)
        return {"audio_response": chunk}

    monkeypatch.setattr(wh, "synthesize_tts_reply", fake_synth)
    monkeypatch.setattr(wh, "chunk_text_for_speech", lambda text, **_kw: text.split())

    async def main() -> list[str]:
        queue: asyncio.Queue = asyncio.Queue()
        await asyncio.gather(wh.run_tts_remote("a1 a2 a3", None, queue), wh.run_tts_remote("b1 b2 b3", None, queue))
        return [queue.get_nowait()["audio_response"] for _ in range(queue.qsize())]

    assert asyncio.run(main()) == ["a1", "a2", "a3", "b1", "b2", "b3"]


def test_a_refresh_on_a_real_server_lets_the_turn_finish(hub):
    """uvicorn and a real client, because the fake page above decides for itself what a close looks like."""
    uvicorn = pytest.importorskip("uvicorn")
    websockets = pytest.importorskip("websockets")
    from fastapi import FastAPI

    import orion.hub.turn_orchestrator as orch

    model = orch.run_unified_turn
    app = FastAPI()
    app.add_api_websocket_route("/ws", wh.websocket_endpoint)

    async def main() -> None:
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="off"))
        serving = asyncio.create_task(server.serve())
        try:
            await _until(lambda: server.started)
            port = server.servers[0].sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as page:
                await page.send(json.dumps(_msg("think hard", DEEP)))
                await page.send(json.dumps(_msg("hi")))
                await page.send(json.dumps(_msg("wait for me")))
                await _until(lambda: len(model.started) == 2)
            await _quiet()
            assert len(wh._ACTIVE_TURNS_BY_CONNECTION) == 1, "the connection lives until its turns are over"
            model.finish("hi", "hello")
            model.finish("think hard", "42")
            await _until(lambda: not wh._ACTIVE_TURNS_BY_CONNECTION)
            assert sorted(model.finished) == ["hi", "think hard"]
            assert "wait for me" not in model.started
        finally:
            server.should_exit = True
            await serving

    asyncio.run(main())


def test_only_the_first_of_two_open_turns_is_her_answer_to_an_outreach(hub, monkeypatch):
    """The database shows the outreach as answered only once a turn is saved, so both would be stamped."""
    async def stamp(_sid):
        return {"in_reply_to": "out-1", "in_reply_to_source": "curiosity_outreach"}
    monkeypatch.setattr(wh, "reply_stamp_for_session", stamp)
    monkeypatch.setattr(hub.main, "bus", object())
    import orion.hub.turn_orchestrator as orch
    meta, inner = {}, orch.run_unified_turn

    async def spy(websocket, **kwargs):
        meta[kwargs["user_message"]] = (kwargs.get("client_meta") or {}).get("in_reply_to")
        return await inner(websocket, **kwargs)
    monkeypatch.setattr(orch, "run_unified_turn", spy)

    async def scenario(page, model):
        page.send(_msg("yes, tell me", DEEP, no_write=False))
        await _until(lambda: model.started == ["yes, tell me"])
        page.send(_msg("what is for lunch", no_write=False))
        await _until(lambda: len(model.started) == 2)
        assert meta == {"yes, tell me": "out-1", "what is for lunch": None}
        model.crash("yes, tell me")
        await _until(lambda: page.closed() == ["yes, tell me"])
        page.send(_msg("as I said, yes", DEEP, no_write=False))
        await _until(lambda: len(model.started) == 3)
        assert meta["as I said, yes"] is None, "the turn that was already running holds it now"
        model.crash("what is for lunch"), model.crash("as I said, yes")
        await _until(lambda: len(page.closed()) == 3)
        page.send(_msg("hello?", no_write=False))
        await _until(lambda: len(model.started) == 4)
        assert meta["hello?"] == "out-1", "every turn that held it died unsaved, so it is free again"
    hub(scenario)


@pytest.mark.parametrize("first_reply, moved", [("", True), ("Here it is.", False)])
def test_a_turn_that_ends_without_a_reply_hands_its_stamp_to_the_one_still_running(hub, monkeypatch, first_reply, moved):
    """Otherwise the reply that is saved clears the outreach and nothing says it was answered."""
    async def stamp(_sid):
        return {"in_reply_to": "out-1", "in_reply_to_source": "curiosity_outreach"}
    monkeypatch.setattr(wh, "reply_stamp_for_session", stamp)
    monkeypatch.setattr(hub.main, "bus", object())
    import orion.hub.turn_orchestrator as orch
    saved, inner = {}, orch.run_unified_turn

    async def spy(websocket, **kwargs):
        frames = await inner(websocket, **kwargs)
        saved[kwargs["user_message"]] = dict(kwargs["client_meta"])  # the row is written at the end of a turn
        return frames
    monkeypatch.setattr(orch, "run_unified_turn", spy)

    async def scenario(page, model):
        page.send(_msg("yes, tell me", DEEP, no_write=False))
        await _until(lambda: model.started == ["yes, tell me"])
        page.send(_msg("so, what was it", no_write=False))
        await _until(lambda: len(model.started) == 2)
        model.finish("yes, tell me", first_reply)
        await _until(lambda: page.closed() == ["yes, tell me"])
        model.finish("so, what was it", "This.")
        await _until(lambda: len(page.closed()) == 2)
        assert saved["so, what was it"] == (await stamp(None) if moved else {})
    hub(scenario)


def test_a_quick_reply_is_saved_when_the_page_left_before_it_came(hub, monkeypatch):
    saved, asked, answer = [], asyncio.Event(), asyncio.Event()

    async def no_stamp(_sid):
        return {}

    async def save(_bus, envelopes, *_a, **_k):
        saved.extend(e.payload.get("role") if isinstance(e.payload, dict) else e.payload.role for e in envelopes)

    class _Cortex:
        async def chat(self, *_a, **_k):
            asked.set()
            await answer.wait()
            return SimpleNamespace(cortex_result=None, final_text="the quick reply", model_dump=lambda **_k: {})

    class _Bus:
        async def publish(self, *_a, **_k): ...

    async def nothing(*_a, **_k): ...
    monkeypatch.setattr(wh, "reply_stamp_for_session", no_stamp)
    monkeypatch.setattr(wh, "publish_chat_history", save)
    monkeypatch.setattr(wh, "publish_chat_turn", nothing)
    monkeypatch.setattr(wh, "hub_effective_chat_text", lambda _r: "the quick reply")
    monkeypatch.setattr(hub.main, "bus", _Bus())
    monkeypatch.setattr(hub.main, "cortex_client", _Cortex())
    for name in ("ENABLE_PRE_TURN_APPRAISAL", "PUBLISH_HUB_CHAT_GRAMMAR", "HUB_HISTORY_ALL_CHATS_ENABLED"):
        monkeypatch.setattr(wh.settings, name, False, raising=False)

    async def scenario(page, _model):
        page.send({"text_input": "hi", "mode": "brain", "session_id": "sid-lanes", "disable_tts": True})
        await asyncio.wait_for(asked.wait(), 5)
        page.leave()
        await _until(lambda: page.client_state == WebSocketState.DISCONNECTED)
        answer.set()
        await _until(lambda: "assistant" in saved)
    hub(scenario)


def test_a_spoken_message_is_answered_when_the_page_left_during_its_transcription(hub, monkeypatch):
    heard, asked = asyncio.Event(), asyncio.Event()

    class _Voice:
        async def transcribe(self, _req):
            asked.set()
            await heard.wait()
            return SimpleNamespace(text="spoken words", metadata={})
    monkeypatch.setattr(hub.main, "tts_client", _Voice())

    async def scenario(page, model):
        spoken = {k: v for k, v in _msg("clip").items() if k != "text_input"}
        page.send({**spoken, "audio": "AAAA"})
        await asyncio.wait_for(asked.wait(), 5)
        page.leave()
        await _until(lambda: page.client_state == WebSocketState.DISCONNECTED)
        heard.set()
        await _until(lambda: model.started == ["spoken words"])
    hub(scenario)


def test_a_message_stopped_before_its_turn_claims_no_pr_review(hub, monkeypatch):
    import scripts.pr_review_claim_chat as claims
    claimed, reading, go = [], asyncio.Event(), asyncio.Event()

    async def claim(prompt, **_kw):
        claimed.append(prompt)
        return {"ok": True, "text": "claimed"} if "review" in prompt else None

    async def slow_history(history, **_kw):
        reading.set()
        await go.wait()
        return history
    monkeypatch.setattr(claims, "handle_pr_review_claim_chat", claim)
    monkeypatch.setattr(wh, "blend_history_with_other_chats", slow_history)

    async def scenario(page, model):
        page.send(_msg("review PR #1234"))
        await asyncio.wait_for(reading.wait(), 5)
        stopped = await wh.cancel_turns_for_connection(page.connection_id, bus=None)
        assert [m.client_turn_id for m in stopped] == ["review PR #1234"]
        go.set()
        await _until(lambda: page.closed() == ["review PR #1234"])
        assert claimed == [] and model.started == []
        page.send(_msg("hi"))
        await _until(lambda: model.started == ["hi"])
        assert await wh.cancel_turns_for_connection(page.connection_id, bus=None), "an ordinary turn can still be stopped"
    hub(scenario)


def test_the_car_quiet_clock_waits_for_her_turn_and_starts_when_it_is_over(hub, monkeypatch):
    """Playback reports of an older reply are now read during her turn; before lanes they waited for its end."""
    quiet_started = []
    monkeypatch.setattr(wh.explore_talk, "is_car_socket", lambda _c: True)
    monkeypatch.setattr(wh.explore_talk, "note_playback_done", quiet_started.append)
    monkeypatch.setattr(wh.explore_talk.clock, "note_playback_done", quiet_started.append)
    monkeypatch.setattr(wh.explore_talk, "note_car_turn_dispatch", lambda *_a, **_k: None)  # its own re-arm
    monkeypatch.setattr(wh.explore_talk.store, "record", lambda *_a, **_k: None)

    async def scenario(page, model):
        await _until(lambda: page.frames)
        wh.explore_talk._car_sockets[page.connection_id] = {"lease_id": None}
        try:
            wh._ACTIVE_TURNS_BY_CONNECTION[page.connection_id].submit(CHAT, _msg("hi"))
            await _until(lambda: model.started == ["hi"])
            assert wh.car_turn_running()
            page.send({"type": "playback_done", "audio_origin": "car", "ok": True})
            await _quiet()
            assert quiet_started == []
            model.finish("hi", "hello")
            await _until(lambda: page.closed() == ["hi"])
            assert quiet_started == [page.connection_id] and not wh.car_turn_running()
            page.send({"type": "playback_done", "audio_origin": "car", "ok": True})
            await _until(lambda: len(quiet_started) == 2)
        finally:
            wh.explore_talk._car_sockets.pop(page.connection_id, None)
    hub(scenario)


def test_a_stop_that_came_too_late_is_not_called_stopped(hub):
    async def scenario(page, model):
        page.send(_msg("late"))
        await _until(lambda: model.started == ["late"])
        assert await wh.cancel_turns_for_connection(page.connection_id, bus=None)
        model.finish("late", "the whole reply")
        await _until(lambda: page.closed() == ["late"])
        assert next(f for f in page.frames if f.get("kind") == "turn_closed")["stopped"] is False
    hub(scenario)


def test_a_message_given_back_to_the_page_is_one_being_answered():
    from scripts.turn_lanes import ConnectionLanes, STILL_ANSWERING_KEY

    async def run(_lane):
        await asyncio.sleep(99)

    async def nothing(*_a):
        return True

    async def scenario():
        lanes = ConnectionLanes(run_lane=run, send=nothing, on_crash=nothing, on_idle=lambda: None)
        message = lanes.submit("chat", {"session_id": "s"}, resume=SimpleNamespace(chat_correlation_id="c"))
        lanes.lanes["chat"].current = message    # what the lane does when it takes it up
        message.history_item = {"role": "user", "content": "long question", STILL_ANSWERING_KEY: True}
        assert [m["content"] for m in lanes.being_answered("s")] == ["long question"] and lanes.being_answered("other") == []
        lanes.cancel()
    asyncio.run(scenario())
