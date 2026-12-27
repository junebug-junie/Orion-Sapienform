"""A spoken Fluid turn: where "Heard you." (scripts/continuer.py) and the short reply (orion/hub/thin_turn.py) meet."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from orion.hub import thin_turn as thin
from orion.hub.turn_depth import deep_parent_of

from test_durable_chat_delivery import _one_set_of_modules  # noqa: F401 -- a fixture for every test here
from test_thin_turn import _Bus, _finals, _fluid, _thought, fluid, stance  # noqa: F401
from test_turn_lanes import _Page, _quiet, _until, hub, wh  # noqa: F401
from test_voice_continuer import _continuers, _spoken, talk  # noqa: F401


@pytest.fixture
def both(talk, fluid):  # noqa: F811
    """The real socket with the voice, the clips and the short path all on."""
    fluid.talk = talk
    return fluid


def _say(clip: str, **extra) -> dict:
    return _spoken(clip, **{"mode": "fluid", "session_id": "sid-fluid", **extra})


def _transcripts(page) -> list[str]:
    return [f["transcript"] for f in page.frames if "transcript" in f]


def test_one_id_from_the_ear_to_the_deeper_reply_and_only_her_words_are_confirmed(both, monkeypatch):
    both.stance.thought = _thought(needs=["tool"])
    timed: list = []
    monkeypatch.setattr(wh, "dispatch_tts_reply", lambda **kw: bool(both.spoken.append(kw)) or True)
    monkeypatch.setattr(wh, "_await_first_audio", lambda depth, sent_at: timed.append((depth.correlation_id, sent_at)))

    async def scenario(page, model):
        before = datetime.now(timezone.utc)
        page.send(_say("clip", speech_ended_ms_ago=1500))
        await _until(lambda: model.started == ["words of clip"])
        [ack], [first] = _continuers(page), _finals(page)
        heard = ack["turn_correlation_id"]
        assert heard == first["correlation_id"] == both.bus.rows()[0]["correlation_id"]
        assert model.corr["words of clip"] == thin.deep_correlation_id(heard)
        assert page.frames.index(ack) < page.frames.index(first)
        [(timed_id, sent_at)] = timed
        assert timed_id == heard
        assert datetime.fromisoformat(sent_at) < before, "the clock starts when she stopped speaking, not on arrival"
        model.finish("words of clip", "The deeper answer.")
        await _until(lambda: len(_finals(page)) == 2)
        await _quiet()
        assert len(_continuers(page)) == 1 and len(both.talk.rows.rows) == 1, "the deeper turn is nothing she said"
        assert both.talk.voice.asked == ["clip"]
        started = [f for f in page.frames if f.get("kind") == "turn_started" and f.get("parent_correlation_id")]
        assert [f["parent_correlation_id"] for f in started] == [heard]
    both.run(scenario)


def test_nothing_confirms_hearing_after_the_reply_is_on_its_way(both, monkeypatch):
    """The continuer is late: the short reply was sent before it."""
    async def scenario(page, _model):
        late, say = asyncio.Event(), wh.continuers.acknowledge

        async def held(*a, **kw):
            await late.wait()
            return await say(*a, **kw)
        monkeypatch.setattr(wh.continuers, "acknowledge", held)
        send = page.send_json

        async def slow(payload):
            await send(payload)
            if payload.get("type") == "final":    # the reply is out and its turn is not over yet
                late.set()
                await _quiet()
        page.send_json = slow
        page.send(_say("clip"))
        await _until(lambda: "clip" in page.closed())
        assert _finals(page) and _continuers(page) == []
        assert [r["reason"] for r in both.talk.rows.rows.values()] == ["turn_over"]
    both.run(scenario)


def test_a_voice_message_that_only_waits_already_keeps_the_deeper_reply_quiet(both):
    both.stance.thought = _thought(needs=["tool"])

    async def scenario(page, model):
        page.send(_say("clip"))
        await _until(lambda: model.started == ["words of clip"])
        both.talk.voice.hold["newer"] = asyncio.Event()
        page.send(_say("newer"))
        await _until(lambda: "newer" in both.talk.voice.asked)
        assert "words of newer" not in _transcripts(page)
        model.finish("words of clip", "The deeper answer.")
        await _until(lambda: any(s["text"] == "The deeper answer." for s in both.spoken))
        deep = next(s for s in both.spoken if s["text"] == "The deeper answer.")
        assert deep["still_wanted"]() is False, "she is speaking: it is written, not said"
        both.stance.thought = _thought()
        both.talk.voice.hold["newer"].set()
        await _until(lambda: "newer" in page.closed())
    both.run(scenario)


@pytest.mark.parametrize("what,spoken", [("no_words", True), ("stt_breaks", False), ("stopped_waiting", True), ("stopped_running", True),
                                         ("guest", True), ("juniper_at_the_game", False), ("somebody_at_the_game", False),
                                         ("car_hello", True), ("another_page_that_left", False)])
def test_only_a_new_word_from_her_keeps_the_deeper_reply_quiet(both, monkeypatch, what, spoken):
    from types import SimpleNamespace

    both.stance.thought = _thought(needs=["tool"])

    async def scenario(page, model):
        page.send(_say("clip"))
        await _until(lambda: model.started == ["words of clip"])
        lanes, extra = wh._ACTIVE_TURNS_BY_CONNECTION[page.connection_id], []
        if what in ("no_words", "stt_breaks"):
            async def transcribe(_req):
                if what == "stt_breaks":    # she spoke, and Hub could not write it out
                    raise RuntimeError("STT error: broken")
                return SimpleNamespace(text="", metadata={})
            monkeypatch.setattr(both.talk.voice, "transcribe", transcribe)
            page.send(_say("cough", mode="orion"))
            await _until(lambda: "cough" in page.closed())
        elif what.startswith("stopped"):
            async def cancel(*_a):
                return None
            page.send(_fluid("one", mode="orion"))
            await _until(lambda: "one" in model.started)
            page.send(_fluid("two", mode="orion"))
            await _quiet()
            if what == "stopped_waiting":
                await lanes.stop(cancel, client_turn_id="two")
                await lanes.stop(cancel, client_turn_id="one")
            else:
                await lanes.stop(cancel, client_turn_id="two")
                await lanes.stop(cancel, client_turn_id="one")
                model.finish("one", "")
                await _until(lambda: "one" in page.closed())
        else:
            import scripts.retro_commentary as retro

            async def who(_bus):
                stated = {"juniper_at_the_game": "juniper", "guest": "guest"}.get(what)
                return stated or "guest", {"player_stated": stated} if stated else None
            monkeypatch.setattr(retro, "who_plays", who)
            game = _Page()
            extra.append((game, asyncio.create_task(wh.websocket_endpoint(game))))
            if what == "car_hello":    # the car's wifi came back
                game.send({"type": "car_hello"})
            elif what == "another_page_that_left":
                game.send(_fluid("hey", mode="orion"))
                await _until(lambda: "hey" in model.started)
                model.finish("hey", "")
                await _until(lambda: "hey" in game.closed())
                game.leave()
                await _until(lambda: len(wh._ACTIVE_TURNS_BY_CONNECTION) == 1)
            else:
                game.send(_fluid("hey", mode="orion", surface_context={"surface": "retro"}))
            await _quiet()
        model.finish("words of clip", "The deeper answer.")
        await _until(lambda: any(s["text"] == "The deeper answer." for s in both.spoken))
        deep = next(s for s in both.spoken if s["text"] == "The deeper answer.")
        assert deep["still_wanted"]() is spoken
        for text, end in model._end.items():
            if not end.done():
                end.set_result("")
        for game, socket in extra:
            game.leave()
            await asyncio.wait_for(socket, 5)
    both.run(scenario)


@pytest.mark.parametrize("host,hers", [("127.0.0.1", True), ("172.18.0.7", False)])
def test_the_deeper_turn_knows_whether_her_message_came_from_a_container(both, monkeypatch, host, hers):
    """It has the rights of her chat, but only when the message it goes on from had them."""
    import orion.hub.turn_orchestrator as orch

    both.stance.thought = _thought(needs=["tool"])
    seen: dict = {}

    async def unified(_page, **kw):
        seen.update(kw)
        return []

    async def scenario(page, _model):
        monkeypatch.setattr(orch, "run_unified_turn", unified)
        page.client.host = host
        page.send(_fluid("which bench?"))
        await _until(lambda: seen)
        assert deep_parent_of(seen["client_meta"]) and seen["caller_outside_docker"] is hers
    both.run(scenario)


def test_stop_finds_a_heard_message_that_still_waits_by_its_id(both):
    async def scenario(page, model):
        page.send(_say("first", mode="orion"))
        await _until(lambda: model.started == ["words of first"])
        page.send(_say("second", mode="orion"))
        await _until(lambda: len(_continuers(page)) == 2)
        lanes = wh._ACTIVE_TURNS_BY_CONNECTION[page.connection_id]
        [stopped] = await lanes.stop(None, correlation_id=_continuers(page)[1]["turn_correlation_id"])
        assert stopped.client_turn_id == "second"
        model.finish("words of first", "ok")
        await _until(lambda: page.closed() == ["first", "second"] or page.closed() == ["second", "first"])
        assert model.started == ["words of first"]
    both.run(scenario)


# --- heard, and then the connection dropped ---------------------------------------------------------------------------


@pytest.mark.parametrize("already_open", [False, True])
def test_a_message_that_was_heard_and_lost_is_told_to_the_next_page_once(both, already_open):
    wh._UNANSWERED_VOICE.clear()

    def told(page):
        return [f for f in page.frames if f.get("kind") == "voice_unanswered"]

    async def scenario(page, model):
        other = _Page()
        socket = asyncio.create_task(wh.websocket_endpoint(other))
        hello = {"type": "session_hello", "session_id": "sid-fluid", "shows_unanswered_voice": True}
        game = _Page()    # in her thread too, and it can not show this
        game_socket = asyncio.create_task(wh.websocket_endpoint(game))
        game.send({"type": "session_hello", "session_id": "sid-fluid"})
        if already_open:
            other.send(hello)
            await _quiet()
        page.send(_say("first", mode="orion"))
        await _until(lambda: model.started == ["words of first"])
        page.send(_say("second", mode="orion"))
        await _until(lambda: len(_continuers(page)) == 2)
        both.talk.voice.hold["third"] = asyncio.Event()
        page.send(_say("third", mode="orion"))    # not written out yet: she was not told it was heard
        await _until(lambda: "third" in both.talk.voice.asked)
        page.leave()
        await _quiet()
        if not already_open:
            assert told(other) == []
            other.send(hello)
        await _until(lambda: told(other))
        [frame] = told(other)
        assert [(m["text"], m["client_turn_id"]) for m in frame["messages"]] == [("words of second", "second")]
        assert model.started == ["words of first"] and told(game) == []
        # Kept until the page says it showed it: a send into a dead socket looks like a good one.
        other.send(hello)
        await _until(lambda: len(told(other)) == 2)
        assert told(other)[1] == frame
        other.send({"type": "voice_unanswered_shown", "ids": [m["id"] for m in frame["messages"]]})
        other.send(hello)
        await _until(lambda: wh._UNANSWERED_VOICE == {})
        await _quiet()
        assert len(told(other)) == 2
        other.leave()
        game.leave()
        model.finish("words of first", "")
        both.talk.voice.hold["third"].set()
        await asyncio.wait_for(asyncio.gather(socket, game_socket), 5)
        assert wh._SHOWS_UNANSWERED_VOICE <= {page.connection_id}
    both.run(scenario)


def test_a_page_that_dies_while_it_is_told_leaves_the_notice_for_the_next_one(both):
    from types import SimpleNamespace

    wh._UNANSWERED_VOICE.clear()
    wh._keep_unanswered_voice(SimpleNamespace(
        data={"session_id": "s"}, words="w", client_turn_id="c", received_at="2026-12-27T00:00:00"), connection_id="gone")

    async def dies(_frame):
        raise wh.WebSocketDisconnect(1006)
    asyncio.run(wh._tell_unanswered_voice("s", dies))
    assert [m["text"] for m in wh._UNANSWERED_VOICE["s"]] == ["w"]
    wh._UNANSWERED_VOICE.clear()


def test_what_is_kept_has_an_end(both):
    from types import SimpleNamespace

    wh._UNANSWERED_VOICE.clear()
    for n in range(wh._UNANSWERED_VOICE_MAX + 5):
        wh._keep_unanswered_voice(SimpleNamespace(
            data={"session_id": f"s{n % 3}"}, words=f"w{n}", client_turn_id=f"c{n}", received_at=f"2026-12-27T00:00:{n:02d}"),
            connection_id="gone")
    kept = sorted(m["heard_at"] for rows in wh._UNANSWERED_VOICE.values() for m in rows)
    assert len(kept) == wh._UNANSWERED_VOICE_MAX and kept[0].endswith(":05"), "the oldest go first"
    wh._UNANSWERED_VOICE.clear()
