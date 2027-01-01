"""The quick ack, the mutters and a message sent mid-turn, through the real websocket_endpoint.

Only the small model, the governor's mailbox, the speech service and the turn are stand-ins.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from orion.schemas.harness_finalize import HarnessRunInterjectResultV1

from test_durable_chat_delivery import (  # noqa: F401 -- durable is a fixture, _one_set_of_modules one for every test here
    FINAL, _SCRIPTS, _drop, _ended, _hers, _one_set_of_modules, _sent, _tab, delivery, durable,
)
from test_turn_lanes import DEEP, _lines, _msg, _quiet, _until, hub, wh  # noqa: F401 -- hub is the fixture
from test_voice_continuer import _continuers, _spoken, talk  # noqa: F401 -- talk is the fixture

inter = _SCRIPTS["scripts.interjections"]


def _of(page, kind: str) -> list[dict]:
    return [f for f in page.frames if f.get("kind") == kind]


@pytest.fixture
def small(monkeypatch):
    """The small model, and what Orion's motor has done so far."""
    world = SimpleNamespace(acks=[], mutters=[], hold=None, line="Mm, one sec.", work=(0, []), doing="", spoke=[], kept=[], ends=[], closed=[])

    async def ack_line(**kw):
        world.acks.append(kw)
        if world.hold is not None:
            await world.hold.wait()
        return world.line, None if world.line else "too_slow"

    async def mutter_line(**kw):
        world.mutters.append(kw)
        return f"mutter {len(world.mutters)}"

    monkeypatch.setattr(wh, "autopilot_lines", SimpleNamespace(
        ack=lambda message_id, **kw: world.kept.append(("ack", message_id, kw)),
        mutter=lambda message_id, **kw: world.kept.append(("mutter", message_id, kw)),
        ended=lambda message_id, how: world.ends.append((message_id, how)),
        answered=lambda ids, **kw: world.closed.append((ids, kw.get("seen", ()), kw["answered_in"]))))
    monkeypatch.setattr(wh.quick_ack, "ack_line", ack_line)
    monkeypatch.setattr(wh.quick_ack, "mutter_line", mutter_line)
    monkeypatch.setattr(wh, "get_runtime_activity",
                        lambda: SimpleNamespace(doing_now=lambda: world.doing, work_of=lambda _id: world.work))
    for name, value in {"HUB_QUICK_ACK_ENABLED": True, "HUB_QUICK_MUTTER_EVERY_SEC": 0.02, "HUB_INTERJECT_ENABLED": True}.items():
        monkeypatch.setattr(wh.settings, name, value, raising=False)
    return world


@pytest.fixture
def motor(monkeypatch):
    """The governor's side: takes every message, unless ``takes`` is off."""
    world = SimpleNamespace(asked=[], takes=True)

    async def ask(_bus, _settings, request):
        world.asked.append(request)
        return HarnessRunInterjectResultV1(chat_correlation_id=request.chat_correlation_id, message_id=request.message_id,
                                           accepted=world.takes, reason=None if world.takes else "closed")

    monkeypatch.setattr(inter, "_ask", ask)
    monkeypatch.setattr(inter, "TRY_EVERY_SEC", 0.01)
    monkeypatch.setattr(inter, "OFFER_AGAIN_SEC", 0.01)
    return world


# ---- the ack -----------------------------------------------------------------------------------------------------

def test_the_ack_runs_beside_the_turn_and_never_in_front_of_it(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        small.hold = asyncio.Event()
        small.doing = "reading the news"
        page.send(_msg("hi"))
        await _until(lambda: model.started == ["hi"] and small.acks)
        assert _of(page, "quick_ack") == [], "the turn started without waiting for the line"
        small.hold.set()
        await _until(lambda: _of(page, "quick_ack"))
        frame = _of(page, "quick_ack")[0]
        assert (frame["text"], frame["client_turn_id"], frame["correlation_id"]) == ("Mm, one sec.", "hi", model.corr["hi"])
        assert small.acks[0]["doing"] == "reading the news" and small.acks[0]["message_id"] == model.corr["hi"]
        assert model.finished == [] and "llm_response" not in frame
    hub(scenario)


def test_no_line_changes_nothing(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        small.line = None
        page.send(_msg("hi"))
        await _until(lambda: small.acks and model.started)
        model.finish("hi", "hello")
        await _until(lambda: page.closed() == ["hi"])
        assert _of(page, "quick_ack") == []
        assert any(f.get("llm_response") == "hello" for f in page.frames)
    hub(scenario)


def test_a_line_that_comes_after_the_reply_is_not_said(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        small.hold = asyncio.Event()
        page.send(_msg("hi"))
        await _until(lambda: small.acks and model.started)
        model.finish("hi", "hello")
        await _until(lambda: page.closed() == ["hi"])
        small.hold.set()
        await _quiet()
        assert _of(page, "quick_ack") == []
    hub(scenario)


def test_the_line_is_in_no_history(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("one"))
        await _until(lambda: _of(page, "quick_ack") and model.started)
        model.finish("one", "The reply.")
        await _until(lambda: page.closed() == ["one"])
        page.send(_msg("two"))
        await _until(lambda: len(model.started) == 2)
        assert _lines(model.saw["two"]) == [("user", "one"), ("assistant", "The reply."), ("user", "two")]
        assert "The reply." in small.acks[1]["before"] and "two" not in small.acks[1]["before"]
    hub(scenario)


@pytest.mark.parametrize("extra", [{"mode": "brain", "verb": "chat_quick"}, {"surface_context": {"surface": "retro"}}])
def test_only_a_message_for_orion_gets_one(hub, small, motor, extra):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("hi", **extra))
        await _quiet()
        assert small.acks == []
    hub(scenario)


# ---- what is kept of it -----------------------------------------------------------------------------------------

SAVES = {"no_write": False}


def test_the_row_is_there_while_the_turn_still_runs(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        small.work = (1, ["Read the log"])
        page.send(_msg("hi", **SAVES))
        await _until(lambda: _of(page, "quick_mutter"))
        assert model.finished == []
        assert small.kept == [("ack", model.corr["hi"], {"session_id": "sid-lanes", "line": "Mm, one sec.", "miss_reason": None}),
                              ("mutter", model.corr["hi"], {"session_id": "sid-lanes", "line": "mutter 1"})]
    hub(scenario)


@pytest.mark.parametrize("why", ["too_slow", "turn_over"])
def test_an_ack_that_did_not_come_is_a_row_with_its_reason(hub, small, motor, why):  # noqa: F811
    async def scenario(page, model):
        if why == "too_slow":
            small.line = None
        else:
            small.hold = asyncio.Event()
        page.send(_msg("hi", **SAVES))
        await _until(lambda: small.acks and model.started)
        if why == "turn_over":
            model.finish("hi", "hello")
            await _until(lambda: page.closed() == ["hi"])
            small.hold.set()
        await _until(lambda: small.kept)
        assert small.kept == [("ack", model.corr["hi"], {"session_id": "sid-lanes", "line": None, "miss_reason": why})]
    hub(scenario)


def test_nothing_is_kept_of_a_message_that_is_not_to_be_saved(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("hi", no_write=True))
        await _until(lambda: _of(page, "quick_ack") and model.started)
        model.crash("hi")
        await _until(lambda: page.closed() == ["hi"])
        assert small.kept == small.ends == []
    hub(scenario)


def _closed(page) -> dict:
    return {f["client_turn_id"]: (f.get("unanswered"), f.get("message_id")) for f in _of(page, "turn_closed")}


def test_a_turn_that_failed_says_so_to_the_row_and_to_the_page(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("one", **SAVES))
        await _until(lambda: _of(page, "quick_ack") and model.started)
        model.crash("one")
        await _until(lambda: page.closed() == ["one"])
        assert small.ends == [(model.corr["one"], "failed")] and _closed(page) == {"one": ("failed", model.corr["one"])}
        page.send(_msg("two", **SAVES))
        await _until(lambda: "two" in model.started)
        model.finish("two", "Here it is.")
        await _until(lambda: page.closed() == ["one", "two"])
        assert len(small.ends) == 1 and _closed(page)["two"] == (None, None), "the saved reply says that it was answered"
    hub(scenario)


def test_a_stopped_message_says_so_also_when_it_only_waited(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("one", **SAVES))
        await _until(lambda: model.started)
        page.send(_msg("two", attachments=[{"sha256": "a" * 64}], **SAVES))
        await _until(lambda: len(_of(page, "quick_ack")) == 2)
        waiting = _of(page, "quick_ack")[1]["correlation_id"]
        await wh.cancel_turns_for_connection(page.connection_id, bus=None, client_turn_id="two")
        await _until(lambda: page.closed() == ["two"])
        assert small.ends == [(waiting, "stopped")] and _closed(page) == {"two": ("stopped", waiting)}
    hub(scenario)


def test_a_waiting_message_whose_page_went_is_dropped(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("one", **SAVES))
        await _until(lambda: model.started)
        page.send(_msg("two", attachments=[{"sha256": "a" * 64}], **SAVES))
        await _until(lambda: len(_of(page, "quick_ack")) == 2)
        waiting = _of(page, "quick_ack")[1]["correlation_id"]
        page.leave()
        await _until(lambda: small.ends)
        assert small.ends == [(waiting, "dropped")]
    hub(scenario)


@pytest.mark.parametrize("words", ["Not this one.", "refuse"])
def test_a_no_of_orions_is_an_answer(hub, small, motor, monkeypatch, words):  # noqa: F811
    import orion.hub.turn_orchestrator as orch

    async def scenario(page, _model):
        async def says_no(websocket, *, correlation_id, **_kw):
            return [{"type": "turn_deferred", "disposition": "refuse", "reason": words, "correlation_id": correlation_id}]

        monkeypatch.setattr(orch, "run_unified_turn", says_no)
        page.send(_msg("one", **SAVES))
        await _until(lambda: page.closed() == ["one"])
        await _until(lambda: small.ends)
        assert {how for _, how in small.ends} == {"declined"} and _closed(page) == {"one": (None, None)}
    hub(scenario)


def test_a_message_orion_puts_off_says_so_and_a_failed_stance_does_not(hub, small, motor, monkeypatch):  # noqa: F811
    import orion.hub.turn_orchestrator as orch

    async def scenario(page, _model):
        async def later(websocket, *, correlation_id, user_message, **_kw):
            how = {"disposition": "defer"} if user_message == "one" else {}
            return [{"type": "turn_deferred", **how, "reason": "x", "correlation_id": correlation_id}]

        monkeypatch.setattr(orch, "run_unified_turn", later)
        page.send(_msg("one", **SAVES))
        page.send(_msg("two", **SAVES))
        await _until(lambda: page.closed() == ["one", "two"])
        assert {k: how for k, (how, _) in _closed(page).items()} == {"one": "deferred", "two": "failed"}
        assert {"deferred", "failed"} == {how for _, how in small.ends}
    hub(scenario)


def test_a_claimed_pull_request_is_an_answer_that_no_turn_wrote(hub, small, motor, monkeypatch):  # noqa: F811
    import scripts.pr_review_claim_chat as claims

    async def claim(prompt, **_kw):
        return {"ok": True, "text": "claimed"}

    monkeypatch.setattr(claims, "handle_pr_review_claim_chat", claim)

    async def scenario(page, model):
        page.send(_msg("review PR 12", **SAVES))
        await _until(lambda: page.closed() == ["review PR 12"])
        await _until(lambda: small.closed)
        assert model.started == small.ends == [] and _closed(page) == {"review PR 12": (None, None)}
        (ids, seen, answered_in), *_ = small.closed
        assert ids == [answered_in] and seen == (), "nobody settled the ack: the next turn is told"
    hub(scenario)


def test_a_turn_that_ends_while_its_ack_is_handed_over_never_said_it(hub, small, motor, monkeypatch):  # noqa: F811
    async def scenario(page, model):
        asked, go = asyncio.Event(), asyncio.Event()

        async def keep_ack(*_a, **_kw):
            asked.set()
            await go.wait()

        monkeypatch.setattr(wh.quick_ack, "keep_ack", keep_ack)
        page.send(_msg("one", **SAVES))
        await _until(lambda: asked.is_set() and model.started)
        model.crash("one")
        await _until(lambda: page.closed() == ["one"])
        go.set()
        await _until(lambda: small.kept)
        assert small.kept[0][2]["miss_reason"] == "turn_over" and small.kept[0][2]["line"] is None
        assert _of(page, "quick_ack") == [] and small.ends[-1] == (model.corr["one"], "failed")
    hub(scenario)


# ---- mutters -----------------------------------------------------------------------------------------------------

def test_it_mutters_only_about_new_steps_and_stops_with_the_turn(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("dig in"))
        await _until(lambda: model.started)
        await _quiet()
        assert small.mutters == [], "nothing was done yet"
        small.work = (2, ["Read the log", "Grep bench"])
        await _until(lambda: _of(page, "quick_mutter"))
        await _quiet()
        assert len(small.mutters) == 1, "no new step, no new line"
        assert small.mutters[0]["steps"] == ["Read the log", "Grep bench"]
        small.work = (3, ["Grep bench", "Read bench.py"])
        await _until(lambda: len(_of(page, "quick_mutter")) == 2)
        assert small.mutters[1]["said"] == ["mutter 1"]
        assert [f["correlation_id"] for f in _of(page, "quick_mutter")] == [model.corr["dig in"]] * 2
        model.finish("dig in", "Found it.")
        await _until(lambda: page.closed() == ["dig in"])
        small.work = (9, ["something else"])
        await _quiet()
        assert len(small.mutters) == 2
    hub(scenario)


@pytest.mark.parametrize("on, kind, fenced", [(True, "someone", True), (False, "someone", False), (True, "juniper", False)])
def test_the_ack_and_the_turn_know_who_is_listening(hub, small, motor, monkeypatch, on, kind, fenced):  # noqa: F811
    """Hub sets the listener on the lane's message. With the switch on, the ack is told and there is no mutter."""
    import functools

    from orion.schemas.listener import ListenerV1

    there = ListenerV1(kind=kind, people=["reddit:somebody" if kind == "someone" else kind])
    lanes = _SCRIPTS["scripts.turn_lanes"]
    monkeypatch.setattr(lanes, "LaneMessage", functools.partial(lanes.LaneMessage, listener=there))
    monkeypatch.setattr(wh.settings, "HUB_LISTENER_FENCE_ENABLED", on, raising=False)

    async def scenario(page, model):
        small.work = (2, ["Read the log"])
        page.send(_msg("hello"))
        await _until(lambda: model.started and _of(page, "quick_ack"))
        await _quiet()
        assert small.acks[0]["listener"] == (there if fenced else None)
        assert bool(small.mutters) is not fenced
        assert model.asked["hello"]["listener"] == there
        model.finish("hello", "Hi.")
        await _until(lambda: page.closed() == ["hello"])
    hub(scenario)


def test_a_message_never_joins_a_turn_that_somebody_else_hears(hub, small, motor, monkeypatch):  # noqa: F811
    from orion.schemas.listener import ListenerV1

    lanes = _SCRIPTS["scripts.turn_lanes"]
    real, first = lanes.LaneMessage, [ListenerV1(kind="someone", people=["reddit:somebody"])]
    monkeypatch.setattr(lanes, "LaneMessage", lambda *a, **k: real(*a, **k, listener=first.pop() if first else None))

    async def scenario(page, model):
        page.send(_msg("theirs"))
        await _until(lambda: model.started == ["theirs"])
        page.send(_msg("hers"))
        await _quiet()
        assert motor.asked == []
        model.finish("theirs", "Hi.")
        await _until(lambda: model.started == ["theirs", "hers"])
    hub(scenario)


# ---- a message sent while the turn runs -----------------------------------------------------------------------------

def test_a_message_the_running_turn_read_is_answered_once(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("the red one?"))
        await _until(lambda: model.started)
        page.send(_msg("and the blue one?"))
        await _until(lambda: motor.asked)
        put = motor.asked[0]
        assert (put.op, put.chat_correlation_id, put.message.text) == ("put", model.corr["the red one?"], "and the blue one?")
        assert put.message.ack == "Mm, one sec."
        model.on_final["the red one?"] = {"interjections": [{"id": put.message_id, "text": "and the blue one?"}]}
        model.finish("the red one?", "Both are fine.")
        await _until(lambda: page.closed() == ["the red one?", "and the blue one?"])
        await _quiet()
        assert model.started == ["the red one?"], "it had no turn of its own"
        closed = {f["client_turn_id"]: f for f in _of(page, "turn_closed")}
        assert closed["and the blue one?"]["answered_in"] == model.corr["the red one?"]
        assert "answered_in" not in closed["the red one?"]
        page.send(_msg("thanks"))
        await _until(lambda: len(model.started) == 2)
        assert _lines(model.saw["thanks"]) == [("user", "the red one?\n\nand the blue one?"), ("assistant", "Both are fine."),
                                               ("user", "thanks")]
    hub(scenario)


@pytest.mark.parametrize("ending", ["not_read", "failed", "refused"])
def test_a_message_no_reply_names_runs_as_its_own_turn(hub, small, motor, ending):  # noqa: F811
    async def scenario(page, model):
        motor.takes = ending != "refused"
        page.send(_msg("one"))
        await _until(lambda: model.started)
        page.send(_msg("two"))
        await _until(lambda: motor.asked)
        if ending == "failed":
            model.crash("one")
        else:
            model.finish("one", "First.")
        await _until(lambda: model.started == ["one", "two"])
        model.finish("two", "Second.")
        await _until(lambda: page.closed() == ["one", "two"])
        assert not any("answered_in" in f for f in _of(page, "turn_closed"))
        assert sum(f.get("llm_response") == "Second." for f in page.frames) == 1
    hub(scenario)


@pytest.mark.parametrize("extra", [{"session_id": "another"}, {"no_write": False}, {"attachments": [{"sha256": "a" * 64}]}])
def test_what_does_not_belong_to_the_running_turn_waits(hub, small, motor, extra):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("one"))
        await _until(lambda: model.started)
        page.send(_msg("two", **extra))
        await _until(lambda: len(small.acks) == 2)
        await _quiet()
        assert motor.asked == []
    hub(scenario)


def test_stop_takes_an_offered_message_back(hub, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("one"))
        await _until(lambda: model.started)
        page.send(_msg("two"))
        await _until(lambda: motor.asked)
        await _quiet()
        await wh.cancel_turns_for_connection(page.connection_id, bus=None, client_turn_id="two")
        await _until(lambda: any(r.op == "withdraw" for r in motor.asked))
        await _until(lambda: page.closed() == ["two"])
        model.finish("one", "First.")
        await _until(lambda: page.closed() == ["two", "one"])
        assert model.started == ["one"]
    hub(scenario)


# ---- the voice ---------------------------------------------------------------------------------------------------

def test_a_spoken_message_hears_the_line_and_no_chime_after_it(talk, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_spoken("clip"))
        await _until(lambda: any(f.get("aside") for f in page.frames))
        frame = next(f for f in page.frames if f.get("aside"))
        assert frame["aside"] == "ack" and wh.quick_ack.is_speech_id(frame["correlation_id"]) and frame["audio_response"]
        assert talk.voice.spoken == ["Mm, one sec."]
        small.work = (1, ["Read the log"])
        await _until(lambda: "mutter 1" in talk.voice.spoken)
        model.finish("words of clip", "The reply.")

        def reply():
            return [f["correlation_id"] for f in page.frames
                    if f.get("audio_response") and not f.get("aside") and f.get("kind") != "continuer"]
        await _until(reply)
        assert reply() == [model.corr["words of clip"]]
        assert sum(f.get("aside") == "ack" for f in page.frames) == 1
    talk.run(scenario)


def test_a_typed_message_only_reads_it(talk, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("hi", disable_tts=False))
        small.work = (1, ["Read the log"])
        await _until(lambda: _of(page, "quick_ack") and _of(page, "quick_mutter"))
        await _quiet()
        assert talk.voice.spoken == []
        model.finish("hi", "hello")
        await _until(lambda: talk.voice.spoken == ["hello"])
    talk.run(scenario)


def test_a_reply_with_nothing_to_add_is_not_spoken(talk, small, motor):  # noqa: F811
    async def scenario(page, model):
        page.send(_msg("thanks", disable_tts=False))
        await _until(lambda: model.started)
        model.on_final["thanks"] = {"adds_to_first_reply": False}
        model.finish("thanks", "You are welcome.")
        await _until(lambda: page.closed() == ["thanks"])
        await _quiet()
        assert talk.voice.spoken == []
        assert any(f.get("type") == "final" and f["adds_to_first_reply"] is False for f in page.frames)
    talk.run(scenario)


# ---- a page that dropped and came back -------------------------------------------------------------------------------

def test_a_message_sent_after_a_reconnect_is_read_by_the_turn_that_was_running(durable, small, motor):  # noqa: F811
    async def scenario(page, world):
        chat_id = await _sent(page, world)
        await _drop(page)
        async with _tab(chat_id) as back:
            await _until(lambda: len(delivery._MESSAGES[chat_id].pages) == 2)
            back.send(_hers("and the garage one?"))
            await _until(lambda: motor.asked)
            put = motor.asked[0]
            assert (put.op, put.chat_correlation_id) == ("put", chat_id)
            await world.attempt(1, {**FINAL, "interjections": [{"id": put.message_id, "text": "and the garage one?"}]})
            await _until(lambda: len(_ended(back)) == 2)
            closed = [f for f in back.frames if f.get("kind") == "turn_closed"]
            assert [f.get("answered_in") for f in closed] == [None, chat_id]
            assert len(world.briefs) == 1 and world.live == [], "the second message started nothing of its own"
            assert [s["text"] for s in world.spoken] == ["It is up."]
            world.briefs.clear()
            world.shown = None
            back.send(_hers("thanks"))
            await _until(lambda: world.briefs)
            await world.attempt(1, {"type": "final", "llm_response": "Any time."})
            await _until(lambda: len(_ended(back)) == 3)
            assert _lines(world.turns[1]["continuity_messages"]) == [
                ("user", "is the camera up?\n\nand the garage one?"), ("assistant", "It is up."), ("user", "thanks")]
    durable(scenario)


def test_a_reply_with_nothing_to_add_stays_silent_after_a_reconnect(durable, small, motor):  # noqa: F811
    async def scenario(page, world):
        chat_id = await _sent(page, world)
        await _drop(page)
        async with _tab(chat_id) as back:
            await _until(lambda: len(delivery._MESSAGES[chat_id].pages) == 2)
            await world.attempt(1, {**FINAL, "adds_to_first_reply": False})
            await _until(lambda: _ended(back) == [(chat_id, False)])
            assert world.spoken == []
            assert any(f.get("adds_to_first_reply") is False for f in back.frames)
    durable(scenario)
