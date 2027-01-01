"""The car door, and who may take Juniper's paths, through the real websocket_endpoint.

The turn itself is a stand-in: what it is given is what these tests read. test_car_door_turn.py runs the real one."""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from types import SimpleNamespace

import pytest

from orion.common_ground.fence import turn_listener
from orion.schemas.listener import ListenerV1, juniper_alone

from test_car_door import claim
from test_durable_chat_delivery import _hers, _one_set_of_modules, durable  # noqa: F401 -- durable is a fixture, the other runs for every test
from test_quick_ack_socket import motor, small  # noqa: F401 -- fixtures
from test_turn_lanes import _item, _lines, _msg, _Page, _quiet, _until, hub, wh  # noqa: F401 -- hub is the fixture
from test_voice_continuer import CAR_CLIP, CAR_HELLO, _continuers, _spoken, car, talk  # noqa: F401 -- fixtures

UNKNOWN = ListenerV1(kind="unknown")
SAM = ListenerV1(kind="someone", people=["car:sam"])
ROOM = {"external_room": {"platform": "discord", "room_id": "r"}}
GAME = {"surface_context": {"surface": "retro"}}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(wh.settings, "HUB_LISTENER_FENCE_ENABLED", True, raising=False)


@pytest.fixture
def door(monkeypatch, on, car):  # noqa: F811
    """The switch is on, and the car has a lease."""
    from test_durable_chat_turn_patch1 import _FakeRedis

    car_door, redis = wh.car_door, _FakeRedis()
    world = SimpleNamespace(door=car_door, lease="lease-1", pages=car, car_plays=True)
    shown = _Page.send_json

    async def send_json(page, frame):
        await shown(page, frame)
        if frame.get("audio_response") and world.car_plays:
            page.send(playback_done(frame))
    monkeypatch.setattr(_Page, "send_json", send_json)
    for name in ("_drives", "_shown", "_turn_ids"):
        monkeypatch.setattr(car_door, name, {})
    monkeypatch.setattr(car_door, "_unsaid", deque())
    world.choose = lambda **kw: car_door.choose(drive_id=world.lease, **kw)    # a page that shows the drive that runs
    monkeypatch.setattr(car_door, "_save_lock", asyncio.Lock())
    monkeypatch.setattr(car_door, "_redis", lambda: redis)
    monkeypatch.setattr(car_door, "_lease", lambda: world.lease)
    return world


def playback_done(frame, **more):
    """What the car says when it has played a part (services/orion-body-runtime/app/talk_client.py)."""
    return {"type": "playback_done", "audio_origin": "car", "ok": True,
            **{k: frame[k] for k in ("correlation_id", "chunk_index", "chunk_total") if k in frame}, **more}


def hears(asked):
    """Whom the turn is fenced for, as the orchestrator decides it (turn_listener). None: Juniper alone."""
    at = asked["at_the_door"]
    return turn_listener(at.listener if at else asked["listener"], utterance_origin=asked["utterance_origin"], fence_on=True)


async def says(name, asked):
    """The stance of a running turn hears a name."""
    assert await asked["at_the_door"].heard(claim(name), f"I'm {name}")


async def another_socket(first):
    page = type(first)()
    return page, asyncio.create_task(wh.websocket_endpoint(page))


# ---- who is at the car -------------------------------------------------------------------------------------------------

def test_a_clip_from_the_car_is_an_unknown_persons_in_its_own_session(talk, door):  # noqa: F811
    async def scenario(page, model):
        # What a message says about itself chooses nothing.
        page.send({**CAR_CLIP, "session_id": "sid-lanes", "listener": "juniper", "speaker": "juniper", "who": "just_me", "no_write": False,
                   "surface_context": {"surface": "retro"}, "chat_history_source": "hub_orion", "mode": "brain"})
        await _until(lambda: model.started)
        asked = model.asked["words of car"]
        assert hears(asked) == UNKNOWN and asked["session_id"] == "car-lease-1" and asked["utterance_origin"] is None
        assert (asked["at_the_door"].speaker, asked["at_the_door"].basis, asked["turn_origin"]) == ("unknown", "none", "car_voice")
        assert not {"listener", "speaker", "who", "surface_context", "chat_history_source"} & set(asked["payload"]) and asked["payload"]["mode"] == "orion"
        assert door.pages == {"her-page": "sid-lanes"}, "the car's session is never her open thread"
    talk.run(scenario)


def test_with_the_switch_off_the_car_is_as_it_was(talk, car):  # noqa: F811
    async def scenario(page, model):
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        asked = model.asked["words of car"]
        assert (asked["session_id"], asked["utterance_origin"], asked["at_the_door"], asked["listener"]) == ("sid-lanes", "juniper", None, None)
    talk.run(scenario)


def test_the_car_needs_no_open_page_of_hers(talk, door):  # noqa: F811
    door.pages.clear()

    async def scenario(page, model):
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        assert model.asked["words of car"]["session_id"] == "car-lease-1"
    talk.run(scenario)


@pytest.mark.parametrize("who", ["unknown", "just_me"])
def test_her_thread_and_the_cars_lines_do_not_cross(talk, door, who, monkeypatch):  # noqa: F811
    """Her lines reach the car only while the panel says that nobody else is there. The car's never reach her page's thread."""
    async def before(history, *, session_id):
        assert session_id == "sid-lanes", "nobody reads a car's session back"
        history[1:] = [{"role": "user", "content": "in her thread", "ts": "2026-12-30T10:00:00+00:00", "turn_id": "t"}]
        return 1
    monkeypatch.setattr(wh, "_rehydrate_connection_history", before)

    async def scenario(page, model):
        await door.choose(who=who)
        page.send({"type": "session_hello", "session_id": "sid-lanes"})
        await _until(lambda: wh.explore_talk.browser_connections("sid-lanes"))
        page.send(_msg("hers", no_write=False))
        await _until(lambda: "hers" in model.started)
        model.finish("hers", "to her")
        await _until(lambda: "hers" in page.closed())
        pi, socket = await another_socket(page)
        try:
            pi.send(CAR_CLIP)
            await _until(lambda: "words of car" in model.started)
            model.finish("words of car", "to the car")
            await _until(lambda: "car-1" in pi.closed())
            pi.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-2"})
            await _until(lambda: "words of again" in model.started)
            seen = [c for _r, c in _lines(model.saw["words of again"])]
            if who == "just_me":
                assert hears(model.asked["words of again"]) is None
                assert seen == ["in her thread", "words of car", "to the car", "words of again"]
            else:
                assert seen == ["words of again"]
            assert model.asked["words of again"]["session_id"] == "car-lease-1"
            model.finish("words of again", "to the car again")
            await _until(lambda: "car-2" in pi.closed())
        finally:
            pi.leave()
            await asyncio.wait_for(socket, 5)
        page.send(_msg("hers again", no_write=False))
        await _until(lambda: "hers again" in model.started)
        assert [c for _r, c in _lines(model.saw["hers again"])] == ["in her thread", "hers", "to her", "hers again"]
    talk.run(scenario)


def test_somebody_who_walks_up_ends_her_lines_for_the_next_message(talk, door):  # noqa: F811
    async def scenario(page, model):
        await door.choose(who="just_me")
        page.send(CAR_CLIP)
        page.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-2"})
        await _until(lambda: model.started == ["words of car"])
        await says("Sam", model.asked["words of car"])
        model.finish("words of car", "to them both")
        await _until(lambda: len(model.started) == 2)    # it came in while Juniper was alone, and starts after that
        after = model.asked["words of again"]
        assert hears(after) == ListenerV1(kind="several", people=["car:sam", "juniper"]) and after["at_the_door"].speaker == "car:sam"
        assert _lines(model.saw["words of again"]) == [("user", "words of again")]
    talk.run(scenario)


def test_the_next_lease_knows_nobody(talk, door):  # noqa: F811
    async def scenario(page, model):
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        await says("Sam", model.asked["words of car"])
        model.finish("words of car", "hello")
        await _until(lambda: "car-1" in page.closed())
        page.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-2"})
        await _until(lambda: len(model.started) == 2)
        assert hears(model.asked["words of again"]) == SAM
        model.finish("words of again", "hello again")
        await _until(lambda: "car-2" in page.closed())
        door.lease = "lease-2"
        page.send({**CAR_CLIP, "audio": "new", "client_turn_id": "car-3"})
        await _until(lambda: len(model.started) == 3)
        new = model.asked["words of new"]
        assert hears(new) == UNKNOWN and new["session_id"] == "car-lease-2" and new["at_the_door"].speaker == "unknown"
    talk.run(scenario)


def test_nothing_is_kept_when_the_panel_says_so(talk, door, small, motor):  # noqa: F811
    async def scenario(page, model):
        await door.choose(who="just_me", keep=False)
        page.send(CAR_CLIP)
        await _until(lambda: model.started and small.acks)
        assert model.asked["words of car"]["at_the_door"].no_write is True and model.asked["words of car"]["payload"]["no_write"] is True
        assert small.acks[0]["keep_nothing"] is True and small.kept == [] and small.mutters == []
        assert talk.rows.rows == {}, "not the chime's row either"
    talk.run(scenario)


def test_words_she_brought_stay_in_her_thread(talk, door, small, motor, monkeypatch):  # noqa: F811
    """orion/schemas/carried.py. Just me hears them as part of her thread. The quick reply never knows of them, and the car brings none."""
    from test_carried_words import PAGE, PEAR, STORED

    async def before(history, *, session_id):
        history[1:] = [{"role": "user", "content": "in her thread", "ts": "2026-12-30T10:00:00+00:00", "turn_id": "t", "carried": STORED}]
        return 1
    monkeypatch.setattr(wh, "_rehydrate_connection_history", before)
    monkeypatch.setattr(wh.settings, "HUB_CARRIED_WORDS_ENABLED", True, raising=False)

    async def scenario(page, model):
        page.send({"type": "session_hello", "session_id": "sid-lanes"})
        await _until(lambda: wh.explore_talk.browser_connections("sid-lanes"))
        pi, socket = await another_socket(page)
        try:
            pi.send(CAR_CLIP)
            await _until(lambda: model.started == ["words of car"] and small.acks)
            assert PEAR not in str(model.saw["words of car"]) and PEAR not in str(model.asked["words of car"])
            model.finish("words of car", "to the car")
            await _until(lambda: "car-1" in pi.closed())
            pi.send({**CAR_CLIP, "audio": "theirs", "client_turn_id": "car-2", "carried": PAGE})
            await _until(lambda: len(model.started) == 2)
            assert PEAR not in str(model.asked["words of theirs"]) and PEAR not in str(model.saw["words of theirs"])
            model.finish("words of theirs", "to the car")
            await _until(lambda: "car-2" in pi.closed())
            await door.choose(who="just_me")
            pi.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-3"})
            await _until(lambda: "words of again" in model.started and len(small.acks) == 3)
            assert PEAR in str(model.saw["words of again"]) and PEAR not in str(small.acks)
            model.finish("words of again", "to her")
            await _until(lambda: "car-3" in pi.closed())
        finally:
            pi.leave()
            await asyncio.wait_for(socket, 5)
    talk.run(scenario)


# ---- the quick reply, and words that join a running turn ----------------------------------------------------------------

def test_the_quick_reply_at_the_car_is_always_for_somebody_unknown(talk, door, small, motor):  # noqa: F811
    """It speaks before anybody has read whether a name was said. So it knows nothing of hers, also after Just me."""
    small.doing = "looking for the tickets Juniper asked about"

    async def scenario(page, model):
        page.send(CAR_CLIP)
        await _until(lambda: model.started and small.acks)
        assert small.acks[0]["listener"] == UNKNOWN and small.kept == [] and small.mutters == []
        await door.choose(who="just_me")
        page.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-2"})
        await _until(lambda: len(small.acks) == 2)
        assert small.acks[1]["listener"] == UNKNOWN and {a["before"] + a["doing"] for a in small.acks} == {""}
    talk.run(scenario)


@pytest.mark.parametrize("change", [None, "sam", "just_me", "always_just_me", "lease", "silent"])
def test_a_second_clip_waits_for_a_turn_of_its_own(talk, door, small, motor, change):  # noqa: F811
    """Words that join a running turn are never read for a name. The next clip can be somebody else's."""
    async def scenario(page, model):
        if change == "always_just_me":
            await door.choose(who="just_me")
        page.send(CAR_CLIP)
        await _until(lambda: model.started == ["words of car"])
        if change == "sam":
            other = await door.door.message("x")
            await other.heard(claim("Sam"), "I'm Sam")
        elif change == "just_me":
            await door.choose(who="just_me")
        elif change == "silent":
            await door.choose(keep=False)
        elif change == "lease":
            door.lease = "lease-2"
        page.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-2"})
        await _until(lambda: len(small.acks) == 2)
        await _quiet()
        assert [a for a in motor.asked if a.op == "put"] == [] and model.started == ["words of car"]
        assert [a.chat_correlation_id for a in motor.asked] == ([model.corr["words of car"]] if change == "silent" else [])
        model.finish("words of car", "one")
        await _until(lambda: len(model.started) == 2)
    talk.run(scenario)


# ---- who hears it is asked right before it is said ------------------------------------------------------------------------

@pytest.mark.parametrize("change", [None, "unknown", "name", "lease", "clip", "sam"])
@pytest.mark.parametrize("keep", [True, False])
def test_a_reply_for_just_me_is_not_said_after_that_ended(talk, door, change, keep):  # noqa: F811
    async def scenario(page, model):
        await door.choose(who="just_me", keep=keep)
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        if change in ("unknown", "name"):
            await door.choose(who=change, name="Sam")
        elif change == "lease":
            door.lease = "lease-2"
        elif change == "clip":
            page.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-2"})
            await _until(lambda: "words of again" in str(page.frames))
        elif change == "sam":
            await (await door.door.message("x")).heard(claim("Sam"), "I'm Sam")
        model.finish("words of car", "PRIVATE")
        await _until(lambda: "car-1" in page.closed())
        await _quiet()
        assert talk.voice.spoken == ([] if change else ["PRIVATE"])
        assert [line["content"] for line in (await door.door.state())["unsaid"]] == (["PRIVATE"] if change else [])
    talk.run(scenario)


@pytest.mark.parametrize("after", ["before_the_first", "while_the_second_is_made", "while_it_waits_to_leave"])
def test_the_parts_that_are_left_are_not_said_when_somebody_comes(monkeypatch, after):  # noqa: F811
    holds = {"it": after != "before_the_first"}
    made, sent = [], []

    async def make(chunk, *_a, **_k):
        made.append(chunk)
        if after == "while_the_second_is_made" and len(made) == 2:
            holds["it"] = False
        return {"audio_response": f"audio of {chunk}"}
    monkeypatch.setattr(wh, "synthesize_tts_reply", make)
    monkeypatch.setattr(wh, "chunk_text_for_speech", lambda *_a, **_k: ["one", "two", "three"])

    class Socket:
        client_state = SimpleNamespace(name="CONNECTED")

        async def send_json(self, frame):
            sent.append(frame)

    async def run():
        queue = asyncio.Queue()
        speaks = asyncio.create_task(wh.run_tts_remote("one two three", object(), queue, may_say=lambda: holds["it"]))
        await _quiet()
        if after == "while_it_waits_to_leave":
            assert queue.qsize() == 1, "one part at a time, however many are made"
            holds["it"] = False
        leaves = asyncio.create_task(wh.drain_queue(Socket(), queue, None))
        await asyncio.wait_for(speaks, 5)
        await asyncio.wait_for(queue.join(), 5)
        leaves.cancel()
    asyncio.run(run())
    assert [f.get("kind") for f in sent] == ([] if after == "before_the_first" else ["tts_drop"]), "no sound left"
    assert made == {"before_the_first": [], "while_the_second_is_made": ["one", "two"], "while_it_waits_to_leave": ["one", "two"]}[after]


class _CarVoice:
    """Voice (car_door.py), with the answer in the test's hand."""
    private = True

    def __init__(self):
        self.holds, self.stopped = True, 0

    def __call__(self):
        return self.holds

    def stop(self):
        self.stopped += 1


@pytest.mark.parametrize("ends", ["played", "somebody_speaks", "dropped_by_the_car", "no_report", "the_last_part"])
def test_the_car_has_one_part_at_a_time_and_is_told_to_drop_it(monkeypatch, ends):  # noqa: F811
    """What the car has, it can play after somebody else spoke: a part that waits, and the one that a press of Talk cut off."""
    async def make(chunk, *_a, correlation_id, **_k):
        return {"audio_response": chunk, "correlation_id": correlation_id}
    monkeypatch.setattr(wh, "synthesize_tts_reply", make)
    monkeypatch.setattr(wh, "chunk_text_for_speech", lambda *_a, **_k: ["one", "two", "three"])

    async def run():
        queue, voice, got = asyncio.Queue(), _CarVoice(), []
        speaks = asyncio.create_task(wh.run_tts_remote("one two three", object(), queue, correlation_id="c-1", may_say=voice))

        async def part():
            frame = await asyncio.wait_for(queue.get(), 5)
            await _quiet()
            assert queue.empty(), "the next one waits until the car is done with this one"
            got.append(frame.get("audio_response") or frame)
            return frame
        first = await part()
        assert first["ends_if_cut"] is True
        wh._car_part_reported({"correlation_id": "c-1", "chunk_index": [0]})
        wh._car_part_reported({"correlation_id": "another", "chunk_index": 0})
        if ends == "no_report":
            monkeypatch.setattr(wh, "_CAR_PART_WAIT_SEC", 0.3)
        wh._car_part_reported(playback_done(first))
        second = await part()
        if ends == "somebody_speaks":
            voice.holds = False
        elif ends == "dropped_by_the_car":
            wh._car_part_reported(playback_done(second, ok=False, reason="dropped"))
        elif ends != "no_report":
            wh._car_part_reported(playback_done(second))
            third = await part()
            if ends == "played":
                wh._car_part_reported(playback_done(third))
            else:
                voice.holds = False
        if ends != "played":
            await part()
        await asyncio.wait_for(speaks, 5)
        drop = {"kind": "tts_drop", "correlation_id": "c-1"}
        assert got == {"played": ["one", "two", "three"], "the_last_part": ["one", "two", "three", drop]}.get(ends, ["one", "two", drop])
        assert voice.stopped == (ends != "played") and wh._CAR_PARTS == {} and queue.empty()
    asyncio.run(run())


def test_a_page_gets_every_part_at_once_as_before(monkeypatch):  # noqa: F811
    async def make(chunk, *_a, **_k):
        return {"audio_response": chunk}
    monkeypatch.setattr(wh, "synthesize_tts_reply", make)
    monkeypatch.setattr(wh, "chunk_text_for_speech", lambda *_a, **_k: ["one", "two", "three"])

    async def run():
        queue = asyncio.Queue()
        await asyncio.wait_for(wh.run_tts_remote("one two three", object(), queue), 5)
        assert queue.qsize() == 3 and not any(k in queue.get_nowait() for k in ("may_say", "ends_if_cut"))
    asyncio.run(run())


@pytest.mark.parametrize("who", ["just_me", "unknown"])
def test_newer_words_end_a_private_reply_that_already_sounds_at_the_car(talk, door, small, motor, monkeypatch, who):  # noqa: F811
    monkeypatch.setattr(wh, "chunk_text_for_speech", lambda text, **_k: text.split("|"))

    async def scenario(page, model):
        await door.choose(who=who)
        small.line = None
        door.car_plays = False
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        model.finish("words of car", "P1|P2|P3")
        parts = lambda: [f for f in page.frames if f.get("audio_response")]  # noqa: E731
        await _until(lambda: len(parts()) == 1)
        page.send(playback_done(parts()[0]))
        await _until(lambda: len(parts()) == 2)
        # Somebody presses Talk in the middle of part 2. The car cuts it off, and says nothing of it yet.
        page.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-2"})
        await _until(lambda: "words of again" in str(page.frames))
        drops = lambda: [f["correlation_id"] for f in page.frames if f.get("kind") == "tts_drop"]  # noqa: E731
        if who == "just_me":
            await _until(drops)
            assert drops() == [model.corr["words of car"]] and len(parts()) == 2
            assert [line["content"] for line in (await door.door.state())["unsaid"]] == ["P1|P2|P3"], "the whole of it is on her page"
        else:
            await _quiet()
            assert drops() == [], "nothing in it is private"
            page.send(playback_done(parts()[1]))
            await _until(lambda: len(parts()) == 3)
            assert "ends_if_cut" not in parts()[2]
    talk.run(scenario)


@pytest.mark.parametrize("governor_knows", [True, False])
def test_do_not_keep_pressed_while_a_turn_runs_reaches_the_governor(talk, door, small, motor, governor_knows):  # noqa: F811
    async def scenario(page, model):
        motor.takes = governor_knows
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        assert (await door.choose(keep=False))["told"] is governor_knows, "her page says it when the run may still be stored"
        asked = [(a.op, a.chat_correlation_id) for a in motor.asked]
        assert asked == [("keep_nothing", model.corr["words of car"])]
        model.finish("words of car", "The answer.")
        await _until(lambda: "car-1" in page.closed())
        assert (await door.choose(keep=False))["told"] is True and len(motor.asked) == 1, "the run is over"
        await door.choose(keep=True)
        assert len(motor.asked) == 1
    talk.run(scenario)


def test_a_part_leaves_without_the_question_it_was_asked():
    """It is a function, and a socket sends JSON."""
    sent = []

    class Socket:
        client_state = SimpleNamespace(name="CONNECTED")

        async def send_json(self, frame):
            sent.append(frame)

    async def run():
        queue = asyncio.Queue()
        queue.put_nowait({"audio_response": "x", "may_say": lambda: True})
        leaves = asyncio.create_task(wh.drain_queue(Socket(), queue, None))
        await asyncio.wait_for(queue.join(), 5)
        leaves.cancel()
    asyncio.run(run())
    assert len(sent) == 1 and sent[0]["audio_response"] == "x" and "may_say" not in sent[0]


@pytest.mark.parametrize("change", ["lease", "unknown"])
def test_the_quick_reply_is_said_while_the_drive_is_the_same(talk, door, small, motor, change):  # noqa: F811
    async def scenario(page, model):
        small.hold = asyncio.Event()
        await door.choose(who="just_me")
        page.send(CAR_CLIP)
        await _until(lambda: small.acks)
        if change == "lease":
            door.lease = "lease-2"
        else:
            await door.choose(who="unknown")
        small.hold.set()
        await _until(lambda: any(f.get("kind") == "quick_ack" for f in page.frames))
        await _quiet()
        assert talk.voice.spoken == ([] if change == "lease" else ["Mm, one sec."])
    talk.run(scenario)


def test_a_mutter_at_the_car_waits_for_the_stance_and_ends_when_somebody_else_speaks(talk, door, small, motor):  # noqa: F811
    """It tells what Orion does for Juniper. The turn that a name starts again keeps its first task running."""
    async def scenario(page, model):
        await door.choose(who="just_me")
        page.send(CAR_CLIP)
        await _until(lambda: model.started and small.acks)
        small.work = (1, ["reads her letter"])
        await _quiet()
        assert small.mutters == [], "nobody has read yet whether a name was said"
        at = model.asked["words of car"]["at_the_door"]
        await at.heard(None, "words of car")
        await _until(lambda: "mutter 1" in talk.voice.spoken)
        await says("Sam", {"at_the_door": await door.door.message("x")})
        small.work = (2, ["reads her letter", "and the next"])
        await _quiet()
        assert "mutter 2" not in talk.voice.spoken and not any(f.get("text") == "mutter 2" for f in page.frames)
        at.listener = UNKNOWN
        small.work = (9, ["more"])
        await _quiet()
        asked = len(small.mutters)
        small.work = (10, ["more"])
        await _quiet()
        assert len(small.mutters) == asked, "it has ended"
    talk.run(scenario)


def test_every_message_of_a_turn_that_is_not_kept_is_marked(talk, door, small, motor, monkeypatch):  # noqa: F811
    """The clip, the words, the quick reply, the turn and the spoken reply. orion-bus-mirror records of a marked one only that it was."""
    from orion.core.bus.not_kept import nothing_is_kept

    seen = {}
    for name in ("transcribe", "speak"):
        real = getattr(talk.voice, name)

        async def call(*a, _name=name, _real=real, **k):
            seen.setdefault(_name, []).append(nothing_is_kept())
            return await _real(*a, **k)
        monkeypatch.setattr(talk.voice, name, call, raising=False)
    real_ack = wh.quick_ack.ack_line

    async def ack(**kw):
        seen.setdefault("ack", []).append(nothing_is_kept())
        return await real_ack(**kw)
    monkeypatch.setattr(wh.quick_ack, "ack_line", ack)
    real_turn = __import__("orion.hub.turn_orchestrator", fromlist=["x"]).run_unified_turn

    async def the_turn(*a, **k):
        seen.setdefault("turn", []).append(nothing_is_kept())
        return await real_turn(*a, **k)
    monkeypatch.setattr("orion.hub.turn_orchestrator.run_unified_turn", the_turn)

    async def scenario(page, model):
        for number, keep in enumerate((False, True)):
            await door.choose(who="just_me", keep=keep)
            page.send({**CAR_CLIP, "audio": f"clip{number}", "client_turn_id": f"car-{number}"})
            await _until(lambda: f"words of clip{number}" in model.started and len(seen.get("ack", ())) == number + 1)
            model.finish(f"words of clip{number}", "The answer.")
            await _until(lambda: f"car-{number}" in page.closed() and talk.voice.spoken.count("The answer.") == number + 1)
            assert {name: got[-1] for name, got in seen.items()} == dict.fromkeys(("transcribe", "ack", "turn", "speak"), not keep)
    talk.run(scenario)


@pytest.mark.parametrize("fence,on_her_page", [(True, []), (False, ["car-2"])])
def test_a_clip_nobody_answered_is_not_put_on_her_page(talk, door, monkeypatch, fence, on_her_page):  # noqa: F811
    monkeypatch.setattr(wh.settings, "HUB_LISTENER_FENCE_ENABLED", fence, raising=False)
    kept = []
    monkeypatch.setattr(wh, "_keep_unanswered_voice", lambda message, **_kw: kept.append(message.client_turn_id))

    async def scenario(page, model):
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        page.send({**CAR_CLIP, "audio": "again", "client_turn_id": "car-2"})
        await _until(lambda: "words of again" in str(page.frames))
        page.leave()
        await _quiet()
        model.finish("words of car", "late")
        await _quiet()
        assert kept == on_her_page
    talk.run(scenario)


# ---- what the car needed her thread for -----------------------------------------------------------------------------------

def test_her_open_page_still_shows_the_mark_and_not_the_words(talk, door):  # noqa: F811
    async def scenario(page, model):
        page.send({"type": "session_hello", "session_id": "sid-lanes"})
        await _until(lambda: wh.explore_talk.browser_connections("sid-lanes"))
        door.pages.pop("her-page")
        pi, socket = await another_socket(page)
        try:
            pi.send(CAR_CLIP)
            await _until(lambda: _continuers(pi) and _continuers(page))
            assert "audio_response" not in _continuers(page)[0]
            await _until(lambda: model.started)
            model.finish("words of car", "to somebody")
            await _until(lambda: "car-1" in pi.closed())
        finally:
            pi.leave()
            await asyncio.wait_for(socket, 5)
        assert "words of car" not in str(page.frames) and "to somebody" not in str(page.frames)
        # The Talk panel shows them, from Hub's own list (GET /api/embodiment/car-door).
        shown = (await door.door.state())["lines"]
        assert [(line["who"], line["content"]) for line in shown] == [("unknown", "words of car"), ("orion", "to somebody")]
    talk.run(scenario)


def test_playback_and_the_quiet_work_without_her_thread(talk, door, monkeypatch):  # noqa: F811
    import scripts.explore_talk as et

    door.pages.clear()
    monkeypatch.setattr(et.clock, "_enabled", lambda: True)
    monkeypatch.setattr(et.clock, "_quiet_sec", lambda: 300.0)

    async def scenario(page, model):
        door.car_plays = False
        page.send(CAR_HELLO)
        await _until(lambda: page.closed() == [None])
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        model.finish("words of car", "The answer.")
        await _until(lambda: any(f.get("chunk_total") for f in page.frames) and "car-1" in page.closed())
        assert talk.voice.spoken == ["The answer."] and et.clock._timer is None
        assert not any(f.get("kind") == "tts_finished" for f in page.frames), "the car has not said that it is done"
        page.send(playback_done(next(f for f in page.frames if f.get("chunk_total"))))
        await _until(lambda: et.clock._timer is not None and any(f.get("kind") == "tts_finished" for f in page.frames))
        et.clock.detach_car_socket()
    talk.run(scenario)


@pytest.mark.parametrize("who", ["unknown", "just_me"])
def test_the_clocks_line_goes_to_whoever_is_there(talk, door, who):  # noqa: F811
    async def scenario(page, model):
        page.send(CAR_HELLO)
        await _until(lambda: page.closed() == [None])
        await door.choose(who=who)
        line = asyncio.create_task(wh.run_car_clock_line(
            connection_id=page.connection_id, session_id="car-lease-1", correlation_id="clock-1", lease_id="lease-1"))
        await _until(lambda: model.started)
        prompt = model.started[0]
        asked = model.asked[prompt]
        assert asked["at_the_door"].own_line is True and asked["session_id"] == "car-lease-1" and asked["utterance_origin"] is None
        assert hears(asked) == (None if who == "just_me" else UNKNOWN) and ("Juniper" in prompt) is (who == "just_me")
        model.finish(prompt, "What next?")
        assert await line == "What next?"
        await _until(lambda: talk.voice.spoken == ["What next?"])
    talk.run(scenario)


@pytest.mark.parametrize("change", ["unknown", "lease", "clip"])
def test_a_clock_line_for_her_alone_is_not_said_to_others(talk, door, change):  # noqa: F811
    async def scenario(page, model):
        page.send(CAR_HELLO)
        await _until(lambda: page.closed() == [None])
        await door.choose(who="just_me")
        line = asyncio.create_task(wh.run_car_clock_line(
            connection_id=page.connection_id, session_id="car-lease-1", correlation_id="clock-1", lease_id="lease-1"))
        await _until(lambda: model.started)
        if change == "unknown":
            await door.choose(who="unknown")
        elif change == "lease":
            door.lease = "lease-2"
        else:
            await door.door.message("x")
        model.finish(model.started[0], "PRIVATE")
        await line
        await _quiet()
        assert talk.voice.spoken == [] and [line["content"] for line in (await door.door.state())["unsaid"]] == ["PRIVATE"]
    talk.run(scenario)


# ---- Juniper's own paths, and who else may take them ------------------------------------------------------------------------

@pytest.mark.parametrize("fence", [True, False])
def test_her_message_is_delivered_durably_with_the_fence_on_too(durable, monkeypatch, fence):  # noqa: F811
    monkeypatch.setattr(wh.settings, "HUB_LISTENER_FENCE_ENABLED", fence, raising=False)

    async def scenario(page, world):
        page.send(_hers("hi"))
        await _until(lambda: world.briefs or world.live)
        assert world.briefs and not world.live
        await wh.cancel_turns_for_connection(page.connection_id, bus=None)
    durable(scenario)


def test_words_said_to_juniper_alone_are_delivered_durably(durable, on, monkeypatch):  # noqa: F811
    """A listener that is Juniper alone is her own turn, not a fenced one."""
    made = wh.LaneMessage.__init__

    def to_her_alone(self, *a, **kw):
        made(self, *a, **kw)
        self.listener = juniper_alone()
    monkeypatch.setattr(wh.LaneMessage, "__init__", to_her_alone)

    async def scenario(page, world):
        page.send(_hers("hi"))
        await _until(lambda: world.briefs or world.live)
        assert world.briefs and not world.live
        await wh.cancel_turns_for_connection(page.connection_id, bus=None)
    durable(scenario)


@pytest.mark.parametrize("sent", [ROOM, {**ROOM, "chat_profile": "social_room"}], ids=["platform_only", "whole"])
def test_a_relayed_room_is_not_hers_on_this_socket(durable, on, sent):  # noqa: F811
    async def scenario(page, world):
        page.send(_hers("hi", **sent))
        await _until(lambda: world.briefs or world.live)
        assert world.live and not world.briefs, "the durable path stores and answers as Juniper's"
    durable(scenario)


@pytest.mark.parametrize("mode", ["brain", "auto", "orion", "agent"])
def test_a_relayed_room_gets_the_full_turn_in_every_mode(hub, on, mode, monkeypatch):  # noqa: F811
    import scripts.pr_review_claim_chat as claims
    claimed = []

    async def claim(text, **_kw):
        claimed.append(text)
        return {"text": "Taken.", "ok": True}
    monkeypatch.setattr(claims, "handle_pr_review_claim_chat", claim)

    async def scenario(page, model):
        page.send(_msg("hers"))
        await _until(lambda: page.closed() == ["hers"])
        assert claimed == ["hers"]
        page.send(_msg("review PR 12", mode=mode, **ROOM))
        await _until(lambda: model.started)
        assert claimed == ["hers"], "a guest claims nothing"
        assert hears(model.asked["review PR 12"]) == UNKNOWN and _lines(model.saw["review PR 12"]) == [("user", "review PR 12")]
        assert model.asked["review PR 12"]["payload"]["mode"] in ("orion", "agent")
    hub(scenario)


def test_a_relayed_room_brings_no_words_of_others_in_her_name(hub, on, monkeypatch):  # noqa: F811
    from test_carried_words import PAGE

    monkeypatch.setattr(wh.settings, "HUB_CARRIED_WORDS_ENABLED", True, raising=False)

    async def ready(_settings):
        return True
    monkeypatch.setattr(wh.carried_words, "governor_reads_them", ready)

    async def scenario(page, model):
        page.send(_msg("look at this", carried=PAGE, **ROOM))
        await _until(lambda: any("Only a message to Orion" in str(f.get("error")) for f in page.frames))
        assert model.started == []
        page.send(_msg("look at this too", carried=PAGE))
        await _until(lambda: model.started == ["look at this too"])    # hers, as ever
    hub(scenario)


def test_without_the_full_turn_somebody_else_is_refused(hub, on, monkeypatch):  # noqa: F811
    monkeypatch.setattr(wh.settings, "ORION_UNIFIED_TURN_ENABLED", False, raising=False)
    asked = []
    monkeypatch.setattr(hub.main, "cortex_client", SimpleNamespace(chat=lambda *a, **k: asked.append(a)), raising=False)

    async def scenario(page, model):
        page.send(_msg("hi", mode="brain", **ROOM))
        await _until(lambda: any("not Juniper" in str(f.get("error")) for f in page.frames))
        await _quiet()
        assert asked == [] and model.started == []
    hub(scenario)


# ---- the game page ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stated,listener,origin", [
    ("juniper", None, "juniper"), ("guest", UNKNOWN, None), (None, None, None)])
@pytest.mark.parametrize("fence", [True, False])
def test_the_game_page_is_fenced_only_for_a_stated_guest(hub, monkeypatch, stated, listener, origin, fence):  # noqa: F811
    import scripts.retro_sitting as sitting

    monkeypatch.setattr(wh.settings, "HUB_LISTENER_FENCE_ENABLED", fence, raising=False)

    async def read(_redis):
        return {"player_stated": stated} if stated else {}
    monkeypatch.setattr(sitting, "read_sitting", read)
    monkeypatch.setattr(hub.main, "bus", SimpleNamespace(redis=object(), enabled=False), raising=False)

    async def scenario(page, model):
        page.send(_msg("hers", no_write=True))
        await _until(lambda: "hers" in model.started)
        model.finish("hers", "ok")
        await _until(lambda: page.closed() == ["hers"])
        page.send(_msg("nice jump", **GAME))
        await _until(lambda: len(model.started) == 2)
        text = model.started[1]
        asked = model.asked[text]
        assert asked["utterance_origin"] == origin
        if fence:
            assert hears(asked) == listener
        else:
            assert asked["listener"] is None
        fenced = fence and listener is not None
        assert ("hers" in [c for _r, c in _lines(model.saw[text])]) is not fenced, "nothing is lost for anybody who is not a stated guest"
    hub(scenario)
