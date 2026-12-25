"""One question Prime asked a camera, answered from the newest picture (app/prime_look.py). The pictures are made-up bytes."""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import foveal_probe as fp
from app.prime_look import PrimeLooker
from orion.core.bus.bus_schemas import ChatRequestPayload
from orion.schemas.prime_look import LOOK_PATH, PrimeLookAskV1

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
WHOLE = b"\xff\xd8" + b"red box on a shelf" + b"\xff\xd9"


class Bus:
    def __init__(self, text="ANSWER: A red box stands on the shelf.", *, finish="stop", wait=0.0, raises=None):
        self.text, self.finish, self.wait, self.raises, self.sent = text, finish, wait, raises, []
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=data)))

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, **_):
        self.sent.append((channel, envelope, timeout_sec))
        if self.raises:
            raise self.raises
        await asyncio.sleep(self.wait)
        return {"data": {"content": self.text, "raw": {"choices": [{"finish_reason": self.finish}]}}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    uploads = []
    monkeypatch.setattr(fp, "upload_frame_bytes", lambda data, **kw: uploads.append(data) or "a" * 64)

    def picture(stream="cam0", age=0.4, data=WHOLE):
        ms = int((NOW - timedelta(seconds=age)).timestamp() * 1000)
        (tmp_path / f"{stream}_{stream}_{ms}_{uuid.uuid4().hex[:8]}.jpg").write_bytes(data)
    s = SimpleNamespace(FOVEAL_FRAMES_DIR=str(tmp_path), FOVEAL_PERCEPT_STORE_URL="http://percepts", FOVEAL_PERCEPT_STORE_TOKEN="",
                        FOVEAL_PERCEPT_UPLOAD_TIMEOUT_SEC=5.0, PRIME_LOOK_LLM_ROUTE="prime", FOVEAL_LLM_ROUTE="chat", FOVEAL_HOST_TIMEOUT_SEC=60.0,
                        CHANNEL_LLM_REQUEST="orion:llm", CHANNEL_LLM_REPLY_PREFIX="orion:llm:reply", SERVICE_NAME="council", SERVICE_VERSION="t")
    return SimpleNamespace(picture=picture, uploads=uploads, looker=PrimeLooker(s, clock=lambda: NOW), s=s, dir=tmp_path)


def ask(camera="office", within=80.0, question="Is there a red box on the shelf?"):
    return PrimeLookAskV1(look_id="look_" + "a" * 16, camera=camera, question=question, asked_at=NOW, answer_within_sec=within)


def answer(world, bus, **kw):
    return asyncio.run(world.looker.answer(bus, ask(**kw)))


def test_the_newest_picture_and_the_question_go_to_the_chat_model_on_primes_route(world):
    world.picture(age=5, data=WHOLE + b"\x00")
    world.picture(age=0.4)
    world.picture("walkway", age=0.1, data=b"\xff\xd8other\xff\xd9")
    bus = Bus()
    got = answer(world, bus)
    assert got.status == "answered" and got.answer == "A red box stands on the shelf." and got.picture_at == NOW - timedelta(seconds=0.4)
    [(channel, env, timeout)] = bus.sent
    sent = ChatRequestPayload.model_validate(env.payload)
    assert channel == "orion:llm" and sent.route == "prime" and world.uploads == [WHOLE] and timeout <= 75
    assert sent.options["purpose"] == "prime_look" and sent.options["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent.options["gateway_pool_wait_sec"] <= 20 and sent.options["max_tokens"] == 220 and len(sent.attachments) == 1
    prompt = json.dumps(env.payload)
    assert "Is there a red box on the shelf?" in prompt and "Do not say or guess who a person is" in prompt


@pytest.mark.parametrize("frames, why", [
    ([], "no picture from this camera"), ([(31, WHOLE)], "31 seconds old"), ([(7200, WHOLE)], "120 minutes old"),
    ([(0.4, WHOLE[:-3]), (40, WHOLE)], "not whole"), ([(0.4, b"")], "not whole")])
def test_without_a_fresh_whole_picture_no_model_is_asked(world, frames, why):
    for age, data in frames:
        world.picture(age=age, data=data)
    bus = Bus()
    got = answer(world, bus)
    assert got.status == "no_picture" and why in got.reason and not bus.sent and not world.uploads


def test_a_half_written_newest_picture_gives_way_to_the_one_before(world):
    world.picture(age=0.1, data=WHOLE[:-4])
    world.picture(age=0.6)
    assert answer(world, Bus()).picture_at == NOW - timedelta(seconds=0.6)


def test_a_picture_dated_in_the_future_is_not_now(world):
    for ahead in (4, 60, 3600, 86400):
        world.picture(age=-ahead)
    bus = Bus()
    got = answer(world, bus)
    assert got.status == "no_picture" and "in the future" in got.reason and not bus.sent
    world.picture(age=0.6)              # behind four of them, and still found
    assert answer(world, bus).picture_at == NOW - timedelta(seconds=0.6)
    world.picture(age=-2)               # clocks differ a little
    assert answer(world, bus).picture_at == NOW + timedelta(seconds=2)


def test_a_folder_that_is_gone_is_said(world):
    world.s.FOVEAL_FRAMES_DIR = str(world.dir / "none")
    assert answer(world, Bus()).status == "no_picture"


@pytest.mark.parametrize("bus, status", [
    (Bus("CANNOT TELL: too dark."), "cannot_tell"), (Bus(""), "failed"), (Bus("  "), "failed"), (Bus("ANSWER: <answer>"), "failed"), (Bus("A red box."), "failed"),
    (Bus("ANSWER: A red box st", finish="length"), "failed"), (Bus("[Error: no seat on the pool]"), "failed"), (Bus(raises=TimeoutError()), "unknown"),
    (Bus(raises=RuntimeError("bus down")), "failed")])
def test_what_is_no_answer_is_never_called_one(world, bus, status):
    world.picture()
    got = answer(world, bus)
    assert got.status == status and bool(got.answer) == (status == "cannot_tell") and (got.answer or got.reason) and len(bus.sent) == 1


def test_a_store_that_can_not_take_the_picture_is_a_failure(world, monkeypatch):
    def broken(data, **kw):
        raise fp.PerceptUploadError("503")
    monkeypatch.setattr(fp, "upload_frame_bytes", broken)
    world.picture()
    bus = Bus()
    assert answer(world, bus).status == "failed" and not bus.sent


@pytest.mark.parametrize("camera", ["doorbell", "carbon", "laptop"])
def test_a_camera_without_pictures_here_is_refused(world, camera):
    assert answer(world, Bus(), camera=camera).status == "refused"


def test_it_answers_before_its_caller_gives_up_and_takes_one_look_at_a_time(world):
    world.picture()

    async def go():
        slow = Bus(wait=5)
        first = asyncio.create_task(world.looker.answer(slow, ask(within=6.0)))
        await asyncio.sleep(0.1)
        second = await world.looker.answer(Bus(), ask())
        got = await first
        third = await world.looker.answer(Bus(), ask())
        return got, second, third
    first, second, third = asyncio.run(go())
    assert first.status == "unknown" and second.status == "refused" and "another look" in second.reason and third.status == "answered"


def test_the_endpoint_is_there_and_reads_the_same_contract():
    from app import main

    assert LOOK_PATH in {r.path for r in main.app.routes}
    got = asyncio.run(main.prime_look(ask()))       # not started: no bus yet
    assert got.status == "failed" and "starting" in got.reason


def test_the_endpoint_is_not_there_while_the_switch_is_off(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main
    from app.settings import Settings

    assert Settings.model_fields["PRIME_LOOK_ENABLED"].default is False
    client, body = TestClient(main.app), ask().model_dump(mode="json")      # no ``with``: the service itself does not start
    monkeypatch.setattr(main.settings, "PRIME_LOOK_ENABLED", False)
    assert client.post(LOOK_PATH, json=body).status_code == 404
    monkeypatch.setattr(main.settings, "PRIME_LOOK_ENABLED", True)
    assert client.post(LOOK_PATH, json=body).json()["status"] == "failed"
