"""Hub's camera button: "off" is only said once the camera was let go."""

from __future__ import annotations

import asyncio
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from test_eye_state import BRIGHT, ROOT, _service, retina_main

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.registry import resolve
from orion.vision import camera_switch


def _ask(action: str, stream: str = "carbon", late: float = 12) -> BaseEnvelope:
    return BaseEnvelope(
        kind=camera_switch.REQUEST_KIND, source=ServiceRef(name="orion-hub"), reply_to="orion:retina:camera_switch:reply:t",
        payload={"target_stream_id": stream, "action": action,
                 "expires_at": (datetime.now(timezone.utc) + timedelta(seconds=late)).isoformat()},
    )


def _record_replies(svc) -> list:
    sent: list = []

    async def publish(channel, env):
        sent.append((channel, env))

    svc.bus.publish = publish
    return sent


def test_off_lets_the_camera_go_before_it_answers_and_on_brings_it_back(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)

    async def go():
        assert await svc.capture_once() is True
        off = await svc.switch_camera("off")
        assert (off.ok, off.paused, off.eye_state) == (True, True, "paused")
        assert svc.source.open is False, "a video call could not open the camera"
        assert await svc.capture_once() is False
        status = await svc.switch_camera("status")
        assert (status.ok, status.paused) == (True, True)
        on = await svc.switch_camera("on")
        assert (on.ok, on.paused) == (True, False)
        assert await svc.capture_once() is True
        assert (await svc.switch_camera("on")).ok is True  # already on

    asyncio.run(go())


def test_the_switch_file_can_be_removed_by_her_own_script(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    asyncio.run(svc.switch_camera("off"))
    assert stat.S_IMODE((tmp_path / "paused").stat().st_mode) == 0o666


def test_off_during_a_recording_is_not_confirmed_but_still_lands(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    monkeypatch.setattr(retina_main, "SWITCH_LOCK_WAIT_SEC", 0.05)

    async def go():
        async with svc.pause_device():
            result = await svc.switch_camera("off")
        assert (result.ok, result.error_code) == (False, "not_confirmed")
        await svc.capture_once()
        assert svc.source.open is False

    asyncio.run(go())


def test_paused_does_not_outlive_the_pause(tmp_path, monkeypatch):
    """Off, on, then off again while the camera opens: the old "paused" is not proof that it is closed."""
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    monkeypatch.setattr(retina_main, "SWITCH_LOCK_WAIT_SEC", 0.05)
    seen = []
    read = svc.source.read

    async def slow_open():
        (tmp_path / "paused").touch()
        seen.append(await svc.switch_camera("status"))
        return await read()

    async def go():
        await svc.switch_camera("off")
        await svc.switch_camera("on")
        svc.source.read = slow_open
        await svc.capture_once()
        (tmp_path / "paused").unlink()
        svc.metrics.eye_state = "paused"
        async with svc.pause_device():  # a clip starts
            seen.append(await svc.switch_camera("off"))

    asyncio.run(go())
    assert [(r.paused, r.eye_state) for r in seen] == [(True, "no_frame"), (True, "no_frame")]


def test_a_request_that_arrives_late_does_nothing(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    sent = _record_replies(svc)
    asyncio.run(svc.switch_camera("off"))
    asyncio.run(svc._handle_switch_request(_ask("on", late=-1)))
    ((_, env),) = sent
    payload = env.payload if isinstance(env.payload, dict) else env.payload.model_dump()
    assert (payload["ok"], payload["error_code"]) == (False, "expired")
    assert (tmp_path / "paused").exists()


def test_every_answer_lists_the_presses_that_were_carried_out(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    sent = _record_replies(svc)
    asks = [_ask("off"), _ask("off"), _ask("on", late=-1), _ask("status")]
    for ask in asks:
        asyncio.run(svc._handle_switch_request(ask))
    last = sent[-1][1].payload
    last = last if isinstance(last, dict) else last.model_dump()
    assert last["taken"] == {str(asks[0].correlation_id): True, str(asks[1].correlation_id): False}
    assert last["laptop_time"]


def test_a_folder_that_cannot_be_written_is_a_failure_not_an_off(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    svc.settings.RETINA_PAUSE_FILE = str(tmp_path / "missing" / "paused")
    result = asyncio.run(svc.switch_camera("off"))
    assert (result.ok, result.paused, result.error_code) == (False, False, "switch_not_writable")


def test_only_the_named_camera_answers(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    sent = _record_replies(svc)
    asyncio.run(svc._handle_switch_request(_ask("off", "cam0")))
    assert sent == [] and not (tmp_path / "paused").exists()
    asyncio.run(svc._handle_switch_request(_ask("off")))
    ((channel, env),) = sent
    assert channel == "orion:retina:camera_switch:reply:t" and env.kind == camera_switch.RESULT_KIND
    payload = env.payload if isinstance(env.payload, dict) else env.payload.model_dump()
    assert payload["ok"] is True and payload["paused"] is True


def test_the_contract_is_registered_and_the_folder_is_writable():
    for name in ("RetinaCameraSwitchRequestPayload", "RetinaCameraSwitchResultPayload"):
        assert resolve(name).__name__ == name
    names = {c["name"] for c in yaml.safe_load((ROOT.parents[1] / "orion/bus/channels.yaml").read_text())["channels"]}
    assert camera_switch.REQUEST_CHANNEL in names and f"{camera_switch.REPLY_PREFIX}:*" in names
    compose = yaml.safe_load((Path(ROOT) / "docker-compose.yml").read_text())
    (mount,) = [v for v in compose["services"]["orion-vision-retina"]["volumes"] if "/var/lib/orion-camera-switch" in v]
    assert not mount.endswith(":ro")
