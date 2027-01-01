"""Explore-talk Pi client tests (spec 2026-12-11). No network, no ALSA.

The rules these pin: the switch gates everything; the claim carries the lease
as a separate field and NO session_id; audio_response frames go to the play
path and nothing else does; playback success is reported as "submitted", and
this module never claims sound was heard (issue #5031's UNVERIFIED line).
"""
from __future__ import annotations

import asyncio
import json
import time

from app.talk_client import TalkClient, pump_replies, talk_enabled


def test_switch_off_by_default(monkeypatch):
    monkeypatch.delenv("ORION_BODY_TALK_ENABLED", raising=False)
    assert talk_enabled() is False
    monkeypatch.setenv("ORION_BODY_TALK_ENABLED", "true")
    assert talk_enabled() is True


def test_run_forever_never_connects_while_off(monkeypatch):
    monkeypatch.delenv("ORION_BODY_TALK_ENABLED", raising=False)
    monkeypatch.setenv("ORION_BODY_HUB_WS_URL", "ws://hub.invalid/ws")
    attempts = []

    def _capture():
        attempts.append(1)
        return None

    client = TalkClient(lease_id_provider=lambda: "lease-1", capture_fn=_capture)

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(client.run_forever(stop))
        await asyncio.sleep(0.2)
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(_main())
    assert attempts == []   # mic never opened while off


def test_hello_claim_carries_lease_and_no_session_id(monkeypatch):
    """The Pi sends no session_id: Hub fills her open browser thread and the
    lease id is a separate field, never the chat thread."""
    sent: list[dict] = []

    class _WS:
        # websockets.connect(...) is awaited AND used as an async context
        # manager; the fake supports both shapes like the real object.
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def send(self, raw):
            sent.append(json.loads(raw))

        async def recv(self):
            await asyncio.sleep(3600)

    ws = _WS()

    def _connect(url, **kw):
        return ws

    import sys, types

    fake = types.ModuleType("websockets")
    fake.connect = _connect
    monkeypatch.setitem(sys.modules, "websockets", fake)
    monkeypatch.setenv("ORION_BODY_TALK_ENABLED", "true")

    captured = {"n": 0}

    def _capture():
        captured["n"] += 1
        if captured["n"] == 1:
            return "AAAA"   # one clip, then stop the loop
        raise _StopLoop()

    class _StopLoop(Exception):
        pass

    client = TalkClient(
        ws_url="ws://hub.invalid/ws",
        lease_id_provider=lambda: "lease-9",
        capture_fn=_capture,
        capture_ended_fn=lambda: time.monotonic() - 2.0,
    )

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(client._run_once(stop))
        await asyncio.sleep(0.2)
        stop.set()
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except (_StopLoop, asyncio.TimeoutError):
            pass

    asyncio.run(_main())
    hello = sent[0]
    assert hello["audio_origin"] == "car"
    assert hello["car_lease_id"] == "lease-9"
    assert "session_id" not in hello
    clip = sent[1]
    assert clip["audio"] == "AAAA"
    assert clip["audio_origin"] == "car"
    assert 2000 <= clip["speech_ended_ms_ago"] < 4000, "her speech ended before this send, and Hub is told when"
    assert "mode" not in clip, "which lane answers is Hub's to say"
    assert "session_id" not in clip


def test_audio_response_plays_and_other_frames_do_not():
    played: list[str] = []

    class _WS:
        def __init__(self, frames):
            self._frames = list(frames)
            self.sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        async def recv(self):
            if not self._frames:
                await asyncio.sleep(3600)
            return json.dumps(self._frames.pop(0))

    ws = _WS([
        {"state": "processing"},
        {"audio_response": "QUFB", "tts_source_text": "hi"},
        {"llm_response": "hi"},
    ])

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(
            pump_replies(ws, lambda b64: played.append(b64), stop)
        )
        await asyncio.sleep(0.2)
        stop.set()
        task.cancel()

    asyncio.run(_main())
    assert played == ["QUFB"]   # only the audio frame reached the speaker path
    assert ws.sent == [{"type": "playback_done", "audio_origin": "car", "ok": True}]


def test_playback_report_echoes_chunk_position():
    """Hub decides "did she hear the whole line" from per-chunk reports, so
    the report must say WHICH chunk it covers. Hub puts chunk_index /
    chunk_total on the audio frame; the client echoes both back."""

    class _WS:
        def __init__(self):
            self.sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        async def recv(self):
            return json.dumps({
                "audio_response": "QUFB", "correlation_id": "corr-9",
                "chunk_index": 1, "chunk_total": 3,
            })

    ws = _WS()

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(
            pump_replies(ws, lambda b64: None, stop)
        )
        await asyncio.sleep(0.2)
        stop.set()
        task.cancel()

    asyncio.run(_main())
    assert ws.sent[0] == {
        "type": "playback_done", "audio_origin": "car", "ok": True,
        "correlation_id": "corr-9", "chunk_index": 1, "chunk_total": 3,
    }


def test_playback_failure_is_logged_not_raised():
    class _WS:
        def __init__(self):
            self.sent = []
            self.read = False

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        async def recv(self):
            if self.read:  # one frame: the client reads on while a clip plays
                await asyncio.sleep(3600)
            self.read = True
            return json.dumps({"audio_response": "QUFB", "correlation_id": "corr-1"})

    def _boom(_b64):
        raise RuntimeError("aplay exit 1")

    ws = _WS()

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(pump_replies(ws, _boom, stop))
        await asyncio.sleep(0.2)
        stop.set()
        task.cancel()

    asyncio.run(_main())   # must not raise; the outer loop keeps the socket
    assert ws.sent == [{
        "type": "playback_done", "audio_origin": "car", "ok": False, "correlation_id": "corr-1",
    }]


# --------------------------------------------------------------------------
# review round 1 (PR #5093): a card number is enumeration order, not identity.
# The play path must refuse a number that no longer names a USB playback card
# and stamp the device it used on the report.
# --------------------------------------------------------------------------


def _fake_asound(tmp_path):
    """A /host/proc/asound tree: card 1 = C920 (capture), card 4 = Jieli
    (playback). The Pi jack/HDMI have no stream0, so they are not here."""
    c1 = tmp_path / "card1"
    c1.mkdir()
    (c1 / "stream0").write_text(
        "C920 (USB Audio) at usb-0000:01:00.0-1.2, Full Speed USB\nCapture:\n"
    )
    c4 = tmp_path / "card4"
    c4.mkdir()
    (c4 / "stream0").write_text(
        "Jieli USB Audio at usb-0000:01:00.0-1.4, Full Speed USB\nPlayback:\n"
    )
    return tmp_path


def test_resolve_play_card_accepts_a_real_playback_card(tmp_path):
    from app.talk_client import _resolve_play_card

    root = _fake_asound(tmp_path)
    got = _resolve_play_card("4", {"ORION_BODY_PROC_ASOUND": str(root)})
    assert got.startswith("card4 (Jieli")


def test_resolve_play_card_refuses_a_moved_or_absent_number(tmp_path):
    """After a replug the number may name the mic, the jack, or nothing.
    Playing there and exiting 0 would write playback_line_complete for sound
    nobody could hear — so it raises instead."""
    from app.talk_client import _resolve_play_card

    root = _fake_asound(tmp_path)
    # card 1 is capture-only (the mic): not a playback card.
    try:
        _resolve_play_card("1", {"ORION_BODY_PROC_ASOUND": str(root)})
        assert False, "capture-only card must not pass"
    except RuntimeError as exc:
        assert "not a USB playback card" in str(exc)
    # card 9 does not exist at all.
    try:
        _resolve_play_card("9", {"ORION_BODY_PROC_ASOUND": str(root)})
        assert False, "absent card must not pass"
    except RuntimeError as exc:
        assert "playback cards seen" in str(exc)


def test_resolve_play_card_refuses_when_the_check_is_unreadable(tmp_path):
    from app.talk_client import _resolve_play_card

    try:
        _resolve_play_card("4", {"ORION_BODY_PROC_ASOUND": str(tmp_path / "gone")})
        assert False, "an unreadable check must not pass"
    except RuntimeError as exc:
        assert "unreadable" in str(exc)


def test_playback_report_stamps_the_device_used():
    """Hub's playback_line_complete row must name the ALSA device that
    accepted the bytes, so a moved card number is visible in the tick log."""

    class _WS:
        def __init__(self):
            self.sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        async def recv(self):
            return json.dumps({"audio_response": "QUFB", "correlation_id": "corr-7"})

    ws = _WS()

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(
            pump_replies(ws, lambda b64: "card4 (Jieli USB Audio)", stop)
        )
        await asyncio.sleep(0.2)
        stop.set()
        task.cancel()

    asyncio.run(_main())
    assert ws.sent[0] == {
        "type": "playback_done", "audio_origin": "car", "ok": True,
        "correlation_id": "corr-7", "device": "card4 (Jieli USB Audio)",
    }


# --------------------------------------------------------------------------
# review round 2 (PR #5093): an unset card key must refuse outright (no
# alsa-default fallthrough) -- the key lives only in .env, env_file is
# optional, and the old empty-value path played to ALSA's default, exited 0,
# and let Hub write accepted rows for sound nobody in the car can hear.
# --------------------------------------------------------------------------


def test_aplay_refuses_an_unset_card_key(monkeypatch, tmp_path):
    from app.talk_client import _aplay_b64

    monkeypatch.delenv("ORION_BODY_AUDIO_CARD", raising=False)
    monkeypatch.setenv("ORION_BODY_PROC_ASOUND", str(tmp_path))
    try:
        _aplay_b64("QUFB")
        assert False, "an unset card must refuse, not play to the default"
    except RuntimeError as exc:
        assert "unset" in str(exc)


def test_aplay_names_the_measured_device_and_refuses_a_moved_card(monkeypatch, tmp_path):
    """Set + valid: returns the device string aplay ran on. Set + moved:
    raises (the round-1 check still bites through the new code path)."""
    from app.talk_client import _aplay_b64

    root = _fake_asound(tmp_path)
    monkeypatch.setenv("ORION_BODY_PROC_ASOUND", str(root))
    monkeypatch.setenv("ORION_BODY_AUDIO_CARD", "9")  # absent after a replug
    try:
        _aplay_b64("QUFB")
        assert False, "a moved card number must raise"
    except RuntimeError as exc:
        assert "not a USB playback card" in str(exc)

    monkeypatch.setenv("ORION_BODY_AUDIO_CARD", "4")
    ran = {}

    class _P:
        returncode = 0

        def __init__(self, args, **kw):
            ran["args"] = list(args)

        def communicate(self, data, timeout):
            ran["data"] = data

    monkeypatch.setattr("app.talk_client.subprocess.Popen", _P)
    device = _aplay_b64("QUFB")
    assert device.startswith("card4 (Jieli")
    assert ran["args"][:2] == ["aplay", "-q"]
    assert "plughw:4,0" in ran["args"] and ran["data"] == b"AAA"


def test_aplay_is_cut_off_when_the_mic_opens(monkeypatch, tmp_path):
    """A real process stands in for aplay: it takes the clip and sounds for 5 s."""
    import time as _time
    import threading

    from app import talk_client

    monkeypatch.setenv("ORION_BODY_PROC_ASOUND", str(_fake_asound(tmp_path)))
    monkeypatch.setenv("ORION_BODY_AUDIO_CARD", "4")
    fake = tmp_path / "bin" / "aplay"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\ncat > /dev/null\nexec sleep 5\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:/usr/bin:/bin")
    monkeypatch.setattr(talk_client, "MIC_LOCK", str(tmp_path / "mic.lock"))
    threading.Timer(0.3, talk_client.mic_open.set).start()
    began = _time.monotonic()
    try:
        _aplay = talk_client._aplay_b64
        try:
            _aplay("QUFB" * 100_000)
            assert False, "it played to its end, into her clip"
        except talk_client.CutOff:
            assert _time.monotonic() - began < 2
    finally:
        talk_client.mic_open.clear()


def test_a_socket_that_hub_closed_is_opened_again(monkeypatch):
    """The clock-only client never sends a clip, so nothing but the reader sees that Hub is gone."""
    import sys
    import types

    opened = []

    class _WS:
        async def __aenter__(self):
            opened.append(1)
            return self

        async def __aexit__(self, *exc):
            return False

        async def send(self, raw): ...

        async def recv(self):
            raise OSError("gone")

    fake = types.ModuleType("websockets")
    fake.connect = lambda url, **kw: _WS()
    monkeypatch.setitem(sys.modules, "websockets", fake)
    client = TalkClient(ws_url="ws://hub.invalid/ws", lease_id_provider=lambda: "l", capture_fn=lambda: None)

    async def _main():
        try:
            await asyncio.wait_for(client._run_once(asyncio.Event()), 3)
        except ConnectionError:
            return True
    assert asyncio.run(_main()) and opened == [1]


# --------------------------------------------------------------------------
# review round 3 (PR #5093) Q4: the card that CAPTURED a clip must reach Hub
# durably. The resolved device string from _spawn_arecord rides the clip
# upload as client_audio_meta.capture_device; Hub writes a durable row.
# --------------------------------------------------------------------------


def test_clip_upload_carries_capture_meta(monkeypatch):
    sent: list[dict] = []

    class _WS:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def send(self, raw):
            sent.append(json.loads(raw))

        async def recv(self):
            await asyncio.sleep(3600)

    def _connect(url, **kw):
        return _WS()

    import sys, types

    fake = types.ModuleType("websockets")
    fake.connect = _connect
    monkeypatch.setitem(sys.modules, "websockets", fake)
    monkeypatch.setenv("ORION_BODY_TALK_ENABLED", "true")

    captured = {"n": 0}

    def _capture():
        captured["n"] += 1
        if captured["n"] == 1:
            return "AAAA"
        raise _StopLoop()

    class _StopLoop(Exception):
        pass

    client = TalkClient(
        ws_url="ws://hub.invalid/ws",
        lease_id_provider=lambda: "lease-9",
        capture_fn=_capture,
        capture_meta_fn=lambda: {"capture_device": "card1 (C920)"},
    )

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(client._run_once(stop))
        await asyncio.sleep(0.2)
        stop.set()
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except (_StopLoop, asyncio.TimeoutError):
            pass

    asyncio.run(_main())
    clip = sent[1]
    assert clip["client_audio_meta"] == {"capture_device": "card1 (C920)"}


def test_clip_upload_without_meta_fn_is_unchanged(monkeypatch):
    """A client with no capture_meta_fn (the clock-only lane never records):
    the upload shape is exactly as before -- no empty meta key."""
    sent: list[dict] = []

    class _WS:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def send(self, raw):
            sent.append(json.loads(raw))

        async def recv(self):
            await asyncio.sleep(3600)

    def _connect(url, **kw):
        return _WS()

    import sys, types

    fake = types.ModuleType("websockets")
    fake.connect = _connect
    monkeypatch.setitem(sys.modules, "websockets", fake)
    monkeypatch.setenv("ORION_BODY_TALK_ENABLED", "true")

    captured = {"n": 0}

    def _capture():
        captured["n"] += 1
        if captured["n"] == 1:
            return "AAAA"
        raise _StopLoop()

    class _StopLoop(Exception):
        pass

    client = TalkClient(
        ws_url="ws://hub.invalid/ws",
        lease_id_provider=lambda: "lease-9",
        capture_fn=_capture,
    )

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(client._run_once(stop))
        await asyncio.sleep(0.2)
        stop.set()
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except (_StopLoop, asyncio.TimeoutError):
            pass

    asyncio.run(_main())
    clip = sent[1]
    assert "client_audio_meta" not in clip


def test_capture_meta_fn_failure_does_not_eat_the_clip(monkeypatch):
    """A stamping bug must never cost Juniper her clip."""
    sent: list[dict] = []

    class _WS:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def send(self, raw):
            sent.append(json.loads(raw))

        async def recv(self):
            await asyncio.sleep(3600)

    def _connect(url, **kw):
        return _WS()

    import sys, types

    fake = types.ModuleType("websockets")
    fake.connect = _connect
    monkeypatch.setitem(sys.modules, "websockets", fake)
    monkeypatch.setenv("ORION_BODY_TALK_ENABLED", "true")

    captured = {"n": 0}

    def _capture():
        captured["n"] += 1
        if captured["n"] == 1:
            return "AAAA"
        raise _StopLoop()

    class _StopLoop(Exception):
        pass

    def _boom():
        raise RuntimeError("stamper exploded")

    client = TalkClient(
        ws_url="ws://hub.invalid/ws",
        lease_id_provider=lambda: "lease-9",
        capture_fn=_capture,
        capture_meta_fn=_boom,
    )

    async def _main():
        stop = asyncio.Event()
        task = asyncio.create_task(client._run_once(stop))
        await asyncio.sleep(0.2)
        stop.set()
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except (_StopLoop, asyncio.TimeoutError):
            pass

    asyncio.run(_main())
    clip = sent[1]
    assert clip["audio"] == "AAAA"
    assert "client_audio_meta" not in clip


def _pump(frames, *, clip_sec=0.0, gaps=None):
    """Feed frames to the client, each after its gap. Returns (what it played, what it reported)."""
    import time as _time

    played, sent = [], []

    class _WS:
        def __init__(self):
            self.left = list(zip(gaps or [0.0] * len(frames), frames))

        async def send(self, raw):
            sent.append(json.loads(raw))

        async def recv(self):
            if not self.left:
                await asyncio.sleep(3600)
            gap, frame = self.left.pop(0)
            await asyncio.sleep(gap)
            return json.dumps(frame)

    def _play(b64):
        _time.sleep(clip_sec)
        played.append(b64)

    async def _main():
        task = asyncio.create_task(pump_replies(_WS(), _play, asyncio.Event()))
        for _ in range(300):
            await asyncio.sleep(0.01)
            if len(sent) == len(frames):
                break
        task.cancel()

    asyncio.run(_main())
    return played, sent


def _heard(cid="continuer-1", within=3):
    return {"kind": "continuer", "audio_response": "HEARD", "correlation_id": cid, "play_within_sec": within}


def _reply(corr="corr-1"):
    return {"audio_response": "REPLY", "correlation_id": corr, "chunk_index": 0, "chunk_total": 1}


def test_a_continuer_alone_is_played_and_reported_under_its_own_id():
    played, sent = _pump([_heard()])
    assert played == ["HEARD"]
    assert sent == [{"type": "playback_done", "audio_origin": "car", "ok": True, "correlation_id": "continuer-1"}]


def test_a_continuer_behind_a_playing_reply_is_dropped_when_the_next_part_is_here():
    played, sent = _pump([_reply("a"), _heard(), _reply("b")], clip_sec=0.1, gaps=[0, 0.02, 0.02])
    assert played == ["REPLY", "REPLY"]
    assert [(r["correlation_id"], r["ok"], r.get("reason")) for r in sent] == [
        ("a", True, None), ("continuer-1", False, "newer_clip"), ("b", True, None)]


def test_a_continuer_that_waited_too_long_is_dropped_and_a_reply_never_is():
    played, sent = _pump([_reply("a"), _heard(within=0.05)], clip_sec=0.2, gaps=[0, 0.02])
    assert played == ["REPLY"] and sent[1]["reason"] == "late"
    played, _ = _pump([_reply("a"), _reply("b")], clip_sec=0.1)
    assert played == ["REPLY", "REPLY"]


def test_a_continuer_does_not_sound_into_her_next_clip():
    from app import cli
    from app.talk_client import mic_open

    seen = []

    class _Proc:
        returncode = 0

        def terminate(self): ...
        def communicate(self, timeout=None):
            return b"", b""

    def keys(_n=iter(["\n", "\n"])):
        seen.append(mic_open.is_set())
        return next(_n)

    cli._capture_loop(5, stop_check=lambda: False, read_key=keys, spawn=_Proc, clock=lambda: 0.0)
    assert seen == [False, True] and not mic_open.is_set(), "open only while arecord runs"
    import threading

    mic_open.set()
    threading.Timer(0.3, mic_open.clear).start()
    played, sent = _pump([_heard(), _reply()])
    assert played == ["REPLY"] and sent[0]["reason"] == "mic_open", "the reply came once she had finished"


def _aside(kind="ack", index=0, total=1, corr="quick-1"):
    return {"aside": kind, "audio_response": f"LINE{index}", "correlation_id": corr, "chunk_index": index, "chunk_total": total}


def test_a_quick_line_is_played_whole_and_never_into_her_next_clip():
    import threading

    from app.talk_client import mic_open

    assert _pump([_aside(index=0, total=2), _aside(index=1, total=2)], clip_sec=0.05)[0] == ["LINE0", "LINE1"]
    mic_open.set()
    threading.Timer(0.3, mic_open.clear).start()
    played, sent = _pump([_aside(index=0, total=2), _reply(), _aside(index=1, total=2)])
    assert played == ["REPLY"] and [r.get("reason") for r in sent] == ["mic_open", None, "part_left_out"]


def test_a_quick_line_cut_by_the_talk_button_is_not_played_again(monkeypatch):
    from app import talk_client

    tries = []

    def cut(b64):
        tries.append(b64)
        raise talk_client.CutOff()

    async def _main():
        sent = []

        class _WS:
            async def send(self, raw):
                sent.append(json.loads(raw))

        player = talk_client._Player(_WS(), cut, None)
        await asyncio.wait_for(player._clip(_aside("mutter"), __import__("time").monotonic()), 2)
        return sent

    (report,) = asyncio.run(_main())
    assert tries == ["LINE0"] and report["reason"] == "mic_open"


def _part(index, total=3, corr="corr-1", **more):
    return {"audio_response": f"PART{index}", "correlation_id": corr, "chunk_index": index, "chunk_total": total, **more}


DROP = {"kind": "tts_drop", "correlation_id": "corr-1"}


def _reports(frames, *, clip_sec, gaps, count, press_at=None):
    """Like _pump, with fewer reports than frames, and a clip that stops as aplay does. Returns (what began, what ended, reports, what the
    client was told of each reply)."""
    import threading

    from app import talk_client

    began, ended, sent, told = [], [], [], []

    class _WS:
        left = list(zip(gaps, frames))

        async def send(self, raw):
            sent.append(json.loads(raw))

        async def recv(self):
            if not self.left:
                await asyncio.sleep(3600)
            gap, frame = self.left.pop(0)
            await asyncio.sleep(gap)
            return json.dumps(frame)

    def _play(b64):
        began.append(b64)
        until = time.monotonic() + clip_sec
        while time.monotonic() < until:
            if talk_client.mic_open.is_set() or talk_client._silence.is_set():
                raise talk_client.CutOff()
            time.sleep(0.01)
        ended.append(b64)

    async def _main():
        task = asyncio.create_task(pump_replies(_WS(), _play, asyncio.Event(), on_played=lambda msg, ok: told.append((msg.get("audio_response"), ok))))
        for _ in range(300):
            await asyncio.sleep(0.01)
            if len(sent) >= count:
                break
        await asyncio.sleep(0.1)
        task.cancel()

    if press_at is not None:
        threading.Timer(press_at, talk_client.mic_open.set).start()
        threading.Timer(press_at + 0.2, talk_client.mic_open.clear).start()
    try:
        asyncio.run(_main())
    finally:
        talk_client.mic_open.clear()
    return began, ended, sent, told


def test_a_reply_that_hub_drops_stops_and_its_parts_that_wait_are_not_heard():
    began, ended, sent, told = _reports([_part(0), _part(1), DROP, _part(2), _reply("corr-2")], clip_sec=0.3, gaps=[0, 0, 0.1, 0, 0], count=4)
    assert began == ["PART0", "REPLY"] and ended == ["REPLY"], "the next answer is heard as usual"
    assert [(r["correlation_id"], r["ok"], r.get("reason")) for r in sent] == [
        ("corr-1", False, "dropped"), ("corr-1", False, "dropped"), ("corr-1", False, "dropped"), ("corr-2", True, None)]
    assert told == [(None, True)] * 3 + [("REPLY", True)], "a dropped part is no fault of the speaker, and was not played to its end"


def test_a_part_for_juniper_alone_ends_when_somebody_presses_talk():
    """Who speaks next can be somebody else. The part before it, cut in the same way, plays again when it may be heard by anybody."""
    began, ended, sent, _ = _reports([_part(0, ends_if_cut=True), _part(1, ends_if_cut=True)], clip_sec=0.3, gaps=[0, 0], count=2, press_at=0.1)
    assert (began, ended) == (["PART0"], []) and [r.get("reason") for r in sent] == ["dropped", "dropped"]
    began, ended, sent, _ = _reports([_part(0, total=1)], clip_sec=0.3, gaps=[0], count=1, press_at=0.1)
    assert (began, ended) == (["PART0", "PART0"], ["PART0"]) and sent[0]["ok"] is True


def test_a_private_part_that_waits_for_her_clip_to_end_is_not_heard_after_it():
    from app.talk_client import mic_open

    mic_open.set()
    began, _, sent, _ = _reports([_part(0, ends_if_cut=True)], clip_sec=0.0, gaps=[0], count=1)
    assert began == [] and sent[0]["reason"] == "dropped"


def test_aplay_is_cut_off_when_hub_drops_the_reply(monkeypatch, tmp_path):
    import threading

    from app import talk_client

    monkeypatch.setenv("ORION_BODY_PROC_ASOUND", str(_fake_asound(tmp_path)))
    monkeypatch.setenv("ORION_BODY_AUDIO_CARD", "4")
    fake = tmp_path / "bin" / "aplay"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\ncat > /dev/null\nexec sleep 5\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:/usr/bin:/bin")
    monkeypatch.setattr(talk_client, "MIC_LOCK", str(tmp_path / "mic.lock"))
    threading.Timer(0.3, talk_client._silence.set).start()
    began = time.monotonic()
    try:
        talk_client._aplay_b64("QUFB" * 100_000)
        assert False, "it played to its end"
    except talk_client.CutOff:
        assert time.monotonic() - began < 2
    finally:
        talk_client._silence.clear()
