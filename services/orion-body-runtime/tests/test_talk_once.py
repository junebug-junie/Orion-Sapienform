"""One press of Talk (app/talk_once.py): the answer reaches the speaker however long the turn takes, and only then does the
Pi stop listening. The fake Hub sends the frames that orion-hub's tests/test_voice_continuer.py pins on the real one."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

from app import talk_client, talk_once
from app.talk_client import mic_open

READY = {"type": "connection_ready", "longest_turn_sec": 9820.0}
HELLO_DONE = {"kind": "turn_closed", "client_turn_id": None, "correlation_id": None, "stopped": False}
HEARD = {"kind": "continuer", "audio_response": "HEARD", "correlation_id": "continuer-1", "turn_correlation_id": "t1",
         "chunk_index": 0, "chunk_total": 1}
NO_THREAD = {"error": "No open browser thread; the car cannot start a turn.", "state": "idle"}
PENDING = {"kind": "tts_pending", "correlation_id": "t1"}
FINISHED = {"kind": "tts_finished", "correlation_id": "t1"}


def _transcript():
    return {"transcript": "her words", "client_turn_id": "MINE"}


def _closed(**over):
    return {"kind": "turn_closed", "client_turn_id": "MINE", "correlation_id": "t1", "stopped": False, **over}


def _part(i, n, corr="t1", sound=None):
    return {"audio_response": sound or f"{corr}-{i}", "correlation_id": corr, "chunk_index": i, "chunk_total": n}


class _Hub:
    """Sends its script once the clip is there. An item may be a frame, a function to call, or an exception to raise."""

    def __init__(self, *script):
        self.script, self.got, self.open = list(script), [], False
        self._clip = asyncio.Event()

    def __call__(self, url, **_kw):
        return self

    async def __aenter__(self):
        self.open = True
        return self

    async def __aexit__(self, *exc):
        self.open = False

    async def send(self, raw):
        self.got.append(json.loads(raw))
        if "audio" in self.got[-1]:
            self._clip.set()

    async def recv(self):
        await self._clip.wait()
        while self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            if callable(item):
                item()
                await asyncio.sleep(0.02)
                continue
            mine = next(m["client_turn_id"] for m in self.got if "audio" in m)
            return json.dumps({k: mine if v == "MINE" else v for k, v in item.items()})
        await asyncio.sleep(3600)

    @property
    def reports(self):
        return [(m.get("correlation_id"), m["ok"], m.get("reason")) for m in self.got if m.get("type") == "playback_done"]


@pytest.fixture(autouse=True)
def _own_speaker(monkeypatch, tmp_path):
    monkeypatch.setattr(talk_client, "SPEAKER_LOCK", str(tmp_path / "speaker.lock"))
    monkeypatch.setattr(talk_client, "MIC_LOCK", str(tmp_path / "mic.lock"))
    monkeypatch.setattr(talk_client, "_SPEAKER_LOOK_S", 0.005)
    monkeypatch.setattr(talk_once, "LOOK_EVERY_S", 0.01)
    monkeypatch.setattr(talk_once, "SPEECH_NEWS_S", 0.15)
    mic_open.clear()
    yield
    mic_open.clear()


def _send(hub, *, play=None, wait=5.0, **kw):
    """(why it stopped listening, what sounded)"""
    played = []

    def sound(b64):
        if play is not None:
            play(b64)
        played.append(b64)

    async def main():
        return await asyncio.wait_for(talk_once.send_clip(
            "ws://hub.test/ws", "window:j:1", "CLIP", None, on_sent=lambda: None, play_fn=sound, connect=hub, **kw), wait)

    return asyncio.run(main()), played


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(at=0.0)
    monkeypatch.setattr(talk_once, "time", SimpleNamespace(monotonic=lambda: now.at, sleep=time.sleep))
    return now


def test_an_answer_after_a_seven_minute_turn_is_heard_and_then_it_stops(clock):
    def seven_minutes():
        clock.at += 7 * 60

    hub = _Hub(READY, HELLO_DONE, _transcript(), HEARD, seven_minutes, _closed(), PENDING, _part(0, 2), _part(1, 2))
    why, played = _send(hub)
    assert why == "answer_played" and played == ["HEARD", "t1-0", "t1-1"]
    assert hub.reports[-1] == ("t1", True, None), "the last part's report is out before the socket closes"
    assert not hub.open


def test_the_limit_is_the_one_hub_says(clock):
    def later(sec):
        def go():
            clock.at += sec
        return go

    limit = dict(READY, longest_turn_sec=600.0)
    assert _send(_Hub(limit, HELLO_DONE, _transcript(), later(601)))[0] == "no_answer_in_time"
    why, played = _send(_Hub(limit, HELLO_DONE, _transcript(), later(599), _closed(), PENDING, later(300), _part(0, 1)))
    assert (why, played) == ("answer_played", ["t1-0"]), "the turn is over: the limit no longer counts"


def test_the_continuer_and_someone_elses_last_part_are_not_the_end():
    hub = _Hub(READY, HELLO_DONE, _transcript(), HEARD, _part(0, 1, corr="clock-line"), _closed(), PENDING, _part(0, 1))
    assert _send(hub) == ("answer_played", ["HEARD", "clock-line-0", "t1-0"])


def test_the_news_that_a_voice_comes_may_arrive_after_the_turn_closed():
    slow = [lambda: time.sleep(0.05)]
    hub = _Hub(READY, HELLO_DONE, _transcript(), _closed(), *slow, PENDING, *slow * 3, _part(0, 1))
    assert _send(hub) == ("answer_played", ["t1-0"])


@pytest.mark.parametrize("script, why", [
    ([NO_THREAD, NO_THREAD], "hub_refused"),                                          # no page is open
    ([HELLO_DONE, NO_THREAD], "hub_refused"),                                         # it closed just before the clip
    ([HELLO_DONE, {"error": "Transcription timed out", "state": "idle"}, _closed(correlation_id=None)], "no_spoken_answer"),
    ([HELLO_DONE, _transcript(), {"type": "turn_error", "error": "hub_turn_failed"}, _closed()], "no_spoken_answer"),
    ([HELLO_DONE, _transcript(), _closed(stopped=True)], "no_spoken_answer"),
    ([HELLO_DONE, _transcript(), _closed()], "no_spoken_answer"),                     # Orion chose silence
    ([HELLO_DONE, _transcript(), _closed(), PENDING, _part(0, 3), FINISHED], "answer_cut_short"),
    ([HELLO_DONE, _transcript(), _closed(), PENDING, FINISHED], "answer_cut_short"),  # no part could be made
    ([HELLO_DONE, _transcript(), HEARD, OSError("connection lost")], "socket_closed"),
])
def test_it_stops_when_hub_has_nothing_more_to_say(script, why):
    hub = _Hub(READY, *script)
    assert _send(hub)[0] == why and not hub.open


def test_a_page_that_opens_between_the_hello_and_the_clip_is_enough():
    hub = _Hub(READY, NO_THREAD, _transcript(), _closed(), lambda: None, PENDING, _part(0, 1))
    assert _send(hub) == ("answer_played", ["t1-0"])


def test_a_speaker_that_fails_is_said():
    def broken(_b64):
        raise RuntimeError("aplay exit 1")
    hub = _Hub(READY, HELLO_DONE, _transcript(), _closed(), PENDING, _part(0, 1))
    assert _send(hub, play=broken)[0] == "speaker_failed" and hub.reports == [("t1", False, None)]


def test_it_stops_when_the_lease_ends_and_the_rest_stays_silent():
    live = [True]
    hub = _Hub(READY, HELLO_DONE, _transcript(), _closed(), PENDING, _part(0, 2), lambda: live.clear(), _part(1, 2))
    why, played = _send(hub, lease_live=lambda: bool(live), play=lambda b64: time.sleep(0.1))
    assert (why, played) == ("lease_ended", ["t1-0"]) and not hub.open


def test_the_reply_of_one_press_never_sounds_into_that_of_another():
    """Two sockets, parts coming in turn: each reply is whole, and no two clips overlap."""
    order, now, most = [], [], []
    lock = threading.Lock()

    def sound(b64):
        with lock:
            now.append(b64)
            most.append(len(now))
        time.sleep(0.03)
        with lock:
            now.remove(b64)
            order.append(b64)

    def one(corr):
        wait = lambda: time.sleep(0.02)  # noqa: E731
        hub = _Hub(READY, HELLO_DONE, _transcript(), _closed(correlation_id=corr), {**PENDING, "correlation_id": corr},
                   _part(0, 3, corr), wait, _part(1, 3, corr), wait, _part(2, 3, corr))
        why.append(_send(hub, play=sound)[0])

    why: list = []
    threads = [threading.Thread(target=one, args=(corr,)) for corr in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert why == ["answer_played"] * 2 and max(most) == 1
    first, second = order[0][0], order[-1][0]
    assert first != second and order == [f"{c}-{i}" for c in (first, second) for i in range(3)]


def test_a_reply_that_breaks_off_frees_the_speaker():
    """tts_finished without the last part: the next reply on another socket is not blocked."""
    holder = talk_client._Speaker()

    async def main():
        ws = _Hub(_part(0, 3), FINISHED, HEARD)
        ws._clip.set()
        ws.got.append({"audio": "x", "client_turn_id": "x"})
        task = asyncio.create_task(talk_client.pump_replies(ws, lambda b64: None, asyncio.Event()))
        for _ in range(200):
            await asyncio.sleep(0.005)
            if len(ws.reports) == 2:
                break
        assert holder.take(), "free again, while that socket is still open"
        holder.release()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(main())


def test_heard_you_is_dropped_while_another_reply_plays():
    other = talk_client._Speaker()
    assert other.take()
    try:
        hub = _Hub(READY, HELLO_DONE, _transcript(), HEARD, _closed(stopped=True))
        assert _send(hub) == ("no_spoken_answer", [])
        assert hub.reports == [("continuer-1", False, "speaker_busy")]
    finally:
        other.release()


def test_a_reply_waits_until_she_has_finished_her_next_clip():
    class Proc:
        returncode = 0

        def terminate(self): ...
        def communicate(self, timeout=None):
            return b"", b""

    seen = []
    talk_once.record_clip(3.0, spawn=Proc, sleep=lambda s: seen.append(mic_open.is_set()))
    assert seen == [True] and not mic_open.is_set()

    def broken():
        raise RuntimeError("no mic")
    with pytest.raises(RuntimeError):
        talk_once.record_clip(3.0, spawn=broken, sleep=seen.append)
    assert not mic_open.is_set(), "a mic that failed must not silence the replies for good"

    mic_open.set()
    done = threading.Timer(0.2, mic_open.clear)
    done.start()
    hub = _Hub(READY, HELLO_DONE, _transcript(), _closed(), PENDING, _part(0, 1))
    why, played = _send(hub, play=lambda b64: seen.append(mic_open.is_set()))
    assert (why, played, seen[-1]) == ("answer_played", ["t1-0"], False)


def test_the_mic_is_seen_open_from_another_process():
    import subprocess
    import sys

    code = ("import fcntl, sys\n" f"f = open({talk_client.MIC_LOCK!r}, 'a'); fcntl.flock(f, fcntl.LOCK_EX)\n"
            "print('open', flush=True); sys.stdin.read()")
    other = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert other.stdout.readline().strip() == b"open" and mic_open.is_set()
    finally:
        other.stdin.close()
        other.wait(5)
    assert not mic_open.is_set(), "a process that dies leaves no mic open"


def test_a_part_that_her_clip_cut_off_plays_again_from_its_start():
    tried = []

    def sound(b64):
        tried.append(b64)
        if len(tried) == 2:
            mic_open.set()
            threading.Timer(0.1, mic_open.clear).start()
            raise talk_client.CutOff()

    hub = _Hub(READY, HELLO_DONE, _transcript(), _closed(), PENDING, _part(0, 2), _part(1, 2))
    assert _send(hub, play=sound) == ("answer_played", ["t1-0", "t1-1"])
    assert tried == ["t1-0", "t1-1", "t1-1"] and [ok for _, ok, _ in hub.reports] == [True, True], "reported once"


def test_a_lock_that_can_not_be_had_does_not_silence_the_answer(monkeypatch):
    def no_locks(*_a):
        raise OSError(37, "No locks available")
    monkeypatch.setattr(talk_client.fcntl, "flock", no_locks)
    hub = _Hub(READY, HELLO_DONE, _transcript(), _closed(), PENDING, _part(0, 1))
    assert _send(hub) == ("answer_played", ["t1-0"])


def test_an_error_on_the_way_does_not_hide_an_answer_that_still_comes():
    hub = _Hub(READY, HELLO_DONE, _transcript(), {"error": "something small"}, _closed(), lambda: time.sleep(0.05), PENDING,
               _part(0, 1))
    assert _send(hub) == ("answer_played", ["t1-0"])


@pytest.mark.parametrize("known", [True, False])
def test_the_clip_says_how_long_ago_her_speech_ended(known):
    """Counted to the send, with the time it took to reach Hub. Hub's own clock starts only when the clip arrives."""
    class _Slow(_Hub):
        async def __aenter__(self):
            await asyncio.sleep(0.3)
            return await super().__aenter__()

    hub = _Slow(READY, HELLO_DONE, NO_THREAD)
    _send(hub, ended_at=time.monotonic() - 1.0 if known else None)
    [clip] = [m for m in hub.got if "audio" in m]
    assert (1300 <= clip["speech_ended_ms_ago"] < 3000) if known else ("speech_ended_ms_ago" not in clip)
    assert "mode" not in clip, "which lane answers is Hub's to say"


def test_a_result_that_can_not_be_told_does_not_end_the_listening():
    async def send(*_a, on_sent, **_kw):
        on_sent()
        return "answer_played"

    def broken(_res):
        raise RuntimeError("bus is down")
    res = talk_once.talk(2, "l", env={}, record=lambda s: ("CLIP", None, None), send=send, on_result=broken)
    assert res["listen_ended"] == "answer_played"


def test_talk_says_why_it_stopped_listening():
    async def send(*_a, on_sent, lease_live, **_kw):
        on_sent()
        assert lease_live() is False
        return "socket_closed"

    told = []
    res = talk_once.talk(2, "window:j:1", env={}, record=lambda s: ("CLIP", None, None), send=send, on_result=told.append,
                         lease_live=lambda: False)
    assert res["sent"] is True and res["listen_ended"] == "socket_closed" and "listen_ended" not in told[0]
