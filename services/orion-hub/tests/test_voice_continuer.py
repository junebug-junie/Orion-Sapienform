"""The continuer: a chime within two seconds of her speech, on every surface that hears her (scripts/continuer.py).

Most of these run the real websocket_endpoint. Only the speech service, the turn and the database are stand-ins.
"""
from __future__ import annotations

import asyncio
import base64
import io
import math
import struct
import sys
import time
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from orion.schemas.situation import SurfaceContextV1
from orion.schemas.tts import TTSResultPayload

from test_durable_chat_delivery import _SCRIPTS, _one_set_of_modules  # noqa: F401 -- a fixture for every test here
from test_turn_lanes import _msg, _quiet, _until, hub, wh  # noqa: F401 -- hub is the fixture

# Other test files drop ``scripts.*`` while pytest collects. This is the copy that ``wh`` uses.
mod = _SCRIPTS["scripts.continuer"]
CHIME = mod.CHIME
Continuers, ContinuerStore = mod.Continuers, mod.ContinuerStore
speech_end_of, spoken_surface = mod.speech_end_of, mod.spoken_surface

VOICE = {"model_name": "xtts", "speaker_wav_basename": "voice_a", "speaker_wav_count": 7}


class _Rows:
    """What would be written to hub_spoken_continuer."""

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    def insert(self, **row) -> None:
        self.rows[row["continuer_id"]] = dict(row, played_at=None)

    def outcome(self, continuer_id, **fields) -> None:
        if self.rows[continuer_id]["status"] == "sent":
            self.rows[continuer_id].update(fields)

    def close_unreported(self, why, *, sent_before) -> None:
        for row in self.rows.values():
            if row["status"] == "sent" and row["sent_at"] < sent_before:
                row.update(status="no_report", reason=why)

    @property
    def only(self) -> dict:
        assert len(self.rows) == 1, self.rows
        return next(iter(self.rows.values()))


class _Voice:
    """The speech service. ``hold`` keeps a transcription open."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.hold: dict[str, asyncio.Event] = {}
        self.asked: list[str] = []

    async def transcribe(self, req):
        self.asked.append(req.audio_b64)
        if req.audio_b64 in self.hold:
            await self.hold[req.audio_b64].wait()
        return SimpleNamespace(text=f"words of {req.audio_b64}", metadata={})

    async def speak(self, req):
        self.spoken.append(req.text)
        return TTSResultPayload(audio_b64="UkVQTFk=", duration_sec=4.0, metadata=VOICE)


@pytest.fixture
def talk(hub, monkeypatch):  # noqa: F811
    """hub, with a voice, and rows we can read."""
    rows, voice = _Rows(), _Voice()
    monkeypatch.setattr(wh, "continuers", Continuers(store=rows))
    monkeypatch.setattr(hub.main, "tts_client", voice)
    for name, value in {"HUB_CONTINUER_ENABLED": True, "HUB_CONTINUER_PLAY_WITHIN_SEC": 3.0}.items():
        monkeypatch.setattr(wh.settings, name, value, raising=False)
    return SimpleNamespace(run=hub, rows=rows, voice=voice, main=hub.main)


def _spoken(clip: str, surface: str = "hub_desktop", **extra) -> dict:
    msg = {k: v for k, v in _msg(clip, **extra).items() if k != "text_input"}
    return {**msg, "audio": clip, "disable_tts": extra.get("disable_tts", False), "no_write": extra.get("no_write", False),
            "surface_context": {"surface": surface, "input_modality": "spoken"}}


def _continuers(page) -> list[dict]:
    return [f for f in page.frames if f.get("kind") == "continuer"]


# ---- the sound -------------------------------------------------------------------------------------------------

def _samples() -> tuple[int, list[int]]:
    with wave.open(io.BytesIO(CHIME.wav)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) == (1, 2, "NONE"), "what aplay and a browser take"
        frames = wav.getnframes()
        return wav.getframerate(), list(struct.unpack(f"<{frames}h", wav.readframes(frames)))


def test_the_chime_is_short_soft_and_has_no_click():
    rate, samples = _samples()
    assert len(samples) / rate == CHIME.duration_sec < 0.6
    assert base64.b64decode(CHIME.audio_b64) == CHIME.wav
    peak = max(map(abs, samples)) / 32768
    rms = math.sqrt(sum(s * s for s in samples) / len(samples)) / 32768
    assert 0.1 < peak < 0.25, "well under a voice, and not silence"
    assert 0.02 < rms < 0.1
    edge = int(rate * 0.003)
    assert samples[0] == samples[-1] == 0
    assert max(map(abs, samples[:edge] + samples[-edge:])) < 0.03 * 32768, "it swells and fades: a hard edge is a click"
    steepest = max(abs(a - b) for a, b in zip(samples, samples[1:]))
    assert steepest < 2 * math.pi * 880 / rate * peak * 32768 * 1.2, "no jump inside it, only the two notes"


def test_it_is_a_sound_and_never_speech(talk):
    """Nothing speaks as Orion before Orion has read the message. The frame holds no words, and no speech is asked for."""
    async def scenario(page, model):
        page.send(_spoken("clip"))
        await _until(lambda: _continuers(page))
        frame = _continuers(page)[0]
        assert base64.b64decode(frame["audio_response"]) == CHIME.wav
        assert not {"tts_source_text", "text", "llm_response"} & set(frame)
        assert talk.voice.spoken == [] and talk.rows.only["sound_key"] == "chime"
    talk.run(scenario)


# ---- through the socket ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("surface", ["hub_desktop", "hub_embodiment"])
def test_a_spoken_message_is_acknowledged_while_the_turn_still_runs(talk, surface):
    async def scenario(page, model):
        page.send({**_spoken("clip", surface), "speech_ended_ms_ago": 400})
        await _until(lambda: _continuers(page) and model.started)
        frame = _continuers(page)[0]
        assert model.finished == [], "the turn has not answered"
        assert frame["audio_response"] == CHIME.audio_b64 and frame["surface"] == surface
        assert frame["client_turn_id"] == "clip"
        row = talk.rows.only
        assert row["surface"] == surface and row["status"] == "sent" and row["played_at"] is None
        # Joined to her chat row, under an id of its own.
        assert row["correlation_id"] == model.corr["words of clip"] == frame["turn_correlation_id"]
        assert frame["correlation_id"] == frame["continuer_id"] != row["correlation_id"]
        assert row["speech_end_from"] == "surface"
        assert timedelta(milliseconds=400) <= row["heard_at"] - row["speech_ended_at"] < timedelta(seconds=2)
        page.send({"type": "continuer_report", "continuer_id": frame["continuer_id"], "status": "played"})
        await _until(lambda: talk.rows.only["status"] == "played")
        assert talk.rows.only["played_at"] >= row["heard_at"]
    talk.run(scenario)


def test_the_continuer_is_in_no_history_and_no_prompt(talk):
    async def scenario(page, model):
        page.send(_spoken("one"))
        await _until(lambda: _continuers(page) and model.started)
        model.finish("words of one", "The reply.")
        await _until(lambda: page.closed() == ["one"])
        page.send(_spoken("two"))
        await _until(lambda: len(model.started) == 2)
        seen = " ".join(str(m.get("content")) for m in model.saw["words of two"])
        assert "The reply." in seen
        assert [m["role"] for m in model.saw["words of two"] if m["role"] != "system"] == ["user", "assistant", "user"]
        assert "continuer" not in seen and "chime" not in seen
    talk.run(scenario)


def test_a_message_behind_a_long_turn_is_heard_at_once_and_answered_in_order(talk):
    async def scenario(page, model):
        page.send(_spoken("first"))
        await _until(lambda: model.started == ["words of first"])
        page.send(_spoken("second"))
        await _until(lambda: len(_continuers(page)) == 2)
        assert [f["transcript"] for f in page.frames if "transcript" in f] == ["words of first", "words of second"]
        assert model.started == ["words of first"], "the second still waits for its lane"
        model.finish("words of first", "ok")
        await _until(lambda: len(model.started) == 2)
        assert model.corr["words of second"] == _continuers(page)[1]["turn_correlation_id"]
        assert talk.voice.asked == ["first", "second"], "each clip is written out once"
    talk.run(scenario)


def test_a_newer_spoken_message_silences_a_continuer_that_is_not_out_yet(talk):
    async def scenario(page, model):
        talk.voice.hold["slow"] = asyncio.Event()
        page.send(_spoken("slow"))
        await _until(lambda: talk.voice.asked == ["slow"])
        page.send(_spoken("fast"))
        await _quiet()
        assert talk.voice.asked == ["slow"] and not _continuers(page), "one clip at a time"
        talk.voice.hold["slow"].set()
        await _until(lambda: len(_continuers(page)) == 2)
        slow, fast = _continuers(page)
        assert fast["client_turn_id"] == "fast" and "audio_response" in fast
        assert slow["client_turn_id"] == "slow" and "audio_response" not in slow, "the mark, without a sound"
        assert talk.rows.rows[slow["continuer_id"]]["reason"] == "newer_message"
    talk.run(scenario)


@pytest.mark.parametrize("why", ["send_breaks", "store_breaks"])
def test_a_continuer_that_fails_never_fails_the_turn(talk, monkeypatch, why):
    if why == "store_breaks":
        monkeypatch.setattr(talk.rows, "insert", lambda **_k: 1 / 0)

    async def scenario(page, model):
        if why == "send_breaks":
            send = page.send_json

            async def broken(payload):
                if payload.get("kind") == "continuer":
                    raise ValueError("boom")
                await send(payload)
            page.send_json = broken
        page.send(_spoken("clip"))
        await _until(lambda: model.started == ["words of clip"])
        model.finish("words of clip", "The reply.")
        await _until(lambda: page.closed() == ["clip"])
        assert any(f.get("llm_response") == "The reply." for f in page.frames)
        assert not any(f.get("type") == "turn_error" for f in page.frames)
    talk.run(scenario)


def test_the_chime_plays_when_no_speech_can_be_made(talk, monkeypatch):
    async def broken(_req):
        raise RuntimeError("the speech service is down")
    monkeypatch.setattr(talk.voice, "speak", broken)

    async def scenario(page, model):
        page.send(_spoken("clip"))
        await _until(lambda: _continuers(page) and model.started)
        assert _continuers(page)[0]["audio_response"] == CHIME.audio_b64 and talk.rows.only["status"] == "sent"
        model.finish("words of clip", "The reply.")
        await _until(lambda: page.closed() == ["clip"])
        assert any(f.get("llm_response") == "The reply." for f in page.frames)
    talk.run(scenario)


def test_a_slow_continuer_does_not_hold_the_turn(talk):
    async def scenario(page, model):
        send, go = page.send_json, asyncio.Event()

        async def slow(payload):
            if payload.get("kind") == "continuer":
                await go.wait()
            await send(payload)
        page.send_json = slow
        page.send(_spoken("clip"))
        await _until(lambda: model.started == ["words of clip"])
        assert not _continuers(page)
        go.set()
        await _until(lambda: _continuers(page))
    talk.run(scenario)


def test_what_gets_no_sound(talk, monkeypatch):
    async def scenario(page, model):
        page.send(_spoken("quiet", disable_tts=True))
        await _until(lambda: _continuers(page))
        assert "audio_response" not in _continuers(page)[0] and talk.rows.only["reason"] == "voice_off"
        page.send(_msg("typed", "deep.thinker.v1"))
        await _until(lambda: "typed" in model.started)
        page.send(_spoken("unsaved", no_write=True))
        await _until(lambda: len(_continuers(page)) == 2)
        assert len(talk.rows.rows) == 1, "a message that saves nothing leaves no row"
        monkeypatch.setattr(wh.settings, "HUB_CONTINUER_ENABLED", False, raising=False)
        page.send(_spoken("off"))
        await _until(lambda: any(f.get("transcript") == "words of off" for f in page.frames))
        await _quiet()
        assert len(_continuers(page)) == 2
    talk.run(scenario)


def test_the_car_hears_it_and_its_report_is_not_a_reply_report(talk, monkeypatch):
    import scripts.explore_talk as et
    ticks: list = []
    monkeypatch.setattr(et.store, "record", lambda decision, **kw: ticks.append((decision, kw)))
    monkeypatch.setattr(et, "_browser_sessions", {})
    monkeypatch.setattr(et, "_car_sockets", {})
    monkeypatch.setattr(et, "_playback_lines", {})
    monkeypatch.setattr(et.clock, "_enabled", lambda: True)
    monkeypatch.setattr(et.clock, "_quiet_sec", lambda: 300.0)
    for name, value in {"HUB_EXPLORE_TALK_ENABLED": True, "HUB_EXPLORE_TALK_CAR_IPS": "127.0.0.1"}.items():
        monkeypatch.setattr(wh.settings, name, value, raising=False)

    async def scenario(page, model):
        told: list = []
        et.note_browser_session("her-page", "sid-lanes")

        async def tell(frame):
            told.append(frame)
        wh._ACTIVE_TURNS_BY_CONNECTION["her-page"] = SimpleNamespace(tell=tell, idle=True, being_answered=lambda sid: [])
        try:
            page.send({"audio": "car", "audio_origin": "car", "car_lease_id": "lease-1"})
            await _until(lambda: _continuers(page) and model.started)
            frame = _continuers(page)[0]
            assert frame["surface"] == "car" and frame["audio_response"]
            await _until(lambda: told)
            assert told[0]["surface"] == "car" and "audio_response" not in told[0], "the page gets the mark only"
            before = list(ticks)
            page.send({"type": "playback_done", "audio_origin": "car", "ok": True, "correlation_id": frame["correlation_id"]})
            await _until(lambda: talk.rows.only["status"] == "played")
            assert talk.rows.only["surface"] == "car"
            assert ticks == before, "no playback row for a reply"
            assert et.clock._timer is None, "the quiet does not start on a continuer"
            assert et._playback_lines == {}
        finally:
            wh._ACTIVE_TURNS_BY_CONNECTION.pop("her-page", None)
    talk.run(scenario)


@pytest.fixture
def car(monkeypatch):
    """The car's switch is on, and its rows go nowhere. Returns her open pages, one for a start."""
    import scripts.explore_talk as et
    monkeypatch.setattr(et.store, "record", lambda *_a, **_kw: None)
    pages = {"her-page": "sid-lanes"}
    for name, value in {"_browser_sessions": pages, "_car_sockets": {}, "_playback_lines": {}}.items():
        monkeypatch.setattr(et, name, value)
    for name, value in {"HUB_EXPLORE_TALK_ENABLED": True, "HUB_EXPLORE_TALK_CAR_IPS": "127.0.0.1"}.items():
        monkeypatch.setattr(wh.settings, name, value, raising=False)
    return pages


CAR_HELLO = {"type": "car_hello", "audio_origin": "car", "car_lease_id": "lease-1"}
CAR_CLIP = {"audio": "car", "audio_origin": "car", "car_lease_id": "lease-1", "client_turn_id": "car-1", "disable_tts": False}


def test_the_car_can_tell_when_its_answer_is_over(talk, car):
    """The frames that orion-body-runtime's app/talk_once.py listens for, from the unified turn."""
    async def scenario(page, model):
        page.send(CAR_HELLO)
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        limit = page.frames[0]["longest_turn_sec"]
        assert limit > wh.settings.HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC, "no turn Hub still waits for is given up"
        assert page.closed() == [None], "the hello is closed too, without the clip's name"
        assert next(f for f in page.frames if "transcript" in f)["client_turn_id"] == "car-1"
        model.finish("words of car", "The answer.")
        await _until(lambda: any(f.get("kind") == "tts_finished" for f in page.frames))
        corr = model.corr["words of car"]
        closed = next(f for f in page.frames if f.get("kind") == "turn_closed" and f["client_turn_id"])
        assert (closed["client_turn_id"], closed["correlation_id"], closed["stopped"]) == ("car-1", corr, False)
        about = [f for f in page.frames if f.get("correlation_id") == corr and (
            f.get("audio_response") or str(f.get("kind")).startswith("tts_"))]
        assert [f.get("kind") for f in about] == ["tts_pending", None, "tts_finished"]
        assert (about[1]["chunk_index"], about[1]["chunk_total"]) == (0, 1)
    talk.run(scenario)


def test_a_page_can_not_say_that_it_is_the_car(talk):
    """Hub's stamp says where she spoke, and with it whose promises are held. A client's own word for it is dropped."""
    async def scenario(page, model):
        page.send({**_msg("typed"), "turn_origin": "car_voice"})
        await _until(lambda: "typed" in model.started)
        assert not model.asked["typed"].get("turn_origin")
        model.finish("typed")
    talk.run(scenario)


@pytest.mark.parametrize("extra", [{}, {"mode": "brain"}, {"mode": "fluid"}])
def test_what_she_says_at_the_car_goes_to_orions_full_turn(talk, car, monkeypatch, extra):
    """The Pi's clip names no mode, and Hub decides: also for an older program there. It can not ask for another lane."""
    async def thread(history, *, session_id):
        assert session_id == "sid-lanes"
        history[1:] = [{"role": "user", "content": "typed before"}, {"role": "assistant", "content": "answered before"}]
        return 2
    monkeypatch.setattr(wh, "_rehydrate_connection_history", thread)
    monkeypatch.setattr(wh.settings, "HUB_THIN_TURN_DESK_ENABLED", True, raising=False)

    async def scenario(page, model):
        page.send(CAR_HELLO)
        page.send({**CAR_CLIP, **extra})
        await _until(lambda: model.started == ["words of car"])
        asked = model.asked["words of car"]
        assert (asked["turn_origin"], asked["session_id"], asked["utterance_origin"]) == ("car_voice", "sid-lanes", "juniper")
        assert asked["payload"]["mode"] == "orion"
        said = [(m["role"], m["content"]) for m in model.saw["words of car"] if m["role"] != "system"]
        assert said == [("user", "typed before"), ("assistant", "answered before"), ("user", "words of car")], "the thread, once"
        model.finish("words of car", "The answer.")
        await _until(lambda: talk.voice.spoken == ["The answer."])
        page.send({**CAR_CLIP, **extra, "client_turn_id": "car-2", "audio": "again"})
        await _until(lambda: model.started == ["words of car", "words of again"])
        said = [m["content"] for m in model.saw["words of again"] if m["role"] != "system"]
        assert said == ["typed before", "answered before", "words of car", "The answer.", "words of again"], (
            "the first turn has no row yet: its lines are this socket's own")
    talk.run(scenario)


def _line(role, content, minute, turn_id=None, **extra):
    return {"role": role, "content": content, "ts": f"2026-12-27T10:{minute:02d}:00+00:00", **({"turn_id": turn_id} if turn_id else {}), **extra}


@pytest.mark.parametrize("own,saved,open_elsewhere,seen", [
    # a turn that just ended or failed, on this socket: no row
    ([_line("user", "q", 1, "a"), _line("assistant", "r", 2, "a"), _line("user", "failed", 3, "b")],
     [_line("user", "old", 0, "o"), _line("assistant", "old r", 0, "o")], [], ["old", "old r", "q", "r", "failed"]),
    # the same, with its row
    ([_line("user", "q", 1, "a"), _line("assistant", "r", 2, "a")],
     [_line("user", "q", 1, "a"), _line("assistant", "r", 1, "a")], [], ["q", "r"]),
    # she says the same words again, and that turn is still running
    ([], [_line("user", "go on", 1, "a"), _line("assistant", "ra", 1, "a")], [_line("user", "go on", 3, "b")], ["go on", "ra", "go on"]),
    # two turns whose rows are saved and that are not over yet
    ([], [_line("user", "A", 1, "a"), _line("assistant", "ra", 1, "a"), _line("user", "B", 2, "b"), _line("assistant", "rb", 2, "b")],
     [_line("user", "A", 1, "a"), _line("user", "B", 2, "b")], ["A", "ra", "B", "rb"]),
])
def test_the_thread_for_the_car_loses_and_doubles_nothing(monkeypatch, own, saved, open_elsewhere, seen):
    async def rows(history, *, session_id):
        history.extend(dict(row) for row in saved)
        return len(saved)
    monkeypatch.setattr(wh, "_rehydrate_connection_history", rows)
    monkeypatch.setattr(wh, "_ACTIVE_TURNS_BY_CONNECTION", {
        "car": SimpleNamespace(being_answered=lambda sid: pytest.fail("its own")),
        "page": SimpleNamespace(being_answered=lambda sid: open_elsewhere if sid == "s" else [])})
    history = [{"role": "system", "content": "p"}, *own]
    elsewhere = asyncio.run(wh._thread_for_the_car(history, session_id="s", connection_id="car", turns=10))
    assert elsewhere == open_elsewhere and not any(item is line for item in history for line in elsewhere)
    now = [dict(item) for item in history]
    wh.merge_live_lines(now, elsewhere)
    assert [m["content"] for m in now[1:]] == seen
    assert all(any(line is item for item in history) for line in own), "a running turn finds its own line again"


@pytest.mark.parametrize("taken_back", [False, True])
def test_a_message_of_the_page_is_open_at_the_car_only_while_it_is_open(talk, car, monkeypatch, taken_back):
    """Two clips on one car socket. Between them the page's turn ends: the second clip must not still see it as unanswered."""
    saved: list[dict] = []

    async def rows(history, *, session_id):
        history.extend(dict(row) for row in saved)
        return len(saved)
    monkeypatch.setattr(wh, "_rehydrate_connection_history", rows)

    async def scenario(page, model):
        async def cancel(*, correlation_id, **_kw):
            model.finish("typed at the desk")
        monkeypatch.setattr(wh, "cancel_in_flight_turn", cancel)
        page.send(_msg("typed at the desk"))
        await _until(lambda: model.started == ["typed at the desk"])
        pi = type(page)()
        socket = asyncio.create_task(wh.websocket_endpoint(pi))
        try:
            pi.send(CAR_HELLO)
            pi.send(CAR_CLIP)
            await _until(lambda: "words of car" in model.started)
            first = [m for m in model.saw["words of car"] if m["role"] != "system"]
            assert [m["content"] for m in first] == ["typed at the desk", "words of car"] and first[0]["still_answering"]
            if taken_back:
                await wh.cancel_turns_for_connection(page.connection_id, bus=None, client_turn_id="typed at the desk")
            else:
                model.finish("typed at the desk", "Desk answer.")
                corr = model.corr["typed at the desk"]
                saved.extend(_line(role, words, 1, corr) for role, words in (("user", "typed at the desk"), ("assistant", "Desk answer.")))
            await _until(lambda: page.closed() == ["typed at the desk"])
            model.finish("words of car", "Car answer.")
            await _until(lambda: "car-1" in pi.closed())
            pi.send({**CAR_CLIP, "client_turn_id": "car-2", "audio": "again"})
            await _until(lambda: "words of again" in model.started)
            second = [m for m in model.saw["words of again"] if m["role"] != "system"]
            assert [m["content"] for m in second] == [*([] if taken_back else ["typed at the desk", "Desk answer."]),
                                                       "words of car", "Car answer.", "words of again"]
            assert not any(m.get("still_answering") for m in second)
            model.finish("words of again", "Again.")
            await _until(lambda: "car-2" in pi.closed())
        finally:
            pi.leave()
            await asyncio.wait_for(socket, 5)
    talk.run(scenario)


def test_an_open_page_knows_what_was_said_at_the_car(talk, car, monkeypatch):
    import scripts.pr_review_claim_chat as claims

    async def claim(text, **_kw):
        return {"text": "Taken.", "ok": True} if text == "words of claim" else None
    monkeypatch.setattr(claims, "handle_pr_review_claim_chat", claim)

    async def scenario(page, model):
        page.send({"type": "session_hello", "session_id": "sid-lanes"})
        await _until(lambda: wh.explore_talk.browser_connections("sid-lanes"))
        pi = type(page)()
        socket = asyncio.create_task(wh.websocket_endpoint(pi))
        try:
            pi.send(CAR_HELLO)
            pi.send(CAR_CLIP)
            await _until(lambda: model.started == ["words of car"])
            model.finish("words of car", "The answer.")
            await _until(lambda: "car-1" in pi.closed())
            pi.send({**CAR_CLIP, "client_turn_id": "car-2", "audio": "claim"})
            await _until(lambda: talk.voice.spoken == ["The answer.", "Taken."])
            await _until(lambda: "car-2" in pi.closed())
        finally:
            pi.leave()
            await asyncio.wait_for(socket, 5)
        page.send(_msg("and then?", "chat"))
        await _until(lambda: "and then?" in model.started)
        said = [m for m in model.saw["and then?"] if m["role"] != "system"]
        assert [m["content"] for m in said] == ["words of car", "The answer.", "words of claim", "Taken.", "and then?"]
        assert not any(m.get("still_answering") for m in said[:-1])
    talk.run(scenario)


def test_a_second_press_of_talk_runs_beside_the_first_and_knows_of_it(talk, car):
    """Each press has a socket of its own. The first turn takes minutes; the second one is not lost and not answered twice."""
    async def scenario(page, model):
        page.send(CAR_CLIP)
        await _until(lambda: model.started == ["words of car"])
        second = type(page)()
        socket = asyncio.create_task(wh.websocket_endpoint(second))
        try:
            second.send(CAR_HELLO)
            second.send({**CAR_CLIP, "audio": "more", "client_turn_id": "car-2"})
            await _until(lambda: model.started == ["words of car", "words of more"])
            said = [m for m in model.saw["words of more"] if m["role"] != "system"]
            assert [m["content"] for m in said] == ["words of car", "words of more"] and said[0]["still_answering"]
            model.finish("words of more", "Second.")
            await _until(lambda: "car-2" in second.closed())
            model.finish("words of car", "First.")
            await _until(lambda: page.closed() == ["car-1"])
            await _until(lambda: talk.voice.spoken == ["Second.", "First."])
            for socket_page, words in ((page, "First."), (second, "Second.")):
                await _until(lambda: any(f.get("tts_source_text") == words for f in socket_page.frames))
                assert [f["tts_source_text"] for f in socket_page.frames if f.get("tts_source_text")] == [words], "each on its own socket"
        finally:
            second.leave()
            await asyncio.wait_for(socket, 5)
    talk.run(scenario)


def test_a_no_from_orion_is_said_at_the_car(talk, car, monkeypatch):
    import orion.hub.turn_orchestrator as orch

    async def refuse(page, *, correlation_id, **_kw):
        frame = {"type": "turn_deferred", "disposition": "refuse", "reason": "I would rather not.", "correlation_id": correlation_id}
        await page.send_json(frame)
        return [frame]
    monkeypatch.setattr(orch, "run_unified_turn", refuse)

    async def scenario(page, model):
        page.send(CAR_CLIP)
        await _until(lambda: any(f.get("kind") == "tts_finished" for f in page.frames))
        assert talk.voice.spoken == ["I would rather not."]
        assert [f["tts_source_text"] for f in page.frames if f.get("tts_source_text")] == ["I would rather not."]
    talk.run(scenario)


def test_the_quiet_clock_waits_out_a_long_turn_and_starts_after_its_sound(talk, car, monkeypatch):
    import scripts.explore_talk as et
    ticks: list = []
    monkeypatch.setattr(et.store, "record", lambda decision, **kw: ticks.append(decision))
    monkeypatch.setattr(et.clock, "_enabled", lambda: True)
    monkeypatch.setattr(et.clock, "_quiet_sec", lambda: 300.0)

    async def scenario(page, model):
        page.send(CAR_HELLO)
        await _until(lambda: page.closed() == [None])
        et.clock.note_playback_done(page.connection_id)
        assert et.clock._timer is not None, "the quiet of an earlier answer is running"
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        cid = _continuers(page)[0]["continuer_id"]
        page.send({"type": "playback_done", "audio_origin": "car", "ok": True, "correlation_id": cid})
        await _until(lambda: talk.rows.only["status"] == "played")
        assert et.clock._timer is None and wh.car_turn_running(), "no line of the clock's while her turn runs, and none after the chime"
        model.finish("words of car", "The answer.")
        await _until(lambda: any(f.get("kind") == "tts_finished" for f in page.frames) and "car-1" in page.closed())
        assert et.clock._timer is None, "the answer has not sounded yet"
        page.send({"type": "playback_done", "audio_origin": "car", "ok": True, "correlation_id": model.corr["words of car"],
                   "chunk_index": 0, "chunk_total": 1})
        await _until(lambda: et.clock._timer is not None)
        et.clock.detach_car_socket()
    talk.run(scenario)


def test_a_car_clip_that_hub_refuses_gets_an_error_and_no_turn_closed(talk, car):
    car.clear()

    async def scenario(page, model):
        page.send(CAR_HELLO)
        page.send(CAR_CLIP)
        await _until(lambda: sum("error" in f for f in page.frames) == 2)
        assert page.closed() == [] and model.started == []
    talk.run(scenario)


def test_an_answer_for_a_car_that_is_gone_is_not_spoken(talk, car):
    """Live chat: the turn runs to its end and is saved, and there is no socket to speak on."""
    async def scenario(page, model):
        page.send(CAR_CLIP)
        await _until(lambda: model.started)
        page.leave()
        await _quiet()
        model.finish("words of car", "The answer.")
        await _until(lambda: model.finished)
        await _quiet()
        assert talk.voice.spoken == []
    talk.run(scenario)


def test_a_report_counts_once_and_only_from_its_own_connection(talk):
    async def scenario(page, model):
        page.send(_spoken("clip"))
        await _until(lambda: _continuers(page))
        cid = _continuers(page)[0]["continuer_id"]
        wh.continuers.report("someone-else", {"continuer_id": cid, "status": "played"})
        assert talk.rows.only["status"] == "sent"
        page.send({"type": "continuer_report", "continuer_id": cid, "status": "skipped", "reason": "autoplay_blocked"})
        page.send({"type": "continuer_report", "continuer_id": cid, "status": "played"})
        await _quiet()
        assert (talk.rows.only["status"], talk.rows.only["reason"]) == ("skipped", "autoplay_blocked")
        assert page.closed() == [], "a report is not a message: it starts and closes nothing"
    talk.run(scenario)


def _state(row: dict) -> tuple:
    return row["status"], row["reason"], row["played_at"]


def test_a_chime_nobody_reported_on_is_closed_and_a_late_word_does_not_make_it_played(talk, caplog):
    caplog.set_level("INFO")

    async def scenario(page, model):
        wh.continuers.no_report_after_sec = 0.05
        page.send(_spoken("clip"))
        await _until(lambda: _continuers(page))
        await _until(lambda: _state(talk.rows.only) == ("no_report", "overdue", None))
        page.send({"type": "continuer_report", "continuer_id": _continuers(page)[0]["continuer_id"], "status": "played"})
        await _until(lambda: "continuer.report_ignored" in caplog.text)
        assert _state(talk.rows.only) == ("no_report", "overdue", None)
        assert not wh.continuers._sent
    talk.run(scenario)


def test_a_chime_whose_page_went_away_is_closed_with_its_connection(talk):
    """Hub ends the connection when its running turn has ended. A turn longer than the limit is the overdue case above."""
    async def scenario(page, model):
        page.send(_spoken("clip"))
        await _until(lambda: _continuers(page))
        page.leave()
        model.finish("words of clip")
        await _until(lambda: _state(talk.rows.only) == ("no_report", "connection_closed", None))
    talk.run(scenario)


def test_a_chime_that_was_reported_stays_as_reported(talk):
    async def scenario(page, model):
        wh.continuers.no_report_after_sec = 0.2
        page.send(_spoken("clip"))
        await _until(lambda: _continuers(page))
        page.send({"type": "continuer_report", "continuer_id": _continuers(page)[0]["continuer_id"], "status": "played"})
        await _until(lambda: talk.rows.only["status"] == "played")
        await asyncio.sleep(0.3)
        page.leave()
        await _quiet()
        assert talk.rows.only["status"] == "played" and talk.rows.only["played_at"]
        model.finish("words of clip")
    talk.run(scenario)


def test_when_too_many_are_open_the_oldest_is_closed_and_not_forgotten(monkeypatch):
    monkeypatch.setattr(mod, "_OPEN_MAX", 2)
    rows = _Rows()

    async def send(_frame):
        return True

    async def three():
        continuers, now = Continuers(store=rows), datetime.now(timezone.utc)
        for i in range(3):
            await continuers.acknowledge(
                connection_id="page", ticket=continuers.spoken_message("page"), send=send, surface="hub_desktop",
                correlation_id=f"c{i}", client_turn_id=None, session_id="s", speech_ended=(now, "surface"), heard_at=now,
                voice_on=True, speaker_busy=False, over=lambda: False, play_within_sec=3.0)
    asyncio.run(three())
    assert [_state(r) for r in rows.rows.values()] == [("no_report", "too_many_open", None), ("sent", None, None), ("sent", None, None)]


def test_hub_closes_what_the_hub_before_it_left_open_when_it_starts():
    source = (Path(wh.__file__).parent / "main.py").read_text(encoding="utf-8")
    assert source.count("_continuers.hub_started()") == 1


def test_the_settings_say_the_same_ceiling_as_the_report():
    root = Path(wh.__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "scripts" / "analysis"))
    from report_time_to_first_sound import CEILINGS, ceilings
    assert set(CEILINGS) == set(mod.SPOKEN_SURFACES)
    page, car = CEILINGS["hub_desktop"], CEILINGS["car"]
    assert page == CEILINGS["hub_embodiment"] == CEILINGS["unknown"]
    rule = f"{page[0]:.0%} of at least {page[1]} chimes on a page, {car[0]:.0%} of at least {car[1]} at the car"
    for name in ("app/settings.py", ".env_example"):
        assert rule in (root / "services/orion-hub" / name).read_text(encoding="utf-8")
    row = {"surface": "car", "sent": 39, "no_report": 39}
    assert "too few" in ceilings([row])[0]
    assert "under" in ceilings([{**row, "sent": 40, "no_report": 10}])[0]
    # Both clocks of one surface are one share: the ceiling is about the surface.
    assert "OVER" in ceilings([{**row, "sent": 20, "no_report": 6}, {**row, "sent": 20, "no_report": 5}])[0]


@pytest.mark.parametrize("what, reason", [("silence", "no_words"), ("breaks", "stt_failed")])
def test_words_that_were_not_understood_are_said_at_once_also_behind_a_long_turn(talk, monkeypatch, what, reason):
    async def scenario(page, model):
        page.send(_spoken("first"))
        await _until(lambda: model.started == ["words of first"])
        hear = talk.voice.transcribe

        async def transcribe(req):
            if what == "breaks":
                raise RuntimeError("STT error: broken")
            return SimpleNamespace(text="", metadata={})
        monkeypatch.setattr(talk.voice, "transcribe", transcribe)
        page.send(_spoken("mumble"))
        await _until(lambda: any(f.get("error") for f in page.frames))
        assert model.finished == [], "the first turn still runs"
        row = next(r for r in talk.rows.rows.values() if r["reason"] == reason)
        assert row["status"] == "skipped" and row["surface"] == "hub_desktop"
        monkeypatch.setattr(talk.voice, "transcribe", hear)
        model.finish("words of first", "ok")
        await _until(lambda: page.closed() == ["first", "mumble"])
        assert len([f for f in page.frames if f.get("error")]) == 1, "told once"
        assert model.started == ["words of first"], "no words, no turn"
    talk.run(scenario)


def test_nothing_is_confirmed_for_a_message_that_was_dropped(talk):
    async def scenario(page, model):
        page.send(_spoken("first"))
        await _until(lambda: model.started == ["words of first"] and talk.rows.rows)
        talk.voice.hold["second"] = asyncio.Event()
        page.send(_spoken("second"))
        await _until(lambda: "second" in talk.voice.asked)
        page.leave()
        await _until(lambda: page.client_state != wh.WebSocketState.CONNECTED)
        await _quiet()
        talk.voice.hold["second"].set()
        await _quiet()
        assert len(talk.rows.rows) == 1, "the dropped message was never heard as far as she knows"
        model.finish("words of first")
    talk.run(scenario)


# ---- the rows --------------------------------------------------------------------------------------------------

def test_a_database_that_hangs_holds_nobody():
    """Hub has one event loop. A write here must not stop it."""
    class _Slow:
        def begin(self):
            time.sleep(0.5)
            raise RuntimeError("no database")
    store = ContinuerStore(engine_getter=_Slow)
    began = time.monotonic()
    store.insert(continuer_id="continuer-1")
    store.outcome("continuer-1", status="played", reason=None, played_at=None)
    assert time.monotonic() - began < 0.2
    store._thread.shutdown(wait=True)


# ---- where she spoke -------------------------------------------------------------------------------------------

def test_the_surface_is_typed_and_the_car_is_never_a_claim():
    assert spoken_surface({"surface_context": {"surface": "hub_embodiment"}}, is_car=False) == "hub_embodiment"
    assert spoken_surface({"surface_context": {"surface": "car"}, "audio_origin": "car"}, is_car=False) == "unknown"
    assert spoken_surface({}, is_car=True) == "car"
    assert SurfaceContextV1(surface="hub_embodiment", input_modality="spoken").surface == "hub_embodiment"


def test_the_readers_of_surface_know_the_embodiment_panel():
    from orion.hub.turn_orchestrator import _reply_can_draw_a_picture
    from orion.regulation.juniper_turns import is_browser_surface_turn
    from orion.situational.context import _build_surface_context
    payload = {"surface_context": {"surface": "hub_embodiment", "input_modality": "spoken"}}
    assert _reply_can_draw_a_picture(payload, None) and is_browser_surface_turn(payload)
    built = _build_surface_context({"metadata": payload})
    assert (built.surface, built.input_modality) == ("hub_embodiment", "spoken")
    # A page this build does not know keeps the rest of the brief alive.
    assert _build_surface_context({"metadata": {"surface_context": {"surface": "retro"}}}).surface == "unknown"


@pytest.mark.parametrize("ms, seconds", [(400, 0.4), (None, 0), ("400", 0), (-5, 0), (True, 0), (10**9, 0)])
def test_speech_end_comes_from_the_page_or_is_the_arrival(ms, seconds):
    now = datetime(2026, 12, 27, tzinfo=timezone.utc)
    ended, who = speech_end_of({"speech_ended_ms_ago": ms}, now)
    assert now - ended == timedelta(seconds=seconds)
    assert who == ("surface" if seconds else "arrival"), "a time that is only the arrival says so"


def test_each_clip_waits_for_its_turn_in_order_and_its_time_starts_then(talk, monkeypatch):
    monkeypatch.setattr(wh.settings, "HUB_STT_TIMEOUT_SEC", 1.0, raising=False)

    async def scenario(page, model):
        for clip in ("one", "two", "back", "three"):
            talk.voice.hold[clip] = asyncio.Event()
            page.send(_spoken(clip))
        await _until(lambda: talk.voice.asked == ["one"])
        await asyncio.sleep(0.25)
        assert talk.voice.asked == ["one"]
        lanes = wh._ACTIVE_TURNS_BY_CONNECTION[page.connection_id]
        await lanes.stop(None, client_turn_id="back")
        for clip in ("one", "two", "three"):
            await _until(lambda: talk.voice.asked[-1] == clip)
            await asyncio.sleep(0.4)    # together longer than one clip's limit
            talk.voice.hold[clip].set()
        await _until(lambda: [f["transcript"] for f in page.frames if "transcript" in f] == ["words of one", "words of two", "words of three"])
        assert talk.voice.asked == ["one", "two", "three"], "one she took back is never written out"
        assert not any(f.get("error") for f in page.frames)
    talk.run(scenario)


def test_a_clip_she_took_back_does_not_hold_up_the_next_one(talk):
    async def scenario(page, model):
        page.send(_spoken("first"))
        await _until(lambda: model.started == ["words of first"])
        talk.voice.hold["hangs"] = asyncio.Event()
        page.send(_spoken("hangs"))
        await _until(lambda: "hangs" in talk.voice.asked)
        page.send(_spoken("next"))
        await wh._ACTIVE_TURNS_BY_CONNECTION[page.connection_id].stop(None, client_turn_id="hangs")
        await _until(lambda: any(f.get("transcript") == "words of next" for f in page.frames))
        assert model.started == ["words of first"]
    talk.run(scenario)


def test_hub_names_the_places_it_knows_when_a_page_connects(talk):
    """The page sends "hub_embodiment" only to a Hub that says it knows it (static/js/app.js)."""
    async def scenario(page, _model):
        await _until(lambda: page.frames)
        for surface in page.frames[0]["surfaces"]:
            SurfaceContextV1(surface=surface)
        assert {"hub_desktop", "hub_embodiment"} <= set(page.frames[0]["surfaces"])
    talk.run(scenario)
