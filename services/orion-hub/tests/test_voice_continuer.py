"""The continuer: "Heard you." within two seconds of her speech, on every surface that hears her (scripts/continuer.py).

Most of these run the real websocket_endpoint. Only the speech service, the turn and the database are stand-ins.
"""
from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.schemas.cortex.contracts import CortexChatResult, CortexClientResult
from orion.schemas.situation import SurfaceContextV1
from orion.schemas.tts import TTSResultPayload

from test_durable_chat_delivery import _SCRIPTS, _one_set_of_modules  # noqa: F401 -- a fixture for every test here
from test_turn_lanes import _msg, _quiet, _until, hub, wh  # noqa: F401 -- hub is the fixture

# Other test files drop ``scripts.*`` while pytest collects. This is the copy that ``wh`` uses.
mod = _SCRIPTS["scripts.continuer"]
CONTINUER_LINES, Clip, ContinuerClips = mod.CONTINUER_LINES, mod.Clip, mod.ContinuerClips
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
    """hub, with a voice, clips that are ready, and rows we can read."""
    clips = ContinuerClips()
    clips._clips = {key: Clip(key, text, f"CLIP-{key}", 0.8) for key, text in CONTINUER_LINES}
    rows, voice = _Rows(), _Voice()
    monkeypatch.setattr(wh, "continuers", Continuers(clips=clips, store=rows))
    monkeypatch.setattr(hub.main, "tts_client", voice)
    for name, value in {"HUB_CONTINUER_ENABLED": True, "HUB_CONTINUER_PLAY_WITHIN_SEC": 3.0}.items():
        monkeypatch.setattr(wh.settings, name, value, raising=False)
    return SimpleNamespace(run=hub, rows=rows, voice=voice, clips=clips, main=hub.main)


def _spoken(clip: str, surface: str = "hub_desktop", **extra) -> dict:
    msg = {k: v for k, v in _msg(clip, **extra).items() if k != "text_input"}
    return {**msg, "audio": clip, "disable_tts": extra.get("disable_tts", False), "no_write": extra.get("no_write", False),
            "surface_context": {"surface": surface, "input_modality": "spoken"}}


def _continuers(page) -> list[dict]:
    return [f for f in page.frames if f.get("kind") == "continuer"]


# ---- the lines -------------------------------------------------------------------------------------------------

def test_no_line_speaks_for_orion():
    """Orion has not read the message yet. No "I", no yes, no promise, no look."""
    for _, text in CONTINUER_LINES:
        words = set(re.findall(r"[a-z']+", text.lower()))
        assert not words & {"i", "i'm", "i'll", "me", "my", "we", "yes", "ok", "okay", "sure", "looking", "checking", "on", "will"}
        assert 0 < len(text) < 40


def test_two_in_a_row_are_never_the_same():
    clips = ContinuerClips()
    clips._clips = {key: Clip(key, text, "A", 0.8) for key, text in CONTINUER_LINES}
    keys = [clips.next().line_key for _ in range(9)]
    assert all(a != b for a, b in zip(keys, keys[1:]))
    assert set(keys) == {key for key, _ in CONTINUER_LINES}


# ---- through the socket ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("surface", ["hub_desktop", "hub_embodiment"])
def test_a_spoken_message_is_acknowledged_while_the_turn_still_runs(talk, surface):
    async def scenario(page, model):
        page.send({**_spoken("clip", surface), "speech_ended_ms_ago": 400})
        await _until(lambda: _continuers(page) and model.started)
        frame = _continuers(page)[0]
        assert model.finished == [], "the turn has not answered"
        assert frame["audio_response"].startswith("CLIP-") and frame["surface"] == surface
        assert frame["client_turn_id"] == "clip"
        row = talk.rows.only
        assert row["surface"] == surface and row["status"] == "sent" and row["played_at"] is None
        # Joined to her chat row, under an id of its own.
        assert row["correlation_id"] == model.corr["words of clip"] == frame["turn_correlation_id"]
        assert frame["correlation_id"] == frame["continuer_id"] != row["correlation_id"]
        assert timedelta(milliseconds=400) <= row["heard_at"] - row["speech_ended_at"] < timedelta(seconds=2)
        page.send({"type": "continuer_report", "continuer_id": frame["continuer_id"], "status": "played"})
        await _until(lambda: talk.rows.only["status"] == "played")
        assert talk.rows.only["played_at"] >= row["heard_at"]
        assert talk.voice.spoken == [], "the clip was ready; nothing was made for it"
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
        assert not any(text in seen for _, text in CONTINUER_LINES)
        assert not any(text in str(f.get("llm_response")) for f in page.frames for _, text in CONTINUER_LINES)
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


@pytest.mark.parametrize("why", ["send_breaks", "store_breaks", "no_clips"])
def test_a_continuer_that_fails_never_fails_the_turn(talk, monkeypatch, why):
    if why == "store_breaks":
        monkeypatch.setattr(talk.rows, "insert", lambda **_k: 1 / 0)
    if why == "no_clips":
        talk.clips._clips = {}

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
        if why == "no_clips":
            assert "audio_response" not in _continuers(page)[0] and talk.rows.only["reason"] == "no_clip"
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
        wh._ACTIVE_TURNS_BY_CONNECTION["her-page"] = SimpleNamespace(tell=tell, idle=True)
        try:
            page.send({"audio": "car", "audio_origin": "car", "car_lease_id": "lease-1", "mode": "orion"})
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
ORION = {"mode": "orion"}


def _chat(answer: str):
    """The classic lane's model call."""
    async def chat(_req, correlation_id):
        return CortexChatResult(final_text=answer, cortex_result=CortexClientResult(
            ok=True, mode="brain", verb="chat_general", status="success", final_text=answer, correlation_id=correlation_id))
    return SimpleNamespace(chat=chat)


def test_the_car_can_tell_when_the_answer_of_the_classic_lane_is_over(talk, car, monkeypatch):
    """The clip exactly as orion-body-runtime sends it. It names no mode, so Hub does not run the unified turn."""
    monkeypatch.setattr(talk.main, "cortex_client", _chat("The answer."))

    async def scenario(page, model):
        page.send(CAR_HELLO)
        page.send(CAR_CLIP)
        await _until(lambda: any(f.get("kind") == "tts_finished" for f in page.frames))
        assert model.started == []
        await _until(lambda: page.closed() == [None, "car-1"])
        corr = next(f["correlation_id"] for f in page.frames if f.get("client_turn_id") == "car-1" and f.get("kind") == "turn_closed")
        about = [f for f in page.frames if f.get("correlation_id") == corr and (
            f.get("audio_response") or str(f.get("kind")).startswith("tts_"))]
        assert [f.get("kind") for f in about] == ["tts_pending", None, "tts_finished"]
        assert (about[1]["chunk_index"], about[1]["chunk_total"]) == (0, 1)
    talk.run(scenario)


def test_the_car_can_tell_when_its_answer_is_over(talk, car):
    """The frames that orion-body-runtime's app/talk_once.py listens for, from the unified turn."""
    async def scenario(page, model):
        page.send(CAR_HELLO)
        page.send({**CAR_CLIP, **ORION})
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
        page.send({**CAR_CLIP, **ORION})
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


# ---- the clips -------------------------------------------------------------------------------------------------

def test_clips_are_made_until_they_all_exist_and_a_too_long_one_is_refused(monkeypatch):
    monkeypatch.setattr(mod, "_WARM_RETRY_SEC", (0.01,))
    calls: list[str] = []

    class _Speech:
        async def speak(self, req):
            calls.append(req.text)
            if len(calls) == 1:
                raise TimeoutError("still loading")
            seconds = 6.0 if len(calls) == 2 else 0.9
            return TTSResultPayload(audio_b64="QQ==", duration_sec=seconds, metadata=VOICE)

    async def main():
        clips = ContinuerClips()
        clips.start_warming(_Speech())
        await asyncio.wait_for(clips._task, 5)
        assert clips.ready == len(CONTINUER_LINES)
        assert all(c.duration_sec == 0.9 for c in clips._clips.values())
        made = len(calls)
        clips.note_voice(dict(VOICE))
        assert clips._task.done() and len(calls) == made, "the same voice: nothing to do"
        clips.note_voice({**VOICE, "speaker_wav_basename": "voice_b"})
        assert clips.next() is None, "never the old voice beside the new one"
        await asyncio.wait_for(clips._task, 5)
        assert clips.ready == len(CONTINUER_LINES)
    asyncio.run(main())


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
    assert now - speech_end_of({"speech_ended_ms_ago": ms}, now) == timedelta(seconds=seconds)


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
