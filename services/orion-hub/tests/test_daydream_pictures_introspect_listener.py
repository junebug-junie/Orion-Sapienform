"""Orion opens an old daydream picture in a turn and shows it to Juniper (issue #5432).

The first tests run the whole path in one process: the real unified turn, the real MCP server and tool, this
Hub responder, the real file store and staging folder, then the final frame and the saved history rows. Only
the governor call (it runs the tool instead of a model) and the database rows are stand-ins; the SQL itself
is tested on a real Postgres in test_daydream_pictures_pg.py.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import struct
import threading
import time
import zlib
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

import orion.hub.turn_orchestrator as turn_orchestrator
import scripts.chat_attachments as chat_attachments
import scripts.daydream_pictures_introspect_listener as dl
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.hub import turn_pictures
from orion.introspect.binding import introspect_binding_for_turn
from orion.introspect.daydream_pictures import QUERY_WORDS_SQL, RECENT_SQL, RESOLVE_SQL, SEARCH_SQL
from orion.introspect.tools import IntrospectTools, IntrospectUnknownError
from orion.introspect.transport import (
    DAYDREAM_PICTURES_REQUEST_CHANNEL,
    REQUEST_KIND,
    RESULT_KIND,
    RESULT_PREFIX,
)
from orion.reverie.visual_storage import store_visual_artifact
from orion.schemas.harness_finalize import HarnessRunV1
from orion.schemas.introspect import IntrospectRequestV1, IntrospectResultV1, IntrospectToolBindingV1
from orion.schemas.thought import HubAssociationBundleV1, StanceHarnessSliceV1, ThoughtEventV1

WHEN = datetime(2026, 12, 18, 3, 0, tzinfo=timezone.utc)


def _png(shade: int) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes([0, shade]))) + chunk(b"IEND", b""))


class _Conn:
    def __init__(self, rows, *, fail=False):
        self.rows, self.fail, self.readonly = rows, fail, []

    @asynccontextmanager
    async def transaction(self, readonly=False):
        self.readonly.append(readonly)
        yield

    async def fetch(self, sql, *args):
        if self.fail:
            raise RuntimeError("password=hunter2 host=db")
        if sql == RESOLVE_SQL:
            return [r for r in self.rows if r["sha"].startswith(args[0])][:2]
        if sql == QUERY_WORDS_SQL:
            return [{"words": 0 if args[0] == "the" else 1}]
        assert sql in (RECENT_SQL, SEARCH_SQL)
        return [{**r, "total": len(self.rows), "matched": ["orreri"]} for r in self.rows[: args[1]]]


class _Pool:
    def __init__(self, conn):
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


class _Bus:
    codec = OrionCodec()

    def __init__(self):
        self.published, self.listener = [], None

    async def publish(self, channel, envelope):
        self.published.append((channel, envelope))

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
        """The governor's side of the bus, wired straight to the Hub responder."""
        assert channel == DAYDREAM_PICTURES_REQUEST_CHANNEL
        await self.listener.handle(envelope)
        out_channel, out = self.published[-1]
        assert out_channel == reply_channel
        return {"data": self.codec.encode(out)}


@pytest.fixture
def house(tmp_path, monkeypatch):
    """A picture store with five paintings, a sandbox folder, and the responder."""
    store = tmp_path / "store"
    sandbox = tmp_path / "sandbox"
    monkeypatch.setenv("HARNESS_ATTACHMENT_SANDBOX_ROOT", str(sandbox))
    sandbox.mkdir()
    monkeypatch.setattr(chat_attachments.settings, "HUB_CHAT_ATTACHMENT_DIR", str(tmp_path / "kept"))
    monkeypatch.delenv("HUB_ATTACHMENT_STAGING_DIR", raising=False)
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_INTROSPECT_ENABLED", "true")
    pictures = [_png(i) for i in range(5)]
    shas = [store_visual_artifact(p, base_dir=store).sha256 for p in pictures]
    rows = [{"sha": s, "caption": f"A brass orrery, number {i}", "created_at": WHEN,
             "made": "daydream", "asked_for": None, "dream_id": None} for i, s in enumerate(shas)]
    bus = _Bus()
    conn = _Conn(rows)
    listener = dl.DaydreamPicturesIntrospectListener(
        pool_provider=lambda: _Pool(conn), source_ref=ServiceRef(name="orion-hub"), image_dir=str(store))
    listener.bus, bus.listener = bus, listener
    turn_pictures._TURNS.clear()
    return SimpleNamespace(store=store, sandbox=sandbox, kept=tmp_path / "kept", pictures=pictures, shas=shas, rows=rows, conn=conn,
                           bus=bus, listener=listener)


HUB_PAGE = {"surface_context": {"surface": "hub_desktop", "input_modality": "typed"}}  # as app.js sends it


def _thought(corr: str) -> ThoughtEventV1:
    return ThoughtEventV1(
        event_id="t", correlation_id=corr, session_id="s", created_at=WHEN, imperative="Answer.", tone="neutral",
        strain_refs=[], evidence_refs=[], disposition="proceed", disposition_reasons=[],
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="direct_response", conversation_frame="mixed", answer_strategy="direct"))


def _run_turn(house, use_tool, *, completes=True, run_fields=None, bus=None, **turn):
    """One unified turn whose motor is ``use_tool(call)``. Returns frames, history envelopes and the folder."""
    import scripts.chat_history as chat_history
    import scripts.thought_client as thought_client

    corr = str(uuid4())
    folder = house.sandbox / "attachments" / corr
    history: list = []

    async def dispatch(_bus, req, **_kw):
        tools = IntrospectTools(house.bus, introspect_binding_for_turn(req.reading_binding))

        async def call(**args):
            return await tools.invoke("daydream_pictures", args)

        call.tools = tools
        await use_tool(call)
        return HarnessRunV1(**{**dict(
            correlation_id=corr, final_text="Here it is.", finalize_ran=True, step_count=2,
            compliance_verdict="completed", grounding_status="grounded"), **(run_fields or {})}) if completes else None

    async def keep(_bus, envelopes, **_kw):
        history.extend(envelopes)

    kwargs = dict(reading_context="unified_chat", utterance_origin="juniper", payload=dict(HUB_PAGE), client_meta=None)
    kwargs.update(turn)
    with patch.object(turn_orchestrator, "build_hub_association_bundle", return_value=HubAssociationBundleV1(
            correlation_id=corr, broadcast=None, broadcast_stale=True, read_source="felt_state_reader")), \
         patch.object(thought_client.ThoughtClient, "react",
                      AsyncMock(return_value=thought_client.ThoughtReactResult(thought=_thought(corr)))), \
         patch.object(turn_orchestrator, "dispatch_unified_harness_run", dispatch), \
         patch.object(chat_history, "publish_chat_history", keep), \
         patch.object(chat_history, "publish_chat_turn", AsyncMock()):
        frames = asyncio.run(turn_orchestrator.execute_unified_turn(
            bus=bus or MagicMock(publish=AsyncMock()), correlation_id=corr, session_id="s", user_message="show me the orrery",
            emit_observation_fn=lambda **_kw: None, **kwargs))
    assert turn_pictures.running(corr) is None, "the turn is no longer open to the tool"
    return SimpleNamespace(frames=frames, history=history, folder=folder)


@pytest.mark.parametrize("turn, hers", [
    ({}, True),
    ({"payload": {**HUB_PAGE, "no_write": True}}, True),  # may not show a picture, still her words
    ({"utterance_origin": None}, False),
    ({"utterance_origin": "orion"}, False),
    ({"reading_context": "curiosity", "utterance_origin": "orion"}, False),
])
def test_the_running_turn_knows_whether_juniper_wrote_it(house, turn, hers) -> None:
    """record_correction reads this before it stores that she agreed."""
    seen = []

    async def use_tool(_call):
        [running] = turn_pictures._TURNS.values()
        seen.append(running.from_juniper)

    _run_turn(house, use_tool, **turn)
    assert seen == [hers]


@pytest.mark.parametrize("message", [str(uuid4()), None])
def test_the_running_turn_knows_which_message_it_answers(house, message) -> None:
    seen = []

    async def use_tool(_call):
        [running] = turn_pictures._TURNS.values()
        seen.append((running.message_id, running.correlation_id, running.from_juniper))

    durable = dict(bus=MagicMock(publish=AsyncMock()), persist_correlation_id=message, persist_attempt=2) if message else {}
    _run_turn(house, use_tool, **durable)
    [(message_id, attempt_id, hers)] = seen
    assert hers and message_id == (message or attempt_id) and (message_id == attempt_id) is (message is None)


def test_a_turn_opens_an_old_picture_and_shows_it_to_juniper(house) -> None:
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session

    from orion.introspect.mcp_server import build_server

    sha, seen = house.shas[2], {}

    async def use_tool(call):
        async with create_connected_server_and_client_session(build_server(call.tools)) as client:
            assert "daydream_pictures" in {t.name for t in (await client.list_tools()).tools}
            response = await client.call_tool("daydream_pictures", {"picture": sha[:12], "show_juniper": True})
            assert not response.isError
            seen["item"] = json.loads(response.content[0].text)["items"][0]
            # What Orion's Read tool opens, while the turn runs.
            seen["bytes"] = Path(seen["item"]["extra"]["path"]).read_bytes()

    stamp = {"in_reply_to": "m-1"}
    turn = _run_turn(house, use_tool, client_meta=stamp)

    assert seen["bytes"] == house.pictures[2]
    assert seen["item"]["extra"]["picture"] == sha and seen["item"]["extra"]["shown_to_juniper"] is True
    assert seen["item"]["extra"]["caption_by"] == "a vision host, not you"
    shown = [{"origin": "daydream", "sha256": sha, "caption": "A brass orrery, number 2"}]
    assert turn.frames[-1]["type"] == "final" and turn.frames[-1]["attachments"] == shown
    # orion-sql-writer keeps the last client_meta of a turn, so every envelope must carry the picture.
    assert [e.payload.role for e in turn.history] == ["user", "assistant"]
    assert all(e.payload.client_meta == {"in_reply_to": "m-1", "attachments": shown} for e in turn.history)
    assert stamp == {"in_reply_to": "m-1"}, "the caller's own stamp is not changed"
    assert not turn.folder.exists(), "a folder only the tool wrote is still cleaned up"


def test_the_picture_survives_a_reply_that_skipped_its_reflection(house) -> None:
    async def use_tool(call):
        await call(picture=house.shas[0], show_juniper=True)

    turn = _run_turn(house, use_tool, run_fields={"finalize_degraded_reason": "substrate_down", "finalize_ran": False})
    assert turn.frames[0]["type"] == "turn_degraded" and "attachments" not in turn.frames[0]
    assert turn.frames[-1]["attachments"][0]["sha256"] == house.shas[0]
    assert all(e.payload.client_meta["attachments"] for e in turn.history)


def test_looking_without_showing_puts_nothing_under_the_reply(house) -> None:
    async def use_tool(call):
        out = await call(picture=house.shas[0])
        assert out["items"][0]["extra"]["shown_to_juniper"] is False

    turn = _run_turn(house, use_tool, client_meta={"in_reply_to": "m-1"})
    assert "attachments" not in turn.frames[-1]
    assert all(e.payload.client_meta == {"in_reply_to": "m-1"} for e in turn.history)


def test_a_failed_turn_shows_no_picture(house) -> None:
    async def use_tool(call):
        await call(picture=house.shas[0], show_juniper=True)

    turn = _run_turn(house, use_tool, run_fields={"final_text": "", "finalize_ran": False})
    assert turn.frames[-1]["type"] == "turn_error" and "attachments" not in turn.frames[-1]
    assert turn.history == []


def test_a_later_turn_clears_what_an_unfinished_one_left(house) -> None:
    async def use_tool(call):
        await call(picture=house.shas[0])

    left = _run_turn(house, use_tool, completes=False).folder
    assert _run_turn(house, use_tool).folder.exists() is False and left.exists(), "a day has not passed"
    old = left.stat().st_mtime - 25 * 3600
    os.utime(left, (old, old))
    _run_turn(house, use_tool)
    assert not left.exists()


@pytest.mark.parametrize("reading_binding", [True, False])
def test_what_an_earlier_attempt_showed_is_on_the_reply_of_a_durable_message(house, monkeypatch, reading_binding) -> None:
    """Orion was told "shown to Juniper", so a retry must not lose it. The four places are counted per message."""
    message = dict(bus=MagicMock(publish=AsyncMock()), persist_correlation_id=str(uuid4()), chat_retry_remains=True)

    async def first(call):
        await call(picture=house.shas[0], show_juniper=True)

    async def second(call):
        if reading_binding:
            await call(picture=house.shas[1], show_juniper=True)
            for sha in house.shas[2:4]:
                await call(picture=sha)
            with pytest.raises(IntrospectUnknownError, match="already opened 4"):
                await call(picture=house.shas[4])

    assert _run_turn(house, first, completes=False, persist_attempt=1, **message).history == []
    if not reading_binding:    # this attempt has no picture tool
        monkeypatch.setattr(turn_orchestrator.turn_pictures, "begin", lambda *_a, **_kw: None)
    turn = _run_turn(house, second, persist_attempt=2, **message)
    wanted = house.shas[:2] if reading_binding else house.shas[:1]
    assert [p["sha256"] for p in turn.frames[-1]["attachments"]] == wanted
    assert len(turn.history) == 2
    assert all([p["sha256"] for p in e.payload.client_meta["attachments"]] == wanted for e in turn.history)
    other = _run_turn(house, AsyncMock(), persist_attempt=1, **{**message, "persist_correlation_id": str(uuid4())})
    assert "attachments" not in other.frames[-1], "another message's pictures stay its own"


def test_a_turn_hub_stopped_waiting_for_keeps_its_files_and_loses_the_tool(house) -> None:
    async def use_tool(call):
        await call(picture=house.shas[0])

    turn = _run_turn(house, use_tool, completes=False)
    assert turn.frames[-1]["error"] == "harness_rpc_timeout"
    assert len(list(turn.folder.iterdir())) == 1, "the governor may still be reading it"


@pytest.mark.parametrize("turn, may_open", [
    (dict(reading_context="curiosity", utterance_origin="orion"), True),
    (dict(payload={**HUB_PAGE, "no_write": True}), True),
    (dict(payload={**HUB_PAGE, "x_no_write": True}), True),
    (dict(reading_context="curiosity"), True),
    (dict(payload={"surface_context": {"surface": "retro"}}), True),  # the game page draws only text
    (dict(payload={}), True),  # a script or a coding session posting to /api/chat: no page at all
    (dict(payload={"surface_context": {"surface": "a_page_added_later"}}), True),
    (dict(payload={"surface_context": "hub_desktop"}), True),
    (dict(payload={"surface_context": {"surface": ["hub_desktop"]}}), True),
    (dict(turn_origin="car_voice"), True),  # the car speaks the reply
    (dict(client_meta={"audio_origin": "car"}), True),
    (dict(utterance_origin=None), True),  # someone else's words, relayed from a social room
])
def test_only_a_saved_chat_turn_with_juniper_can_show(house, turn, may_open) -> None:
    async def use_tool(call):
        with pytest.raises(IntrospectUnknownError, match="only a saved chat turn with Juniper"):
            await call(picture=house.shas[0], show_juniper=True)
        assert (await call(picture=house.shas[0]))["ok"] is may_open

    out = _run_turn(house, use_tool, **turn)
    assert "attachments" not in out.frames[-1]


def test_one_turn_opens_at_most_four_and_a_repeat_is_free(house) -> None:
    async def use_tool(call):
        for sha in [*house.shas[:4], house.shas[0]]:
            await call(picture=sha)
        with pytest.raises(IntrospectUnknownError, match="already opened 4"):
            await call(picture=house.shas[4])

    _run_turn(house, use_tool)


def test_a_picture_that_could_not_be_opened_does_not_use_up_a_place(house) -> None:
    (house.store / f"{house.shas[4]}.png").write_bytes(b"not the picture")

    async def use_tool(call):
        with pytest.raises(IntrospectUnknownError, match="its hash is wrong"):
            await call(picture=house.shas[4], show_juniper=True)
        (house.store / f"{house.shas[4]}.png").unlink()
        with pytest.raises(IntrospectUnknownError, match="file is missing"):
            await call(picture=house.shas[4])
        for sha in house.shas[:4]:
            await call(picture=sha)

    turn = _run_turn(house, use_tool)
    assert "attachments" not in turn.frames[-1], "wrong bytes are never shown"


def test_a_write_that_ends_after_its_turn_leaves_no_file(house, monkeypatch) -> None:
    turn = turn_pictures.begin("late", can_show=True)
    real = dl.stage_picture_bytes

    def slow(data, **kw):
        staged = real(data, **kw)
        turn_pictures.end(turn)  # the reply landed while the file was being written
        return staged

    monkeypatch.setattr(dl, "stage_picture_bytes", slow)
    result = _ask(house, {"picture": house.shas[0], "show_juniper": True}, trace="late")
    assert not result.ok and "the turn ended first" in result.error
    assert not (house.sandbox / "attachments" / "late").exists() and turn.shown == []


def test_a_slow_store_is_given_up_before_the_tool_does_and_never_shows_later(house, monkeypatch) -> None:
    """Orion was told it was not shown, so it must not turn up under the reply. The turn still ends cleanly."""
    from orion.introspect.tools import RPC_TIMEOUT_SEC

    assert dl.ANSWER_LIMIT_SEC < RPC_TIMEOUT_SEC
    monkeypatch.setattr(dl, "ANSWER_LIMIT_SEC", 0.2)
    gate, real = threading.Event(), dl.load_visual_artifact

    def slow(sha, **kw):
        assert gate.wait(10)
        return real(sha, **kw)

    async def use_tool(call):
        monkeypatch.setattr(dl, "load_visual_artifact", slow)
        with pytest.raises(IntrospectUnknownError, match="took too long"):
            await call(picture=house.shas[0], show_juniper=True)
        gate.set()  # the read ends while the turn is still running
        monkeypatch.setattr(dl, "load_visual_artifact", real)
        monkeypatch.setattr(dl, "ANSWER_LIMIT_SEC", 10.0)
        for sha in house.shas[1:]:  # and it did not use up a place
            await call(picture=sha)

    turn = _run_turn(house, use_tool)
    assert "attachments" not in turn.frames[-1]
    assert not turn.folder.exists()


def test_a_read_that_ends_after_the_limit_and_the_turn_leaves_no_file(house, monkeypatch) -> None:
    monkeypatch.setattr(dl, "ANSWER_LIMIT_SEC", 0.2)
    turn = turn_pictures.begin("late", can_show=True)
    gate, real = threading.Event(), dl.load_visual_artifact
    written = []

    def slow(sha, **kw):
        assert gate.wait(10)
        return real(sha, **kw)

    def stage(data, **kw):
        written.append(real_stage(data, **kw))
        return written[-1]

    real_stage = dl.stage_picture_bytes
    monkeypatch.setattr(dl, "load_visual_artifact", slow)
    monkeypatch.setattr(dl, "stage_picture_bytes", stage)
    publish = house.bus.publish

    async def publish_then_end(channel, envelope):
        await publish(channel, envelope)
        turn_pictures.end(turn)
        gate.set()  # asyncio.run waits for the thread before _ask returns

    monkeypatch.setattr(house.bus, "publish", publish_then_end)
    result = _ask(house, {"picture": house.shas[0], "show_juniper": True}, trace="late")
    assert not result.ok and "took too long" in result.error
    assert len(written) == 1, "the abandoned thread did write"
    assert not (house.sandbox / "attachments" / "late").exists() and turn.shown == [] and turn.opened == []


def test_a_database_that_hangs_even_on_cancel_does_not_hold_the_listener(house, monkeypatch) -> None:
    """asyncpg's rollback after a cancel has no time limit. The answer must not wait for it."""
    monkeypatch.setattr(dl, "ANSWER_LIMIT_SEC", 0.2)

    @asynccontextmanager
    async def stuck(readonly=False):
        try:
            await asyncio.sleep(30)  # the server stopped answering; the cancel lands here
            yield
        finally:
            await asyncio.sleep(3)  # and so does nothing about the rollback

    monkeypatch.setattr(house.conn, "transaction", stuck)
    seen = {}
    publish = house.bus.publish

    async def timed(channel, envelope):
        seen["at"] = time.monotonic()
        await publish(channel, envelope)

    monkeypatch.setattr(house.bus, "publish", timed)
    began = time.monotonic()
    assert _ask(house, {}).error == dl.QUERY_UNAVAILABLE
    assert seen["at"] - began < 2


def test_a_picture_ready_only_after_the_limit_is_not_shown(house) -> None:
    """The event loop can stall and resume the finished work before it notices the time limit."""
    turn = turn_pictures.begin("t", can_show=True)
    binding = IntrospectToolBindingV1(
        invocation_context="unified_chat", parent_run_id="r", parent_trace_id="t", memory_allowed=True)

    async def past_the_deadline():
        await house.listener._open(house.shas[0], True, binding, asyncio.get_running_loop().time() - 1)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(past_the_deadline())
    assert turn.shown == [] and turn.opened == []


def test_stopping_the_listener_stops_the_work_it_waits_for(house, monkeypatch) -> None:
    monkeypatch.setattr(dl.DaydreamPicturesIntrospectListener, "answer", lambda *_a: asyncio.sleep(30))

    async def run():
        waiting = asyncio.create_task(house.listener._in_time(None, None, WHEN, 20.0))
        await asyncio.sleep(0.05)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        await asyncio.sleep(0)
        assert not house.listener._working

    asyncio.run(run())


def test_time_spent_waiting_behind_another_request_counts(house) -> None:
    turn = turn_pictures.begin("t", can_show=True)
    old = datetime.now(timezone.utc) - timedelta(seconds=dl.ANSWER_LIMIT_SEC + 1)
    result = _ask(house, {"picture": house.shas[0], "show_juniper": True}, trace="t", created_at=old)
    assert not result.ok and "took too long" in result.error and turn.shown == []
    assert _ask(house, {}, created_at=old).error == dl.QUERY_UNAVAILABLE


def test_a_folder_the_governor_cannot_see_is_refused(house, tmp_path, monkeypatch) -> None:
    """Hub's writable mount and the sandbox are not the same directory: the path would lead Orion nowhere."""
    from orion.harness import attachment_staging

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(attachment_staging, "HUB_STAGING_MOUNT", str(elsewhere))
    monkeypatch.setenv("HUB_ATTACHMENT_STAGING_DIR", str(elsewhere))
    turn = turn_pictures.begin("t", can_show=True)
    result = _ask(house, {"picture": house.shas[0], "show_juniper": True}, trace="t")
    assert not result.ok and "could not put the file where this turn can read it" in result.error
    assert turn.shown == [] and turn.opened == []
    assert list(elsewhere.rglob("*.png")), "the write worked; only the path check refused it"


# --- the responder on its own -------------------------------------------------

def _ask(house, args, *, trace="no-such-turn", reply_to=None, operation="daydream_pictures", created_at=None):
    corr = uuid4()
    binding = IntrospectToolBindingV1(
        invocation_context="unified_chat", parent_run_id="r", parent_trace_id=trace, memory_allowed=True)
    before = len(house.bus.published)
    asyncio.run(house.listener.handle(BaseEnvelope(
        kind=REQUEST_KIND, correlation_id=corr, source=ServiceRef(name="orion-harness-governor"),
        reply_to=reply_to or f"{RESULT_PREFIX}{corr}", created_at=created_at or datetime.now(timezone.utc),
        payload=IntrospectRequestV1(operation=operation, binding=binding, args=args).model_dump(mode="json"))))
    if len(house.bus.published) == before:
        return None
    channel, envelope = house.bus.published[-1]
    assert channel == f"{RESULT_PREFIX}{corr}" and envelope.kind == RESULT_KIND
    return IntrospectResultV1.model_validate(envelope.payload)


def test_a_list_needs_no_running_turn_and_an_open_does(house) -> None:
    listed = _ask(house, {"limit": 2})
    assert listed.ok and listed.total_available == 5 and [i.extra["picture"] for i in listed.items] == house.shas[:2]
    assert house.conn.readonly == [True]
    opened = _ask(house, {"picture": house.shas[0]})
    assert not opened.ok and "running in Hub" in opened.error
    assert not (house.sandbox / "attachments").exists()


def test_a_missing_or_shared_id_start_is_said_in_words(house) -> None:
    turn_pictures.begin("t", can_show=True)
    assert "not found" in _ask(house, {"picture": "f" * 12 + "0"}, trace="t").error
    house.rows.append({**house.rows[0], "sha": house.shas[0][:12] + "f" * 52})
    assert "more than one picture" in _ask(house, {"picture": house.shas[0][:12]}, trace="t").error


def test_a_query_of_common_words_is_not_reported_as_no_match(house) -> None:
    assert _ask(house, {"query": "orrery"}).items[0].extra["matched_words"] == ["orreri"]
    result = _ask(house, {"query": "the"})
    assert not result.ok and result.error.startswith("not searched")


def test_a_database_failure_is_unknown_and_leaks_no_detail(house) -> None:
    house.conn.fail = True
    result = _ask(house, {})
    assert not result.ok and result.error == dl.QUERY_UNAVAILABLE
    house.listener.pool_provider = lambda: None
    assert "answer unknown" in _ask(house, {}).error


def test_other_reply_channels_and_operations_are_not_answered(house) -> None:
    assert _ask(house, {}, reply_to="orion:somewhere:else") is None
    assert "not answered here" in _ask(house, {}, operation="node_history").error
    assert _ask(house, {"show_juniper": True}).error.startswith("invalid daydream_pictures request")


def test_orion_is_given_the_governors_path_not_hubs(tmp_path) -> None:
    from orion.harness.attachment_staging import stage_picture_bytes

    (tmp_path / "mount").mkdir()
    staged = stage_picture_bytes(_png(1), correlation_id="t", root=tmp_path / "sandbox", write_root=tmp_path / "mount")
    assert staged.path.startswith(str(tmp_path / "sandbox"))
    assert (tmp_path / "mount" / "t" / Path(staged.path).name).read_bytes() == _png(1)


@pytest.mark.parametrize("made, why", [("dream", {"dream_id": "dream:153"}), ("asked", {"asked_for": "a lamp"})])
def test_a_dream_or_asked_for_picture_is_shown_as_what_it_is(house, made, why) -> None:
    house.rows[0].update(made=made, **why)
    seen = {}

    async def use_tool(call):
        seen.update((await call(picture=house.shas[0], show_juniper=True))["items"][0])

    turn = _run_turn(house, use_tool)
    assert seen["kind"] == f"{made}_picture"
    assert (seen["extra"].get("dream_id"), seen["extra"].get("you_asked_for")) == (why.get("dream_id"), why.get("asked_for"))
    [shown] = turn.frames[-1]["attachments"]
    assert shown["origin"] == made and shown["sha256"] == house.shas[0]


def test_a_file_from_orions_folder_is_shown_and_kept(house) -> None:
    drawing = house.sandbox / "scratch" / "orbit.png"
    drawing.parent.mkdir()
    drawing.write_bytes(_png(99))
    sha = hashlib.sha256(_png(99)).hexdigest()

    async def use_tool(call):
        out = await call(path=str(drawing), show_juniper=True)
        [item] = out["items"]
        assert item["extra"]["shown_to_juniper"] is True
        assert "will be under your reply" in item["text"] and item["epistemic_status"] == "unsettled"  # not saved yet
        assert sorted(p.name for p in house.sandbox.rglob("*")) == ["orbit.png", "scratch"], "Hub writes nothing there"
        drawing.unlink()  # Orion's folder is swept; her page draws the kept copy
        # Another day: the now line prints this id, and the tool finds the kept copy by it.
        house.rows.append({"sha": sha, "caption": "orbit.png", "created_at": WHEN, "made": "file",
                           "asked_for": None, "dream_id": None})
        again = (await call(picture=sha[:12]))["items"][0]
        assert Path(again["extra"]["path"]).read_bytes() == _png(99) and again["extra"]["caption_by"] is None

    turn = _run_turn(house, use_tool)
    shown = [{"origin": "file", "sha256": sha, "caption": "orbit.png"}]
    assert turn.frames[-1]["attachments"] == shown
    assert all(e.payload.client_meta["attachments"] == shown for e in turn.history)
    assert chat_attachments.load_bytes(sha) == (_png(99), "image/png")


def test_a_page_cannot_plant_a_picture_as_orions(house) -> None:
    """The finder trusts origin "file" on a saved row, because only Hub writes it, when Orion shows a file."""
    planted = {"attachments": [{"origin": "file", "sha256": "ab" * 32, "caption": "planted.png"}]}

    async def use_tool(call):
        await call(picture=house.shas[0], show_juniper=True)

    turn = _run_turn(house, use_tool, payload={**HUB_PAGE, **planted, "client_meta": planted})
    assert [[p["sha256"] for p in e.payload.client_meta["attachments"]] for e in turn.history] == [[house.shas[0]]] * 2


def test_a_file_that_may_not_be_shown_is_refused_and_not_kept(house, monkeypatch) -> None:
    outside = house.sandbox.parent / "outside.png"
    outside.write_bytes(_png(98))
    (house.sandbox / "link.png").symlink_to(outside)
    (house.sandbox / "notes.png").write_text("not an image")
    (house.sandbox / "big.png").write_bytes(_png(97) + b"0" * 2000)
    monkeypatch.setattr(chat_attachments.settings, "HUB_CHAT_ATTACHMENT_MAX_BYTES", 1000)
    root = str(house.sandbox)

    async def use_tool(call):
        for path, why in [(str(outside), "is outside"), (f"{root}/link.png", "is outside"),
                          (f"{root}/../outside.png", "is outside"), (f"{root}/none.png", "no file at that path"),
                          (root, "not a file"), (f"{root}/notes.png", "unsupported attachment type"),
                          (f"{root}/big.png", "larger than 1000 bytes")]:
            with pytest.raises(IntrospectUnknownError, match=why):
                await call(path=path, show_juniper=True)
        for sha in house.shas[:4]:  # none of those used up a place
            await call(picture=sha)
        (house.sandbox / "fifth.png").write_bytes(_png(96))
        with pytest.raises(IntrospectUnknownError, match="already opened 4"):
            await call(path=f"{root}/fifth.png", show_juniper=True)

    turn = _run_turn(house, use_tool)
    assert "attachments" not in turn.frames[-1]
    assert not house.kept.exists() or not list(house.kept.iterdir())


def test_a_file_cannot_be_shown_where_no_picture_can(house) -> None:
    (house.sandbox / "a.png").write_bytes(_png(95))

    async def use_tool(call):
        with pytest.raises(IntrospectUnknownError, match="only a saved chat turn with Juniper"):
            await call(path=str(house.sandbox / "a.png"), show_juniper=True)

    _run_turn(house, use_tool, payload={"surface_context": {"surface": "retro"}})
    assert not house.kept.exists()


def test_a_file_that_is_ready_only_after_the_limit_is_not_shown(house) -> None:
    (house.sandbox / "a.png").write_bytes(_png(94))
    turn = turn_pictures.begin("t", can_show=True)
    binding = IntrospectToolBindingV1(
        invocation_context="unified_chat", parent_run_id="r", parent_trace_id="t", memory_allowed=True)

    async def past_the_deadline():
        await house.listener._show_file(str(house.sandbox / "a.png"), binding, asyncio.get_running_loop().time() - 1)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(past_the_deadline())
    assert turn.shown == [] and turn.opened == []


def test_a_copy_of_a_painting_is_shown_as_the_painting_and_an_upload_is_never_orions(house) -> None:
    async def use_tool(call):
        copy = (await call(picture=house.shas[1]))["items"][0]["extra"]["path"]
        assert (await call(path=copy, show_juniper=True))["items"][0]["kind"] == "daydream_picture"
        upload = Path(copy).with_name("me.png")
        upload.write_bytes(_png(93))
        with pytest.raises(IntrospectUnknownError, match="Juniper has that one already"):
            await call(path=str(upload), show_juniper=True)

    turn = _run_turn(house, use_tool)
    assert turn.frames[-1]["attachments"] == [
        {"origin": "daydream", "sha256": house.shas[1], "caption": "A brass orrery, number 1"}]
    assert not house.kept.exists()
