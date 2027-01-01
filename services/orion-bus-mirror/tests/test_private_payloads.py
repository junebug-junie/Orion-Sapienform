"""The raw log never holds what the body car saw: Orion can forget a place, and this copy would outlive that."""
from __future__ import annotations

import asyncio
import sqlite3
from unittest.mock import AsyncMock, patch

import pytest

from app.main import _serialize_envelope, mirror_bus
from app.private_payloads import KEPT_FIELDS, for_the_log
from app.settings import settings
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import HeartbeatOnly
from orion.core.bus.codec import OrionCodec
from orion.core.bus.not_kept import keeping_nothing, marked
from orion.schemas.physical_body_roam import BodyPlaceReplyV1, BodyPlaceRequestV1, BodyRoamDecisionV1
from tests.test_mirror_resubscribe import _DropsFirstSubscribeBus, _until

SECRETS = ("place-1a2b", "a hallway", "sofa", "ab" * 32, "0.123456", "c0de42")


def _env(payload, kind="k"):
    return BaseEnvelope(kind=kind, source=ServiceRef(name="t"), payload=payload)


def _messages() -> list[tuple[str, dict]]:
    decision = {"decision_id": "brd-1", "roam_id": "roam-1", "outcome": "chose", "chosen": "left", "caption": "a hallway",
                "look_sha256": "ab" * 32, "place_id": "place-1a2b", "look_embedding": [0.123456], "belief": {"place-1a2b": 1.0},
                "options": [{"option_id": "left", "things": ["sofa"]}], "map_state": "writing"}
    view = {"artifact_id": "a", "inputs": {"stream_id": "body_car", "percept_sha256": "ab" * 32},
            "outputs": {"caption": {"text": "a hallway"}, "embedding": {"vector": [0.123456]}}}
    return [("orion:body_roam:decision", decision), ("orion:vision:artifacts", view),
            ("orion:body_place:request", {"request_id": "q", "op": "forget", "target_id": "place-1a2b", "code": "c0de42"}),
            ("orion:body_place:reply", {"request_id": "q", "op": "forget", "target_id": "place-1a2b", "ok": True, "code": "c0de42"})]


@pytest.mark.asyncio
async def test_no_row_of_the_log_holds_what_the_car_saw(tmp_path, monkeypatch) -> None:
    codec = OrionCodec()
    other = ("orion:vision:artifacts", {"inputs": {"stream_id": "cam0"}, "outputs": {"caption": {"text": "a desk"}}})
    raw = [{"type": "pmessage", "channel": c.encode(), "data": codec.encode(_env(p))} for c, p in [*_messages(), other]]
    raw.append({"type": "pmessage", "channel": b"orion:body_roam:decision", "data": b'{"caption": "a hallway", "place_id": "place-1a2b"}'})
    bus = _DropsFirstSubscribeBus(raw)
    bus.codec, bus.connect, bus.close = codec, AsyncMock(), AsyncMock()
    db = tmp_path / "mirror.sqlite"
    monkeypatch.setattr(settings, "MIRROR_PARQUET_DIR", str(tmp_path / "parquet"))
    monkeypatch.setattr(settings, "MIRROR_SQLITE_PATH", str(db))
    monkeypatch.setattr(settings, "MIRROR_GRAPH_ENABLED", False)

    def rows() -> list[tuple]:
        with sqlite3.connect(db) as conn:
            try:
                return conn.execute("SELECT channel, envelope_json FROM bus_events WHERE channel LIKE 'orion:%'").fetchall()
            except sqlite3.OperationalError:
                return []

    with patch("app.main.OrionBusAsync", return_value=bus), patch(
        "app.main.build_heartbeat_chassis", return_value=AsyncMock(spec=HeartbeatOnly)
    ):
        task = asyncio.create_task(mirror_bus())
        try:
            await _until(lambda: len(rows()) == len(raw))
        finally:   # a failed wait must not leave the mirror running: pytest would hang on it
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    text = str(rows())
    assert not [s for s in SECRETS if s in text]
    assert "brd-1" in text and "chose" in text and "a desk" in text  # the rest is still recorded


def test_every_field_that_is_kept_exists_and_none_can_name_a_place() -> None:
    for model, channel in ((BodyRoamDecisionV1, "orion:body_roam:decision"), (BodyPlaceRequestV1, "orion:body_place:request"),
                           (BodyPlaceReplyV1, "orion:body_place:reply")):
        kept = set(KEPT_FIELDS[channel])
        assert kept <= set(model.model_fields)
        assert not kept & {"place_id", "target_id", "refusal_id", "caption", "options", "belief", "route_guess", "code"}


def test_another_message_is_recorded_as_it_came() -> None:
    decoded = OrionCodec().decode(OrionCodec().encode(_env({"text": "hello"})))
    assert for_the_log("orion:chat", decoded) is decoded and "hello" in _serialize_envelope(decoded)


@pytest.mark.parametrize("channel", ["orion:stt:intake", "orion:stt:result:1", "orion:tts:intake", "orion:tts:result:1", "orion:thought:request",
                                     "orion:harness:run:request:fenced", "orion:exec:request", "orion:spark:introspect:candidate"])
def test_of_a_turn_that_is_not_kept_only_the_fact_is_recorded(channel) -> None:
    """"Don't keep what is said": the clip, the words, the spoken reply and every model request of that turn."""
    words = {"audio_b64": "CLIP", "text": "WORDS", "context": {"user_message": "WORDS"}}
    with keeping_nothing():
        sent = OrionCodec().encode(marked(_env(words, kind="tts.synthesize.request")))
    row = _serialize_envelope(for_the_log(channel, OrionCodec().decode(sent)))
    assert "CLIP" not in row and "WORDS" not in row and "tts.synthesize.request" in row and "not_kept" in row
    broken = sent.replace(b'"kind"', b'"no_such_field":1,"kind"')
    row = _serialize_envelope(for_the_log(channel, OrionCodec().decode(broken)))
    assert "CLIP" not in row and "WORDS" not in row, "also when it cannot be read"
    assert "WORDS" in _serialize_envelope(for_the_log(channel, OrionCodec().decode(OrionCodec().encode(_env(words)))))
