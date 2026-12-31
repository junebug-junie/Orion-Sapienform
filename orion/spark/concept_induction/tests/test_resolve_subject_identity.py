"""Subject routing for concept induction must align with Graph autonomy (relationship vs orion)."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.chat_history import ChatHistoryMessageV1, ChatHistoryTurnV1
from orion.spark.concept_induction.bus_worker import ConceptWorker
from orion.spark.concept_induction.identity import RELATIONSHIP_SUBJECT, SELF_SUBJECT, resolve_subject_identity


def _env(payload: dict, *, source_name: str = "orion-hub") -> BaseEnvelope:
    return BaseEnvelope(
        kind="chat.history",
        source=ServiceRef(name=source_name, node="n1", version="1"),
        correlation_id=uuid4(),
        created_at=datetime.now(timezone.utc),
        payload=payload,
    )


def test_chat_history_turn_resolves_to_relationship_not_orion_hub() -> None:
    env = _env(
        {
            "prompt": "hello",
            "response": "hi there",
            "source": "hub_ws",
            "session_id": "s1",
        },
        source_name="orion-hub",
    )
    assert resolve_subject_identity(env, "orion:chat:history:turn") == RELATIONSHIP_SUBJECT


def test_orion_in_non_hub_source_still_self_for_legacy_envelopes() -> None:
    env = _env({"content": "internal note"}, source_name="orion-cortex-exec")
    assert resolve_subject_identity(env, "orion:internal:note") == SELF_SUBJECT


def test_explicit_subject_wins() -> None:
    env = _env({"subject": "orion", "prompt": "a", "response": "b"}, source_name="orion-hub")
    assert resolve_subject_identity(env, "orion:chat:history:turn") == "orion"


def _turn(**said) -> dict:
    return ChatHistoryTurnV1(source="hub_orion", prompt="hello", response="hi there", session_id="s1", **said).model_dump(mode="json")


def test_a_hub_turn_that_says_who_spoke_is_still_about_the_relationship() -> None:
    env = _env(_turn(speaker="juniper", speaker_basis="assumed", door="hub"))
    assert resolve_subject_identity(env, "orion:chat:history:turn") == RELATIONSHIP_SUBJECT
    # an event that is not a chat turn may still be about its speaker
    assert resolve_subject_identity(_env({"content": "a note", "speaker": "juniper"}), "orion:journal") == "juniper"
    worker = ConceptWorker.__new__(ConceptWorker)
    worker.cfg = SimpleNamespace(subjects=["orion", "juniper", "relationship"])
    before = worker._select_trigger_subjects(_env(_turn()), "orion:chat:history:turn", "chat_turn", "hello\nhi there")
    assert worker._select_trigger_subjects(env, "orion:chat:history:turn", "chat_turn", "hello\nhi there") == before == ["relationship"]


@pytest.mark.parametrize("said, kept", [
    ({}, True), ({"speaker": "juniper", "speaker_basis": "assumed", "door": "hub"}, True),
    ({"speaker": "orion", "speaker_basis": "none", "door": "hub"}, True),
    ({"speaker": "unknown", "speaker_basis": "none", "door": "game"}, False),
    ({"speaker": "juniper", "speaker_basis": "assumed", "door": "car"}, False),
    # social.turn.v1 and social.turn.stored.v1 have no speaker fields: a town turn is told by its room.
    ({"client_meta": {"external_room": {"platform": "aitown", "room_id": "aitown-town"}}}, False),
    ({"client_meta": {"external_room": {"platform": "hub", "room_id": "hub-direct"}}}, True)])
def test_somebody_elses_turn_does_not_reach_the_profiles(said, kept) -> None:
    worker = ConceptWorker.__new__(ConceptWorker)
    seen = []

    def text(env):
        seen.append(env)
        raise LookupError("reached")

    worker._extract_text = text
    with pytest.raises(LookupError) if kept else nullcontext():
        asyncio.run(worker.handle_envelope(_env(_turn(**said)), "orion:chat:history:turn"))
    assert bool(seen) == kept


@pytest.mark.parametrize("said, kept", [
    (None, True), ({"speaker": "juniper", "speaker_basis": "assumed", "door": "hub"}, True),
    ({"speaker": "unknown", "speaker_basis": "none", "door": "game"}, False),
    ({"speaker": "juniper", "speaker_basis": "assumed", "door": "car"}, False)])
def test_somebody_elses_single_line_does_not_reach_the_profiles(said, kept) -> None:
    """The same words also come as one line on the log channel, with who spoke under ``said``."""
    worker = ConceptWorker.__new__(ConceptWorker)
    seen = []

    def text(env):
        seen.append(env)
        raise LookupError("reached")

    worker._extract_text = text
    line = ChatHistoryMessageV1(role="user", speaker="user", content="hello", session_id="s1", said=said).model_dump(mode="json")
    with pytest.raises(LookupError) if kept else nullcontext():
        asyncio.run(worker.handle_envelope(_env(line), "orion:chat:history:log"))
    assert bool(seen) == kept


@pytest.mark.parametrize("payload, subjects", [
    (dict(role="assistant", speaker="orion-hub", content="I told Juniper about it"), ["orion"]),
    (dict(role="user", speaker="user", content="Juniper here"), ["juniper", "relationship"])])
def test_orion_naming_juniper_is_not_juniper_speaking(payload, subjects) -> None:
    worker = ConceptWorker.__new__(ConceptWorker)
    worker.cfg = SimpleNamespace(subjects=["orion", "juniper", "relationship"])
    line = ChatHistoryMessageV1(session_id="s1", **payload).model_dump(mode="json")
    assert worker._select_trigger_subjects(_env(line), "orion:chat:history:log", "chat_turn", payload["content"]) == subjects


def test_a_turn_orion_opened_that_names_juniper_is_not_filed_as_hers() -> None:
    worker = ConceptWorker.__new__(ConceptWorker)
    worker.cfg = SimpleNamespace(subjects=["orion", "juniper", "relationship"])
    env = _env(_turn(speaker="orion", speaker_basis="none", door="hub"))
    assert worker._select_trigger_subjects(env, "orion:chat:history:turn", "chat_turn", "Juniper, hello") == ["relationship"]
