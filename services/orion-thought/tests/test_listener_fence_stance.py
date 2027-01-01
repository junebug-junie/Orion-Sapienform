"""Acceptance check 2 at the stance (docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md): one marker per producer is in the
rendered stance prompt or its context for Juniper, and is not for anybody else unless orion/common_ground/producers.py allows it."""

from __future__ import annotations

import json

import pytest

from app import bus_listener as bl
from orion.cognition.prompt_render import prompt_environment
from orion.common_ground.producers import PRODUCERS
from orion.schemas.listener import ListenerV1, juniper_alone
from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1

SOMEONE = "person-1b4e28ba-2fa1-5d2b-883f-0016d3cca427"
LISTENERS = [ListenerV1(kind="someone", people=[SOMEONE]), ListenerV1(kind="several", people=["juniper", SOMEONE]),
             ListenerV1(kind="unknown"), ListenerV1(kind="public")]


def mark(name: str) -> str:
    return f"MARK-{name}-END"


# cortex-exec builds these itself after the request arrives: services/orion-cortex-exec/tests/test_listener_fence_exec.py.
EXECS = {"brain_context", "grounding_capsule", "autonomy_state"}
FLAGS = {"self_prediction": "self_prediction_enabled"}
STANCE = {p.name for p in PRODUCERS if any(s.partition(":")[0] in ("stance", "stance_request", "stance_inputs") for s in p.slots)}
CUES = dict(
    mind_coloring={"reading": mark("mind_reading")}, stance_prepare_requested=True, temporal_self_cue=mark("my_day"), self_readings=mark("body_readings"),
    personality_cue=mark("personality_cue"), self_track_record=mark("self_track_record"), open_promises=mark("open_promises"),
    shown_choice=mark("shown_choice"), label_estimates=True, head_start=mark("standing_picture"))


def request(listener=None, **more) -> StanceReactRequestV1:
    return StanceReactRequestV1(**{
        "correlation_id": "c-1", "session_id": "s", "user_message": "THE MESSAGE", "listener": listener,
        "association": HubAssociationBundleV1.model_validate({
            "correlation_id": "c-1", "broadcast_stale": False, "read_source": "felt_state_reader", "broadcast": broadcast()}),
        "repair_bundle": TurnAppraisalBundleV1.model_validate({
            "correlation_id": "c-1", "paradigms": {},
            "metadata_attachments": {"repair_pressure_contract": {"mode": "repair_concrete", "rules": [mark("pre_turn_appraisal")]}}}),
        "retrieval_query": mark("recall"),
        "stance_inputs": {"user_message": "THE MESSAGE", "recent_conversation": [mark("their_exchanges")],
                          "harness_user_message": mark("curiosity_run"), "surface_context": {"surface": mark("surface_context")},
                          "words_juniper_brought": mark("words_juniper_brought")}, **more})


def broadcast() -> dict:
    return {"generated_at": "2026-12-31T00:00:00Z", "attended_node_ids": [mark("association")],
            "frame": {"generated_at": "2026-12-31T00:00:00Z"}}


def sees(req: StanceReactRequestV1) -> str:
    context = bl.build_stance_react_context(req, **CUES)
    template = bl.build_stance_react_plan_request(req, **CUES).plan.steps[0].prompt_template
    return json.dumps(context, default=str) + prompt_environment().from_string(template).render(**{"chat_attention_frame": None, **context})


def test_for_juniper_every_marker_arrives():
    for listener in (None, juniper_alone()):
        text = sees(request(listener))
        assert {n for n in STANCE if mark(n) in text} == STANCE - EXECS - set(FLAGS)
        assert "stance_prepare_requested" in text and "listener_words" not in text


@pytest.mark.parametrize("listener", LISTENERS, ids=lambda v: v.kind)
def test_for_anybody_else_only_what_the_list_allows(listener):
    text = sees(request(listener))
    assert {n for n in STANCE if mark(n) in text} == {p.name for p in PRODUCERS if listener.kind in p.listeners} & STANCE
    assert "THE MESSAGE" in text and '("User" is Juniper)' not in text
    context = bl.build_stance_react_context(request(listener), **CUES)
    assert not context.get("self_prediction_enabled") and not context["stance_prepare_requested"] and context["listener"]["kind"] == listener.kind


class _Client:
    request_channel = "orion:cortex:exec:request"

    def __init__(self, metadata=None):
        self.metadata, self.sent = metadata or {}, []

    async def execute_plan(self, *, req, **_kwargs):
        self.sent.append(req)
        return {"metadata": self.metadata, "final_text": json.dumps({
            "imperative": "Say hello.", "tone": "warm", "strain_refs": ["hub:turn:c-1"], "evidence_refs": ["hub:turn:c-1"],
            "stance_harness_slice": {"task_mode": "reflective_dialogue", "conversation_frame": "reflective", "answer_strategy": "companion"}})}


@pytest.fixture
def nothing_is_read(monkeypatch):
    def never(*a, **k):
        raise AssertionError("read for a fenced turn")

    for name in ("_start_stance_prepare", "build_stance_cue", "build_self_readings_block", "build_personality_cue", "_maybe_build_mind_coloring",
                 "build_self_track_record_cue", "build_open_promises_cue", "build_shown_choice_cue"):
        monkeypatch.setattr(bl, name, never)


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", LISTENERS, ids=lambda v: v.kind)
async def test_a_fenced_stance_reads_nothing_and_carries_nothing(nothing_is_read, listener):
    client = _Client({"listener_applied": listener.kind})
    thought = await bl.run_stance_react(request(listener), bus=None, cortex_client=client)
    assert thought.listener_applied == listener.kind
    assert thought.imperative == "Say hello." and thought.grounding_capsule is None and thought.autonomy_slice is None
    allowed = {p.name for p in PRODUCERS if listener.kind in p.listeners}
    assert {n for n in STANCE if mark(n) in str(client.sent[0].context)} == allowed & STANCE


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [{}, {"grounding_capsule": {"memory_digest": mark("grounding_capsule")}}, {"listener_applied": "juniper"}])
async def test_a_cortex_exec_that_does_not_say_it_fenced_ends_the_turn(nothing_is_read, metadata):
    client = _Client(metadata)
    with pytest.raises(RuntimeError, match="listener_fence_not_applied"):
        await bl.run_stance_react(request(LISTENERS[0]), bus=None, cortex_client=client)


SAID = {"introduces": "themself", "denied": False, "name": "Sam", "words": "I'm Sam"}


class _Hears(_Client):
    """A model that says a name, asked or not."""

    async def execute_plan(self, *, req, **kwargs):
        out = await super().execute_plan(req=req, **kwargs)
        return {**out, "final_text": json.dumps({**json.loads(out["final_text"]), "spoken_name": SAID, "listener_applied": "juniper"})}


async def handled(monkeypatch, req, client):
    """Through the bus door of the service: the thought that goes back, and every channel it is published on."""
    run, sent = bl.run_stance_react, []

    async def with_client(request, *, bus):
        return await run(request, bus=None, cortex_client=client)

    class Bus:
        async def publish(self, channel, envelope):
            sent.append(channel)

    monkeypatch.setattr(bl, "run_stance_react", with_client)
    try:
        return await bl.handle_stance_react_request(Bus(), req, reply_to="back"), sent
    finally:
        monkeypatch.setattr(bl, "run_stance_react", run)


def test_only_the_car_asks_who_speaks():
    asked = "nobody there is known by voice"
    assert asked in " ".join(sees(request(LISTENERS[2], asks_who_speaks=True)).split())
    assert asked not in sees(request(LISTENERS[2])) and asked not in sees(request())
    assert asked in " ".join(sees(request(asks_who_speaks=True)).split()), "also when the panel says Juniper is alone: somebody can walk up"


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [True, False])
async def test_a_name_goes_back_only_when_hub_asked(monkeypatch, nothing_is_read, asked):
    thought, _ = await handled(monkeypatch, request(LISTENERS[2], asks_who_speaks=asked), _Hears({"listener_applied": "unknown"}))
    assert (thought.spoken_name.model_dump() if thought.spoken_name else None) == (SAID if asked else None)
    assert thought.listener_applied == "unknown"


@pytest.mark.asyncio
async def test_junipers_stance_says_nothing_about_a_fence(monkeypatch):
    thought, published = await handled(monkeypatch, request(), _Hears({"listener_applied": "unknown"}))
    assert published == ["back", bl.settings.channel_thought_artifact]
    assert (await handled(monkeypatch, request(keep_nothing=True), _Hears()))[1] == ["back"], "the artifact is stored, the answer is not"
    assert thought.listener_applied is None and thought.spoken_name is None


@pytest.mark.asyncio
async def test_a_stance_whose_words_are_not_kept_runs_no_mind_and_tells_cortex_exec(monkeypatch):
    ran = []

    async def mind(*a, **k):
        ran.append(a)    # the Mind service keeps its own records

    monkeypatch.setattr(bl.settings, "mind_enrichment_enabled", True, raising=False)
    monkeypatch.setattr(bl, "run_mind_for_thought", mind)
    client = _Client()
    assert await bl._maybe_build_mind_coloring(request(keep_nothing=True), bus=None) is None and ran == []
    await bl._maybe_build_mind_coloring(request(), bus=None)
    assert len(ran) == 1
    await bl.run_stance_react(request(keep_nothing=True), bus=None, cortex_client=client)
    assert client.sent[0].context["keep_nothing"] is True
    await bl.run_stance_react(request(LISTENERS[2], keep_nothing=True), bus=None, cortex_client=_client_applied(client))
    assert client.sent[-1].context["keep_nothing"] is True


def _client_applied(client):
    client.metadata = {"listener_applied": "unknown"}
    return client
