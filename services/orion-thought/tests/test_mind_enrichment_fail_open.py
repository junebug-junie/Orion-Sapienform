from __future__ import annotations

import importlib
from uuid import uuid4

import httpx
import pytest

from orion.mind.v1 import MindHandoffBriefV1, MindRunResultV1
from orion.schemas.mind.artifact import MindRunArtifactV1
from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1


class _FakeCortexClient:
    def __init__(self, exec_result: dict) -> None:
        self._exec_result = exec_result
        self.captured_context = None

    async def execute_plan(self, *, req, **_kwargs) -> dict:
        self.captured_context = req.context
        return self._exec_result


def _request() -> StanceReactRequestV1:
    return StanceReactRequestV1(
        correlation_id="corr-1",
        session_id="sess-1",
        user_message="how are you today?",
        association=HubAssociationBundleV1(
            correlation_id="corr-1",
            broadcast=None,
            broadcast_stale=True,
            read_source="hub_sql_fallback",
        ),
        repair_bundle=None,
        stance_inputs={"user_message": "how are you today?"},
    )


def _stance_json() -> str:
    return (
        '{"imperative":"Stay present with Juniper.","tone":"warm",'
        '"strain_refs":["hub:turn:corr-1"],"evidence_refs":["hub:turn:corr-1"],'
        '"stance_harness_slice":{"task_mode":"reflective_dialogue",'
        '"conversation_frame":"reflective","answer_strategy":"companion"}}'
    )


@pytest.mark.asyncio
async def test_enrichment_disabled_is_baseline(monkeypatch):
    monkeypatch.setenv("ORION_THOUGHT_MIND_ENRICHMENT_ENABLED", "false")
    import app.settings as s
    importlib.reload(s)
    import app.bus_listener as bl
    importlib.reload(bl)

    client = _FakeCortexClient({"final_text": _stance_json(), "metadata": {}})
    thought = await bl.run_stance_react(_request(), bus=None, cortex_client=client)
    assert thought.imperative == "Stay present with Juniper."
    assert "mind_coloring" not in client.captured_context


@pytest.mark.asyncio
async def test_enrichment_enabled_but_mind_fails_open(monkeypatch):
    monkeypatch.setenv("ORION_THOUGHT_MIND_ENRICHMENT_ENABLED", "true")
    import app.settings as s
    importlib.reload(s)
    import app.mind_enrichment as me
    importlib.reload(me)
    import app.bus_listener as bl
    importlib.reload(bl)

    async def _boom(*_a, **_k):
        return None  # simulate Mind timeout/error → fail-open

    monkeypatch.setattr(bl, "run_mind_for_thought", _boom)

    client = _FakeCortexClient({"final_text": _stance_json(), "metadata": {}})
    thought = await bl.run_stance_react(_request(), bus=None, cortex_client=client)
    assert thought.imperative == "Stay present with Juniper."
    assert "mind_coloring" not in client.captured_context


@pytest.mark.asyncio
async def test_enrichment_enabled_meaningful_injects_coloring(monkeypatch):
    monkeypatch.setenv("ORION_THOUGHT_MIND_ENRICHMENT_ENABLED", "true")
    import app.settings as s
    importlib.reload(s)
    import app.mind_enrichment as me
    importlib.reload(me)
    import app.bus_listener as bl
    importlib.reload(bl)

    async def _mind(*_a, **_k):
        return MindRunResultV1(
            mind_run_id=uuid4(),
            ok=True,
            snapshot_hash="hash-1",
            brief=MindHandoffBriefV1(mind_quality="meaningful_synthesis"),
            mind_quality="meaningful_synthesis",
        )

    monkeypatch.setattr(bl, "run_mind_for_thought", _mind)
    monkeypatch.setattr(
        bl,
        "select_mind_coloring",
        lambda *_a, **_k: {"attention_frontier": [], "reflective_themes": ["continuity"]},
    )

    client = _FakeCortexClient({"final_text": _stance_json(), "metadata": {}})
    thought = await bl.run_stance_react(_request(), bus=None, cortex_client=client)
    assert client.captured_context["mind_coloring"] == {
        "attention_frontier": [],
        "reflective_themes": ["continuity"],
    }
    assert thought.imperative == "Stay present with Juniper."


@pytest.mark.asyncio
async def test_enrichment_selector_raises_fails_open(monkeypatch):
    monkeypatch.setenv("ORION_THOUGHT_MIND_ENRICHMENT_ENABLED", "true")
    import app.settings as s
    importlib.reload(s)
    import app.mind_enrichment as me
    importlib.reload(me)
    import app.bus_listener as bl
    importlib.reload(bl)

    async def _mind(*_a, **_k):
        return object()  # non-None so the selector is reached

    def _boom_selector(*_a, **_k):
        raise RuntimeError("selector blew up")

    monkeypatch.setattr(bl, "run_mind_for_thought", _mind)
    monkeypatch.setattr(bl, "select_mind_coloring", _boom_selector)

    client = _FakeCortexClient({"final_text": _stance_json(), "metadata": {}})
    thought = await bl.run_stance_react(_request(), bus=None, cortex_client=client)
    assert thought.imperative == "Stay present with Juniper."
    assert "mind_coloring" not in client.captured_context


@pytest.mark.asyncio
async def test_enrichment_passes_utterance_origin_to_selector(monkeypatch):
    monkeypatch.setenv("ORION_THOUGHT_MIND_ENRICHMENT_ENABLED", "true")
    import app.settings as s
    importlib.reload(s)
    import app.mind_enrichment as me
    importlib.reload(me)
    import app.bus_listener as bl
    importlib.reload(bl)

    captured: dict = {}

    async def _mind(*_a, **_k):
        return MindRunResultV1(
            mind_run_id=uuid4(),
            ok=True,
            snapshot_hash="hash-1",
            brief=MindHandoffBriefV1(mind_quality="meaningful_synthesis"),
            mind_quality="meaningful_synthesis",
        )

    def _selector(*_a, **kwargs):
        captured.update(kwargs)
        return {"reflective_themes": ["continuity"]}

    monkeypatch.setattr(bl, "run_mind_for_thought", _mind)
    monkeypatch.setattr(bl, "select_mind_coloring", _selector)

    request = _request()
    request.stance_inputs["utterance_origin"] = "orion"
    client = _FakeCortexClient({"final_text": _stance_json(), "metadata": {}})
    thought = await bl.run_stance_react(request, bus=None, cortex_client=client)
    assert captured.get("utterance_origin") == "orion"
    assert thought.imperative == "Stay present with Juniper."


@pytest.mark.asyncio
async def test_a_mind_timeout_is_stored_as_a_failed_run(monkeypatch):
    """Issue #5295: the turn goes on without coloring, and the run leaves one row that says it timed out."""
    monkeypatch.setenv("ORION_THOUGHT_MIND_ENRICHMENT_ENABLED", "true")
    monkeypatch.setenv("ORION_THOUGHT_MIND_ARTIFACT_PUBLISH_ENABLED", "true")
    import app.settings as s
    importlib.reload(s)
    import app.mind_enrichment as me
    importlib.reload(me)
    import app.bus_listener as bl
    importlib.reload(bl)

    def _timeout(request):
        raise httpx.ReadTimeout("", request=request)

    monkeypatch.setattr(me, "_mind_transport", lambda: httpx.MockTransport(_timeout))
    published = []

    class _Bus:
        async def publish(self, channel, envelope):
            published.append((channel, envelope))

    assert await bl._maybe_build_mind_coloring(_request(), bus=_Bus()) is None
    [(channel, envelope)] = published
    row = MindRunArtifactV1.model_validate(envelope.payload)
    assert channel == "orion:mind:artifact" and row.correlation_id == "corr-1"
    assert (row.ok, row.error_code) == (False, "mind_http_timeout")
    assert row.result_jsonb["timing_ms_by_phase"]["caller_waited_ms"] >= 0
