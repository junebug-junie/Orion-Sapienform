"""Integration patch 7d: the chat stance records its arc cites as experience use (app/temporal_self_cue.py
post_arc_use / schedule_arc_use, called from app/bus_listener.py run_stance_react).

Posts once per decision whose cue showed arcs, never when the cue was empty, and a failed post never fails the stance.
"""
from __future__ import annotations

import ast
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

import app.temporal_self_cue as cue_mod
from app.settings import ThoughtSettings, settings
from orion.schemas.temporal_self import DayCitationCheckV1, TemporalSelfStanceCueV1

SERVICE = Path(__file__).resolve().parents[1]
AT = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
A1, A2, A3 = "a" * 16, "b" * 16, "c" * 16


def _cue(text: str = "On now: talking [arc:aaaaaaaaaaaaaaaa].", arcs=(A1, A2, A3)) -> TemporalSelfStanceCueV1:
    return TemporalSelfStanceCueV1(text=text, rendered_at=AT, arc_ids=list(arcs))


def _mock(monkeypatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(cue_mod, "_transport", lambda: httpx.MockTransport(wrapped))
    return seen


@pytest.mark.asyncio
async def test_posts_once_with_shown_and_gated_cited_arcs(monkeypatch):
    seen = _mock(monkeypatch, lambda r: httpx.Response(200, json={"uses": [{"event_id": "e"}], "rejected_over_cap": []}))
    dc = DayCitationCheckV1(shown=3, cited_valid=[f"arc:{A2}"])
    task = cue_mod.schedule_arc_use("corr-1", _cue(), dc, "chat")
    assert task is not None
    out = await task
    assert out == {"uses": [{"event_id": "e"}], "rejected_over_cap": []}
    assert len(seen) == 1 and seen[0].url.path == "/temporal-self/arcs/use" and seen[0].method == "POST"
    assert json.loads(seen[0].content) == {"turn_workflow": "chat", "reader_run_ref": "thought_decision:corr-1",
                                           "shown_arc_ids": [A1, A2, A3], "cited_arc_ids": [A2]}


@pytest.mark.asyncio
async def test_a_decision_that_cited_nothing_still_posts_its_read(monkeypatch):
    seen = _mock(monkeypatch, lambda r: httpx.Response(200, json={"uses": []}))
    await cue_mod.schedule_arc_use("corr-2", _cue(), None, "world_pulse_read")
    assert json.loads(seen[0].content)["cited_arc_ids"] == []
    assert json.loads(seen[0].content)["turn_workflow"] == "world_pulse_read"


@pytest.mark.asyncio
async def test_a_turn_without_a_workflow_label_posts_nothing(monkeypatch):
    """An older Hub or a relayed turn: its cites must not land under a guessed organ."""
    seen = _mock(monkeypatch, lambda r: httpx.Response(200, json={}))
    assert await cue_mod.schedule_arc_use("c", _cue(), None, None) is None
    assert await cue_mod.post_arc_use("c", [A1], [A1], "  ") is None
    assert seen == []


@pytest.mark.asyncio
async def test_never_posts_when_the_cue_showed_nothing_or_the_flag_is_off(monkeypatch):
    seen = _mock(monkeypatch, lambda r: httpx.Response(200, json={}))
    assert cue_mod.schedule_arc_use("c", _cue(text=""), None) is None  # cue skipped: nothing shown
    assert cue_mod.schedule_arc_use("c", _cue(arcs=()), None) is None
    assert cue_mod.schedule_arc_use("c", None, None) is None
    monkeypatch.setattr(cue_mod.settings, "temporal_self_arc_use_enabled", False)
    assert cue_mod.schedule_arc_use("c", _cue(), None) is None
    assert await cue_mod.post_arc_use("c", [A1], [], "chat") is None
    assert seen == []


@pytest.mark.asyncio
async def test_a_cite_of_an_arc_that_was_not_shown_is_dropped_before_posting(monkeypatch):
    seen = _mock(monkeypatch, lambda r: httpx.Response(200, json={}))
    await cue_mod.post_arc_use("c", [A1], [f"arc:{A1}", f"arc:{A3}"], "chat")
    assert json.loads(seen[0].content)["cited_arc_ids"] == [A1]


@pytest.mark.asyncio
@pytest.mark.parametrize("handler", [
    lambda r: httpx.Response(503, text="down"),
    lambda r: httpx.Response(422, json={"detail": []}),
    lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")),
    lambda r: httpx.Response(200, text="not json"),
])
async def test_a_failed_post_returns_none_and_never_raises(monkeypatch, handler):
    _mock(monkeypatch, handler)
    assert await cue_mod.post_arc_use("c", [A1], [A1], "chat") is None


@pytest.mark.asyncio
async def test_a_slow_server_is_cut_at_the_timeout(monkeypatch):
    async def slow(*a, **k):
        await asyncio.sleep(5)

    monkeypatch.setattr(httpx.AsyncClient, "post", slow)
    started = asyncio.get_running_loop().time()
    assert await cue_mod.post_arc_use("c", [A1], [A1], "chat", timeout_sec=0.05) is None
    assert asyncio.get_running_loop().time() - started < 1.0


def test_run_stance_react_schedules_the_post_after_the_citation_gate():
    """The call sits after apply_stance_react_pipeline (cited_valid is the gate's result, not the model's claim)."""
    src = (SERVICE / "app/bus_listener.py").read_text()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.AsyncFunctionDef) and n.name == "run_stance_react")
    body = ast.get_source_segment(src, fn)
    assert body.index("apply_stance_react_pipeline(") < body.index(
        "schedule_arc_use(request.correlation_id, day_cue, enriched.day_citations, request.turn_workflow)")


def test_flag_ships_on_in_settings_and_env_example():
    assert ThoughtSettings.model_fields["temporal_self_arc_use_enabled"].default is True
    assert "TEMPORAL_SELF_ARC_USE_ENABLED=true" in (SERVICE / ".env_example").read_text()
    assert settings.temporal_self_frame_url  # the post goes to the same durable-runs base as the cue
