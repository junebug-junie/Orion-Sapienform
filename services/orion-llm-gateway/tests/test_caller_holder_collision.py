"""X-Orion-Caller names stay free, except a real bus/service holder (issue #4641)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import passthrough_proxy


class _Req:
    def __init__(self, headers):
        self.headers = {k.lower(): v for k, v in headers.items()}


@pytest.fixture
def routes(monkeypatch):
    monkeypatch.setattr(
        passthrough_proxy,
        "route_spec",
        lambda route: SimpleNamespace(work_class="fast"),
    )


@pytest.mark.parametrize("name", [
    "orion-mind", "cortex-exec", "vision-council", "Orion-Mind",
    "orion-topic-foundry", "orion-recall", "dream",
    # The other spelling, and a dotted part of an organ (both live pool holders).
    "mind", "orion-notify", "orion-hub.retro_commentary", "orion-hub.retro_watch", "orion-fcc", "LLMGateway",
    "orion_mind", "orion.mind", "cortex_exec", "orion", "orion-autonomy-verifier", "orion-grammar",
    # The two door callers in another spelling: stored as sent, they would miss the exact-match report maps.
    "FCC", "Fcc", "AI-Town", "ai_town",
])
def test_holder_for_refuses_a_bus_holder_name(routes, name):
    req = _Req({passthrough_proxy.CALLER_HEADER: name})
    with pytest.raises(passthrough_proxy.CallerNameCollision):
        passthrough_proxy.holder_for(req, "quick", "http:openai")


@pytest.mark.parametrize("name", [
    "expecting-replay", "self-predicts-choices", "judge-lane-compare", "understanding-with-self",
    "understanding-bench", "effort-probe", "claude-live-check", "my-script.v2", "ai-town",
])
def test_live_caller_names_stay_free(routes, name):
    req = _Req({passthrough_proxy.CALLER_HEADER: name})
    assert passthrough_proxy.holder_for(req, "quick", "http:openai") == f"http:openai/{name}"


def test_holder_for_keeps_a_free_name(routes):
    req = _Req({passthrough_proxy.CALLER_HEADER: "my-script"})
    assert passthrough_proxy.holder_for(req, "quick", "http:openai") == "http:openai/my-script"
    req = _Req({passthrough_proxy.CALLER_HEADER: "fcc"})
    assert passthrough_proxy.holder_for(req, "quick", "http:anthropic") == "http:anthropic/fcc"
