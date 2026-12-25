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
])
def test_holder_for_refuses_a_bus_holder_name(routes, name):
    req = _Req({passthrough_proxy.CALLER_HEADER: name})
    with pytest.raises(passthrough_proxy.CallerNameCollision):
        passthrough_proxy.holder_for(req, "quick", "http:openai")


def test_holder_for_keeps_a_free_name(routes):
    req = _Req({passthrough_proxy.CALLER_HEADER: "my-script"})
    assert passthrough_proxy.holder_for(req, "quick", "http:openai") == "http:openai/my-script"
    req = _Req({passthrough_proxy.CALLER_HEADER: "fcc"})
    assert passthrough_proxy.holder_for(req, "quick", "http:anthropic") == "http:anthropic/fcc"
