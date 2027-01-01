"""HTTP holder resolution.

An eval's one-off gateway call on an operator route names its holder (leased_llm.gateway_call), so
gpu_pool_events says which eval ran. Orion's own routes never take that operator header.

Any HTTP door also accepts X-Orion-Caller (#4260). A valid name is stored as "<door>/<name>".
No header, or a name that does not match, keeps the door label. A valid operator header wins.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import passthrough_proxy


class _Req:
    def __init__(self, headers):
        self.headers = {k.lower(): v for k, v in headers.items()}


@pytest.fixture
def routes(monkeypatch):
    classes = {"operator_fast": "operator_fast", "quick": "fast", "operator": "operator"}

    def spec(route):
        if route not in classes:
            raise KeyError(route)
        return SimpleNamespace(work_class=classes[route])
    monkeypatch.setattr(passthrough_proxy, "route_spec", spec)


@pytest.mark.parametrize("route,header,want", [
    ("operator_fast", "operator:qwen35-fast-eval", "operator:qwen35-fast-eval"),
    ("operator", "operator:x", "operator:x"),
    ("quick", "operator:qwen35-fast-eval", "http:openai"),          # Orion's route keeps its holder
    ("operator_fast", "orion-mind", "http:openai"),                 # not operator-shaped
    ("operator_fast", "operator:" + "x" * 80, "http:openai"),       # too long
    ("operator_fast", "operator:a b", "http:openai"),
    ("unknown", "operator:x", "http:openai"),
    ("operator_fast", None, "http:openai"),
])
def test_holder_for(routes, route, header, want):
    req = _Req({passthrough_proxy.OPERATOR_HOLDER_HEADER: header} if header else {})
    assert passthrough_proxy.holder_for(req, route, "http:openai") == want


@pytest.mark.parametrize("caller,default,want", [
    ("ai-town", "http:openai", "http:openai/ai-town"),
    ("my-script", "http:anthropic", "http:anthropic/my-script"),
    ("A1._-z", "http:openai", "http:openai/A1._-z"),
    ("a" * 64, "http:openai", "http:openai/" + "a" * 64),
    ("", "http:openai", "http:openai"),
    ("   ", "http:openai", "http:openai"),
    ("-ai", "http:openai", "http:openai"),                 # must start with a letter or digit
    ("ai/town", "http:openai", "http:openai"),             # one slash is the door separator
    ("operator:x", "http:openai", "http:openai"),          # cannot impersonate an operator holder
    ("a" * 65, "http:openai", "http:openai"),
    ("ai town", "http:openai", "http:openai"),
    (None, "http:anthropic", "http:anthropic"),
])
def test_caller_header_composes_onto_the_door_label(routes, caller, default, want):
    headers = {passthrough_proxy.CALLER_HEADER: caller} if caller is not None else {}
    assert passthrough_proxy.holder_for(_Req(headers), "quick", default) == want


def test_operator_header_wins_over_caller_header(routes):
    req = _Req({
        passthrough_proxy.OPERATOR_HOLDER_HEADER: "operator:qwen35-fast-eval",
        passthrough_proxy.CALLER_HEADER: "ai-town",
    })
    assert passthrough_proxy.holder_for(req, "operator_fast", "http:openai") == "operator:qwen35-fast-eval"


def test_accepted_operator_header_does_not_read_a_colliding_caller(routes):
    # holder_for returns before the caller collision check when the operator header is accepted.
    req = _Req({
        passthrough_proxy.OPERATOR_HOLDER_HEADER: "operator:qwen35-fast-eval",
        passthrough_proxy.CALLER_HEADER: "orion-hub",
    })
    assert passthrough_proxy.holder_for(req, "operator_fast", "http:openai") == "operator:qwen35-fast-eval"


def test_rejected_operator_header_still_allows_caller(routes):
    req = _Req({
        passthrough_proxy.OPERATOR_HOLDER_HEADER: "not-operator-shaped",
        passthrough_proxy.CALLER_HEADER: "ai-town",
    })
    assert passthrough_proxy.holder_for(req, "operator_fast", "http:openai") == "http:openai/ai-town"


def test_operator_header_on_orion_route_does_not_hide_caller(routes):
    # A valid operator header is ignored on Orion's own route, so the caller name still records.
    req = _Req({
        passthrough_proxy.OPERATOR_HOLDER_HEADER: "operator:qwen35-fast-eval",
        passthrough_proxy.CALLER_HEADER: "ai-town",
    })
    assert passthrough_proxy.holder_for(req, "quick", "http:openai") == "http:openai/ai-town"
