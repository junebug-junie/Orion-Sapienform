"""Mind gateway calls name llm_call_usage.verb. The client still bypasses cortex."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
for path in (str(REPO_ROOT), str(SERVICE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

_guard_path = Path(__file__).resolve().parent / "_mind_import_guard.py"


def _mind_prep() -> None:
    spec = importlib.util.spec_from_file_location("_mind_guard_lazy", _guard_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ensure_orion_mind_app()


def _capture(monkeypatch) -> dict[str, Any]:
    _mind_prep()
    from app.llm_client import MindLLMClient

    seen: dict[str, Any] = {}

    def fake_bus_chat(self, *, system_prompt, user_prompt, route, options, context, timeout_sec):
        seen["options"] = options
        seen["route"] = route
        return '{"ok": true}', {}, route, {}

    monkeypatch.setattr(MindLLMClient, "_bus_chat", fake_bus_chat)
    return seen


def test_phase_names_the_verb(monkeypatch) -> None:
    seen = _capture(monkeypatch)
    from app.llm_client import MindLLMClient
    from app.llm_context import MindLLMRequestContext

    ctx = MindLLMRequestContext(correlation_id="c", mind_run_id="m", phase_name="semantic_synthesis")
    parsed, err, _ = MindLLMClient(rpc_health=False).request_json(
        system_prompt="s", user_prompt="u", route="metacog_turn", max_tokens=8, context=ctx
    )
    assert err is None and parsed == {"ok": True}
    assert seen["options"]["verb"] == "mind_semantic_synthesis"


def test_route_names_the_verb_when_no_phase(monkeypatch) -> None:
    seen = _capture(monkeypatch)
    from app.llm_client import MindLLMClient

    for route, verb in (
        ("agent", "mind_agent"),
        ("prime", "mind_prime"),
        ("metacog", "mind_metacog"),
        ("metacog_turn", "mind_metacog_turn"),
        ("prime_consent", "mind_prime_consent"),
        ("prime_starved", "mind_prime_starved"),
    ):
        MindLLMClient(rpc_health=False).request_json(
            system_prompt="s", user_prompt="u", route=route, max_tokens=8
        )
        assert seen["options"]["verb"] == verb


def test_caller_verb_in_extra_options_is_kept(monkeypatch) -> None:
    seen = _capture(monkeypatch)
    from app.llm_client import MindLLMClient

    MindLLMClient(rpc_health=False).request_json(
        system_prompt="s",
        user_prompt="u",
        route="metacog",
        max_tokens=8,
        extra_options={"verb": "mind_custom"},
    )
    assert seen["options"]["verb"] == "mind_custom"


def test_bus_chat_still_sends_a_gateway_request(monkeypatch) -> None:
    _mind_prep()
    from app import llm_client
    from app.llm_client import MindLLMClient

    seen = {}

    class _Bus:
        def __init__(self, **kw):
            pass

        async def connect(self):
            pass

        async def close(self):
            pass

        async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
            seen["channel"] = channel
            seen["kind"] = envelope.kind
            seen["verb"] = (envelope.payload or {}).get("options", {}).get("verb")
            raise TimeoutError

    monkeypatch.setattr(llm_client, "OrionBusAsync", _Bus)
    with pytest.raises(TimeoutError):
        MindLLMClient(rpc_health=False)._bus_chat(
            system_prompt="s",
            user_prompt="u",
            route="metacog",
            options={"verb": "mind_metacog"},
            context=None,
            timeout_sec=1.0,
        )
    assert seen["kind"] == "llm.chat.request"
    assert seen["verb"] == "mind_metacog"
