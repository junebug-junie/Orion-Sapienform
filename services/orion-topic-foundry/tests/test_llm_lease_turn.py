"""A training run's LLM calls lease the GPU under the run act's id (issue #4740, PR #4757).

Light imports only (no joblib/numpy), so CI runs it beside test_llm_route_background.py.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.services import llm_client


class _Bus:
    sent: list = []

    def __init__(self, url=None, enabled=True):
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(
            ok=True, envelope=SimpleNamespace(payload={"content": '{"a": 1}'})))

    async def connect(self):
        pass

    async def close(self):
        pass

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
        _Bus.sent.append(env)
        return {"data": b""}


def _client(monkeypatch):
    _Bus.sent = []
    monkeypatch.setattr(llm_client, "OrionBusAsync", _Bus)
    monkeypatch.setattr(llm_client, "gateway_chat_fields_from_cortex_payload",
                        lambda body: {"content": body.get("content"), "raw": {}})
    client = llm_client.TopicFoundryLLMClient()
    monkeypatch.setattr(client, "_use_bus", lambda: True)
    return client


def _options(env):
    return env.payload["options"]


def test_the_run_turn_rides_the_cortex_request_options(monkeypatch):
    client = _client(monkeypatch)
    token = llm_client.RUN_LEASE_TURN.set("run-corr")
    try:
        assert client.request_json(system_prompt="s", user_prompt="u", temperature=0.1) == {"a": 1}
    finally:
        llm_client.RUN_LEASE_TURN.reset(token)
    client.request_json(system_prompt="s", user_prompt="u", temperature=0.1)
    leased, alone = _Bus.sent
    assert _options(leased)[llm_client.LEASE_TURN_OPTION] == "run-corr"
    assert str(leased.correlation_id) != "run-corr"           # the envelope id stays fresh per call
    assert llm_client.LEASE_TURN_OPTION not in _options(alone)


def test_the_spawned_thread_path_keeps_the_run_turn(monkeypatch):
    # Orion's review of PR #4757, Q7: with an event loop running, _run_blocking runs the call in a plain
    # Thread, which does not inherit context variables. The turn is read on the calling thread
    # (request_json) and passed in as an argument, so the spawned thread never needs the context.
    client = _client(monkeypatch)

    async def inside_a_loop():
        token = llm_client.RUN_LEASE_TURN.set("run-corr")
        try:
            return client.request_json(system_prompt="s", user_prompt="u", temperature=0.1)
        finally:
            llm_client.RUN_LEASE_TURN.reset(token)

    assert asyncio.run(inside_a_loop()) == {"a": 1}
    (env,) = _Bus.sent
    assert _options(env)[llm_client.LEASE_TURN_OPTION] == "run-corr"
