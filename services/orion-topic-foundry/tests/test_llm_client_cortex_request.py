"""Topic foundry asks cortex, then reads the gateway block back for JSON and shed."""
from __future__ import annotations

from types import SimpleNamespace

from orion.core.bus.bus_schemas import ChatResultPayload

from app.services import llm_client as llm_mod
from app.settings import settings


class _FakeBus:
    def __init__(self, *args, **kwargs):
        self.sent = None
        self.reply = kwargs.get("reply")

    async def connect(self):
        return None

    async def close(self):
        return None

    async def rpc_request(self, channel, env, **kwargs):
        self.sent = (channel, env, kwargs)
        return {"data": b"x"}

    @property
    def codec(self):
        reply = self.reply

        class _Codec:
            @staticmethod
            def decode(_data):
                return SimpleNamespace(ok=True, error=None, envelope=SimpleNamespace(payload=reply))

        return _Codec()


def _install(monkeypatch, reply):
    holder = {}

    def _factory(*args, **kwargs):
        bus = _FakeBus(*args, reply=reply, **kwargs)
        holder["bus"] = bus
        return bus

    monkeypatch.setattr(llm_mod, "OrionBusAsync", _factory)
    monkeypatch.setattr(settings, "topic_foundry_llm_use_bus", True)
    monkeypatch.setattr(settings, "orion_bus_enabled", True)
    monkeypatch.setattr(settings, "topic_foundry_llm_bus_route", "quick_background")
    monkeypatch.setattr(settings, "topic_foundry_llm_timeout_secs", 60)
    monkeypatch.setattr(settings, "topic_foundry_cortex_request_channel", "orion:cortex:request")
    monkeypatch.setattr(settings, "topic_foundry_cortex_result_prefix", "orion:cortex:result")
    return holder


def test_request_json_sends_a_verbatim_cortex_verb(monkeypatch):
    reply = {
        "ok": True,
        "verb": "topic_foundry_extract",
        "status": "success",
        "final_text": '{"labels": {"1": "x"}}',
        "steps": [
            {
                "result": {
                    "LLMGatewayService": {
                        "content": '{"labels": {"1": "x"}}',
                        "raw": {},
                    }
                }
            }
        ],
    }
    holder = _install(monkeypatch, reply)
    client = llm_mod.TopicFoundryLLMClient()
    parsed = client.request_json(system_prompt="SYS", user_prompt="USER", temperature=0.2, max_tokens=40)
    assert parsed == {"labels": {"1": "x"}}
    channel, env, kwargs = holder["bus"].sent
    assert channel == "orion:cortex:request"
    assert env.kind == "cortex.orch.request"
    assert kwargs["timeout_sec"] == 60
    payload = env.payload
    assert payload["verb"] == "topic_foundry_extract"
    assert payload["options"]["caller_messages_verbatim"] is True
    assert payload["options"]["execution_lane"] == "background"
    assert payload["options"]["llm_route"] == "quick_background"
    assert payload["options"]["return_json"] is True
    assert payload["options"]["temperature"] == 0.2
    assert payload["options"]["max_tokens"] == 40
    assert payload["options"]["gateway_read_timeout_sec"] == 60.0
    assert payload["recall"]["enabled"] is False
    messages = payload["context"]["messages"]
    assert messages[0] == {"role": "system", "content": "SYS"}
    assert messages[1] == {"role": "user", "content": "USER"}


def test_shed_refusal_still_reads_the_gateway_block(monkeypatch):
    reply = {
        "ok": False,
        "status": "fail",
        "final_text": "",
        "steps": [
            {
                "result": {
                    "LLMGatewayService": {
                        "content": "",
                        "raw": {
                            "error": "gpu_pool_unavailable",
                            "details": {"reason": "shed:cabinet_hot", "retry_after_sec": 45.0},
                        },
                    }
                }
            }
        ],
    }
    _install(monkeypatch, reply)
    client = llm_mod.TopicFoundryLLMClient()
    assert client.request_json(system_prompt="s", user_prompt="u", temperature=0) is None
    assert client.last_failure() == "pool_refused:shed:cabinet_hot"


def test_unknown_verb_is_a_named_failure_not_an_empty_topic(monkeypatch):
    reply = {
        "ok": False,
        "status": "fail",
        "final_text": None,
        "steps": [],
        "error": {"message": "No verb YAML found for 'topic_foundry_extract'"},
    }
    _install(monkeypatch, reply)
    client = llm_mod.TopicFoundryLLMClient()
    assert client.request_json(system_prompt="s", user_prompt="u", temperature=0) is None
    assert client.last_failure().startswith("cortex_fail:No verb YAML found")


def test_error_shaped_final_text_is_not_parsed_as_json(monkeypatch):
    reply = {
        "ok": False,
        "status": "fail",
        "final_text": "[Error: llamacpp timed out after waiting]",
        "steps": [],
    }
    _install(monkeypatch, reply)
    client = llm_mod.TopicFoundryLLMClient()
    assert client.request_json(system_prompt="s", user_prompt="u", temperature=0) is None
    assert client.last_failure().startswith("cortex_fail:")


def test_chat_result_shape_still_satisfies_shed_helper():
    """The shed helper reads ChatResultPayload.raw. The cortex adapter must keep that shape."""
    result = ChatResultPayload(
        content="",
        raw={"error": "gpu_pool_unavailable", "details": {"reason": "shed:cabinet_hot", "retry_after_sec": 45.0}},
    )
    from orion.gpu_pool.shed_backoff import gateway_shed_refusal

    assert gateway_shed_refusal(result)[0] == "shed:cabinet_hot"
