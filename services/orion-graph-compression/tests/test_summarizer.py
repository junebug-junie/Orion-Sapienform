"""Region summaries go out as a cortex verb with reply_to on the envelope.

Issue #4139: the old request used kind chat.request.v1 and put the reply
channel inside the payload. The gateway accepts only llm.chat.request or
legacy.message, and it answers unsupported_kind on the envelope reply_to,
which was empty. Every summary timed out and fell back to structural text.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID

import pytest
import yaml

from app.summarizer import VERB_NAME, RegionSummarizer
from orion.cognition.plan_loader import load_prompt_template, load_verb_yaml
from orion.schemas.cortex.contracts import CortexClientRequest


def _summarizer(**overrides) -> RegionSummarizer:
    bus = overrides.pop("bus", SimpleNamespace())
    return RegionSummarizer(
        bus=bus,
        request_channel=overrides.pop("request_channel", "orion:cortex:request"),
        result_prefix=overrides.pop("result_prefix", "orion:cortex:result"),
        service_name="orion-graph-compression",
        service_version="0.1.0",
        max_tokens=overrides.pop("max_tokens", 200),
        timeout_sec=overrides.pop("timeout_sec", 120.0),
    )


def _nodes() -> set[str]:
    return {
        "http://conjourney.net/orion/recall/falkor/Juniper",
        "http://conjourney.net/orion/recall/falkor/gpu-pool",
    }


def test_request_is_a_cortex_verb_with_reply_to_on_the_envelope():
    summarizer = _summarizer()
    corr = UUID("11111111-1111-1111-1111-111111111111")
    reply = f"orion:cortex:result:{corr}"
    env = summarizer.build_request(scope="episodic", kind="community", nodes=_nodes(), corr=corr, reply_channel=reply)

    assert env.kind == "cortex.orch.request"
    assert env.reply_to == reply
    assert env.correlation_id == corr
    assert env.source.name == "orion-graph-compression"

    req = CortexClientRequest.model_validate(env.payload)
    assert req.verb == VERB_NAME
    assert req.mode == "brain"
    assert req.recall.enabled is False
    assert req.options["max_tokens"] == 200
    assert req.options["chat_template_kwargs"] == {"enable_thinking": False}
    assert req.options["llm_route"] == "quick_background"
    assert req.options["llm_lane"] == "chat"
    assert req.options["execution_lane"] == "background"
    assert req.options["skip_brain_reply_context"] is True
    assert req.options["output_mode"] == "direct_answer"
    assert req.options["response_profile"] == "direct_answer"
    user = req.context.messages[0].content
    assert "episodic" in user
    assert "Juniper" in user
    assert "gpu-pool" in user


def test_empty_reply_channel_is_refused():
    summarizer = _summarizer()
    with pytest.raises(ValueError, match="cortex_reply_channel_empty"):
        summarizer.build_request(
            scope="episodic",
            kind="community",
            nodes=_nodes(),
            corr=UUID("22222222-2222-2222-2222-222222222222"),
            reply_channel="",
        )


def test_llm_summarize_publishes_on_cortex_and_reads_final_text():
    captured: dict = {}

    async def rpc(channel, envelope, *, reply_channel, timeout_sec):
        captured["channel"] = channel
        captured["envelope"] = envelope
        captured["reply"] = reply_channel
        captured["timeout"] = timeout_sec
        return {"data": b"reply"}

    bus = SimpleNamespace(
        rpc_request=rpc,
        codec=SimpleNamespace(
            decode=lambda data: SimpleNamespace(
                ok=True,
                error=None,
                envelope=SimpleNamespace(payload={"ok": True, "final_text": "  Juniper and the gpu pool.  "}),
            )
        ),
    )
    summarizer = _summarizer(bus=bus, timeout_sec=12.0)
    text, kind = asyncio.run(summarizer.summarize(scope="episodic", kind="community", nodes=_nodes()))

    assert (text, kind) == ("Juniper and the gpu pool.", "llm")
    assert captured["channel"] == "orion:cortex:request"
    assert captured["envelope"].kind == "cortex.orch.request"
    assert captured["envelope"].reply_to == captured["reply"]
    assert captured["reply"].startswith("orion:cortex:result:")
    assert captured["timeout"] == 12.0


def test_empty_or_failed_cortex_reply_falls_back_to_structural():
    async def rpc(*_args, **_kwargs):
        return {"data": b"reply"}

    def decode(_data):
        return SimpleNamespace(ok=True, error=None, envelope=SimpleNamespace(payload={"ok": True, "final_text": "  "}))

    summarizer = _summarizer(bus=SimpleNamespace(rpc_request=rpc, codec=SimpleNamespace(decode=decode)))
    text, kind = asyncio.run(summarizer.summarize(scope="substrate", kind="hotspot", nodes=_nodes()))
    assert kind == "structural"
    assert text.startswith("[structural] substrate hotspot cluster:")
    assert "Juniper" in text


def test_cortex_timeout_falls_back_to_structural():
    async def rpc(*_args, **_kwargs):
        raise TimeoutError("RPC timeout waiting on orion:cortex:result:x")

    summarizer = _summarizer(bus=SimpleNamespace(rpc_request=rpc))
    text, kind = asyncio.run(summarizer.summarize(scope="episodic", kind="community", nodes=_nodes()))
    assert kind == "structural"
    assert "2 nodes" in text


def test_not_ok_reply_falls_back_to_structural():
    async def rpc(*_args, **_kwargs):
        return {"data": b"reply"}

    def decode(_data):
        return SimpleNamespace(
            ok=True,
            error=None,
            envelope=SimpleNamespace(payload={"ok": False, "error": {"message": "verb_missing"}}),
        )

    summarizer = _summarizer(bus=SimpleNamespace(rpc_request=rpc, codec=SimpleNamespace(decode=decode)))
    _text, kind = asyncio.run(summarizer.summarize(scope="episodic", kind="community", nodes=_nodes()))
    assert kind == "structural"


def test_verb_yaml_matches_the_caller_and_renders():
    data = load_verb_yaml(VERB_NAME)
    assert data["name"] == VERB_NAME
    assert data["prompt_template"] == "graph_compression_summarize.j2"
    assert data["physiology"]["family"] == "graph.compression"
    assert data["physiology"]["tier"] == 2
    assert data["physiology"]["lanes"] == ["fast"]
    template = load_prompt_template(data["prompt_template"])
    assert template
    rendered = template  # static prose; no placeholders to fill
    assert "1 to 3 sentences" in rendered


def test_routing_registry_no_longer_lists_the_summarizer_as_a_gateway_bypass():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    registry = yaml.safe_load((root / "config/integration/cortex_routing.yaml").read_text())
    bypass = registry.get("bypass") or {}
    assert "services/orion-graph-compression/app/summarizer.py" not in bypass
