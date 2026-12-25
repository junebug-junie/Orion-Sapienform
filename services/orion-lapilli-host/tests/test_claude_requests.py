"""What the gateway must do to a Claude Code request (POST /v1/messages) before Lapilli gets it. No GPU, no engine source.

The bodies are made up. Their shapes were seen in real requests of the pinned claude binary: evals/claude_requests.py runs
that binary, the gateway and Lapilli's own server together, and is the wider proof."""
from __future__ import annotations

import copy
import importlib.util
import os
import sys
from pathlib import Path

import pytest

if not os.environ.get("CI"):   # in CI a missing package is a failure, not a skip
    pytest.importorskip("fastapi")
SERVICE = Path(__file__).resolve().parents[1]
# serve/prompt.py of engine commit 255981e, the 400 for a request that does not fit
TOO_LONG = ("request exceeds the context window: prompt (185901 tokens) + max tokens (16384) exceeds the context (200000); requests are "
            "never truncated. Send a smaller max_tokens (at most 14091 here), or start the server with --fit-max-tokens")


@pytest.fixture(scope="module")
def gateway():
    """The gateway's own modules, by the loader that keeps its `app` package apart from other services'."""
    name = "lapilli_lane_requests"
    lane = sys.modules.get(name)
    if lane is None:
        spec = importlib.util.spec_from_file_location(name, SERVICE / "evals/lane_requests.py")
        lane = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lane)
    with lane.service("orion-llm-gateway") as load:
        yield {n: load(f"app.{n}") for n in ("anthropic_passthrough", "ctx_overflow", "passthrough_proxy", "vision")}


def _body() -> dict:
    return {
        "model": "llamacpp/agent", "max_tokens": 16384, "stream": True, "thinking": {"type": "adaptive", "display": "updates"},
        "output_config": {"effort": "high"},
        "system": [{"type": "text", "text": "You are a test."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Do the synthetic task."}]},
            {"role": "system", "content": "A hook's words."},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "a thought", "signature": ""},
                {"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {"query": "select:mcp__demo__look"}},
                {"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "/tmp/dot.png"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "tool_reference", "tool_name": "mcp__demo__look"}]},
                {"type": "tool_result", "tool_use_id": "t2", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]},
            {"role": "system", "content": [{"type": "text", "text": "More words."}]}],
        "tools": [{"name": n, "description": "d", "defer_loading": n.startswith("mcp__"),
                   "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}
                  for n in ("ToolSearch", "Read", "mcp__demo__look")],
    }


def _sent(gateway) -> dict:
    return gateway["anthropic_passthrough"].normalize_anthropic_system_messages(copy.deepcopy(_body()))


def test_no_system_message_is_left_inside_the_talk_and_no_words_are_lost(gateway):
    sent = _sent(gateway)
    assert {m["role"] for m in sent["messages"]} == {"user", "assistant"}
    assert "A hook's words." in str(sent) and "More words." in str(sent)


def test_every_tool_call_is_answered_in_the_next_message(gateway):
    messages = _sent(gateway)["messages"]
    for i, m in enumerate(messages):
        calls = [b["id"] for b in m["content"] if isinstance(b, dict) and b["type"] == "tool_use"]
        if calls:
            answers = [b.get("tool_use_id") for b in messages[i + 1]["content"] if isinstance(b, dict) and b["type"] == "tool_result"]
            assert answers == calls


def test_tools_found_by_tool_search_stay_whole(gateway):
    sent = _sent(gateway)
    assert sent["tools"] == _body()["tools"]
    assert {"type": "tool_reference", "tool_name": "mcp__demo__look"} in [
        b for m in sent["messages"] for r in m["content"] if isinstance(r, dict) and r["type"] == "tool_result" for b in r["content"]]


def test_a_picture_inside_a_tool_result_becomes_words_for_a_blind_lapilli(gateway):
    vision = gateway["vision"]
    assert "lapilli" in gateway["passthrough_proxy"].BLIND_CHECK_BACKENDS
    sent = _sent(gateway)
    assert vision.count_images(sent, anthropic=True) == 1
    blind, n = vision.replace_images_with_note(sent, anthropic=True, reason="test")
    assert n == 1 and vision.count_images(blind, anthropic=True) == 0 and "image not shown" in str(blind)


def test_the_gateway_reads_lapillis_too_long_answer_as_an_overflow(gateway):
    body = {"error": {"type": "invalid_request_error", "message": TOO_LONG}}
    assert gateway["ctx_overflow"].is_context_overflow(400, body)
    assert not gateway["ctx_overflow"].is_context_overflow(400, {"error": {"type": "invalid_request_error", "message": "tools: not a list"}})


def test_the_harness_reads_lapillis_too_long_answer_as_an_overflow():
    from orion.fcc.context_budget import is_context_overflow_text

    assert is_context_overflow_text(f"API Error: 400 {TOO_LONG}")
