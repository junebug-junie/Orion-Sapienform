"""Qwen3.5-9B lanes (quick, metacog, operator_fast, ...): the GGUF's embedded template 500'd on two
request shapes that Strata and Bonsai answer fine.

1. A lone system message: 'No user query found in messages.'
2. Two leading system messages: 'System message must be at the beginning.'

Seen live 2026-11-30 by POSTing {"model": "quick", "messages": [{"role": "system", ...}]} to the
gateway (issue #4038 comment). Earlier hits (#3299, #3313) were fixed caller-side only. The shipped
template (config/chat_templates/qwen3.5-9b.jinja) is the embedded one plus the edits in
tests/qwen35_9b_template_patch.py.

These render with Python jinja2, not llama.cpp's own engine. The real-engine render is a
post-deploy check.
"""
from __future__ import annotations

import json
from pathlib import Path

import jinja2
import pytest
import yaml
from jinja2.sandbox import ImmutableSandboxedEnvironment

from qwen35_9b_template_patch import build as build_shipped_template

HOST = Path(__file__).resolve().parents[1]
REPO = HOST.parents[1]
EMBEDDED = HOST / "tests" / "fixtures" / "chat_templates" / "qwen3.5-9b-ud-q5_k_xl.embedded.jinja"
SHIPPED = REPO / "config" / "chat_templates" / "qwen3.5-9b.jinja"
LIVE_PROFILE = "qwen35-9b-udq5kxl-v100-32gb-circe-shared-32k"

TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
}]
CALL = {"type": "function", "function": {"name": "read_file", "arguments": {"path": "/tmp/a.txt"}}}

# Shapes the embedded template already accepted. The shipped one must render them byte-identical.
ACCEPTED = {
    "user_only": [{"role": "user", "content": "hello"}],
    "user_chat": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}],
    "empty_system": [{"role": "system", "content": ""}, {"role": "user", "content": "hello"}],
    "multi_turn": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "<think>\nhmm\n</think>\n\nhello"},
        {"role": "user", "content": "again"},
    ],
    "tool_round_trip": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "read /tmp/a.txt"},
        {"role": "assistant", "content": "", "tool_calls": [CALL]},
        {"role": "tool", "content": "file body"},
        {"role": "assistant", "content": "It says: file body"},
        {"role": "user", "content": "thanks"},
    ],
    "tool_pending": [
        {"role": "user", "content": "read /tmp/a.txt"},
        {"role": "assistant", "content": "", "tool_calls": [CALL]},
        {"role": "tool", "content": "file body"},
    ],
}

# Shapes the embedded template refused (HTTP 500).
REFUSED = {
    "system_only": ([{"role": "system", "content": "Reply: ready"}], "No user query found in messages."),
    "two_leading_systems": (
        [
            {"role": "system", "content": "You are Orion."},
            {"role": "system", "content": "Self-study context."},
            {"role": "user", "content": "go"},
        ],
        "System message must be at the beginning.",
    ),
    "two_leading_systems_no_user": (
        [{"role": "system", "content": "You are Orion."}, {"role": "system", "content": "Self-study context."}],
        "No user query found in messages.",
    ),
    "system_assistant_tool": (
        [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "content": "file body"},
        ],
        "No user query found in messages.",
    ),
}


def _template(path: Path) -> jinja2.Template:
    def raise_exception(message: str) -> None:
        raise jinja2.exceptions.TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda value, **_kw: json.dumps(value, ensure_ascii=False)
    return env.from_string(path.read_text(encoding="utf-8"))


def _render(path: Path, messages, *, enable_thinking=False, tools=None) -> str:
    kwargs = {"messages": messages, "add_generation_prompt": True, "tools": tools}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    return _template(path).render(**kwargs)


def test_shipped_template_is_the_embedded_one_plus_only_the_documented_edits():
    """Regenerate with: python tests/qwen35_9b_template_patch.py <embedded fixture> > config/chat_templates/qwen3.5-9b.jinja"""
    assert SHIPPED.read_text(encoding="utf-8") == build_shipped_template(EMBEDDED.read_text(encoding="utf-8"))


GGUF = "Qwen3.5-9B-UD-Q5_K_XL.gguf"  # the file the fixture template was read from


def test_live_9b_profile_points_at_the_shipped_template():
    profiles = yaml.safe_load((REPO / "config" / "llm_profiles.yaml").read_text())["profiles"]
    rel = profiles[LIVE_PROFILE]["llamacpp"]["chat_template_file"]
    assert (REPO / "config" / rel).resolve() == SHIPPED.resolve()


def test_template_and_gguf_move_together():
    """Every profile on this GGUF uses the patched template, and the patched template is used only
    with this GGUF. A one-line profile flip cannot land on the unpatched template, and a model swap
    forces a fixture refresh (README: Chat template override)."""
    profiles = yaml.safe_load((REPO / "config" / "llm_profiles.yaml").read_text())["profiles"]
    on_gguf = {n for n, p in profiles.items() if (p.get("llamacpp") or {}).get("hf_filename") == GGUF}
    on_template = {
        n for n, p in profiles.items()
        if (p.get("llamacpp") or {}).get("chat_template_file")
        and (REPO / "config" / p["llamacpp"]["chat_template_file"]).resolve() == SHIPPED.resolve()
    }
    assert LIVE_PROFILE in on_gguf
    assert on_gguf == on_template


@pytest.mark.parametrize("shape", sorted(REFUSED))
def test_embedded_template_refuses_these_shapes(shape):
    messages, error = REFUSED[shape]
    with pytest.raises(jinja2.exceptions.TemplateError, match=error):
        _render(EMBEDDED, messages)


@pytest.mark.parametrize("shape", sorted(ACCEPTED))
@pytest.mark.parametrize("enable_thinking", [False, True, None])
@pytest.mark.parametrize("tools", [None, TOOLS])
def test_shipped_template_is_byte_identical_on_shapes_that_already_worked(shape, enable_thinking, tools):
    kw = {"enable_thinking": enable_thinking, "tools": tools}
    assert _render(SHIPPED, ACCEPTED[shape], **kw) == _render(EMBEDDED, ACCEPTED[shape], **kw)


@pytest.mark.parametrize("shape", sorted(REFUSED))
@pytest.mark.parametrize("enable_thinking", [False, True, None])
@pytest.mark.parametrize("tools", [None, TOOLS])
def test_shipped_template_renders_the_shapes_that_500d(shape, enable_thinking, tools):
    out = _render(SHIPPED, REFUSED[shape][0], enable_thinking=enable_thinking, tools=tools)
    assert out.endswith("<|im_start|>assistant\n<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
    assert out.count("<|im_start|>system\n") == 1
    if tools:
        assert "<tools>" in out


def test_system_only_renders_as_one_system_block_then_the_answer_slot():
    out = _render(SHIPPED, REFUSED["system_only"][0])
    assert out == "<|im_start|>system\nReply: ready<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_two_leading_systems_merge_in_order():
    out = _render(SHIPPED, REFUSED["two_leading_systems"][0])
    assert out.startswith("<|im_start|>system\nYou are Orion.\nSelf-study context.<|im_end|>\n<|im_start|>user\ngo<|im_end|>\n")


# No user turn and no instruction text: still a 500, on purpose (an instruction-free completion is noise).
INSTRUCTION_FREE = {
    "empty_system": [{"role": "system", "content": ""}],
    "whitespace_system": [{"role": "system", "content": "  \n "}],
    "system_without_content_key": [{"role": "system"}],
    "two_empty_systems": [{"role": "system", "content": ""}, {"role": "developer", "content": None}],
}


@pytest.mark.parametrize("shape", sorted(INSTRUCTION_FREE))
@pytest.mark.parametrize("tools", [None, TOOLS])
def test_a_request_with_no_instruction_at_all_is_still_refused(shape, tools):
    with pytest.raises(jinja2.exceptions.TemplateError, match="No user query found in messages."):
        _render(SHIPPED, INSTRUCTION_FREE[shape], tools=tools)


def test_an_empty_system_with_later_turns_still_renders():
    # Not instruction-free: the assistant/tool turns carry the context, as before the patch (where
    # a user turn existed) and as Bonsai/Q4 do.
    msgs = [{"role": "system", "content": ""}, {"role": "assistant", "content": "", "tool_calls": [CALL]},
            {"role": "tool", "content": "file body"}]
    assert _render(SHIPPED, msgs).endswith("<think>\n\n</think>\n\n")


@pytest.mark.parametrize("late_role", ["system", "developer"])
def test_a_system_message_after_a_user_turn_is_still_refused(late_role):
    msgs = [{"role": "user", "content": "hi"}, {"role": late_role, "content": "late"}]
    with pytest.raises(jinja2.exceptions.TemplateError, match="System message must be at the beginning."):
        _render(SHIPPED, msgs)
