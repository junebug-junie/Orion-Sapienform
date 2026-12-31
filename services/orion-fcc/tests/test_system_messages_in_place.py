"""Mid-turn system messages stay where they were said, so each prompt only grows at its end.

The replay sends an invented run, call after call, through the REAL patched FCC app to a stub
upstream, turns what arrives there into the prompt text with the served Qwen chat template, and
checks that each prompt starts with the whole previous one. Needs the repo checkout: the
template is a fixture of services/orion-llamacpp-host.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import api.routes  # noqa: F401  (installs the patches)
from api.models.anthropic import MessagesRequest, TokenCountRequest
from api.web_tools.request import forced_tool_turn_text
from core.anthropic.conversion import build_base_request_body
from jinja2.sandbox import ImmutableSandboxedEnvironment
from orion_fcc_messages_transport import is_compaction_request, place_system_messages, prepare_request
from test_correlation_forward import PROBE
from test_messages_transport import COMPACT_TURN

TEMPLATE = (Path(__file__).resolve().parents[2]
            / "orion-llamacpp-host/tests/fixtures/chat_templates/qwen3.8-27b-ud-q4_k_xl.embedded.jinja")
TOOLS = [{"name": "Read", "description": "Read a file", "input_schema": {"type": "object"}}]
SYSTEM = [{"type": "text", "text": "You are a careful assistant."},
          {"type": "text", "text": "Work in small steps.", "cache_control": {"type": "ephemeral"}}]
INTERRUPT = "PostToolUse:Read hook additional context: new message: also water the fern"


def system(text, new=False):
    """The CLI sends a reminder as blocks with cache_control while it is new, then as a string."""
    if new:
        return {"role": "system", "content": [
            {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]}
    return {"role": "system", "content": text}


def calls(*ids):
    return {"role": "assistant", "content": [
        {"type": "thinking", "thinking": f"I need {ids[0]}.", "signature": "s"},
        *({"type": "tool_use", "id": i, "name": "Read", "input": {"file_path": f"/{i}.txt"}} for i in ids)]}


def results(*ids):
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": i, "content": f"text of {i}"} for i in ids]}


def run_messages(step):
    """Messages of call number step (1 to 4) of one run."""
    steps = [
        [{"role": "user", "content": "Which notes mention the fern?"}, "SessionStart hook context: the shed is open"],
        [calls("t1"), results("t1"), "<total_tokens>9000 tokens left</total_tokens>"],
        [calls("t2", "t3"), results("t2", "t3"), INTERRUPT],
        [calls("t4"), results("t4")],
    ][:step]
    return [system(m, new=n == step) if isinstance(m, str) else m
            for n, part in enumerate(steps, 1) for m in part]


def request(messages, **extra):
    return {"model": "claude-sonnet-4", "max_tokens": 8, "stream": True, "system": SYSTEM,
            "tools": TOOLS, "messages": messages, **extra}


def sent_upstream(requests):
    """The bodies the model server gets when these requests go through the real app."""
    head, _, _ = PROBE.partition("def call(client, tag")
    head = head.replace('seen.append((payload["messages"][0]["content"], [', "seen.append((payload, [")
    probe = head + (
        "with TestClient(app) as client:\n"
        "    for body in json.loads(sys.stdin.read()):\n"
        "        r = client.post('/v1/messages', json=body)\n"
        "        assert r.status_code == 200, r.text[:300]\n"
        "print(json.dumps([p for p, _ in seen]))\n")
    out = subprocess.run([sys.executable, "-c", probe], input=json.dumps(requests), capture_output=True,
                         text=True, timeout=120, env={**os.environ})
    if out.returncode:
        raise AssertionError(out.stderr[-3000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def as_chat(body):
    """As llama.cpp turns a Messages body into chat messages: a user turn's text goes BEFORE its tool results."""
    chat = [{"role": "system", "content": "".join(b["text"] for b in body["system"])}]
    for message in body["messages"]:
        blocks = message["content"]
        if isinstance(blocks, str):
            blocks = [{"type": "text", "text": blocks}]
        by = {}
        for block in blocks:
            by.setdefault(block["type"], []).append(block)
        turn = {"role": message["role"], "content": "\n".join(b["text"] for b in by.get("text", []))}
        if "thinking" in by:
            turn["reasoning_content"] = by["thinking"][0]["thinking"]
        if "tool_use" in by:
            turn["tool_calls"] = [{"function": {"name": b["name"], "arguments": b["input"]}} for b in by["tool_use"]]
        if turn["content"] or "tool_use" in by:
            chat.append(turn)
        chat.extend({"role": "tool", "content": b["content"]} for b in by.get("tool_result", []))
    return chat


def template_error(message):
    raise ValueError(message)


def render(chat, tools=TOOLS):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = template_error
    return env.from_string(TEMPLATE.read_text()).render(messages=chat, tools=tools, add_generation_prompt=True)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bodies = sent_upstream([request(run_messages(n)) for n in (1, 2, 3, 4)])
        cls.prompts = [render(as_chat(b)) for b in cls.bodies]

    def test_each_prompt_starts_with_the_previous_one(self):
        self.assertEqual(len(self.prompts), 4)
        for before, after in zip(self.prompts, self.prompts[1:]):
            shared = len(os.path.commonprefix([before, after]))
            self.assertEqual(shared, len(before), f"changed at: {after[max(0, shared - 80):shared + 80]!r}")
            self.assertGreater(len(after), len(before))

    def test_the_system_prompt_is_byte_identical_and_holds_no_reminder(self):
        self.assertEqual({json.dumps(b["system"]) for b in self.bodies}, {json.dumps(SYSTEM)})

    def test_no_system_role_is_left_for_the_template_to_refuse(self):
        for body in self.bodies:
            self.assertLessEqual({m["role"] for m in body["messages"]}, {"user", "assistant"})
        with self.assertRaisesRegex(ValueError, "must be at the beginning"):
            render([*as_chat(self.bodies[0]), {"role": "system", "content": "late"}])

    def test_an_interrupt_stands_after_the_step_it_came_in(self):
        prompt = self.prompts[-1]
        self.assertEqual(prompt.count(INTERRUPT), 1)
        self.assertIn(f"<|im_start|>user\n<system-reminder>\n{INTERRUPT}\n</system-reminder><|im_end|>", prompt)
        self.assertLess(prompt.index("text of t3"), prompt.index(INTERRUPT))
        self.assertLess(prompt.index(INTERRUPT), prompt.index("/t4.txt"))

    def test_openai_chat_providers_get_the_same_order(self):
        # The other transport (nvidia_nim and others) builds its body from the same parsed request.
        chats = [build_base_request_body(MessagesRequest.model_validate(request(run_messages(n))))["messages"]
                 for n in (1, 2, 3, 4)]
        for before, after in zip(chats, chats[1:]):
            self.assertEqual(after[:len(before)], before)
        self.assertEqual([m["role"] for m in chats[2]], [
            "system", "user", "user", "assistant", "tool", "user", "assistant", "tool", "tool", "user"])


class PlacementTests(unittest.TestCase):
    def place(self, *messages):
        return [m["content"][0]["text"].split("\n")[1] if "system-reminder" in str(m["content"]) else m
                for m in place_system_messages(list(messages))]

    def test_a_reminder_never_splits_a_call_from_its_results(self):
        a, r1, r2 = calls("t1", "t2"), results("t1"), results("t2")
        user = {"role": "user", "content": "go"}
        self.assertEqual(self.place(user, a, system("x"), r1, system("y"), r2), [user, a, r1, r2, "x", "y"])

    def test_calls_without_results_do_not_hold_a_reminder_forever(self):
        a, go_on = calls("t1"), {"role": "user", "content": "never mind"}
        self.assertEqual(self.place(a, system("x"), go_on, system("y")), [a, "x", go_on, "y"])
        self.assertEqual(self.place(a, system("x")), [a, "x"])

    def test_leading_system_messages_still_join_the_system_prompt(self):
        messages = [system("rule"), {"role": "user", "content": "hi"}, system("late"), system("")]
        for model in (MessagesRequest, TokenCountRequest):
            parsed = model.model_validate({"model": "m", "system": "base", "messages": messages})
            self.assertEqual(parsed.system, "base\n\nrule")
            self.assertEqual([m.role for m in parsed.messages], ["user", "user"])
            self.assertEqual(parsed.messages[1].content[0].text, "<system-reminder>\nlate\n</system-reminder>")

    def test_a_reminder_after_the_compaction_prompt_does_not_hide_it(self):
        history = [{"role": "user", "content": "start"}, calls("t1"), results("t1")]
        out = prepare_request(MessagesRequest.model_validate(request(
            [*history, {"role": "user", "content": COMPACT_TURN}, system("water the fern")])))
        self.assertIsNone(out.tools)
        self.assertEqual(len(out.messages), 1)
        transcript, _, tail = out.messages[0].content.partition("</transcript>")
        self.assertIn("water the fern", transcript)
        self.assertEqual(tail.strip(), COMPACT_TURN)

    def test_a_compaction_prompt_quoted_in_a_reminder_is_not_a_compaction(self):
        self.assertFalse(is_compaction_request(MessagesRequest.model_validate(request(
            [{"role": "user", "content": "start"}, system(COMPACT_TURN)]))))

    def test_a_forced_web_search_still_reads_the_query(self):
        parsed = MessagesRequest.model_validate(request(
            [{"role": "user", "content": "query: fern care"}, system("late")],
            tool_choice={"type": "tool", "name": "web_search"}))
        self.assertEqual(forced_tool_turn_text(parsed), "query: fern care")


if __name__ == "__main__":
    unittest.main()
