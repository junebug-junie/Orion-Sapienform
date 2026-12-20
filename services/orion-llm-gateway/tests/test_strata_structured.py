"""Strata structured output, done in the gateway (app/strata_structured.py; supersedes the judge-only retry #3292).

Strata only prompts and validates; its 502 throws the text away. These tests pin: Strata's own
directive and strict parse are reproduced, the one exact repair (Python-literal dicts), one
corrective retry, and the same failure message callers already handle when that fails too.
"""
from __future__ import annotations

import json
from typing import Any, Callable, List

import httpx
import pytest

from app import strata_structured as ss
from app import upstream_cancel
from app.llm_backend import _execute_openai_chat
from app.models import ChatBody
from app.settings import settings


# ── pure parts ──────────────────────────────────────────────────────────────────────────────

def test_take_over_moves_the_format_into_strata_s_own_directive() -> None:
    payload = {"messages": [{"role": "system", "content": "be Orion"}, {"role": "user", "content": "hi"}],
               "response_format": {"type": "json_object"}, "max_tokens": 9}
    sent, taken = ss.take_over(payload)
    assert taken and "response_format" not in sent and sent["max_tokens"] == 9
    assert sent["messages"][0]["content"] == 'be Orion\n\n' + ss.directive({"type": "object"})
    assert payload["messages"][0]["content"] == "be Orion"  # the caller's payload is not changed


def test_take_over_inserts_a_system_message_and_uses_the_named_schema() -> None:
    schema = {"type": "object", "properties": {"mood": {"type": "string"}}}
    sent, taken = ss.take_over({"messages": [{"role": "user", "content": "hi"}], "response_format": {
        "type": "json_schema", "json_schema": {"name": "Mood", "schema": schema}}})
    assert taken and sent["messages"][0] == {"role": "system", "content": ss.directive(schema)}


@pytest.mark.parametrize("payload", [
    {"messages": [], "response_format": {"type": "text"}},
    {"messages": []},
    {"messages": [], "response_format": {"type": "json_object"}, "tools": [{"type": "function"}]},
])
def test_take_over_leaves_everything_else_to_strata(payload) -> None:
    assert ss.take_over(payload) == (payload, False)


def test_valid_reply_is_canonical_like_strata() -> None:
    v = ss.check('```json\n{"a": 1,  "b": "x"}\n```', "stop")
    assert v.ok and v.text == '{"a":1,"b":"x"}' and v.repaired is None


def test_python_literal_dict_is_repaired_exactly() -> None:
    # The 2026-11-13 stance_react failure: "Expecting property name ... line 1 column 2 (char 1)".
    v = ss.check("{'mood': 'calm', 'n': 2, 'ok': True, 'none': None, 'xs': ['a', \"b's\"]}", "stop")
    assert v.ok and v.repaired == "python_literal"
    assert json.loads(v.text) == {"mood": "calm", "n": 2, "ok": True, "none": None, "xs": ["a", "b's"]}


@pytest.mark.parametrize("text", [
    "{'a': __import__('os')}",      # a call: never evaluated
    "{'a': float('nan')}",
    "{1: 'non-string key'}",
    "['not', 'a', 'dict']",
])
def test_no_repair_beyond_plain_literals(text) -> None:
    v = ss.check(text, "stop")
    assert not v.ok and v.error.startswith("model did not return valid JSON")


def test_bare_quote_inside_a_string_is_not_guessed_at() -> None:
    v = ss.check('{"why": "Juniper said "hello" to me", "x": 1}', "stop")
    assert not v.ok and "Expecting ',' delimiter" in v.error and v.retryable


def test_duplicate_keys_and_nan_are_refused_like_strata() -> None:
    assert not ss.check('{"a": 1, "a": 2}', "stop").ok
    assert not ss.check('{"a": NaN}', "stop").ok
    assert not ss.check("{'a': 1, 'a': 2}", "stop").ok  # the repair keeps Strata's duplicate-key rule


def test_adjacent_strings_are_never_joined() -> None:
    # Python would read "x" "b" as "xb": the bare-quote failure turned into the wrong text.
    assert not ss.check('{"a": "x" "b"}', "stop").ok
    assert not ss.check("{'a': 'she said ' 'hi'}", "stop").ok


def test_a_reply_without_finish_reason_is_not_called_incomplete() -> None:
    assert ss.check('{"a": 1}', None).ok


def test_an_unfinished_reply_is_incomplete_and_not_retried() -> None:
    v = ss.check('{"a": "cut', "length")
    assert not v.ok and not v.retryable and "finish_reason=length" in v.error


def test_corrective_messages_show_the_model_its_reply_and_the_error() -> None:
    bad = '{"why": "she said "yay" today"}'
    msgs = ss.corrective_messages([{"role": "user", "content": "q"}], bad, "model did not return valid JSON: x")
    assert msgs[1] == {"role": "assistant", "content": bad}
    assert "x" in msgs[2]["content"] and '\\"' in msgs[2]["content"]


# ── the real request path, against a fake Strata ────────────────────────────────────────────

def _reply(content: str, finish: str = "stop") -> dict:
    return {"model": "Active-GGUF-Model", "choices": [{"message": {"content": content}, "finish_reason": finish}]}


def _strata(monkeypatch, replies: List[dict]) -> List[dict]:
    """A fake Strata that answers ``replies`` in order and records each request body."""
    seen: List[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=replies[len(seen) - 1])

    monkeypatch.setattr(upstream_cancel, "cancellable_transport", lambda: httpx.MockTransport(handler))
    return seen


@pytest.fixture(autouse=True)
def _no_lane_routing(monkeypatch):
    monkeypatch.setattr(settings, "llm_lane_routing_enabled", False)


def _body() -> ChatBody:
    return ChatBody(route="chat", messages=[{"role": "user", "content": "stance?"}],
                    options={"response_format": {"type": "json_object"}}, trace_id="corr-json")


def _run(backend: str = "strata") -> dict:
    return _execute_openai_chat(_body(), "m", "http://circe:8011", backend, route="chat", served_by="circe-worker-chat")


def test_a_valid_reply_is_one_call_and_strata_never_sees_response_format(monkeypatch) -> None:
    seen = _strata(monkeypatch, [_reply('{"stance": "warm"}')])
    result = _run()
    assert len(seen) == 1 and "response_format" not in seen[0]
    assert ss.directive({"type": "object"}) in seen[0]["messages"][0]["content"]
    assert result["text"] == '{"stance":"warm"}' and "error" not in result["raw"]


def test_a_python_literal_is_repaired_without_a_second_call(monkeypatch) -> None:
    seen = _strata(monkeypatch, [_reply("{'stance': 'warm'}")])
    result = _run()
    assert len(seen) == 1 and json.loads(result["text"]) == {"stance": "warm"}


def test_a_bad_reply_gets_one_corrective_retry(monkeypatch) -> None:
    bad = '{"why": "she said "yay" today"}'
    seen = _strata(monkeypatch, [_reply(bad), _reply('{"why": "she said \\"yay\\" today"}')])
    result = _run()
    assert len(seen) == 2
    retry = seen[1]["messages"]
    assert retry[-2] == {"role": "assistant", "content": bad} and "not one valid JSON object" in retry[-1]["content"]
    assert json.loads(result["text"]) == {"why": 'she said "yay" today'}


def test_two_bad_replies_fail_with_strata_s_own_message(monkeypatch) -> None:
    seen = _strata(monkeypatch, [_reply('{"a": "x" "b"}'), _reply('{"a": "x" "b"}')])
    result = _run()
    assert len(seen) == 2 and result["text"] == ""
    assert result["raw"]["error"] == "upstream_http_5xx"
    details = result["raw"]["details"]
    assert details["reason"] == "http_502" and details["message"].startswith("model did not return valid JSON: ")


def test_a_cut_off_reply_is_not_retried(monkeypatch) -> None:
    seen = _strata(monkeypatch, [_reply('{"a": "cut', finish="length")])
    result = _run()
    assert len(seen) == 1 and "finish_reason=length" in result["raw"]["details"]["message"]


def test_other_backends_keep_response_format_and_one_call(monkeypatch) -> None:
    seen = _strata(monkeypatch, [_reply("{'not': 'checked here'}")])
    result = _run(backend="llamacpp")
    assert len(seen) == 1 and seen[0]["response_format"] == {"type": "json_object"}
    assert result["text"] == "{'not': 'checked here'}"


# ── review findings (2026-11-13) ────────────────────────────────────────────────────────────

# Strata 0.2.7's own words, copied from /opt/strata/terminal/serve/structured.py prepare_format. A
# change to the gateway's copy that Strata did not make must fail here, not pass silently.
STRATA_DIRECTIVE_HEAD = (
    "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
    "No Markdown, headings, code fences, commentary, or text outside the JSON. "
    "Use every required field, correct types, and only allowed fields. "
    "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n"
)


def test_directive_is_strata_s_literal_text() -> None:
    assert ss.directive({"type": "object"}) == STRATA_DIRECTIVE_HEAD + '{"type":"object"}'


@pytest.mark.parametrize("text", [
    r"{'formula': '\alpha + \beta'}",   # Python: \a is BEL; JSON: invalid
    r"{'a': '\x41'}",                   # Python: "A"
    r"{'a': '\101'}",                   # octal
    r"{'a': 'x\/y'}",                   # JSON reads /, Python keeps the backslash
    "{'a': r'raw'}",                    # prefixed string
    "{'a': '''triple'''}",
])
def test_a_repair_never_changes_what_a_string_says(text) -> None:
    assert not ss.check(text, "stop").ok


def test_same_meaning_escapes_are_still_repaired() -> None:
    v = ss.check(r"{'a': 'line\nnext \"q\" é tab\t it\'s'}", "stop")
    assert v.ok and json.loads(v.text) == {"a": 'line\nnext "q" é tab\t it\'s'}


def test_take_over_appends_to_list_system_content() -> None:
    sent, taken = ss.take_over({"messages": [{"role": "system", "content": [{"type": "text", "text": "be"}]}],
                                "response_format": {"type": "json_object"}})
    assert taken and sent["messages"][0]["content"][-1] == {"type": "text", "text": ss.directive({"type": "object"})}


def test_a_schema_json_cannot_hold_is_left_to_strata() -> None:
    payload = {"messages": [], "response_format": {"type": "json_schema", "json_schema": {
        "name": "N", "schema": {"type": "object", "properties": {"x": {"maximum": float("nan")}}}}}}
    assert ss.take_over(payload) == (payload, False)


def test_an_empty_reply_is_retried() -> None:
    v = ss.check("", "stop")
    assert not v.ok and v.retryable


OVERFLOW_400 = {"error": {"message": "the request exceeds the available context size", "type": "invalid_request_error"}}


def _strata_raw(monkeypatch, responses: List[httpx.Response]) -> List[dict]:
    seen: List[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return responses[len(seen) - 1]

    monkeypatch.setattr(upstream_cancel, "cancellable_transport", lambda: httpx.MockTransport(handler))
    return seen


@pytest.mark.parametrize("second", [
    httpx.Response(400, json=OVERFLOW_400),
    httpx.Response(503, json={"error": {"message": "engine starting"}}),
])
def test_a_failed_retry_hands_back_the_original_json_failure(monkeypatch, second) -> None:
    seen = _strata_raw(monkeypatch, [httpx.Response(200, json=_reply('{"a": "x" "b"}')), second])
    result = _run()
    assert len(seen) == 2 and result["text"] == ""
    details = result["raw"]["details"]
    assert details["reason"] == "http_502" and details["message"].startswith("model did not return valid JSON")
    assert result["raw"]["error"] == "upstream_http_5xx"  # never context_overflow: no re-lease of the whole call


def test_no_retry_when_the_first_call_used_the_budget(monkeypatch) -> None:
    from app import llm_backend

    seen = _strata_raw(monkeypatch, [httpx.Response(200, json=_reply('{"a": "x" "b"}'))])
    monkeypatch.setattr(llm_backend, "_resolve_http_read_timeout_sec", lambda body: 0.0)
    result = _run()
    assert len(seen) == 1 and result["raw"]["details"]["reason"] == "http_502"



@pytest.mark.parametrize("bad", ["{", " { ", "", "{\n"])
def test_a_stopped_reply_is_retried_fresh_not_echoed(bad) -> None:
    # Live 11-17: the model wrote '{' then ended its turn; echoed back, it copied it (6 of 8 retries failed).
    msgs = [{"role": "user", "content": "q"}]
    assert ss.corrective_messages(msgs, bad, "model did not return valid JSON: x") == msgs


def test_a_brace_only_reply_gets_a_fresh_second_call(monkeypatch) -> None:
    seen = _strata(monkeypatch, [_reply("{"), _reply('{"stance": "warm"}')])
    result = _run()
    assert len(seen) == 2 and seen[1]["messages"] == seen[0]["messages"]
    assert json.loads(result["text"]) == {"stance": "warm"}


# ── missing final closing brace (2026-12-20, issue #5560) ───────────────────────────────────

_PRIME_MISSING_BRACE = (
    '{"thought": "The morning check settled cleanly; one open thread about the audio log still '
    'waits on a quiet slot.", '
    '"refs": [{"kind": "experience", "id": "exp-001", "note": "checked \\"audio\\" status"}], '
    '"threads": [], "move": null'
)

_OPERATOR_MISSING_BRACE = (
    '{"reading": "The two replicas agree on the symptom but differ on whether the retry fired.", '
    '"stance": "narrow_agreement", '
    '"reason": "Both point to the same timeout window {t0..t1} without citing the second hop."'
)

_AGENT_REFLECT_MISSING_BRACE = (
    '{"verdict": "complete", "confidence": 0.85, "checks": ["tests", "lint"], '
    '"summary": {"status": "ok", "next": ["open draft PR"]}'
)


@pytest.mark.parametrize("raw,expected,expected_repaired", [
    (_PRIME_MISSING_BRACE, {
        "thought": "The morning check settled cleanly; one open thread about the audio log still waits on a quiet slot.",
        "refs": [{"kind": "experience", "id": "exp-001", "note": 'checked "audio" status'}],
        "threads": [],
        "move": None,
    }, "missing_closing_brace"),
    (_OPERATOR_MISSING_BRACE, {
        "reading": "The two replicas agree on the symptom but differ on whether the retry fired.",
        "stance": "narrow_agreement",
        "reason": "Both point to the same timeout window {t0..t1} without citing the second hop.",
    }, "missing_closing_brace"),
    (_AGENT_REFLECT_MISSING_BRACE, {
        "verdict": "complete",
        "confidence": 0.85,
        "checks": ["tests", "lint"],
        "summary": {"status": "ok", "next": ["open draft PR"]},
    }, "missing_closing_brace"),
    ('```json\n{"a": 1, "b": false, "c": [1, 2]}\n```', {"a": 1, "b": False, "c": [1, 2]}, None),
    ('```json\n{"a": 1, "b": false\n```', {"a": 1, "b": False}, "missing_closing_brace"),
    ('{"escaped_slash": "path\\\\", "braces": "}{][", "n": 42   \n ', {
        "escaped_slash": "path\\",
        "braces": "}{][",
        "n": 42,
    }, "missing_closing_brace"),
])
def test_missing_closing_brace_repaired_only_when_complete_stop(raw, expected, expected_repaired) -> None:
    v = ss.check(raw, "stop")
    assert v.ok
    assert json.loads(v.text) == expected
    assert v.repaired == expected_repaired


@pytest.mark.parametrize("finish_reason", ["length", None, "tool_calls", "content_filter"])
def test_missing_closing_brace_refused_unless_finish_reason_is_stop(finish_reason) -> None:
    v = ss.check(_PRIME_MISSING_BRACE, finish_reason)
    assert not v.ok
    assert v.repaired is None
    if finish_reason is None:
        assert v.retryable
    else:
        assert not v.retryable and f"finish_reason={finish_reason}" in v.error


@pytest.mark.parametrize("bad", [
    "{",
    '{"a": 1,',
    '{"a":',
    '{"a"',
    '{"a": "unterminated',
    '{"a": "unterminated escape \\"',
    '{"why": "she said "hello" today", "move": null',
    '{"a": {"b": 1',
    '{"a": [1, 2',
    '{"a": [{"b": 1}',
    '{"a": [1}',
    '{"a": 1, "a": 2',
    '{"a": NaN',
    '{"a": Infinity',
    '{"a": 1e309',
    '{"a": 1 trailing prose',
    '[1, 2',
    '{"a": 1e',
])
def test_malformed_or_multi_depth_payloads_are_never_repaired(bad) -> None:
    v = ss.check(bad, "stop")
    assert not v.ok and v.repaired is None


def test_missing_closing_brace_helper_refuses_second_root_object() -> None:
    raw = '{"a": 1}{"b": 2'
    exc = json.JSONDecodeError("Expecting ',' delimiter", raw, len(raw))
    assert ss._missing_closing_brace_text(raw, exc) is None


def test_corrective_messages_reminds_model_to_close_braces_and_brackets() -> None:
    msgs = ss.corrective_messages(
        [{"role": "user", "content": "q"}],
        '{"a": {"b": 1',
        "model did not return valid JSON: Expecting ',' delimiter",
    )
    assert "closed with } and ]" in msgs[-1]["content"]


def test_prime_missing_closing_brace_repaired_in_one_call_and_logged(monkeypatch, caplog) -> None:
    seen = _strata(monkeypatch, [_reply(_PRIME_MISSING_BRACE, finish="stop")])
    with caplog.at_level("WARNING", logger="orion-llm-gateway.backend"):
        result = _execute_openai_chat(
            ChatBody(route="prime", messages=[{"role": "user", "content": "think"}],
                     options={"return_json": True}, trace_id="corr-prime-brace"),
            "m", "http://circe:8011", "strata", route="prime", served_by="circe-worker-chat",
        )
    assert len(seen) == 1
    assert "error" not in result["raw"]
    parsed = json.loads(result["text"])
    assert parsed["threads"] == [] and parsed["move"] is None
    diag = result["structured_output_diagnostics"]
    assert diag["strata_json_repaired"] == "missing_closing_brace"
    assert diag["strata_json_attempts"] == 1
    assert diag["strata_json_key_count"] == 4
    assert any(
        "strata_json_recovered" in rec.message
        and "repaired=missing_closing_brace" in rec.message
        and "finish_reason=stop" in rec.message
        and f"raw_len={len(_PRIME_MISSING_BRACE)}" in rec.message
        and "key_count=4" in rec.message
        and "keys=move,refs,thought,threads" in rec.message
        for rec in caplog.records
    )


def test_truncated_missing_closing_brace_is_rejected_and_logged(monkeypatch, caplog) -> None:
    seen = _strata(monkeypatch, [_reply(_PRIME_MISSING_BRACE, finish="length")])
    with caplog.at_level("WARNING", logger="orion-llm-gateway.backend"):
        result = _run()
    assert len(seen) == 1
    assert result["text"] == ""
    assert result["raw"]["error"] == "upstream_http_5xx"
    assert "finish_reason=length" in result["raw"]["details"]["message"]
    assert any(
        "strata_json_rejected" in rec.message
        and "finish_reason=length" in rec.message
        and f"raw_len={len(_PRIME_MISSING_BRACE)}" in rec.message
        for rec in caplog.records
    )


def test_depth_two_unclosed_object_still_retries_and_recovers(monkeypatch) -> None:
    bad = '{"a": {"b": 1'
    seen = _strata(monkeypatch, [_reply(bad, finish="stop"), _reply('{"a": {"b": 1}}', finish="stop")])
    result = _run()
    assert len(seen) == 2
    assert "closed with } and ]" in seen[1]["messages"][-1]["content"]
    assert json.loads(result["text"]) == {"a": {"b": 1}}
    diag = result["structured_output_diagnostics"]
    assert diag["strata_json_repaired"] is None
    assert diag["strata_json_attempts"] == 2
    assert diag["strata_json_key_count"] == 1


def test_missing_closing_brace_refuses_shallow_object_missing_schema_required_keys() -> None:
    shallow = '{"reading": "only got this far"'
    v = ss.check(shallow, "stop", required_keys=("reading", "concerns", "move"))
    assert not v.ok and v.repaired is None and v.retryable
    complete = '{"reading": "ok", "concerns": [], "move": null'
    v2 = ss.check(complete, "stop", required_keys=("reading", "concerns", "move"))
    assert v2.ok and v2.repaired == "missing_closing_brace"
    assert v2.keys == ("concerns", "move", "reading")


def test_json_schema_required_keys_block_shallow_brace_repair_and_retry(monkeypatch) -> None:
    shallow = '{"reading": "only got this far"'
    full = '{"reading": "full answer", "concerns": [], "move": null}'
    seen = _strata(monkeypatch, [_reply(shallow, finish="stop"), _reply(full, finish="stop")])
    body = ChatBody(
        route="prime",
        messages=[{"role": "user", "content": "think"}],
        options={
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "PrimeAnswer",
                    "schema": {"type": "object", "required": ["reading", "concerns", "move"]},
                },
            }
        },
        trace_id="corr-prime-req",
    )
    result = _execute_openai_chat(body, "m", "http://circe:8011", "strata", route="prime", served_by="circe-worker-chat")
    assert len(seen) == 2
    assert json.loads(result["text"]) == {"reading": "full answer", "concerns": [], "move": None}
    diag = result["structured_output_diagnostics"]
    assert diag["strata_json_attempts"] == 2
    assert diag["strata_json_repaired"] is None
    assert diag["strata_json_key_count"] == 3
