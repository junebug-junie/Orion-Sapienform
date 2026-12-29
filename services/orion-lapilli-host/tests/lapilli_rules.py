"""What Lapilli's server refuses with a 400, for the request fields this repo sends. Not Lapilli's code: its rules, each with
the file it was read from (engine commit 255981e, paths under serve/), so the repo's tests need no engine source.

    problems(payload) -> list[str]     # [] = the Python half of the server takes this /v1/chat/completions body

What this cannot say: whether the engine's grammar compiler takes a schema (src/program/grammar/, only a run of its own
compiler or the live server shows that) and whether the prompt fits the context.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

MAX_STOP = 4               # util/text.py OPENAI_MAX_STOP
MAX_TOP_LOGPROBS = 20      # api/logprobs.py MAX_TOP
EFFORTS = {"none", "off", "minimal", "disabled", "false", "no_think", "low", "medium", "high", "xhigh", "max", "maximum"}   # frontend.py
# Fields whose meaning was read in the server. Any other field is reported: Lapilli would drop it without a word, and a
# caller that relies on it would never learn.
KNOWN = {"model", "messages", "stream", "stream_options", "temperature", "top_p", "min_p", "top_k", "presence_penalty", "frequency_penalty",
         "repetition_penalty", "penalty_last_n", "seed", "max_tokens", "max_completion_tokens", "n", "stop", "logprobs", "top_logprobs", "response_format",
         "chat_template_kwargs", "reasoning_effort", "tools", "tool_choice"}


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _whole(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# config.py SAMPLING_KEYS. null means "left out".
_SAMPLING = {
    "temperature": lambda v: _num(v) and v >= 0,
    "top_p": lambda v: _num(v) and 0 < v <= 1,          # 0 is refused, unlike llama.cpp
    "min_p": lambda v: _num(v) and 0 <= v <= 1,
    "top_k": lambda v: _whole(v) and v >= -1,
    "presence_penalty": _num,
    "frequency_penalty": _num,
    "repetition_penalty": lambda v: _num(v) and v > 0,
    "penalty_last_n": lambda v: _whole(v) and v >= 0,
    "seed": lambda v: _whole(v) and -2 ** 63 <= v < 2 ** 64,
}


def problems(payload: Mapping[str, Any]) -> list[str]:
    out = [f"{k}: Lapilli does not read this field" for k in sorted(set(payload) - KNOWN)]
    if not (isinstance(payload.get("model"), str) and payload["model"].strip()):
        out.append("model: a missing or blank name is a 404")           # handler.py, the model check
    out += [f"{k}: {payload[k]!r} is out of range" for k, ok in _SAMPLING.items() if payload.get(k) is not None and not ok(payload[k])]
    for key in ("max_tokens", "max_completion_tokens"):                 # handler.py _checked_max_tokens
        if payload.get(key) is not None and not (_whole(payload[key]) and payload[key] >= -1):
            out.append(f"{key}: {payload[key]!r} is not a whole number >= -1")
    if payload.get("n") is not None and payload["n"] != 1:              # api/openai.py checked_n
        out.append("n: only 1 is served")
    return out + _stream(payload) + _stop(payload) + _logprobs(payload) + _messages(payload) + _thinking(payload) + _format(payload.get("response_format"))


def _stream(payload: Mapping[str, Any]) -> list[str]:                   # api/openai.py
    options = payload.get("stream_options")
    if options is None:
        return []
    if not isinstance(options, dict):
        return ["stream_options: not an object"]
    return [] if isinstance(options.get("include_usage", False), bool) else ["stream_options.include_usage: not a boolean"]


def _stop(payload: Mapping[str, Any]) -> list[str]:                     # util/text.py stop_strings
    stop = payload.get("stop")
    if stop is None or isinstance(stop, str):
        return []
    if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
        return ["stop: not a string or a list of strings"]
    return [] if len(stop) <= MAX_STOP else [f"stop: {len(stop)} strings, at most {MAX_STOP}"]


def _logprobs(payload: Mapping[str, Any]) -> list[str]:                 # api/logprobs.py checked
    on, top = payload.get("logprobs"), payload.get("top_logprobs")
    out = [] if on is None or isinstance(on, bool) else ["logprobs: not a boolean"]
    if top is not None and not (_whole(top) and 0 <= top <= MAX_TOP_LOGPROBS):
        out.append(f"top_logprobs: {top!r} is not 0..{MAX_TOP_LOGPROBS}")
    if top is not None and not on:
        out.append("top_logprobs: needs logprobs true")
    return out


def _messages(payload: Mapping[str, Any]) -> list[str]:                 # frontend.py openai_to_messages, service.py continuation
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return ["messages: not a list with something in it"]
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            out.append(f"messages[{i}]: no role this server knows")
        elif not isinstance(m.get("content"), str):                     # lists of parts are legal there; this repo sends text
            out.append(f"messages[{i}]: content is not text")
    if not out and messages[-1]["role"] == "assistant":
        out.append("messages: the last one is the assistant's, so the server would carry on writing it instead of answering")
    return out


def _thinking(payload: Mapping[str, Any]) -> list[str]:                 # frontend.py
    kwargs = payload.get("chat_template_kwargs")
    if kwargs is not None and not isinstance(kwargs, dict):
        return ["chat_template_kwargs: not an object"]
    out = []
    for effort in (payload.get("reasoning_effort"), (kwargs or {}).get("reasoning_effort")):
        if effort is not None and str(effort).lower() not in EFFORTS:
            out.append(f"reasoning_effort: {effort!r} is not one it knows")
    if "enable_thinking" in (kwargs or {}) and not isinstance(kwargs["enable_thinking"], bool):
        out.append("enable_thinking: not a boolean; null would switch thinking off")
    return out


def _format(fmt: Any) -> list[str]:                                     # api/structured.py check_format
    if fmt is None:
        return []
    if not isinstance(fmt, dict):
        return ["response_format: not an object"]
    kind = fmt.get("type")
    if kind == "text":
        return []
    if kind == "json_object":
        return ["response_format: json_object with a schema beside it; the schema is dropped"] if "schema" in fmt else []
    if kind != "json_schema":
        return [f"response_format.type: {kind!r}"]
    spec = fmt.get("json_schema")
    if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
        return ["response_format.json_schema: no schema object"]
    out = []
    if not (isinstance(spec.get("name"), str) and spec["name"]):
        out.append("response_format.json_schema: no name")
    if not isinstance(spec.get("strict", True), bool):
        out.append("response_format.json_schema.strict: not a boolean")
    schema = spec["schema"]
    if schema.get("type") != "object":
        out.append("response_format schema: the root is not type object")
    return out + _refs(schema, schema)


def _refs(node: Any, root: Mapping[str, Any]) -> list[str]:             # check_refs, then the engine's own look-up
    if isinstance(node, list):
        return [p for item in node for p in _refs(item, root)]
    if not isinstance(node, dict):
        return []
    out = []
    for key, value in node.items():
        if key in ("$ref", "$dynamicRef") and isinstance(value, str):
            if not value.startswith("#"):
                out.append(f"{key} {value}: not local")
            elif not _resolves(value, root):
                out.append(f"{key} {value}: points at nothing")
        else:
            out += _refs(value, root)
    return out


def _resolves(ref: str, root: Any) -> bool:
    for part in [p for p in ref[1:].split("/") if p]:
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(root, dict) or part not in root:
            return False
        root = root[part]
    return True
