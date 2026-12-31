"""OpenTelemetry id checks for the chat-turn trace.

The id is 32 hex characters. It is not the correlation UUID, and it is not
``trace["trace_id"]`` (the chassis log key). A span id is 16 hex characters.
All-zero ids are not real spans.
"""
from __future__ import annotations


def _hex(raw: object, width: int) -> str | None:
    if isinstance(raw, dict):
        raw = raw.get("otel_trace_id")
    if not isinstance(raw, str):
        return None
    text = raw.strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    if len(text) != width or any(c not in "0123456789abcdef" for c in text):
        return None
    if int(text, 16) == 0:
        return None
    return text


def valid_trace_id(raw: object) -> str | None:
    """32-hex ``otel_trace_id``, or None. A dict is read at that key only."""
    return _hex(raw, 32)


def valid_span_id(raw: object) -> str | None:
    """16-hex span id, or None. A dict is not a span id."""
    if isinstance(raw, dict):
        return None
    return _hex(raw, 16)
