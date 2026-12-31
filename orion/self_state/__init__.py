"""Shared self-state readers and types (spec 2026-12-17, Parts 5, 8, 9).

Pure formatters are imported eagerly from ``orion.self_state.formatting`` so
services without SQLAlchemy (e.g. ``orion-harness-governor``) can import
``orion.self_state.formatting`` without loading ``orion.self_state.reader``.
Reader symbols remain re-exported lazily via ``__getattr__``.
"""
from __future__ import annotations

from typing import Any

from orion.self_state.formatting import (
    DEFINITION_UNREADABLE_TEXT,
    SELF_BODY_CONCEPT_ID,
    SELF_BODY_WHERE_TO_READ,
    format_body_pointer_line,
    format_definition_line,
    format_showing_lines,
)

_READER_EXPORTS = frozenset(
    {
        "CURRENT_SELF_CTX_KEYS",
        "DEFAULT_CACHE_TTL_SEC",
        "DEFAULT_FAIL_RETRY_SEC",
        "DEFAULT_STALE_AFTER_DAYS",
        "SELF_BODY_CTX_KEY",
        "SELF_BODY_SQL",
        "SELF_DEFINITION_CONCEPT_ID",
        "SELF_DEFINITION_CTX_KEY",
        "SELF_DEFINITION_SQL",
        "SELF_SHOWING_CHAT_CTX_KEY",
        "SELF_SHOWING_SQL",
        "SELF_SURFACES",
        "CurrentSelf",
        "SelfRecord",
        "SelfRecordStatus",
        "SelfStateReader",
        "SelfSurface",
        "read_current_self",
        "reset_self_state_reader_for_tests",
        "self_record_from_ctx_payload",
    }
)


def __getattr__(name: str) -> Any:
    if name in _READER_EXPORTS:
        from orion.self_state import reader

        return getattr(reader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CURRENT_SELF_CTX_KEYS",
    "DEFAULT_CACHE_TTL_SEC",
    "DEFAULT_FAIL_RETRY_SEC",
    "DEFAULT_STALE_AFTER_DAYS",
    "DEFINITION_UNREADABLE_TEXT",
    "SELF_BODY_CONCEPT_ID",
    "SELF_BODY_CTX_KEY",
    "SELF_BODY_SQL",
    "SELF_BODY_WHERE_TO_READ",
    "SELF_DEFINITION_CONCEPT_ID",
    "SELF_DEFINITION_CTX_KEY",
    "SELF_DEFINITION_SQL",
    "SELF_SHOWING_CHAT_CTX_KEY",
    "SELF_SHOWING_SQL",
    "SELF_SURFACES",
    "CurrentSelf",
    "SelfRecord",
    "SelfRecordStatus",
    "SelfStateReader",
    "SelfSurface",
    "format_body_pointer_line",
    "format_definition_line",
    "format_showing_lines",
    "read_current_self",
    "reset_self_state_reader_for_tests",
    "self_record_from_ctx_payload",
]
