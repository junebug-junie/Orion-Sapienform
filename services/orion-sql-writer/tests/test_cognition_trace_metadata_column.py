"""A cognition-trace payload key ``metadata`` has to land on attribute ``metadata_``.

The column is ``Column("metadata")`` on ``metadata_``, because ``metadata`` is
reserved on the declarative base. The generic key loop then drops the dict.
Live rows confirmed the hole: the column was null on every stored trace.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

import app.worker as worker  # noqa: E402
from app.models.cognition_trace import CognitionTraceSQL  # noqa: E402

TRACE = "ab" * 16


def test_payload_metadata_is_kept_on_the_column_attribute() -> None:
    row = worker._row_kwargs(
        CognitionTraceSQL,
        {
            "correlation_id": "c1",
            "mode": "brain",
            "verb": "chat",
            "metadata": {"otel_trace_id": TRACE, "status": "ok"},
        },
    )
    assert row["correlation_id"] == "c1"
    assert row["metadata_"]["otel_trace_id"] == TRACE
    assert "metadata" not in row


def test_non_dict_metadata_is_not_invented() -> None:
    row = worker._row_kwargs(
        CognitionTraceSQL,
        {"correlation_id": "c1", "metadata": "nope"},
    )
    assert "metadata_" not in row
