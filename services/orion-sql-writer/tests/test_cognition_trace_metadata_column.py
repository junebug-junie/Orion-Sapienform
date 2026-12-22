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


def test_external_room_message_keeps_metadata_on_the_attribute() -> None:
    from app.models.external_room_message import ExternalRoomMessageSQL

    row = worker._row_kwargs(
        ExternalRoomMessageSQL,
        {
            "event_id": "e1",
            "platform": "hub",
            "room_id": "room",
            "direction": "inbound",
            "event_type": "message",
            "transport_message_id": "t1",
            "sender_id": "s1",
            "sender_kind": "peer_ai",
            "text": "hi",
            "source": "test",
            "observed_at": "2026-12-18T00:00:00Z",
            "metadata": {"room": "kept"},
        },
    )
    assert row["metadata_"]["room"] == "kept"
    assert "metadata" not in row


def test_write_row_inserts_the_trace_metadata(monkeypatch) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine("sqlite://")
    CognitionTraceSQL.__table__.create(engine)
    Session = sessionmaker(bind=engine)

    def _open():
        return Session()

    monkeypatch.setattr(worker, "get_session", _open)
    monkeypatch.setattr(worker, "remove_session", lambda: None)
    assert worker._write_row(
        CognitionTraceSQL,
        {
            "correlation_id": "c-insert",
            "mode": "brain",
            "verb": "chat",
            "timestamp": "2026-12-18T00:00:00+00:00",
            "metadata": {"otel_trace_id": TRACE},
        },
    ) is True
    check = Session()
    try:
        stored = check.get(CognitionTraceSQL, "c-insert")
        assert stored is not None
        assert stored.metadata_["otel_trace_id"] == TRACE
    finally:
        check.close()


def test_evidence_unit_keeps_metadata_on_metadata_json() -> None:
    from app.models.evidence_unit import EvidenceUnitSQL

    direct = worker._row_kwargs(
        EvidenceUnitSQL,
        {"unit_id": "u1", "metadata": {"source": "bus"}},
    )
    assert direct["metadata_json"]["source"] == "bus"
    assert "metadata" not in direct

    renamed = worker._row_kwargs(
        EvidenceUnitSQL,
        {"unit_id": "u1", "metadata_json": {"source": "adapter"}},
    )
    assert renamed["metadata_json"]["source"] == "adapter"


def test_chatgpt_tables_without_their_own_copy_keep_metadata_on_meta() -> None:
    from app.models.chat_gpt_conversation import ChatGptConversationSQL
    from app.models.chat_gpt_derived_example import ChatGptDerivedExampleSQL
    from app.models.chat_gpt_import_run import ChatGptImportRunSQL

    for model in (ChatGptConversationSQL, ChatGptDerivedExampleSQL, ChatGptImportRunSQL):
        row = worker._row_kwargs(model, {"metadata": {"kept": model.__tablename__}})
        assert row["meta"]["kept"] == model.__tablename__
        assert "metadata" not in row


def test_chat_message_and_chatgpt_message_do_not_take_metadata_here() -> None:
    from app.models.chat_gpt_message import ChatGptMessageSQL
    from app.models.chat_message import ChatMessageSQL

    for model in (ChatMessageSQL, ChatGptMessageSQL):
        row = worker._row_kwargs(
            model,
            {"id": "m1", "role": "user", "content": "hi", "metadata": {"x": 1}},
        )
        assert "meta" not in row
