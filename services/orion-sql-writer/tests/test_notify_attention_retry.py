"""A sender that retries a Pending Attention card must not make a second one (Orion, PR #5175 review)."""
from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker

from app import worker
from app.models.notify_models import NotificationRequestDB


@compiles(JSONB, "sqlite")
def _jsonb_as_json(_type, _compiler, **_kw):
    return "JSON"


def _card(attention_id: str, title: str) -> dict:
    # notify makes a new notification_id on every POST; the attention_id is the sender's.
    return {"notification_id": str(uuid4()), "source_service": "orion-docker-door",
            "event_kind": "orion.chat.attention", "severity": "warning", "title": title,
            "context": {"attention_id": attention_id, "require_ack": True}, "tags": [],
            "recipient_group": "default", "status": "pending"}


def test_a_retried_card_is_skipped_and_the_first_one_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = create_engine("sqlite://")
    NotificationRequestDB.__table__.create(engine)
    make = sessionmaker(bind=engine)
    monkeypatch.setattr(worker, "get_session", make)
    monkeypatch.setattr(worker, "remove_session", lambda: None)
    attention_id = str(uuid4())

    assert worker._write_row(NotificationRequestDB, _card(attention_id, "first")) is True
    assert worker._write_row(NotificationRequestDB, _card(attention_id, "retry")) is False
    assert worker._write_row(NotificationRequestDB, _card(str(uuid4()), "another")) is True

    rows = make().query(NotificationRequestDB).all()
    assert sorted(r.title for r in rows) == ["another", "first"]
    assert [r.attention_id for r in rows if r.title == "first"] == [attention_id]
