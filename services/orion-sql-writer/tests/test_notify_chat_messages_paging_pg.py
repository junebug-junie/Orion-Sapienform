"""/chat/messages paging (issue #5737): the cursor reaches every open message once, on a REAL Postgres.

The tables are built from the SQLAlchemy models. ``ORION_TEST_PG_URI`` must be a throwaway database: these
tests DROP notify_requests and notify_receipts. orion-sql-writer-tests.yml runs them.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_notify_chat_messages_paging_pg.py
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from uuid import uuid4

import pytest

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

T0 = datetime(2026, 12, 20, 12, 0, 0, 123456)
TAG = "endogenous_outreach"


def _id(name: str) -> str:
    """A real message id is a UUID. Its last digit is the row's number."""
    return f"00000000-0000-4000-8000-{int(name[1:]):012d}"


DISMISSED, OTHER_TAG = _id("m8"), _id("m9")


@pytest.fixture
def client(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import app.api_notify as api_notify
    from app.models.notify_models import NotificationReceiptDB, NotificationRequestDB

    engine = create_engine(PG)
    tables = [NotificationReceiptDB.__table__, NotificationRequestDB.__table__]
    NotificationRequestDB.metadata.drop_all(engine, tables=tables)
    NotificationRequestDB.metadata.create_all(engine, tables=tables)
    session = sessionmaker(bind=engine)()
    # Seven open messages: 1 newest, 5 that share ONE created_at, 1 oldest. Then rows no page may hold.
    times = [T0, *[T0 - timedelta(minutes=1)] * 5, T0 - timedelta(minutes=2)]
    for i, at in enumerate(times):
        session.add(_request(_id(f"m{i}"), at))
    session.add(_request(DISMISSED, T0 - timedelta(minutes=1)))
    session.add(_request(OTHER_TAG, T0 - timedelta(minutes=1), tags=["chat"]))
    session.flush()
    session.add(NotificationReceiptDB(
        receipt_id=str(uuid4()), message_id=DISMISSED, session_id="s", receipt_type="dismissed", received_at=T0))
    session.commit()

    monkeypatch.setattr(api_notify, "get_session", lambda: session)
    monkeypatch.setattr(api_notify, "remove_session", session.rollback)
    app = FastAPI()
    app.include_router(api_notify.router)
    yield TestClient(app)
    session.close()
    engine.dispose()


def _request(message_id: str, at: datetime, tags=(TAG,)):
    from app.models.notify_models import NotificationRequestDB

    return NotificationRequestDB(
        notification_id=str(uuid4()), source_service="orion-hub", event_kind="orion.chat.message", severity="info",
        title="t", body_text="b", recipient_group="juniper_primary", status="stored", created_at=at,
        message_id=message_id, message_session_id="s", tags=list(tags))


def _get(client, **params):
    return client.get("/chat/messages", params={"status": "open", "tag": TAG, **params})


@pytest.mark.parametrize("limit", (1, 2, 3, 7))
def test_pages_reach_every_open_message_once_across_a_tie(client, limit) -> None:
    seen, cursor = [], {}
    for _ in range(12):
        page = _get(client, limit=limit, **cursor).json()
        if not page:
            break
        seen += [m["message_id"] for m in page]
        # As the browser does it: the last row's own text, unchanged.
        cursor = {"before": page[-1]["created_at"], "before_id": page[-1]["message_id"]}
    assert seen == [_id(m) for m in ("m0", "m5", "m4", "m3", "m2", "m1", "m6")]


def test_an_aware_cursor_is_read_as_the_same_moment(client) -> None:
    aware = (T0 - timedelta(minutes=1) + timedelta(hours=2)).isoformat() + "+02:00"
    assert [m["message_id"] for m in _get(client, before=aware, before_id=_id("m2")).json()] == [_id("m1"), _id("m6")]


def test_before_without_an_id_is_strictly_older_and_an_id_alone_is_refused(client) -> None:
    tie = (T0 - timedelta(minutes=1)).isoformat()
    assert [m["message_id"] for m in _get(client, before=tie).json()] == [_id("m6")]
    assert _get(client, before_id=_id("m2")).status_code == 422
    assert _get(client, before="yesterday").status_code == 422
