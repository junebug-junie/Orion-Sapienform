"""Postgres round-trip for a classification row on chat_stance_belief_log.

Opt-in like the other DB tests: set ORION_SQL_WRITER_TEST_DATABASE_URI to a
scratch database. The test creates a throwaway schema, builds the table in
the pre-Epic-0a shape, runs the same ALTER statements sql-writer runs at
boot, then writes the bus payload through the real worker._write_row path
and reads it back.
"""
from __future__ import annotations

import json
import os
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import scoped_session, sessionmaker

from orion.substrate import chat_stance_belief_bus as bus_module

from app import worker
from app.models.chat_stance_belief import (
    CLASSIFICATION_MUTATION_COLUMNS_DDL,
    NEEDS_SELF_MODEL_CHECK_COLUMN_DDL,
    ChatStanceBeliefLogSQL,
)

pytestmark = pytest.mark.integration

# Column set from before the raw/mutation ALTER. Live also has three indexes
# (created_at, session_id, correlation_id). This boot path does not create
# them, so the fixture leaves them out. The risk under test is a failed
# ADD COLUMN, which the round-trip below catches.
_OLD_TABLE = """
CREATE TABLE chat_stance_belief_log (
    entry_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    correlation_id VARCHAR,
    session_id VARCHAR,
    shift_kind VARCHAR,
    anchor_summary TEXT,
    degraded_producers JSONB,
    lineage_summary TEXT,
    interaction_regime VARCHAR,
    task_mode VARCHAR
)
"""


class _FakeRedisClient:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes]] = []

    def publish(self, channel: str, data: bytes) -> None:
        self.published.append((channel, data))


@pytest.fixture
def pg_factory(monkeypatch):
    uri = os.environ.get("ORION_SQL_WRITER_TEST_DATABASE_URI")
    if not uri:
        pytest.skip("ORION_SQL_WRITER_TEST_DATABASE_URI not set")
    schema = f"stance_cls_{uuid.uuid4().hex[:10]}"
    admin = create_engine(uri)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(uri, connect_args={"options": f"-csearch_path={schema}"})
    with engine.begin() as conn:
        conn.exec_driver_sql(_OLD_TABLE)
        for statement in (
            *CLASSIFICATION_MUTATION_COLUMNS_DDL,
            *NEEDS_SELF_MODEL_CHECK_COLUMN_DDL,
        ):
            conn.exec_driver_sql(statement)
    session_factory = scoped_session(sessionmaker(bind=engine))
    monkeypatch.setattr(worker, "get_session", session_factory)
    monkeypatch.setattr(worker, "remove_session", session_factory.remove)
    try:
        yield engine, session_factory
    finally:
        session_factory.remove()
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def test_classification_payload_round_trips_with_null_anchor_and_raw_fields(pg_factory, monkeypatch) -> None:
    _engine, session_factory = pg_factory
    monkeypatch.setenv("ORION_BUS_ENABLED", "true")
    fake_client = _FakeRedisClient()
    monkeypatch.setattr(bus_module, "_sync_redis", lambda: fake_client)

    bus_module.publish_chat_stance_belief_log_sync(
        anchors=None,
        degraded_producers=None,
        lineage=None,
        ctx={"correlation_id": "corr-pg", "session_id": "sess-pg"},
        interaction_regime="relational",
        task_mode="reflective_dialogue",
        raw_interaction_regime="instrumental",
        raw_task_mode="direct_response",
        classification_mutated=True,
    )

    assert len(fake_client.published) == 1
    channel, data = fake_client.published[0]
    assert channel == bus_module.CHANNEL_CHAT_STANCE_BELIEF_WRITE
    decoded = json.loads(data.decode("utf-8"))
    assert decoded["kind"] == "chat_stance.belief.write.v1"
    payload = decoded["payload"]
    assert payload["anchor_summary"] is None
    assert payload["interaction_regime"] == "relational"
    assert payload["task_mode"] == "reflective_dialogue"

    assert worker._write_row(ChatStanceBeliefLogSQL, payload) is True

    sess = session_factory()
    try:
        row = sess.execute(
            text(
                "SELECT anchor_summary, interaction_regime, task_mode, "
                "raw_interaction_regime, raw_task_mode, classification_mutated "
                "FROM chat_stance_belief_log WHERE correlation_id = :c"
            ),
            {"c": "corr-pg"},
        ).mappings().one()
    finally:
        sess.close()

    assert row["anchor_summary"] is None
    assert row["interaction_regime"] == "relational"
    assert row["task_mode"] == "reflective_dialogue"
    assert row["raw_interaction_regime"] == "instrumental"
    assert row["raw_task_mode"] == "direct_response"
    assert row["classification_mutated"] is True
