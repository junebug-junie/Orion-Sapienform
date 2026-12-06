"""A second POST /runs/train waits on the shared vector-host mill (issue #4424).

One train embeds at a time. A queued run, or a running run whose stage is
missing or "training", holds the mill. A running enrich pass does not.
"""

from __future__ import annotations

import zlib
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException

from app.models import RunTrainRequest
from app.routers import runs as runs_module
from app.storage import repository as repository_module

HOLDER_ID = "33333333-3333-3333-3333-333333333333"
SPECS = {
    "dataset": {
        "dataset_id": "22222222-2222-2222-2222-222222222222",
        "name": "ds",
        "source_table": "chat_history_log",
        "id_column": "correlation_id",
        "time_column": "created_at",
        "text_columns": ["prompt", "response"],
        "created_at": "2026-08-29T00:00:00+00:00",
    },
}


def test_lock_key_is_the_named_crc32():
    assert repository_module.VECTOR_HOST_MILL_ADVISORY_LOCK_KEY == (
        zlib.crc32(b"topic_foundry_vector_host_mill") & 0x7FFFFFFF
    )
    assert repository_module.VECTOR_HOST_MILL_ADVISORY_LOCK_KEY == 1315557284


class _SinkCursor:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.sink.append((sql, params))

    def fetchone(self):
        return None


class _SinkConn:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self, cursor_factory=None):
        return _SinkCursor(self.sink)


def test_mill_holder_query_shape(monkeypatch):
    sink = []
    monkeypatch.setattr(repository_module, "pg_conn", lambda: _SinkConn(sink))
    assert repository_module.fetch_vector_host_mill_holder() is None
    sql, params = sink[0]
    normalized = " ".join(sql.split())
    assert normalized == (
        "SELECT * FROM topic_foundry_runs "
        "WHERE status = 'queued' "
        "OR ( status = 'running' AND ( stage IS NULL OR btrim(stage) = '' "
        "OR lower(stage) = 'training' ) ) "
        "ORDER BY created_at ASC LIMIT 1"
    )
    assert params in (None, ())


def _stage_holds_mill(stage) -> bool:
    if stage is None:
        return True
    text = str(stage).strip()
    return text == "" or text.lower() == "training"


def _row_holds_mill(row) -> bool:
    if row.get("status") == "queued":
        return True
    return row.get("status") == "running" and _stage_holds_mill(row.get("stage"))


class _MillCursor:
    def __init__(self, db):
        self.db = db
        self._pending = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        text = " ".join(sql.split())
        self.db["statements"].append((text, params))
        self._pending = None
        lowered = text.lower()
        if "pg_advisory_xact_lock" in lowered:
            return
        if lowered.lstrip().startswith("select") and "topic_foundry_runs" in lowered:
            holders = [row for row in self.db["rows"] if _row_holds_mill(row)]
            holders.sort(key=lambda row: row["created_at"])
            self._pending = dict(holders[0]) if holders else None
            return
        if lowered.lstrip().startswith("insert"):
            self.db["inserts"].append(params)
            self.db["rows"].append(
                {
                    "run_id": params[0],
                    "status": params[5],
                    "stage": params[6],
                    "created_at": params[9],
                }
            )

    def fetchone(self):
        return self._pending


class _MillConn:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self, cursor_factory=None):
        return _MillCursor(self.db)


def _db():
    return {"rows": [], "statements": [], "inserts": []}


def _seed(db, *, status, stage, run_id=HOLDER_ID, created_at=None):
    db["rows"].append(
        {
            "run_id": run_id,
            "status": status,
            "stage": stage,
            "created_at": created_at or datetime(2026, 12, 1, tzinfo=timezone.utc),
        }
    )


def _install_db(monkeypatch, db):
    monkeypatch.setattr(repository_module, "pg_conn", lambda: _MillConn(db))


def _train_request(**kw):
    return RunTrainRequest(
        model_id=uuid4(),
        dataset_id=UUID(SPECS["dataset"]["dataset_id"]),
        start_at=datetime(2026, 9, 29, tzinfo=timezone.utc),
        end_at=datetime(2026, 10, 29, tzinfo=timezone.utc),
        **kw,
    )


def _install_endpoint(monkeypatch, db, *, existing=None):
    _install_db(monkeypatch, db)
    calls = {"enqueued": [], "bare_create": []}
    model_row = {
        "windowing_spec": {},
        "model_spec": {"embedding_source_url": "http://vector-host:8320/embedding"},
        "enrichment_spec": None,
    }
    monkeypatch.setattr(runs_module, "fetch_model", lambda model_id: model_row)
    monkeypatch.setattr(
        runs_module,
        "fetch_dataset",
        lambda dataset_id: SPECS["dataset"] | {"dataset_id": str(dataset_id)},
    )
    monkeypatch.setattr(runs_module, "fetch_run_by_spec_hash", lambda *a, **k: existing)
    monkeypatch.setattr(
        runs_module,
        "create_run",
        lambda run: calls["bare_create"].append(run),
        raising=False,
    )
    monkeypatch.setattr(runs_module, "enqueue_training", lambda *a, **k: calls["enqueued"].append(a))
    return calls


def _statement_kinds(db):
    kinds = []
    for sql, _params in db["statements"]:
        lowered = sql.lower()
        if "pg_advisory_xact_lock" in lowered:
            kinds.append("lock")
        elif lowered.lstrip().startswith("select"):
            kinds.append("select")
        elif lowered.lstrip().startswith("insert"):
            kinds.append("insert")
    return kinds


@pytest.mark.parametrize(
    "status,stage",
    [
        ("queued", "training"),
        ("queued", None),
        ("running", "training"),
        ("running", "Training"),
        ("running", None),
        ("running", ""),
        ("running", "   "),
    ],
)
def test_train_refuses_when_mill_is_held(monkeypatch, status, stage):
    db = _db()
    _seed(db, status=status, stage=stage)
    calls = _install_endpoint(monkeypatch, db)
    with pytest.raises(HTTPException) as exc:
        runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert exc.value.status_code == 409
    assert exc.value.detail == {
        "reason": "vector_host_busy",
        "holding_run_id": HOLDER_ID,
        "status": status,
        "stage": stage,
    }
    assert calls["bare_create"] == []
    assert calls["enqueued"] == []
    assert db["inserts"] == []
    assert _statement_kinds(db) == ["lock", "select"]
    lock_params = [params for sql, params in db["statements"] if "pg_advisory_xact_lock" in sql]
    assert lock_params == [(repository_module.VECTOR_HOST_MILL_ADVISORY_LOCK_KEY,)]


def test_force_does_not_bypass_the_mill(monkeypatch):
    db = _db()
    _seed(db, status="running", stage="training")
    calls = _install_endpoint(monkeypatch, db)
    with pytest.raises(HTTPException) as exc:
        runs_module.train_run_endpoint(_train_request(force=True), background_tasks=None)
    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "vector_host_busy"
    assert calls["enqueued"] == []
    assert db["inserts"] == []


def test_running_enriching_does_not_hold_the_mill(monkeypatch):
    db = _db()
    _seed(db, status="running", stage="enriching")
    calls = _install_endpoint(monkeypatch, db)
    resp = runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert resp.status == "queued"
    assert calls["bare_create"] == []
    assert len(calls["enqueued"]) == 1
    assert len(db["inserts"]) == 1
    assert _statement_kinds(db) == ["lock", "select", "insert"]
    insert_sql = next(sql for sql, _params in db["statements"] if sql.lstrip().lower().startswith("insert"))
    assert "run_id, model_id, dataset_id, specs, spec_hash, status, stage, stats, artifact_paths" in insert_sql


def test_second_train_sees_the_first_insert_and_refuses(monkeypatch):
    db = _db()
    calls = _install_endpoint(monkeypatch, db)
    first = runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert first.status == "queued"
    assert len(db["inserts"]) == 1
    assert len(calls["enqueued"]) == 1
    with pytest.raises(HTTPException) as exc:
        runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert exc.value.status_code == 409
    assert exc.value.detail["reason"] == "vector_host_busy"
    assert exc.value.detail["holding_run_id"] == str(first.run_id)
    assert exc.value.detail["status"] == "queued"
    assert exc.value.detail["stage"] == "training"
    assert len(db["inserts"]) == 1
    assert len(calls["enqueued"]) == 1
    assert calls["bare_create"] == []


def test_spec_hash_dedup_returns_before_the_mill_check(monkeypatch):
    db = _db()
    existing = {"run_id": HOLDER_ID, "status": "running"}
    calls = _install_endpoint(monkeypatch, db, existing=existing)
    resp = runs_module.train_run_endpoint(_train_request(), background_tasks=None)
    assert str(resp.run_id) == HOLDER_ID
    assert resp.status == "running"
    assert db["statements"] == []
    assert db["inserts"] == []
    assert calls["enqueued"] == []


def test_fetch_holder_skips_enriching_and_keeps_the_oldest_queued(monkeypatch):
    db = _db()
    older = datetime(2026, 12, 1, tzinfo=timezone.utc)
    newer = datetime(2026, 12, 2, tzinfo=timezone.utc)
    _seed(db, status="running", stage="enriching", run_id="enriching", created_at=older)
    _seed(db, status="queued", stage="training", run_id="newer", created_at=newer)
    _seed(db, status="queued", stage=None, run_id="older-queued", created_at=older)
    _install_db(monkeypatch, db)
    row = repository_module.fetch_vector_host_mill_holder()
    assert row["run_id"] == "older-queued"
