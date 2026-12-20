"""Swing 4 boot DDL that already exists must not be sent again.

CREATE TABLE IF NOT EXISTS and CREATE INDEX IF NOT EXISTS still need CREATE or
ownership when the object exists. orion_topic_foundry, orion_sql_writer, and
orion_hub do not have CREATE.
"""
from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


class _Sql:
    """Stand-in for sqlalchemy.text when the static-gates job has no SQLAlchemy."""

    def __init__(self, sql: str) -> None:
        self.sql = sql

    def __str__(self) -> str:
        return self.sql


def _stub_missing_drivers() -> None:
    """The Postgres gate job does not install service drivers."""
    try:
        __import__("sqlalchemy")
    except ModuleNotFoundError:
        sa = types.ModuleType("sqlalchemy")
        sa.create_engine = lambda *args, **kwargs: None
        sa.text = _Sql
        engine = types.ModuleType("sqlalchemy.engine")
        engine.Engine = object
        sys.modules["sqlalchemy"] = sa
        sys.modules["sqlalchemy.engine"] = engine
    try:
        __import__("asyncpg")
    except ModuleNotFoundError:
        sys.modules["asyncpg"] = types.ModuleType("asyncpg")


_stub_missing_drivers()


def _load(name: str, rel: str):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Scalar:
    def __init__(self, value: object) -> None:
        self.value = value

    def scalar(self) -> object:
        return self.value


class _Conn:
    def __init__(self, values: list[object]) -> None:
        self.values = list(values)
        self.sql: list[str] = []
        self.dialect = type("Dialect", (), {"name": "postgresql"})()

    def execute(self, statement, params=None):
        self.sql.append(str(statement))
        value = self.values.pop(0) if self.values else None
        return _Scalar(value)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


class _Engine:
    def __init__(self, conn: _Conn) -> None:
        self.dialect = type("Dialect", (), {"name": "postgresql"})()
        self._conn = conn

    def begin(self):
        return self._conn

    def connect(self):
        return self._conn


def test_world_episodes_skips_create_when_objects_exist(caplog) -> None:
    from orion.autonomy import world_episodes

    conn = _Conn(["a", "b", "c"])
    with caplog.at_level("INFO"):
        world_episodes.ensure_table(conn)
    assert "boot_ddl_skipped store=world_episodes reason=objects_present" in caplog.text
    assert not any("CREATE TABLE" in sql for sql in conn.sql)


def test_world_episodes_creates_when_an_object_is_missing() -> None:
    from orion.autonomy import world_episodes

    conn = _Conn(["a", None])
    world_episodes.ensure_table(conn)
    assert any("CREATE TABLE" in sql for sql in conn.sql)


def test_retro_memory_export_skips_create_when_objects_exist(caplog) -> None:
    mod = _load("retro_memory_export_swing4", "services/orion-hub/scripts/retro_memory_export.py")
    mod._table_ready = False

    class AsyncConn:
        def __init__(self) -> None:
            self.executed: list[str] = []

        async def fetchval(self, sql: str, rel: str):
            assert "to_regclass" in sql
            return rel

        async def execute(self, sql: str):
            self.executed.append(sql)

    conn = AsyncConn()
    with caplog.at_level("INFO"):
        asyncio.run(mod._ensure_table(conn))
    assert conn.executed == []
    assert "boot_ddl_skipped store=retro_memory_export reason=objects_present" in caplog.text


def test_retro_memory_export_creates_when_an_object_is_missing() -> None:
    mod = _load("retro_memory_export_swing4_missing", "services/orion-hub/scripts/retro_memory_export.py")
    mod._table_ready = False

    class _Tx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class AsyncConn:
        def __init__(self) -> None:
            self.answers = ["public.retro_play_sessions", None]
            self.executed: list[str] = []

        def transaction(self):
            return _Tx()

        async def fetchval(self, sql: str, rel: str):
            return self.answers.pop(0)

        async def execute(self, sql: str):
            self.executed.append(sql)

    conn = AsyncConn()
    asyncio.run(mod._ensure_table(conn))
    assert any("CREATE TABLE" in sql for sql in conn.executed)


def test_mutation_queue_skips_create_when_all_tables_exist(caplog) -> None:
    from orion.substrate.mutation_queue import SubstrateMutationStore

    store = SubstrateMutationStore(sql_db_path=None)
    conn = _Conn(["present"] * 25)
    store.postgres_url = "postgresql://orion_hub:@127.0.0.1:55432/conjourney"
    store._pg_engine = lambda: _Engine(conn)
    with caplog.at_level("INFO"):
        store._ensure_postgres_schema()
    assert "boot_ddl_skipped store=mutation_queue reason=objects_present" in caplog.text
    assert not any("CREATE TABLE" in sql for sql in conn.sql)


def test_mutation_queue_creates_only_missing_tables() -> None:
    from orion.substrate.mutation_queue import SubstrateMutationStore

    store = SubstrateMutationStore(sql_db_path=None)
    conn = _Conn([None] + ["present"] * 25)
    store.postgres_url = "postgresql://orion_hub:@127.0.0.1:55432/conjourney"
    store._pg_engine = lambda: _Engine(conn)
    store._ensure_postgres_schema()
    created = [sql for sql in conn.sql if "CREATE TABLE" in sql]
    assert len(created) == 1


def test_policy_profiles_skips_create_when_all_tables_exist(caplog) -> None:
    from orion.substrate.policy_profiles import SubstratePolicyProfileStore

    store = SubstratePolicyProfileStore(sql_db_path=None)
    conn = _Conn(["a", "b", "c"])
    store.postgres_url = "postgresql://orion_hub:@127.0.0.1:55432/conjourney"
    store._engine = lambda: _Engine(conn)
    with caplog.at_level("INFO"):
        store._ensure_postgres_schema()
    assert "boot_ddl_skipped store=policy_profiles reason=objects_present" in caplog.text
    assert not any("CREATE TABLE" in sql for sql in conn.sql)


def test_policy_profiles_creates_when_a_table_is_missing() -> None:
    from orion.substrate.policy_profiles import SubstratePolicyProfileStore

    store = SubstratePolicyProfileStore(sql_db_path=None)
    conn = _Conn(["a", None, "c"])
    store.postgres_url = "postgresql://orion_hub:@127.0.0.1:55432/conjourney"
    store._engine = lambda: _Engine(conn)
    store._ensure_postgres_schema()
    assert any("CREATE TABLE" in sql for sql in conn.sql)


def test_review_queue_skips_create_when_table_exists(caplog) -> None:
    from orion.substrate.review_queue import GraphReviewQueue

    store = GraphReviewQueue(sql_db_path=None)
    conn = _Conn(["public.substrate_review_queue_item"])
    store.postgres_url = "postgresql://orion_hub:@127.0.0.1:55432/conjourney"
    store._engine = lambda: _Engine(conn)
    with caplog.at_level("INFO"):
        store._ensure_postgres_schema()
    assert "boot_ddl_skipped store=review_queue reason=objects_present" in caplog.text
    assert not any("CREATE TABLE" in sql for sql in conn.sql)


def test_review_queue_creates_when_table_is_missing() -> None:
    from orion.substrate.review_queue import GraphReviewQueue

    store = GraphReviewQueue(sql_db_path=None)
    conn = _Conn([None])
    store.postgres_url = "postgresql://orion_hub:@127.0.0.1:55432/conjourney"
    store._engine = lambda: _Engine(conn)
    store._ensure_postgres_schema()
    assert any("CREATE TABLE" in sql for sql in conn.sql)


def test_review_telemetry_skips_create_when_table_exists(caplog) -> None:
    from orion.substrate.review_telemetry import GraphReviewTelemetryRecorder

    store = GraphReviewTelemetryRecorder(sql_db_path=None)
    conn = _Conn(["public.substrate_review_telemetry"])
    store.postgres_url = "postgresql://orion_hub:@127.0.0.1:55432/conjourney"
    store._engine = lambda: _Engine(conn)
    with caplog.at_level("INFO"):
        store._ensure_postgres_schema()
    assert "boot_ddl_skipped store=review_telemetry reason=objects_present" in caplog.text
    assert not any("CREATE TABLE" in sql for sql in conn.sql)


def test_review_telemetry_creates_when_table_is_missing() -> None:
    from orion.substrate.review_telemetry import GraphReviewTelemetryRecorder

    store = GraphReviewTelemetryRecorder(sql_db_path=None)
    conn = _Conn([None])
    store.postgres_url = "postgresql://orion_hub:@127.0.0.1:55432/conjourney"
    store._engine = lambda: _Engine(conn)
    store._ensure_postgres_schema()
    assert any("CREATE TABLE" in sql for sql in conn.sql)


def test_sql_writer_needs_create_all_behavior_and_source_guards(caplog) -> None:
    """Exercise _missing_model_tables, _needs_create_all, and _ensure_base_schema directly."""
    import ast
    import logging

    import pytest

    sw = (REPO / "services/orion-sql-writer/app/main.py").read_text(encoding="utf-8")
    assert "_ensure_base_schema(engine)" in sw
    assert "boot_ddl_skipped store=sql_writer_create_all reason=objects_present" in sw
    assert "boot_ddl_missing store=sql_writer_create_all missing_tables=" in sw

    tree = ast.parse(sw)
    fn_nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"_missing_model_tables", "_needs_create_all", "_ensure_base_schema"}
    ]
    fake_tables = {
        "chat_history_log": type("Tbl", (), {"name": "chat_history_log"})(),
        "vision_events": type("Tbl", (), {"name": "vision_events"})(),
    }
    create_calls: list[object] = []

    class _FakeMeta:
        tables = fake_tables

        def create_all(self, bind=None):
            create_calls.append(bind)
            if getattr(bind, "raise_42501", False):
                err = RuntimeError("permission denied for schema public")
                err.orig = type("Orig", (), {"pgcode": "42501"})()
                raise err

    test_logger = logging.getLogger("test.sql_writer.boot_ddl")
    ns = {
        "Base": type("Base", (), {"metadata": _FakeMeta()})(),
        "logger": test_logger,
    }
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "sql_writer_main", "exec"), ns)
    needs_create_all = ns["_needs_create_all"]
    ensure_base_schema = ns["_ensure_base_schema"]

    # Postgres with all tables present -> False (skips create_all)
    assert needs_create_all(_Engine(_Conn(["public.chat_history_log", "public.vision_events"]))) is False
    # Postgres with one table missing -> True
    assert needs_create_all(_Engine(_Conn(["public.chat_history_log", None]))) is True
    # Non-Postgres dialect (e.g. sqlite tests) -> True
    sqlite_engine = _Engine(_Conn([]))
    sqlite_engine.dialect = type("Dialect", (), {"name": "sqlite"})()
    assert needs_create_all(sqlite_engine) is True

    # _ensure_base_schema skips create_all when all tables exist
    create_calls.clear()
    with caplog.at_level(logging.INFO, logger="test.sql_writer.boot_ddl"):
        ensure_base_schema(_Engine(_Conn(["public.chat_history_log", "public.vision_events"])))
    assert create_calls == []
    assert "boot_ddl_skipped store=sql_writer_create_all reason=objects_present" in caplog.text

    # _ensure_base_schema logs missing table names and re-raises 42501 (never swallows it)
    caplog.clear()
    missing_eng = _Engine(_Conn(["public.chat_history_log", None]))
    missing_eng.raise_42501 = True
    with caplog.at_level(logging.ERROR, logger="test.sql_writer.boot_ddl"):
        with pytest.raises(RuntimeError, match="permission denied"):
            ensure_base_schema(missing_eng)
    assert "boot_ddl_missing store=sql_writer_create_all missing_tables=vision_events" in caplog.text

    tf = (REPO / "services/orion-topic-foundry/app/storage/repository.py").read_text(encoding="utf-8")
    assert "to_regclass" in tf
    assert "boot_ddl_skipped store=topic_foundry reason=objects_present" in tf


def test_mutation_queue_non_postgres_dialect_skips_to_regclass() -> None:
    from orion.substrate.mutation_queue import SubstrateMutationStore

    store = SubstrateMutationStore(sql_db_path=None)
    conn = _Conn([])
    eng = _Engine(conn)
    eng.dialect = type("Dialect", (), {"name": "sqlite"})()
    store.postgres_url = "sqlite:///:memory:"
    store._pg_engine = lambda: eng
    store._ensure_postgres_schema()
    assert not any("to_regclass" in sql for sql in conn.sql)
    assert any("CREATE TABLE" in sql for sql in conn.sql)
