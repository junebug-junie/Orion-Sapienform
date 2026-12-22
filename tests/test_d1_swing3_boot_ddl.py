"""Boot DDL that already exists must not be sent again.

CREATE TABLE IF NOT EXISTS and CREATE INDEX IF NOT EXISTS still need CREATE or
ownership when the object exists. These fourteen roles do not have CREATE.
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
    """The Postgres gate job does not install service drivers. The boot functions
    only need sqlalchemy.text and an importable asyncpg name."""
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


def _load_graphiti_store(name: str, monkeypatch):
    """Graphiti's store imports psycopg2. Stub it only for this test: a module-level
    stub would make other files' importorskip("psycopg2") find an empty module."""
    try:
        __import__("psycopg2")
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "psycopg2", types.ModuleType("psycopg2"))
    return _load(name, "services/orion-graphiti-adapter/app/store.py")


def _load(name: str, rel: str):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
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


def test_graph_compression_skips_create_when_all_three_tables_exist(caplog) -> None:
    store_mod = _load("gc_store_swing3", "services/orion-graph-compression/app/store.py")
    store = store_mod.CompressionStore.__new__(store_mod.CompressionStore)
    conn = _Conn(["stale_queue", "compression_artifacts", "compression_jobs"])
    store._engine = _Engine(conn)
    with caplog.at_level("INFO"):
        store.ensure_tables()
    assert not any("CREATE TABLE" in sql for sql in conn.sql)
    # A skip says so in the log, so a skip is not confused with a silent failure.
    assert "boot_ddl_skipped store=graph_compression" in caplog.text


def test_graph_compression_creates_when_one_table_is_missing() -> None:
    store_mod = _load("gc_store_swing3_missing", "services/orion-graph-compression/app/store.py")
    store = store_mod.CompressionStore.__new__(store_mod.CompressionStore)
    conn = _Conn(["stale_queue", None])
    store._engine = _Engine(conn)
    store.ensure_tables()
    assert any("CREATE TABLE" in sql for sql in conn.sql)


def test_substrate_telemetry_skips_create_when_table_and_index_exist(caplog) -> None:
    db = _load("substrate_telemetry_db_swing3", "services/orion-substrate-telemetry/app/db.py")

    class Conn:
        def __init__(self) -> None:
            self.executed: list[str] = []

        async def fetchval(self, sql: str):
            assert "to_regclass" in sql
            return "public.present"

        async def execute(self, sql: str):
            self.executed.append(sql)

    conn = Conn()
    with caplog.at_level("INFO"):
        asyncio.run(db.ensure_schema(conn))
    assert conn.executed == []
    assert "boot_ddl_skipped store=substrate_telemetry" in caplog.text


def test_substrate_telemetry_creates_when_the_index_is_missing() -> None:
    db = _load("substrate_telemetry_db_swing3_missing", "services/orion-substrate-telemetry/app/db.py")

    class Conn:
        def __init__(self) -> None:
            self.answers = ["public.substrate_tier_outcomes_events", None]
            self.executed: list[str] = []

        async def fetchval(self, sql: str):
            return self.answers.pop(0)

        async def execute(self, sql: str):
            self.executed.append(sql)

    conn = Conn()
    asyncio.run(db.ensure_schema(conn))
    assert conn.executed == [db.CREATE_TABLE_SQL]


def test_control_surface_skips_create_when_the_relations_exist(caplog) -> None:
    from orion.substrate.mutation_control_surface import RuntimeControlSurfaceStore

    store = RuntimeControlSurfaceStore(sql_db_path=":memory:")
    conn = _Conn(["a", "b", "c"])
    store.postgres_url = "postgresql://orion_cortex_orch:@orion-athena-sql-db:5432/conjourney"
    store._engine = lambda: _Engine(conn)
    with caplog.at_level("INFO"):
        store._ensure_postgres_schema()
    assert "boot_ddl_skipped store=runtime_control_surface" in caplog.text
    assert any("to_regclass" in sql for sql in conn.sql)
    assert not any("CREATE TABLE" in sql for sql in conn.sql)
    assert not any("CREATE INDEX" in sql for sql in conn.sql)


def test_control_surface_creates_when_a_relation_is_missing() -> None:
    from orion.substrate.mutation_control_surface import RuntimeControlSurfaceStore

    store = RuntimeControlSurfaceStore(sql_db_path=":memory:")
    conn = _Conn(["a", None])
    store.postgres_url = "postgresql://orion_cortex_orch:@orion-athena-sql-db:5432/conjourney"
    store._engine = lambda: _Engine(conn)
    store._ensure_postgres_schema()
    assert any("CREATE TABLE" in sql for sql in conn.sql)


def test_graphiti_skips_create_when_tables_and_indexes_exist(caplog, monkeypatch) -> None:
    store = _load_graphiti_store("graphiti_store_swing3", monkeypatch)
    present = set(store._GRAPHITI_OBJECTS)

    class Cur:
        def __init__(self) -> None:
            self.sql: list[str] = []
            self._rel = None

        def execute(self, sql, params=None):
            self.sql.append(sql)
            self._rel = params[0] if params else None

        def fetchone(self):
            return (self._rel,) if self._rel in present else (None,)

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            return False

    class Conn:
        def __init__(self) -> None:
            self.autocommit = False
            self.cur = Cur()

        def cursor(self):
            return self.cur

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            return False

    conn = Conn()
    monkeypatch.setattr(store.psycopg2, "connect", lambda dsn: conn, raising=False)
    with caplog.at_level("INFO"):
        store.apply_graphiti_schema("postgresql://orion_graphiti_adapter:@db/conjourney")
    assert not any("CREATE TABLE" in sql for sql in conn.cur.sql)
    assert "boot_ddl_skipped store=graphiti" in caplog.text


def test_graphiti_creates_when_an_index_is_missing(monkeypatch) -> None:
    store = _load_graphiti_store("graphiti_store_swing3_missing", monkeypatch)
    present = set(store._GRAPHITI_OBJECTS) - {"public.idx_graphiti_edges_from"}

    class Cur:
        def __init__(self) -> None:
            self.sql: list[str] = []
            self._rel = None

        def execute(self, sql, params=None):
            self.sql.append(sql)
            self._rel = params[0] if params else None

        def fetchone(self):
            return (self._rel,) if self._rel in present else (None,)

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            return False

    class Conn:
        def __init__(self) -> None:
            self.autocommit = False
            self.cur = Cur()

        def cursor(self):
            return self.cur

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            return False

    conn = Conn()
    monkeypatch.setattr(store.psycopg2, "connect", lambda dsn: conn, raising=False)
    store.apply_graphiti_schema("postgresql://orion_graphiti_adapter:@db/conjourney")
    assert any("CREATE TABLE" in sql for sql in conn.cur.sql)


def test_social_memory_source_skips_postgres_create_all_when_tables_exist() -> None:
    text = (REPO / "services/orion-social-memory/app/service.py").read_text(encoding="utf-8")
    assert "to_regclass" in text
    assert 'bind.dialect.name != "postgresql"' in text
    assert "if _needs_create_all(engine):" in text


def test_calibration_profiles_skips_create_when_table_and_index_exist(caplog) -> None:
    """Issue #5539: orion_cortex_exec must not send CREATE TABLE/INDEX on schema public when present."""
    from orion.reasoning.calibration_profiles import SqlCalibrationProfileStore

    store = SqlCalibrationProfileStore.__new__(SqlCalibrationProfileStore)
    conn = _Conn(["calibration_profiles", "idx_calibration_profiles_state"])
    store._engine = _Engine(conn)
    with caplog.at_level("INFO"):
        store._ensure_tables()
    assert any("to_regclass" in sql for sql in conn.sql)
    assert not any("CREATE TABLE" in sql for sql in conn.sql)
    assert not any("CREATE INDEX" in sql for sql in conn.sql)
    assert "boot_ddl_skipped store=calibration_profiles" in caplog.text


def test_calibration_profiles_creates_when_table_or_index_is_missing() -> None:
    from orion.reasoning.calibration_profiles import SqlCalibrationProfileStore

    store = SqlCalibrationProfileStore.__new__(SqlCalibrationProfileStore)
    conn = _Conn(["calibration_profiles", None])
    store._engine = _Engine(conn)
    store._ensure_tables()
    assert any("CREATE TABLE" in sql for sql in conn.sql)
    assert any("CREATE INDEX" in sql for sql in conn.sql)
