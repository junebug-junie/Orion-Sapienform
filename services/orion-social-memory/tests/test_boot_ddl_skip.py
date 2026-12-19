"""create_all on Postgres is permission-denied once the tables exist."""
from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import create_engine

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
for name in [name for name in sys.modules if name == "app" or name.startswith("app.")]:
    sys.modules.pop(name)
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SERVICE_ROOT))

from app.service import _needs_create_all  # noqa: E402


def test_sqlite_still_needs_create_all() -> None:
    assert _needs_create_all(create_engine("sqlite://")) is True


def test_postgres_skips_when_every_mapped_table_exists() -> None:
    class Result:
        def scalar(self):
            return "public.present"

    class Conn:
        def execute(self, statement, params=None):
            assert "to_regclass" in str(statement)
            return Result()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Engine:
        dialect = type("Dialect", (), {"name": "postgresql"})()

        def connect(self):
            return Conn()

    assert _needs_create_all(Engine()) is False


def test_postgres_creates_when_a_mapped_table_is_missing() -> None:
    class Result:
        def __init__(self, value):
            self.value = value

        def scalar(self):
            return self.value

    class Conn:
        def __init__(self):
            self.n = 0

        def execute(self, statement, params=None):
            self.n += 1
            return Result("public.present" if self.n == 1 else None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Engine:
        dialect = type("Dialect", (), {"name": "postgresql"})()

        def connect(self):
            return Conn()

    assert _needs_create_all(Engine()) is True
