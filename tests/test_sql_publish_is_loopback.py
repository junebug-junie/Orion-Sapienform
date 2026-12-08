"""The host Postgres port is loopback-only.

A publish on every interface accepts a superuser TCP login that never passes
the Docker door. Containers on the Docker network still reach sql-db by name;
that path is issue #4201.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_sql_db_publishes_postgres_on_loopback_only() -> None:
    text = (ROOT / "services/orion-sql-db/docker-compose.yml").read_text()
    assert '127.0.0.1:${POSTGRES_PORT:-55432}:5432' in text
    assert '"${POSTGRES_PORT:-55432}:5432"' not in text
