"""DSN checks for a service that must not fall back to the Postgres superuser."""
from __future__ import annotations

from urllib.parse import quote


def require_nonempty(value: str, env_key: str, role: str) -> str:
    """Reject a blank DSN. An empty login must stop boot, not fall back to postgres."""
    text = (value or "").strip()
    if not text:
        raise ValueError(
            f"{env_key} is empty. It must be "
            f"postgresql://{role}:<password>@orion-athena-sql-db:5432/conjourney"
        )
    return text


def with_application_name(dsn: str, application_name: str) -> str:
    """Put the service directory name on the connection.

    scripts/check_postgres_live_drift.py matches application_name to the login
    role. A keyword already in the DSN is left alone.
    """
    if "application_name=" in dsn:
        return dsn
    joiner = "&" if "?" in dsn else "?"
    return f"{dsn}{joiner}application_name={quote(application_name)}"
