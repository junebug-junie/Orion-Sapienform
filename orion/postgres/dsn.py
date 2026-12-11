"""DSN checks for a service that must not fall back to the Postgres superuser."""
from __future__ import annotations

from urllib.parse import quote, urlparse


def require_nonempty(value: str, env_key: str, role: str) -> str:
    """Reject a blank DSN and a URL with no password.

    The example file ships postgresql://role:@host/db. That string is not blank,
    and Postgres then fails the login with an auth error. Boot should say the
    password is missing. The error does not repeat the URL.
    """
    text = (value or "").strip()
    example = f"postgresql://{role}:<password>@orion-athena-sql-db:5432/conjourney"
    if not text:
        raise ValueError(f"{env_key} is empty. It must be {example}")
    parsed = urlparse(text)
    if parsed.scheme not in ("postgresql", "postgres") or not parsed.password:
        raise ValueError(f"{env_key} has no password. It must be {example}")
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
