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


def require_role(got: str | None, role: str) -> None:
    """Refuse a connection that did not log in as this service's role.

    A superuser URL in the service DSN would otherwise boot and keep working.
    The error names the role it saw and the role it wanted. It does not repeat the URL.
    """
    name = "" if got is None else str(got)
    if name != role:
        raise RuntimeError(
            f"logged in as {name or 'unknown'}. This service must log in as {role}. "
            "A superuser URL in the service DSN is refused."
        )


def with_application_name(dsn: str, application_name: str) -> str:
    """Put the service directory name on the connection.

    scripts/check_postgres_live_drift.py matches application_name to the login
    role. A keyword already in the DSN is left alone.
    """
    if "application_name=" in dsn:
        return dsn
    joiner = "&" if "?" in dsn else "?"
    return f"{dsn}{joiner}application_name={quote(application_name)}"


def _has_sqlstate(exc: BaseException, target: str) -> bool:
    """True when exc or an explicit wrapper chain (.orig / __cause__) carries the target SQLSTATE.

    Intentionally skips __context__ (Orion PR #5634 review Q10): an older unrelated exception
    in an implicit chain must not mislabel a later failure.
    """
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if getattr(cur, "pgcode", None) == target or getattr(cur, "sqlstate", None) == target:
            return True
        for nxt in (getattr(cur, "orig", None), cur.__cause__):
            if isinstance(nxt, BaseException) and id(nxt) not in seen:
                stack.append(nxt)
    return False


def is_permission_denied(exc: BaseException) -> bool:
    """True when a psycopg2 / asyncpg / SQLAlchemy exception carries Postgres SQLSTATE 42501."""
    return _has_sqlstate(exc, "42501")


def is_statement_timeout(exc: BaseException) -> bool:
    """True when a psycopg2 / asyncpg / SQLAlchemy exception carries Postgres SQLSTATE 57014 (query_canceled)."""
    return _has_sqlstate(exc, "57014")
