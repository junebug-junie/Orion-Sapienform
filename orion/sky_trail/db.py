"""The resolver's one database port: ``query(sql, params) -> rows``.

Both adapters run the same SQL, wrapped so Postgres returns the rows as one JSON array. That gives both
callers the same value types (strings, numbers, nested JSON; timestamps as ISO text), whatever the driver.
Placeholders are ``:name`` (SQLAlchemy ``text()`` style).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping, Protocol

_PARAM_RE = re.compile(r"(?<![:\w]):([A-Za-z_]\w*)")
_DENIED_RE = re.compile(r"permission denied for (?:table|relation|view|schema) \"?([\w.]+)")
_MISSING_RE = re.compile(r'relation "([\w.]+)" does not exist')


class SkyDbError(RuntimeError):
    pass


class NoGrant(SkyDbError):
    def __init__(self, table: str) -> None:
        super().__init__(f"no read grant on {table}")
        self.table = table


class NoRelation(SkyDbError):
    def __init__(self, table: str) -> None:
        super().__init__(f"no relation {table}")
        self.table = table


class SkyDb(Protocol):
    def query(self, sql: str, params: Mapping[str, Any] | None = None) -> list[dict[str, Any]]: ...


def wrap_json(sql: str) -> str:
    # array_to_json, not json_agg: json_agg puts newlines between elements, which psql -A prints as lines.
    # The alias must not clash with a column name: array_agg(t) over a column named t aggregates the column.
    return (f"SELECT coalesce(array_to_json(array_agg(sky_row_)), '[]'::json) AS rows "
            f"FROM ({sql.strip().rstrip(';')}) sky_row_")


def raise_for(message: str) -> None:
    if m := _DENIED_RE.search(message):
        raise NoGrant(m.group(1))
    if m := _MISSING_RE.search(message):
        raise NoRelation(m.group(1))
    raise SkyDbError(" ".join(message.split())[:300])


def _rows(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value)
    return list(value or [])


def literal(value: Any) -> str:
    """A SQL literal for the psql port (no bind parameters on that path)."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return repr(value)
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError("NUL in a string parameter")
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, (list, tuple)):
        return "ARRAY[" + ", ".join(literal(v) for v in value) + "]::text[]" if value else "ARRAY[]::text[]"
    raise TypeError(f"unsupported parameter type {type(value).__name__}")


def render(sql: str, params: Mapping[str, Any] | None) -> str:
    params = params or {}

    def sub(m: re.Match) -> str:
        if m.group(1) not in params:
            raise KeyError(f"missing SQL parameter {m.group(1)}")
        return literal(params[m.group(1)])

    return _PARAM_RE.sub(sub, sql)


class SqlAlchemyDb:
    """The Hub's engine (role postgres)."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def query(self, sql: str, params: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        from sqlalchemy import text

        try:
            with self.engine.connect() as conn:
                value = conn.execute(text(wrap_json(sql)), dict(params or {})).scalar()
        except Exception as exc:  # noqa: BLE001 - every driver error is classified below
            raise_for(str(exc))
        return _rows(value)


class PsqlDb:
    """``ReadOnlyPsql`` (role orion_readonly, READ ONLY transaction). Its ``run(sql, flags)`` takes no
    parameters, so they are rendered as literals here."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner

    def query(self, sql: str, params: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        out, code = self.runner.run(wrap_json(render(sql, params)), ["-At"])
        if code != 0:
            raise_for(out)
        for line in out.splitlines():
            if line.startswith("["):
                return _rows(line)
        raise SkyDbError(f"psql returned no JSON row: {' '.join(out.split())[:200]}")
