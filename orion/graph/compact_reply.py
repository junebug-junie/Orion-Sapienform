"""Read FalkorDB rows without asking it to print a list. Needs only a redis client.

FalkorDB crashes when it prints a list as text and the text exactly fills its buffer: one byte
lands past the end, on the reply beside it, and the whole server stops (issue #5896, present in
4.18.11, 4.24.1 and FalkorDB main on 2026-12-25). Only the plain reply format prints lists.
``--compact`` sends each value as ``[type, value]`` and never builds that text.

`orion.graph.falkor_client` gets the same format from redis-py's graph module, which redis-py 6
dropped. This module is for a caller that holds a bare connection. `tests/test_no_plain_falkor_reads.py`
stops a new plain read.

Single values stay as the plain format sent them: a double is ``'1.5'`` and a boolean is ``'true'``,
so a caller that moves here sees a change only in its lists and maps, which are now real ones.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

# Value types on the wire, from FalkorDB's src/resultset/formatters/resultset_formatter.h.
_ARRAY, _EDGE, _NODE, _PATH, _MAP = 6, 7, 8, 9, 10
_POINT, _VECTOR, _DATETIME, _DATE, _TIME = 11, 12, 13, 14, 15
_WHOLE_ENTITIES = {_EDGE: "an edge", _NODE: "a node", _PATH: "a path"}
_EPOCH = datetime(1970, 1, 1)


def read_rows(client: Any, graph: str, cypher: str) -> list[dict[str, Any]]:
    """Run one read-only query and return rows keyed by column name."""
    return rows_from_reply(client.execute_command("GRAPH.RO_QUERY", graph, cypher, "--compact"))


def rows_from_reply(reply: Any) -> list[dict[str, Any]]:
    """``[header, rows, stats]`` to ``[{column: value}]``. Empty when the reply has no rows part.

    Raises ValueError for a reply in the plain format, and for a whole node, edge or path."""
    if not isinstance(reply, (list, tuple)) or len(reply) < 2 or not isinstance(reply[0], (list, tuple)):
        return []
    names = [str(column[-1]) if isinstance(column, (list, tuple)) and column else str(column) for column in reply[0]]
    rows = [row for row in reply[1] or [] if isinstance(row, (list, tuple))]
    return [{name: _value(cell, name) for name, cell in zip(names, row)} for row in rows]


def _value(cell: Any, column: str) -> Any:
    if not isinstance(cell, (list, tuple)) or len(cell) != 2 or not isinstance(cell[0], int):
        raise ValueError(f"column {column}: not a compact FalkorDB value")
    kind, raw = cell
    if kind in _WHOLE_ENTITIES:
        # Its labels and keys come as numbers that need more queries to name.
        raise ValueError(f"column {column} is {_WHOLE_ENTITIES[kind]}: return its properties by name instead")
    if raw is None:
        return None
    if kind == _ARRAY:
        return [_value(item, column) for item in raw]
    if kind == _MAP:
        return {raw[i]: _value(raw[i + 1], column) for i in range(0, len(raw), 2)}
    if kind == _POINT:
        return {"latitude": raw[0], "longitude": raw[1]}
    if kind == _VECTOR:
        return list(raw)
    if kind in (_DATETIME, _DATE, _TIME):
        moment = _EPOCH + timedelta(seconds=int(raw))
        return (moment if kind == _DATETIME else moment.date() if kind == _DATE else moment.time()).isoformat()
    return raw


def compact_reply(columns: list[str], rows: list[list[Any]]) -> list[Any]:
    """For tests: the compact reply FalkorDB would send for these rows."""
    return [[[1, name] for name in columns], [[_encode(value) for value in row] for row in rows], []]


def _encode(value: Any) -> list[Any]:
    if value is None:
        return [1, None]
    if isinstance(value, bool):
        return [4, "true" if value else "false"]
    if isinstance(value, int):
        return [3, value]
    if isinstance(value, float):
        return [5, f"{value:.15g}"]
    if isinstance(value, (list, tuple)):
        return [_ARRAY, [_encode(item) for item in value]]
    if isinstance(value, dict):
        return [_MAP, [part for key, item in value.items() for part in (key, _encode(item))]]
    return [2, str(value)]
