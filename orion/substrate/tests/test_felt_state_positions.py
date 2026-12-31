"""The `orion_positions` hydration (orion/substrate/felt_state_reader.py). All words are invented."""
from datetime import datetime, timedelta, timezone

from orion.curiosity import wonder_mine
from orion.curiosity.tests.test_wonder_mine import KEPT, LIVED
from orion.curiosity.wonder_shown import POSITIONS_CTX_KEY, READ_FAILED_LINE
from orion.substrate import felt_state_reader as mod
from orion.substrate.tests.test_felt_state_lived_answers import _Conn, _reader

BACK = datetime.now(timezone.utc) - KEPT[0]["created_at"] - timedelta(days=40)


def _moved(rows, key):
    return [{**r, key: r[key] + BACK} for r in rows]


class _Engine:
    def __init__(self, error=None):
        self.queries, self.error = [], error

    def connect(self):
        if self.error:
            raise self.error
        engine = self

        class _Both(_Conn):
            def execute(self, query, params):
                rows = _moved(KEPT, "created_at") if "wonder_stand" in str(query) else _moved(LIVED, "occurred_at")
                self._rows = rows if "wonder_" in str(query) else []
                return super().execute(query, params)

        return _Both(engine.queries, [])


def _with(engine):
    reader = _reader([])
    reader._engine = engine
    return reader


def test_closed_the_tables_are_never_asked():
    reader, ctx = _with(_Engine()), {}
    reader.hydrate(ctx, lanes=(POSITIONS_CTX_KEY,))
    assert ctx == {} and reader._engine.queries == []


def test_open_only_a_caller_that_names_it_gets_it(monkeypatch):
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    reader, ctx = _with(_Engine()), {}
    reader.hydrate(ctx)
    assert POSITIONS_CTX_KEY not in ctx
    reader.hydrate(ctx, lanes=(POSITIONS_CTX_KEY,))
    assert ctx[POSITIONS_CTX_KEY]["shown"] == ["s1:v3"] and len(ctx[POSITIONS_CTX_KEY]["lines"]) == 2
    asked = len(reader._engine.queries)
    reader.hydrate({}, lanes=(POSITIONS_CTX_KEY,))
    assert len(reader._engine.queries) == asked, "the next turn uses what was read"


def test_a_failed_read_says_so_and_is_tried_again(monkeypatch):
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)
    clock = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    reader, ctx = _with(_Engine(PermissionError("denied"))), {}
    reader.hydrate(ctx, lanes=(POSITIONS_CTX_KEY,))
    assert ctx[POSITIONS_CTX_KEY]["lines"] == [READ_FAILED_LINE] and ctx[POSITIONS_CTX_KEY]["read_error"] == "PermissionError"
    reader._engine, clock[0], ctx = _Engine(), 1000.0 + mod._LIVED_ANSWERS_FAIL_RETRY_SEC + 1, {}
    reader.hydrate(ctx, lanes=(POSITIONS_CTX_KEY,))
    assert ctx[POSITIONS_CTX_KEY]["shown"] == ["s1:v3"]
