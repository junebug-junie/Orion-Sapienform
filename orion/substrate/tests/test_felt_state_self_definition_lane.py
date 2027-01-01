"""Shared self-state hydration through `SubstrateFeltStateReader` (Patch 3).

`orion_self_definition`, `orion_self_showing_chat`, and `orion_self_body` are delegated to the one
shared reader (`orion/self_state/reader.py::SelfStateReader`) so old definitions are stated as old
instead of dropped, text is never cut, and read failures follow the 3-step fallback.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

from orion.self_state.reader import (
    CURRENT_SELF_CTX_KEYS,
    DEFAULT_CACHE_TTL_SEC,
    DEFINITION_UNREADABLE_TEXT,
    SELF_DEFINITION_CONCEPT_ID,
    SELF_DEFINITION_SQL,
)
from orion.substrate.felt_state_reader import _LANES, SubstrateFeltStateReader


class _Conn:
    def __init__(self, sink: list, row_by_sql):
        self._sink = sink
        self._row_by_sql = row_by_sql

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params):
        sql = str(query)
        p = dict(params or {})
        self._sink.append((sql, p))
        row = self._row_by_sql(sql, p) if callable(self._row_by_sql) else self._row_by_sql

        class _R:
            def __init__(self, row):
                self._row = row

            def mappings(self):
                return self

            def first(self):
                return self._row

        return _R(row)


class _Engine:
    def __init__(self, row):
        self.queries: list = []
        self._row = row

    def connect(self):
        return _Conn(self.queries, self._row)


def _reader(row) -> SubstrateFeltStateReader:
    reader = SubstrateFeltStateReader(enabled=False, database_url="postgresql://x", max_age_sec=600)
    reader._enabled = True
    reader._engine = _Engine(row)
    return reader


def _def_row(content: str, *, version: int = 1, age_days: int = 0) -> dict:
    return {
        "entry_id": f"e-{version}",
        "content": content,
        "version": version,
        "evidence_refs": ["episode_memory:1"],
        "created_at": datetime.now(timezone.utc) - timedelta(days=age_days),
        "change_note": "moved",
    }


def test_self_definition_uses_shared_reader_sql_not_legacy_lane() -> None:
    assert all(l.ctx_key != "orion_self_definition" for l in _LANES)
    assert "WHERE concept_id = 'self:definition' AND produced_by = 'curiosity_self_inquiry'" in SELF_DEFINITION_SQL
    assert "ORDER BY (change_note IS NOT NULL) DESC, created_at DESC" in SELF_DEFINITION_SQL
    assert "prior_entry_id" not in SELF_DEFINITION_SQL
    assert "retest_outcome" not in SELF_DEFINITION_SQL


def test_a_week_old_definition_is_served_fresh_and_a_45_day_definition_is_marked_old() -> None:
    reader = _reader(_def_row("week old", version=2, age_days=7))
    ctx: dict = {}
    reader.hydrate(ctx, lanes=("orion_self_definition",))
    assert ctx["orion_self_definition"]["content"] == "week old"
    assert ctx["orion_self_definition"]["status"] == "fresh"
    assert ctx["orion_self_definition"]["is_old"] is False

    old_reader = _reader(_def_row("45 days old", version=3, age_days=45))
    ctx_old: dict = {}
    old_reader.hydrate(ctx_old, lanes=("orion_self_definition",))
    assert ctx_old["orion_self_definition"]["content"] == "45 days old"
    assert ctx_old["orion_self_definition"]["status"] == "old"
    assert ctx_old["orion_self_definition"]["is_old"] is True


def test_cache_ttl_refreshes_definition_without_waiting_for_row_age() -> None:
    reader = _reader(_def_row("v1", version=1))
    ctx: dict = {}
    reader.hydrate(ctx, lanes=("orion_self_definition",))
    assert ctx["orion_self_definition"]["content"] == "v1"
    n_after_first = sum(1 for q, _ in reader._engine.queries if "'self:definition'" in q)

    rec, _, is_fail = reader._self_reader._cache[SELF_DEFINITION_CONCEPT_ID]
    reader._self_reader._cache[SELF_DEFINITION_CONCEPT_ID] = (
        rec,
        time.monotonic() - (DEFAULT_CACHE_TTL_SEC + 1),
        is_fail,
    )
    reader._engine._row = _def_row("v2", version=2)
    ctx2: dict = {}
    reader.hydrate(ctx2, lanes=("orion_self_definition",))
    n_after_second = sum(1 for q, _ in reader._engine.queries if "'self:definition'" in q)
    assert n_after_second == n_after_first + 1
    assert ctx2["orion_self_definition"]["content"] == "v2"


def test_projection_id_lanes_still_query_by_pid() -> None:
    def _route(sql: str, _params: dict):
        if "self_concept_history" in sql:
            return _def_row("I am", version=1)
        return {"payload": {"k": 1}, "ts": datetime.now(timezone.utc)}

    reader = _reader(_route)
    ctx: dict = {}
    reader.hydrate(ctx)
    pid_queries = [(q, p) for q, p in reader._engine.queries if "projection_id = :pid" in q]
    assert pid_queries, "projection lanes unchanged"
    assert all("pid" in p for _, p in pid_queries)


def test_a_clean_miss_is_cached_and_leaves_ctx_empty() -> None:
    reader = _reader(None)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=("orion_self_definition",))
    n1 = sum(1 for q, _ in reader._engine.queries if "'self:definition'" in q)
    reader.hydrate({}, lanes=("orion_self_definition",))
    n2 = sum(1 for q, _ in reader._engine.queries if "'self:definition'" in q)
    assert n1 == 1 and n2 == 1
    assert "orion_self_definition" not in ctx


def test_lanes_without_an_explicit_cache_ttl_still_requery_on_a_miss() -> None:
    reader = _reader(None)
    reader.hydrate({})
    reader.hydrate({})
    n = sum(1 for q, _ in reader._engine.queries if "substrate_endogenous_curiosity_candidates" in q)
    assert n == 2


def test_a_failing_query_emits_read_failed_for_self_definition_and_caches_retry() -> None:
    class _Boom(_Engine):
        def connect(self):
            self.queries.append(("boom", {}))
            raise RuntimeError("db down")

    reader = _reader(None)
    reader._engine = _Boom(None)
    ctx: dict = {}
    reader.hydrate(ctx)
    reader.hydrate({})
    assert ctx["orion_self_definition"]["status"] == "read_failed"
    assert ctx["orion_self_definition"]["status_note"] == DEFINITION_UNREADABLE_TEXT
    from orion.substrate.felt_state_reader import _pinned_lived_concept_ids

    opted_in = sum(1 for lane in _LANES if lane.cache_ttl_sec is not None)
    lived = 1 if _pinned_lived_concept_ids() else 0
    # 3 shared self-state concepts (each cached on failure) + _LANES + lived + concept-page titles.
    # Titles fail once and stay cached for the retry window. The operational key is a Redis read,
    # not a query.
    concepts = len(CURRENT_SELF_CTX_KEYS) - 1
    titles = 1
    assert len(reader._engine.queries) == 2 * len(_LANES) - opted_in + lived + concepts + titles


def test_hydrate_can_be_limited_to_one_lane() -> None:
    reader = _reader(_def_row("I am", version=1))
    ctx: dict = {}
    reader.hydrate(ctx, lanes=("orion_self_definition",))
    tables = {q.split("FROM ")[1].split()[0] for q, _ in reader._engine.queries}
    assert tables == {"self_concept_history"}
    assert ctx["orion_self_definition"]["content"] == "I am"


def test_an_off_reader_says_the_self_record_could_not_be_read_and_stamps_it(caplog) -> None:
    """Round 3, Q4: a disabled felt-state reader never leaves WHO YOU ARE silently without a definition."""
    from orion.self_state.reader import DEFINITION_READER_OFF_TEXT, READ_ERROR_READER_OFF

    reader = SubstrateFeltStateReader(enabled=False, database_url="postgresql://x", max_age_sec=600)
    ctx: dict = {}
    with caplog.at_level("WARNING", logger="orion.substrate.felt_state_reader"):
        reader.hydrate(ctx)
    d = ctx["orion_self_definition"]
    assert d["status"] == "read_failed"
    assert d["read_error"] == READ_ERROR_READER_OFF
    assert d["status_note"] == DEFINITION_READER_OFF_TEXT
    assert "self_state_read_failed concept_id=self:definition kind=reader_off" in caplog.text


def test_an_off_reader_leaves_a_lane_subset_without_the_definition_alone() -> None:
    reader = SubstrateFeltStateReader(enabled=False, database_url="postgresql://x", max_age_sec=600)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=("orion_voice_note",))
    assert "orion_self_definition" not in ctx


def test_a_raise_outside_the_query_is_stamped_at_warning_and_said_as_a_failure(caplog) -> None:
    """Round 3, Q4: the hydrate wrapper no longer swallows at debug level."""
    reader = _reader(_def_row("I am", version=1))

    def _boom(*a, **k):
        raise ValueError("bad payload")

    reader._self_reader.hydrate_ctx = _boom
    ctx: dict = {}
    with caplog.at_level("WARNING", logger="orion.substrate.felt_state_reader"):
        reader.hydrate(ctx)
    assert ctx["orion_self_definition"]["status"] == "read_failed"
    assert ctx["orion_self_definition"]["read_error"] == "error"
    assert ctx["orion_self_definition"]["status_note"] == DEFINITION_UNREADABLE_TEXT
    assert "self_state_read_failed concept_id=self:definition kind=error err=ValueError" in caplog.text
