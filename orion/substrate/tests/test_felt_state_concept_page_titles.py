"""Concept-page title index through the felt-state reader (wiki scratch Swing 5)."""
from __future__ import annotations

from orion.substrate.felt_state_reader import CONCEPT_PAGE_TITLES_CTX_KEY, SubstrateFeltStateReader


class _Engine:
    def __init__(self, rows, *, missing_status: bool = False, boom: bool = False):
        self.queries: list[str] = []
        self._rows = rows
        self.missing_status = missing_status
        self.boom = boom

    def connect(self):
        engine = self

        class _Conn:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, query, params=None):
                sql = str(query)
                engine.queries.append(sql)
                if engine.boom:
                    raise RuntimeError("db down")
                if engine.missing_status and "memory_page_status" in sql:
                    raise RuntimeError('relation "memory_page_status" does not exist')

                class _R:
                    def mappings(self):
                        return self

                    def all(self):
                        return list(engine._rows)

                return _R()

        return _Conn()


def _reader(engine: _Engine) -> SubstrateFeltStateReader:
    reader = SubstrateFeltStateReader(enabled=False, database_url="postgresql://x", max_age_sec=120)
    reader._enabled = True
    reader._engine = engine
    return reader


def test_hydrate_lists_active_concept_slugs_only() -> None:
    engine = _Engine([
        {"concept_id": "page:concept:drag-race"},
        {"concept_id": "page:concept:office-cat"},
        {"concept_id": "page:juniper"},
    ])
    reader = _reader(engine)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(CONCEPT_PAGE_TITLES_CTX_KEY,))
    assert ctx[CONCEPT_PAGE_TITLES_CTX_KEY] == ["drag-race", "office-cat"]
    assert any("memory_page_status" in q for q in engine.queries)
    assert all("wiki:" not in q for q in engine.queries)


def test_missing_status_table_falls_back_to_every_concept_row() -> None:
    engine = _Engine([{"concept_id": "page:concept:drag-race"}], missing_status=True)
    reader = _reader(engine)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(CONCEPT_PAGE_TITLES_CTX_KEY,))
    assert ctx[CONCEPT_PAGE_TITLES_CTX_KEY] == ["drag-race"]
    assert any("memory_page_status" in q for q in engine.queries)
    assert any("memory_page_status" not in q and "page:concept:" in q for q in engine.queries)


def test_other_title_read_errors_do_not_list_pages() -> None:
    engine = _Engine([{"concept_id": "page:concept:drag-race"}], boom=True)
    reader = _reader(engine)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(CONCEPT_PAGE_TITLES_CTX_KEY,))
    assert CONCEPT_PAGE_TITLES_CTX_KEY not in ctx
