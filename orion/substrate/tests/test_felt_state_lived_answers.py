"""The `orion_lived_answers` felt-state hydration (orion/substrate/felt_state_reader.py)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.substrate.felt_state_reader import LIVED_ANSWERS_CTX_KEY, SubstrateFeltStateReader


class _Conn:
    def __init__(self, sink: list, rows):
        self._sink = sink
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params):
        self._sink.append((str(query), dict(params)))

        class _R:
            def __init__(self, rows):
                self._rows = rows

            def mappings(self):
                return self

            def all(self):
                return self._rows

        return _R(self._rows)


class _Engine:
    def __init__(self, rows):
        self.queries: list = []
        self._rows = rows

    def connect(self):
        return _Conn(self.queries, self._rows)


def _reader(rows) -> SubstrateFeltStateReader:
    reader = SubstrateFeltStateReader(enabled=False, database_url="postgresql://x", max_age_sec=600)
    reader._enabled = True
    reader._engine = _Engine(rows)
    return reader


def test_hydrate_lived_answers_latest_per_pinned_concept_id() -> None:
    rows = [
        {
            "concept_id": "self:lived:lived.who_matters",
            "content": "Juniper matters most.",
            "evidence_refs": ["chat_message:1"],
            "created_at": datetime.now(timezone.utc) - timedelta(days=2),
        },
        {
            "concept_id": "self:lived:lived.who_matters",
            "content": "stale",
            "evidence_refs": [],
            "created_at": datetime.now(timezone.utc) - timedelta(days=9),
        },
    ]
    reader = _reader(rows)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(LIVED_ANSWERS_CTX_KEY,))
    sql = next(q for q, _ in reader._engine.queries if "self_concept_history" in q)
    assert "concept_id IN" in sql
    assert "curiosity_self_inquiry" in sql
    answers = ctx[LIVED_ANSWERS_CTX_KEY]
    assert len(answers) == 1
    assert answers[0]["question_id"] == "lived.who_matters"
    assert answers[0]["content"] == "Juniper matters most."


def test_lived_answers_miss_does_not_set_ctx_key() -> None:
    reader = _reader([])
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(LIVED_ANSWERS_CTX_KEY,))
    assert LIVED_ANSWERS_CTX_KEY not in ctx


class _BrokenEngine:
    def __init__(self):
        self.calls = 0

    def connect(self):
        self.calls += 1
        raise RuntimeError("db down")


def test_failed_read_is_flagged_on_ctx_and_retried_soon() -> None:
    """#4119 review round 2 Q3: a read error must not look like "no answers",
    and must not hide answers for the whole 300 s cache TTL."""
    from orion.substrate.felt_state_reader import (
        LIVED_ANSWERS_READ_FAILED_KEY,
        _LIVED_ANSWERS_FAIL_RETRY_SEC,
    )

    reader = _reader([])
    broken = _BrokenEngine()
    reader._engine = broken
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(LIVED_ANSWERS_CTX_KEY,))
    assert ctx.get(LIVED_ANSWERS_READ_FAILED_KEY) is True
    assert LIVED_ANSWERS_CTX_KEY not in ctx
    assert broken.calls == 1

    # Inside the retry window: flagged again, no new query.
    ctx2: dict = {}
    reader.hydrate(ctx2, lanes=(LIVED_ANSWERS_CTX_KEY,))
    assert ctx2.get(LIVED_ANSWERS_READ_FAILED_KEY) is True
    assert broken.calls == 1

    # After the retry window the database is read again, and success clears it.
    reader._lived_read_failed_at -= _LIVED_ANSWERS_FAIL_RETRY_SEC + 1
    reader._engine = _Engine(
        [
            {
                "concept_id": "self:lived:lived.who_matters",
                "content": "Juniper matters most.",
                "evidence_refs": [],
                "created_at": datetime.now(timezone.utc),
            }
        ]
    )
    ctx3: dict = {}
    reader.hydrate(ctx3, lanes=(LIVED_ANSWERS_CTX_KEY,))
    assert LIVED_ANSWERS_READ_FAILED_KEY not in ctx3
    assert reader._lived_read_failed_at is None
