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


# --- Gist pairing (spec 2026-12-02 lived gists, section 3; acceptance check 6) ---

from collections.abc import Mapping  # noqa: E402


class _RowMapping(Mapping):
    """Stands in for SQLAlchemy's RowMapping: a Mapping, but not a dict."""

    def __init__(self, data: dict):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


def _row(concept_id: str, entry_id: str, content: str, days_ago: float, refs=(), version: int = 1):
    return _RowMapping(
        {
            "concept_id": concept_id,
            "entry_id": entry_id,
            "content": content,
            "evidence_refs": list(refs),
            "created_at": datetime.now(timezone.utc) - timedelta(days=days_ago),
            "version": version,
        }
    )


def _gist_row(qid: str, entry_id: str, gist: str, answer_entry_id: str, days_ago: float, version: int = 1):
    return _row(f"self:lived_gist:{qid}", entry_id, gist, days_ago,
                refs=[f"self_concept_history:{answer_entry_id}", "written_by:test", "gist_from:own"], version=version)


def _hydrated(rows) -> list[dict]:
    reader = _reader(rows)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(LIVED_ANSWERS_CTX_KEY,))
    return ctx[LIVED_ANSWERS_CTX_KEY]


def test_current_gist_is_paired_and_carries_entry_ids_and_question_text() -> None:
    from orion.curiosity.self_question_pool import load_seed_questions

    rows = [
        _row("self:lived:lived.care", "self-lived:r2", "A ledger I keep.", 1),
        _gist_row("lived.care", "self-lived-gist:r2", "I care in a ledger I keep on purpose.", "self-lived:r2", 0.9),
    ]
    [answer] = _hydrated(rows)
    seed_text = next(q.text for q in load_seed_questions() if q.question_id == "lived.care")
    assert answer["entry_id"] == "self-lived:r2"
    assert answer["question_text"] == seed_text
    assert answer["gist"] == "I care in a ledger I keep on purpose."
    assert answer["gist_state"] == "current"
    assert answer["gist_entry_id"] == "self-lived-gist:r2"


def test_gist_naming_an_older_answer_is_stale_and_not_shown() -> None:
    rows = [
        _row("self:lived:lived.care", "self-lived:r3", "The newest answer.", 0.5),
        _row("self:lived:lived.care", "self-lived:r2", "The older answer.", 3),
        # An older gist named the current answer, but only the NEWEST gist row counts.
        _gist_row("lived.care", "self-lived-gist:r2b", "Gist written for the older answer.", "self-lived:r2", 1),
        _gist_row("lived.care", "self-lived-gist:old", "An even older gist.", "self-lived:r3", 2),
    ]
    [answer] = _hydrated(rows)
    assert answer["content"] == "The newest answer."
    assert answer["gist_state"] == "stale"
    assert answer["gist"] == "" and answer["gist_entry_id"] == ""


def test_retire_row_hides_the_gist() -> None:
    rows = [
        _row("self:lived:lived.care", "self-lived:r2", "A ledger.", 2),
        _gist_row("lived.care", "self-lived-gist:r2", "I care in a ledger I keep on purpose.", "self-lived:r2", 1.5),
        _row("self:lived_gist:lived.care", "self-lived-gist:r4:lived.care", "it dropped the doubt", 0.2,
             refs=["retires:self_concept_history:self-lived-gist:r2", "self_concept_history:self-lived:r2",
                   "gist_from:retire"], version=2),
    ]
    [answer] = _hydrated(rows)
    assert answer["gist_state"] == "retired" and answer["gist"] == ""


def test_no_gist_row_is_missing() -> None:
    [answer] = _hydrated([_row("self:lived:lived.care", "self-lived:r2", "A ledger.", 1)])
    assert answer["gist_state"] == "missing" and answer["gist"] == ""


def test_order_is_seed_order_and_gist_ids_are_an_exact_in_list() -> None:
    from orion.curiosity.self_question_pool import rendered_lived_question_ids

    seed = list(rendered_lived_question_ids())
    rows = []
    for i, qid in enumerate(reversed(seed)):
        rows.append(_row(f"self:lived:{qid}", f"self-lived:r-{qid}", f"answer {qid}", 1 + i * 0.01))
        rows.append(_gist_row(qid, f"self-lived-gist:r-{qid}", f"gist for {qid}", f"self-lived:r-{qid}", 0.5))
    reader = _reader(rows)
    ctx: dict = {}
    reader.hydrate(ctx, lanes=(LIVED_ANSWERS_CTX_KEY,))
    answers = ctx[LIVED_ANSWERS_CTX_KEY]
    assert [a["question_id"] for a in answers] == seed
    assert all(a["gist_state"] == "current" and a["gist"] == f"gist for {a['question_id']}" for a in answers)
    sql, params = next((q, p) for q, p in reader._engine.queries if "self_concept_history" in q)
    assert "LIKE" not in sql.upper()
    assert "DISTINCT ON (concept_id)" in sql, "newest row per concept only"
    assert set(params.values()) == {f"self:lived:{q}" for q in seed} | {f"self:lived_gist:{q}" for q in seed}
    assert "self:lived_gist:lived.voice" not in params.values()
    assert len(reader._engine.queries) == 1, "answers and gists in one query"
