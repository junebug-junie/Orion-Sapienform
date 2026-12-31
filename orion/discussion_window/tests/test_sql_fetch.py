from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.discussion_window.sql_fetch import select_turns


def _row(minutes_from_epoch: int, tag: str) -> dict:
    return {
        "created_at": datetime(2026, 7, 13, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=minutes_from_epoch),
        "source": "hub_orion",
        "user_id": None,
        "correlation_id": tag,
        "prompt": f"prompt-{tag}",
        "response": f"response-{tag}",
    }


def test_contiguous_suffix_only_stops_at_gap_over_ninety_minutes() -> None:
    # Regression for the exact bug: a real conversation early in the window,
    # then a >90min idle gap, then a burst of unrelated activity right before
    # "now". contiguous_suffix_only=True must only keep the trailing cluster.
    rows = [
        _row(0, "early-1"),
        _row(5, "early-2"),
        _row(10, "early-3"),
        # >90 minute gap (5400s) here
        _row(600, "recent-1"),
        _row(605, "recent-2"),
    ]
    clustered, strategy = select_turns(rows, contiguous_suffix_only=True, max_turns=30)
    assert strategy == "time_bound_then_contiguous_suffix"
    assert [r["correlation_id"] for r in clustered] == ["recent-1", "recent-2"]


def test_contiguous_suffix_only_false_keeps_everything_across_the_gap() -> None:
    # "Compact the last N hours" must not lose the early conversation just
    # because a later idle period (or a burst of workflow-trigger noise, which
    # gets filtered separately by the compactor) broke contiguity.
    rows = [
        _row(0, "early-1"),
        _row(5, "early-2"),
        _row(10, "early-3"),
        _row(600, "recent-1"),
        _row(605, "recent-2"),
    ]
    clustered, strategy = select_turns(rows, contiguous_suffix_only=False, max_turns=30)
    assert strategy == "time_bound_recent_n"
    assert [r["correlation_id"] for r in clustered] == [
        "early-1",
        "early-2",
        "early-3",
        "recent-1",
        "recent-2",
    ]


def test_contiguous_suffix_only_false_respects_max_turns_cap() -> None:
    rows = [_row(i, f"t{i}") for i in range(5)]
    clustered, _ = select_turns(rows, contiguous_suffix_only=False, max_turns=3)
    assert [r["correlation_id"] for r in clustered] == ["t2", "t3", "t4"]


def test_empty_input_yields_empty_output_both_strategies() -> None:
    assert select_turns([], contiguous_suffix_only=True, max_turns=30) == ([], "time_bound_then_contiguous_suffix")
    assert select_turns([], contiguous_suffix_only=False, max_turns=30) == ([], "time_bound_recent_n")


def test_sql_row_limit_scales_with_max_turns() -> None:
    from orion.discussion_window.sql_fetch import sql_row_limit

    assert sql_row_limit(30) == 500
    assert sql_row_limit(5000) == 10_000


def test_request_schema_accepts_a_whole_day_of_turns() -> None:
    import pytest
    from pydantic import ValidationError

    from orion.cognition.chat_history_compactor.constants import COMPACTOR_MAX_TURNS
    from orion.schemas.discussion_window import DiscussionWindowRequestV1

    DiscussionWindowRequestV1(lookback_seconds=86400, max_turns=COMPACTOR_MAX_TURNS)
    with pytest.raises(ValidationError):
        DiscussionWindowRequestV1(lookback_seconds=86400, max_turns=COMPACTOR_MAX_TURNS + 1)


def test_fetch_keeps_newest_rows_when_capped(monkeypatch) -> None:
    """SQL is newest-first (DESC LIMIT) then reversed, so a cap drops the oldest rows."""
    import sys
    import types

    from orion.discussion_window import sql_fetch
    from orion.schemas.discussion_window import DiscussionWindowRequestV1

    captured = {}
    rows_desc = [_row(10 - i, f"t{10 - i}") for i in range(3)]  # t10, t9, t8
    rows_desc[0].update(speaker="unknown", speaker_basis="none", door="car")

    class _Result:
        def mappings(self):
            return rows_desc

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            captured["sql"] = str(sql)
            captured["params"] = params
            return _Result()

    class _Engine:
        def connect(self):
            return _Conn()

    fake = types.SimpleNamespace(create_engine=lambda *a, **k: _Engine(), text=lambda s: s)
    monkeypatch.setitem(sys.modules, "sqlalchemy", fake)
    req = DiscussionWindowRequestV1(
        lookback_seconds=86400,
        end_time_utc=datetime(2026, 7, 13, 12, 0, tzinfo=timezone.utc),
        max_turns=2,
        contiguous_suffix_only=False,
    )
    out = sql_fetch.fetch_discussion_window("postgresql://x", req)
    assert "ORDER BY created_at DESC" in captured["sql"]
    assert captured["params"]["row_limit"] == 500
    assert [t.correlation_id for t in out.turns] == ["t9", "t10"]
    assert [t.prompt for t in out.turns] == ["prompt-t9", "(Someone at the car said this) prompt-t10"]
    assert "speaker, speaker_basis, door" in captured["sql"]


def test_another_speakers_prompt_says_so_in_the_digest_text() -> None:
    from orion.discussion_window.sql_fetch import _named_prompt

    row = _row(0, "t")
    assert _named_prompt(row) == _named_prompt({**row, "speaker": "juniper", "door": "hub"}) == "prompt-t"
    assert _named_prompt({**row, "speaker": "unknown", "door": "hub"}) == "(Someone (not known to be Juniper) said this) prompt-t"
    assert _named_prompt({**row, "speaker": "unknown", "door": "car"}) == "(Someone at the car said this) prompt-t"
    assert _named_prompt({**row, "speaker": "orion", "door": "car"}) == "(Orion spoke first)"
