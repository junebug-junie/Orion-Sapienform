"""Curiosity finding bets, graded (swing A, PR #4603): read-only observable, self-grading void, one row per bet."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from app.finding_bets import FindingBets, ReadRoleUnavailable, grade_one
from orion.curiosity import finding_bet as fb

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _bet(run_id="ab12cd34", sql="SELECT count(*) FROM chat_history_log", op=">", a=5.0, b=None, p=0.95,
         deadline=NOW - timedelta(minutes=1)):
    return {"run_id": run_id, "placed_at": NOW - timedelta(days=2), "observable": sql, "expected_op": op,
            "expected_a": a, "expected_b": b, "deadline": deadline, "stated_p": p}


class _Store:
    def __init__(self, bets=(), rows=None, plan=None, error=None):
        self.bets, self.rows, self.plan, self.error = list(bets), rows, plan or [{"Plan": {}}], error
        self.inserted, self.executed = [], []

    def pending_finding_bets(self, now, limit):
        return self.bets[:limit]

    def read_observable(self, sql, timeout_ms, refuse):
        assert timeout_ms == fb.STATEMENT_TIMEOUT_MS
        if self.error:
            raise self.error
        reason = refuse(self.plan)
        if reason:
            return None, reason
        self.executed.append(sql)
        return self.rows, None

    def insert_turn_self_bets(self, rows):
        self.inserted += rows
        return len(rows)


def test_a_bet_that_held_and_one_that_missed():
    hit = grade_one(_Store(rows=[{"count": 9}]), _bet(), NOW)
    assert hit["status"] == "happened" and hit["hit"] is True and hit["observed"] == 9.0
    miss = grade_one(_Store(rows=[{"count": 2}]), _bet(), NOW)
    assert miss["status"] == "not_happened" and miss["hit"] is False
    assert fb.bet_surprisal(miss["stated_p"], miss["hit"]) == pytest.approx(math.log(20))


def test_reading_a_lane_table_is_void_and_never_runs():
    store = _Store(rows=[{"n": 1}])
    row = grade_one(store, _bet(sql="SELECT count(*) FROM curiosity_run_outcomes"), NOW)
    assert row["status"] == "void" and row["void_reason"] == "self_graded:curiosity_run_outcomes"
    assert store.executed == []


def test_a_view_over_a_lane_table_is_caught_by_its_plan_before_it_runs():
    plan = [{"Plan": {"Plans": [{"Relation Name": "grammar_acts"}]}}]
    store = _Store(rows=[{"n": 1}], plan=plan)
    row = grade_one(store, _bet(sql="SELECT count(*) FROM some_innocent_view"), NOW)
    assert row["void_reason"] == "self_graded:grammar_acts" and store.executed == []


@pytest.mark.parametrize("rows,reason", [([], "no_row"), ([{"a": None}], "null_value"), ([{"a": "x"}], "non_numeric"),
                                         ([{"a": 1}, {"a": 2}], "more_than_one_row")])
def test_no_single_number_is_void(rows, reason):
    assert grade_one(_Store(rows=rows), _bet(), NOW)["void_reason"] == reason


def test_a_query_error_is_void_with_the_error():
    row = grade_one(_Store(error=RuntimeError('relation "nope" does not exist')), _bet(), NOW)
    assert row["status"] == "void" and row["void_reason"].startswith("query_error: RuntimeError")


def test_a_statement_timeout_is_its_own_void_reason():
    """Orion review pt 6: QueryCanceled voids as 'timeout', apart from query_error."""
    class QueryCanceled(Exception):
        pass
    row = grade_one(_Store(error=QueryCanceled("canceling statement due to statement timeout")), _bet(), NOW)
    assert row["status"] == "void" and row["void_reason"] == "timeout"


def test_a_stored_clause_that_no_longer_passes_the_check_is_refused():
    row = grade_one(_Store(rows=[{"n": 1}]), _bet(sql="DELETE FROM x"), NOW)
    assert row["status"] == "void" and row["void_reason"].startswith("refused:")


def test_a_missing_read_role_waits_then_expires():
    store = _Store(error=ReadRoleUnavailable("role orion_readonly does not exist"))
    assert grade_one(store, _bet(), NOW) is None
    old = _bet(deadline=NOW - fb.EXPIRY_AFTER_DEADLINE - timedelta(minutes=1))
    assert grade_one(store, old, NOW)["void_reason"] == "expired_unread"


def test_a_permission_error_is_its_own_void_reason():
    class InsufficientPrivilege(Exception):
        pass

    row = grade_one(_Store(error=InsufficientPrivilege("permission denied for table x")), _bet(), NOW)
    assert row["void_reason"].startswith("permission_denied:")


def test_a_plan_that_calls_a_denied_function_is_refused_before_it_runs():
    store = _Store(rows=[{"n": 1}], plan=[{"Plan": {"Node Type": "Function Scan", "Function Name": "ts_stat"}}])
    row = grade_one(store, _bet(sql="SELECT count(*) FROM some_function_view"), NOW)
    assert row["void_reason"] == "refused: plan calls ts_stat" and store.executed == []


def test_settle_pass_writes_one_row_per_bet_and_counts():
    store = _Store(bets=[_bet("aa"), _bet("bb", sql="SELECT 1 FROM orion_project")], rows=[{"n": 9}])
    out = FindingBets(store, clock=lambda: NOW).settle_pending()
    assert out["settled"] == 2 and out["rows_written"] == 2 and out["waiting"] == 0
    assert {r["bet_id"] for r in store.inserted} == {"curiosity.finding:aa", "curiosity.finding:bb"}
    assert out["counts"] == {"happened": 1, "void:self_graded": 1}
    from app.store import TURN_SELF_BET_COLS
    assert all(set(r) == set(TURN_SELF_BET_COLS) for r in store.inserted)
