"""Finding bets (swing A, PR #4603): the clause parser, the self-grading check, and the grade."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from orion.curiosity import finding_bet as fb

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
GOOD = {"bet_observable": "SELECT count(*) FROM chat_history_log WHERE created_at > now() - interval '1 day'",
        "bet_expected": "> 5", "bet_deadline": "2d", "bet_stated_p": 0.9,
        "bet_why": "she writes more on weekdays"}


def test_a_full_clause_places_a_bet():
    d = fb.parse_clause(GOOD, NOW)
    assert d.placed and d.reason is None
    assert d.expected == fb.Expected(">", 5.0) and d.stated_p == 0.9 and d.deadline == NOW + timedelta(days=2)
    assert d.observable.startswith("SELECT count(*)") and d.why == "she writes more on weekdays"


def test_no_bet_is_stored_and_places_nothing():
    assert fb.parse_clause({"no_bet": "the finding is about meaning, not a number"}, NOW) == fb.FindingBetDecision(
        fb.STATUS_NO_BET, "stated: the finding is about meaning, not a number")
    assert fb.parse_clause({"no_bet": True}, NOW).reason == "stated"
    assert fb.parse_clause({}, NOW).reason == "absent"
    assert fb.parse_clause(None, NOW).reason == "absent"
    both = fb.parse_clause({**GOOD, "no_bet": "x"}, NOW)
    assert not both.placed and both.reason.startswith("unparsed")


@pytest.mark.parametrize("field,value,why", [
    ("bet_observable", "UPDATE x SET a = 1", "SELECT or WITH"),
    ("bet_observable", "SELECT 1; DROP TABLE x", "one statement"),
    ("bet_observable", "SELECT * INTO t FROM x", "'into'"),
    ("bet_observable", "SELECT 1 FROM x FOR UPDATE", "'update'"),
    ("bet_observable", "SELECT set_config('a', 'b', true)", "set_config"),
    ("bet_observable", "SELECT pg_sleep(100)", "pg_sleep"),
    ("bet_observable", "SELECT 1 -- hidden", "comments"),
    ("bet_observable", "SELECT $$x$$", "dollar"),
    ("bet_observable", "", "empty"),
    ("bet_expected", "about 5", "expected"),
    ("bet_expected", ">= 5", "expected"),
    ("bet_expected", "> nan", "expected"),
    ("bet_deadline", "soon", "deadline"),
    ("bet_stated_p", 1.0, "between 0 and 1"),
    ("bet_stated_p", 0, "between 0 and 1"),
    ("bet_stated_p", "very", "stated_p"),
    ("bet_stated_p", True, "stated_p"),
    ("bet_why", "", "no why"),
])
def test_a_clause_that_does_not_parse_places_no_bet(field, value, why):
    d = fb.parse_clause({**GOOD, field: value}, NOW)
    assert not d.placed and d.reason.startswith("unparsed") and why in d.reason, d.reason


@pytest.mark.parametrize("sql", [
    # review of this branch: an E'' escape hid a semicolon chain from the literal stripper
    "SELECT E'\\'';COMMIT;DROP TABLE x;SELECT E'\\''",
    "SELECT E'\\'' ; RESET ROLE ; SELECT count(*) FROM curiosity_run_outcomes WHERE E'\\'' = ''",
    "SELECT U&'\\0041'",
    "SELECT 'a\\b'",
    # a quoted identifier is still a call
    'SELECT "set_config"(\'role\', \'none\', true)',
    "SELECT pg_catalog.set_config('role', 'none', true)",
    # functions that run SQL given as text
    "SELECT count(*) FROM ts_stat('SELECT x FROM curiosity_finding_bet')",
    "SELECT length(query_to_xml('SELECT 1', true, true, '')::text)",
    "SELECT length(schema_to_xml('public', true, true, '')::text)",
    "SELECT pg_advisory_lock(1)",
])
def test_review_bypasses_are_refused(sql):
    with pytest.raises(ValueError):
        fb.check_observable(sql)


def test_the_grader_runs_one_wrapped_statement():
    assert fb.wrapped("WITH a AS (SELECT 1 AS v) SELECT v FROM a") == (
        "SELECT * FROM (WITH a AS (SELECT 1 AS v) SELECT v FROM a) AS observable LIMIT 2")
    plan = [{"Plan": {"Plans": [{"Node Type": "Function Scan", "Function Name": "ts_stat"},
                                {"Node Type": "Function Scan", "Function Name": "generate_series"}]}}]
    assert fb.plan_functions(plan) == ["ts_stat"]


def test_a_write_word_inside_a_string_literal_is_not_a_write():
    assert fb.check_observable("SELECT count(*) FROM x WHERE note = 'insert into y'") \
        == "SELECT count(*) FROM x WHERE note = 'insert into y'"
    assert fb.check_observable("WITH a AS (SELECT 1 AS v) SELECT v FROM a;") == "WITH a AS (SELECT 1 AS v) SELECT v FROM a"


def test_expected_forms():
    assert fb.parse_expected("< 0.5") == fb.Expected("<", 0.5)
    assert fb.parse_expected("== 3") == fb.Expected("==", 3.0)
    assert fb.parse_expected("between 2 7") == fb.Expected("between", 2.0, 7.0)
    assert fb.parse_expected("between 7 and 2").holds(5) and not fb.parse_expected("between 2 7").holds(7.5)
    assert fb.Expected("==", 3.0).holds(3.0) and not fb.Expected(">", 5.0).holds(5.0)


def test_deadline_is_clamped_between_one_hour_and_fourteen_days():
    assert fb.parse_deadline("10m", NOW) == (NOW + timedelta(hours=1), True)
    assert fb.parse_deadline("30 days", NOW) == (NOW + timedelta(days=14), True)
    assert fb.parse_deadline("6h", NOW) == (NOW + timedelta(hours=6), False)
    assert fb.parse_deadline("2026-12-10T00:00:00Z", NOW) == (datetime(2026, 12, 10, tzinfo=timezone.utc), False)
    assert fb.parse_deadline("2026-12-01T00:00:00", NOW) == (NOW + timedelta(hours=1), True)
    d = fb.parse_clause({**GOOD, "bet_deadline": "60d", "bet_stated_p": 0.999}, NOW)
    assert d.placed and d.clamped == ("deadline", "stated_p") and d.stated_p == fb.P_MAX


def test_stated_p_clamps_like_the_other_bets():
    assert fb.parse_stated_p(0.001) == (0.02, True)
    assert fb.parse_stated_p("95%") == (0.95, False)
    assert fb.parse_stated_p("0.5") == (0.5, False)


def test_reading_a_lane_table_is_self_grading_lexically_and_by_plan():
    assert fb.self_graded_tables("SELECT count(*) FROM public.grammar_acts") == ["grammar_acts"]
    assert fb.self_graded_tables('SELECT count(*) FROM "curiosity_run_outcomes"') == ["curiosity_run_outcomes"]
    assert fb.self_graded_tables("SELECT count(*) FROM chat_history_log WHERE prompt = 'grammar_acts'") == []
    plan = [{"Plan": {"Node Type": "Aggregate", "Plans": [
        {"Node Type": "Seq Scan", "Relation Name": "orion_project_step"},
        {"Node Type": "Seq Scan", "Relation Name": "chat_history_log"}]}}]
    assert fb.plan_relations(plan) == {"orion_project_step", "chat_history_log"}
    assert fb.self_graded_tables("SELECT count(*) FROM some_view", plan) == ["orion_project_step"]


def test_scalar_value_needs_one_finite_number():
    assert fb.scalar_value([{"count": 7}]) == (7.0, None)
    assert fb.scalar_value([{"v": Decimal("2.5")}]) == (2.5, None)
    assert fb.scalar_value([]) == (None, "no_row")
    assert fb.scalar_value([{"a": 1}, {"a": 2}]) == (None, "more_than_one_row")
    assert fb.scalar_value([{"a": 1, "b": 2}]) == (None, "not_one_column")
    assert fb.scalar_value([{"a": None}]) == (None, "null_value")
    assert fb.scalar_value([{"a": "7"}]) == (None, "non_numeric")
    assert fb.scalar_value([{"a": True}]) == (None, "non_numeric")
    assert fb.scalar_value([{"a": float("nan")}]) == (None, "non_numeric")


BET = {"run_id": "ab12cd34", "placed_at": NOW - timedelta(days=2), "stated_p": 0.95, "expected_op": ">",
       "expected_a": 5.0, "expected_b": None}


def test_settle_row_is_one_turn_self_bet_row():
    hit = fb.settle_row(BET, NOW, value=9.0)
    assert hit["bet_id"] == "curiosity.finding:ab12cd34" and hit["correlation_id"] == "finding:ab12cd34"
    assert (hit["faculty"], hit["caller"], hit["claim_kind"]) == ("curiosity.finding", "curiosity", "probability")
    assert hit["status"] == "happened" and hit["hit"] is True and hit["observed"] == 9.0
    miss = fb.settle_row(BET, NOW, value=2.0)
    assert miss["status"] == "not_happened" and miss["hit"] is False
    void = fb.settle_row(BET, NOW, void_reason="self_graded:grammar_acts")
    assert void["status"] == "void" and void["hit"] is None and void["void_reason"] == "self_graded:grammar_acts"
    assert set(hit) == set(void)


def test_a_confident_miss_costs_ln_20_and_a_hit_almost_nothing():
    assert fb.bet_surprisal(0.95, False) == pytest.approx(math.log(20))
    assert fb.bet_surprisal(0.95, True) == pytest.approx(-math.log(0.95))


def test_bet_cypher_reads_only_this_run_and_refuses_a_non_hex_id():
    q = fb.bet_cypher("ab12cd34")
    assert "t.run_id = 'ab12cd34'" in q and all(f"t.{p} AS {p}" in q for p in fb.PROPS)
    with pytest.raises(ValueError):
        fb.bet_cypher("x' OR 1=1")


class _Reader:
    def __init__(self, rows=None, boom=False):
        self.rows, self.boom = rows or [], boom

    def query(self, cypher):
        if self.boom:
            raise RuntimeError("graph down")
        return self.rows


def test_read_bet_from_the_graph():
    assert fb.read_bet(_Reader([GOOD]), "ab12cd34", NOW).placed
    assert fb.read_bet(_Reader([]), "ab12cd34", NOW).reason == "absent"
    assert fb.read_bet(_Reader(boom=True), "ab12cd34", NOW).reason == "graph_unread"
    assert fb.read_bet(None, "ab12cd34", NOW).reason == "graph_unread"


def test_prompt_shows_no_numeric_stated_p_and_its_arithmetic_is_true():
    """Orion review pt 4: an example number anchors the bet; the stated arithmetic must match the bar."""
    import math
    import re

    from orion.curiosity.kickoff_prompt import _finding_bet_section
    text = "\n".join(_finding_bet_section(run_id="abc123"))
    assert not re.search(r"bet_stated_p\s*=\s*[0-9.]", text)
    assert "bet_stated_p = <P>" in text
    assert -math.log(1 - 0.9) >= math.log(10) - 1e-9 > -math.log(1 - 0.89)
    assert f"{-math.log(1 - 0.8):.2f} nats" in text and f"{-math.log(0.8):.2f} nats" in text
    assert f"{math.log(10):.2f} nats" in text


def test_one_bet_per_observable_thread_day():
    """Orion review pt 10: the pure independence helper."""
    from datetime import datetime, timezone
    d1 = datetime(2026, 12, 8, 1, tzinfo=timezone.utc)
    d1_late = datetime(2026, 12, 8, 23, tzinfo=timezone.utc)
    d2 = datetime(2026, 12, 9, 0, 30, tzinfo=timezone.utc)
    bets = [("SELECT count(*) FROM t", "ref:a", d1), ("select   COUNT(*)\nfrom t", "ref:a", d1_late),
            ("SELECT count(*) FROM t", "ref:b", d1), ("SELECT count(*) FROM t", "ref:a", d2),
            ("SELECT max(x) FROM t", "ref:a", d1)]
    kept = fb.one_per_observable_thread_day(bets, lambda b: fb.independence_key(*b))
    assert kept == [bets[0], bets[2], bets[3], bets[4]]
    assert fb.normalize_observable("SELECT  a\n FROM t") == "select a from t"
