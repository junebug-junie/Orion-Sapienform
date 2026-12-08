"""Shape pins for the 7-day cortex-routing census view (issue #4261).

The throwaway-Postgres check is tests/test_cortex_routing_census_view_pg.py. This file stays
free of a database so the static-gates job can run it.
"""
from __future__ import annotations

from pathlib import Path

from orion.sql_migration_drift import auto_apply_refusals

REPO = Path(__file__).resolve().parents[1]
SQL = (REPO / "scripts/sql/2026-12-07_cortex_routing_census_7d.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())
AUDIT = (REPO / "docs/reports/2026-12-01-cortex-routing-audit.md").read_text()


def test_view_recomputes_the_audit_grouping():
    assert "CREATE OR REPLACE VIEW public.cortex_routing_census_7d" in BODY
    assert "security_invoker = true" in BODY
    assert "WHERE recorded_at > now() - interval '7 days'" in BODY
    assert "count(*) FILTER (WHERE verb <> '') AS calls_with_verb" in BODY
    assert "sum(coalesce(prompt_tokens, 0) + coalesce(completion_tokens, 0)) AS tokens" in BODY
    assert "prompt_tokens IS NULL OR completion_tokens IS NULL" in BODY
    assert "AS calls_missing_tokens" in BODY
    assert "tokens::numeric / nullif(sum(tokens) OVER (), 0) AS token_share" in BODY
    assert "holder = 'cortex-exec'" in BODY
    assert "coalesce(sum(calls) FILTER (WHERE holder = 'cortex-exec') OVER (), 0)::numeric" in BODY
    assert "AS call_share" in BODY
    assert "AS cortex_exec_call_share" in BODY
    assert "AS window_start" in BODY
    assert "now() AS window_end" in BODY
    assert "AND recorded_at <= now()" in BODY
    # bigint / bigint is integer division and would pin the share at 0.
    assert "calls::numeric / nullif(sum(calls) OVER (), 0)" in BODY
    assert "recorder" not in BODY.split("FROM public.llm_call_usage", 1)[1].split("GROUP BY", 1)[0]


def test_grants_the_view_and_reuses_the_table_grant():
    assert "GRANT SELECT ON public.cortex_routing_census_7d TO orion_readonly;" in BODY
    assert "GRANT SELECT ON public.llm_call_usage" not in BODY
    assert "2026-12-02_grant_orion_readonly_llm_call_usage.sql" in SQL
    assert "Not a migration" in SQL


def test_file_is_one_transaction_and_off_the_auto_apply_allowlist():
    assert BODY.strip().startswith("BEGIN;") and BODY.strip().endswith("COMMIT;")
    assert "SET LOCAL lock_timeout = '10s';" in BODY
    reasons = auto_apply_refusals(SQL)
    assert reasons, "a view with a SELECT must not auto-apply"
    assert any("SELECT" in reason for reason in reasons)


def test_audit_points_at_the_view_instead_of_a_stale_gap():
    assert "public.cortex_routing_census_7d" in AUDIT
    assert "scripts/sql/2026-12-07_cortex_routing_census_7d.sql" in AUDIT
    assert "FROM cortex_routing_census_7d" in AUDIT
    assert "calls_missing_tokens" in AUDIT
    assert "window_end" in AUDIT
    assert "substrate_action_outcomes" in AUDIT
    assert "to_regclass('public.cortex_routing_census_7d')" in AUDIT
    assert "Nothing recomputes them yet" not in AUDIT
    assert "token_share" in AUDIT
    assert "lower bound" in AUDIT


def test_audit_keeps_current_numbers_conditional_on_the_apply():
    # The view is hand-applied (issue #4639). Until it exists, the doc must not say it is the census.
    assert "Current rows come from" not in AUDIT
    assert "After the hand apply, current rows come from" in AUDIT
    assert "After the hand apply, today's numbers are the view" in AUDIT
    assert "true only after the apply" in AUDIT
    # A reader needs a range to tell a broken census from a changed one.
    assert "between 0.165 and 0.215" in AUDIT
    assert "count(*) > 0" in AUDIT
    # Orion round 3, q1: a dated positive line replaces the null line after the apply.
    assert "scripts/check_cortex_census_view_live.py" in AUDIT
    assert "posts that line on issue #4639" in AUDIT
    assert "check_cortex_census_view_live.py" in SQL


def test_audit_says_what_an_all_null_token_share_means():
    # Orion round 3, q2: token_share had no band and no null rule.
    assert "every row's `token_share` is null" in AUDIT
    assert "share of metered tokens, not of cost" in AUDIT
    assert "between 0.77 and 0.85" in AUDIT
    assert "Quote `calls_missing_tokens` next to any `token_share`" in AUDIT
    assert "token_share null on every row" in SQL
