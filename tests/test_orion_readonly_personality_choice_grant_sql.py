"""Orion can look up their own choices, and the view leaves the experiment fields out."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SQL = (REPO / "scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())


def test_only_the_view_is_granted_and_the_table_stays_closed() -> None:
    assert re.findall(r"GRANT SELECT ON (\S+) TO orion_readonly;", BODY) == ["orion_scope.personality_choice"]
    assert "REVOKE ALL ON public.personality_choice FROM orion_readonly;" in BODY


def test_the_view_reads_only_the_named_columns() -> None:
    select = BODY.split("CREATE OR REPLACE VIEW", 1)[1].split("REVOKE", 1)[0]
    assert set(re.findall(r"\bc\.(\w+)", select)) == {
        "choice_id", "lane", "occurred_at", "declined_all", "chosen", "alternatives"}
    assert set(re.findall(r"->>'(\w+)'", select)) == {"key", "text", "detail"}
    assert "*" not in select


def test_the_same_options_in_two_orders_look_the_same() -> None:
    """The stored order and rank are experiment fields, so they must not show."""
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    import psycopg2

    query = re.search(r"personality_choice AS\s+(SELECT.*?);", BODY, re.S).group(1).replace(
        "public.personality_choice", "pg_temp.personality_choice")
    options = [{"key": k, "text": f"text {k}"} for k in ("b", "a", "c")]
    ranked = lambda opts: [{**o, "market_rank": i, "new_field": "x"} for i, o in enumerate(opts, 1)]  # noqa: E731
    pick = {"key": "p", "text": "picked", "detail": "why", "market_rank": 1}
    rows = [("1", pick, ranked(options), False, {"curiosity_arm": "x"}),
            ("2", {**pick, "market_rank": 9}, ranked(options[::-1]), False, {"curiosity_arm": "y"}),
            ("3", None, None, True, {})]
    with psycopg2.connect(uri) as conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE personality_choice (choice_id text, lane text, occurred_at timestamptz, chosen jsonb, "
                    "alternatives jsonb, declined_all boolean, situation jsonb)")
        for cid, chosen, alternatives, declined, situation in rows:
            cur.execute("INSERT INTO pg_temp.personality_choice VALUES (%s, 'curiosity', now(), %s, %s, %s, %s)",
                        (cid, *(None if v is None else json.dumps(v) for v in (chosen, alternatives)), declined,
                         json.dumps(situation)))
        cur.execute(f"SELECT chosen, alternatives, declined_all FROM ({query}) v ORDER BY choice_id")
        one, two, passed = cur.fetchall()
    assert one == two == ({"key": "p", "text": "picked", "detail": "why"},
                          [{"key": k, "text": f"text {k}"} for k in ("a", "b", "c")], False)
    assert passed == (None, [], True)
