"""Orion can look up their own choices, and the view leaves the experiment fields out."""
from __future__ import annotations

import importlib.util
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
        "choice_id", "lane", "occurred_at", "declined_all", "chosen", "alternatives", "correlation_id",
        "created_at", "picks_in_decision"}
    assert set(re.findall(r"->>'(\w+)'", select)) == {"key", "text", "detail"}
    assert "*" not in select


def test_a_hub_dossier_drops_the_same_fields() -> None:
    from orion.sky_trail.blind import scrub

    kept, hidden = scrub("personality_choice", {"choice_id": "1", "situation": {"a": 1}, "chosen_market_rank": 2})
    assert kept == {"choice_id": "1"} and hidden == ["chosen_market_rank", "situation"]


def test_the_real_file_on_the_real_table_and_the_live_check_that_guards_it() -> None:
    """Applies the grant file to the table its migration makes, reads it as orion_readonly, then breaks the view by hand."""
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    import psycopg2

    spec = importlib.util.spec_from_file_location("blind_gate", REPO / "scripts/check_orion_readonly_blind_live.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    migration = (REPO / "services/orion-sql-db/manual_migration_personality_choice_v1.sql").read_text()
    table = re.search(r"CREATE TABLE IF NOT EXISTS personality_choice \(.*?\n\);", migration, re.S).group(0)
    grant = re.sub(r"\b(BEGIN|COMMIT);", "", BODY)
    options = [{"key": k, "text": f"text {k}"} for k in ("b", "a", "c")]
    ranked = lambda opts: [{**o, "market_rank": i, "new_field": "x"} for i, o in enumerate(opts, 1)]  # noqa: E731
    pick = {"key": "p", "text": "picked", "detail": "why", "market_rank": 1}
    rows = [("1", pick, ranked(options), False), ("2", {**pick, "market_rank": 9}, ranked(options[::-1]), False),
            ("3", None, ranked(options[:1]), True)]
    conn = psycopg2.connect(uri)
    try:
        with conn.cursor() as cur:
            cur.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            cur.execute("DROP VIEW IF EXISTS orion_scope.personality_choice")
            cur.execute("DROP TABLE IF EXISTS public.personality_choice CASCADE")
            cur.execute(table)
            for cid, chosen, alternatives, declined in rows:
                cur.execute("INSERT INTO public.personality_choice (choice_id, lane, occurred_at, chosen, alternatives, "
                            "declined_all, situation, written_by, correlation_id) VALUES (%s, 'curiosity', now(), %s, %s, %s, %s, 'bus', %s)",
                            (cid, None if chosen is None else json.dumps(chosen), json.dumps(alternatives), declined,
                             json.dumps({"secret": cid}), f"turn-{cid}"))
            cur.execute(grant)
            cur.execute(grant)  # safe to run twice
            cur.execute("SELECT has_table_privilege('orion_readonly', 'public.personality_choice', 'SELECT')")
            assert cur.fetchone() == (False,)
            cur.execute("SET LOCAL ROLE orion_readonly")
            cur.execute("SELECT correlation_id FROM orion_scope.personality_choice ORDER BY choice_id")
            assert [r[0] for r in cur.fetchall()] == ["turn-1", "turn-2", "turn-3"]
            cur.execute("SELECT count(created_at), sum(picks_in_decision) FROM orion_scope.personality_choice")
            assert tuple(cur.fetchone()) == (3, 3)
            cur.execute("SELECT chosen, alternatives, declined_all FROM orion_scope.personality_choice ORDER BY choice_id")
            one, two, passed = cur.fetchall()
            cur.execute("RESET ROLE")
            assert one == two == ({"key": "p", "text": "picked", "detail": "why"},
                                  [{"key": k, "text": f"text {k}"} for k in ("a", "b", "c")], False)
            assert passed == (None, [{"key": "b", "text": "text b"}], True)

            def verdict_after(*edits: tuple[str, str]) -> str:
                edited = grant
                for old, new in edits:
                    assert old in edited, old
                    edited = edited.replace(old, new)
                cur.execute("DROP VIEW orion_scope.personality_choice")
                cur.execute(edited)
                cur.execute(gate.CHOICE_VIEW_SQL)
                return cur.fetchone()[0]

            NEWEST = ("c.correlation_id,\n         c.created_at,\n         c.picks_in_decision", "c.correlation_id")
            assert verdict_after() == "ok"
            assert verdict_after(("FROM public.personality_choice c", "FROM public.personality_choice c WHERE c.choice_id <> '3'")) == "missing rows"
            assert verdict_after(("c.declined_all,", "c.declined_all, c.situation,")) == "columns"
            # Merged and not applied yet: the live view is the file without its newest columns. Said as a waiting step.
            assert "waits to be applied" in verdict_after(NEWEST)
            assert verdict_after(NEWEST, ("c.declined_all,", "c.declined_all, c.situation,")) == "columns"
            assert verdict_after(NEWEST, ("'detail', o->>'detail'", "'detail', o->>'detail', 'market_rank', o->>'market_rank'")) == "option fields"
            assert verdict_after(("'detail', o->>'detail'", "'detail', o->>'detail', 'market_rank', o->>'market_rank'")) == "option fields"
            assert verdict_after(("'detail', c.chosen->>'detail'", "'detail', c.chosen->>'detail', 'x', 1")) == "option fields"
            assert verdict_after(("ORDER BY (o->>'key') COLLATE \"C\", (o->>'text') COLLATE \"C\"", "ORDER BY (o->>'key') DESC")) == "option order"
            for bad, reason in (([{"text": "no key"}], "option without a key"), ({"not": "a list"}, "choice without options")):
                cur.execute("SAVEPOINT bad")
                cur.execute("UPDATE public.personality_choice SET alternatives = %s WHERE choice_id = '3'", (json.dumps(bad),))
                assert verdict_after() == reason
                cur.execute("ROLLBACK TO SAVEPOINT bad")
            # Live size on 2026-12-22 (3,105 choices, 25,467 options). A self-join over the options ran past 120 s there, so
            # the check often gave no verdict (issue #5584). It takes about 5 s with lag().
            cur.execute("INSERT INTO public.personality_choice (choice_id, lane, occurred_at, chosen, alternatives, declined_all, "
                        "situation, written_by, correlation_id) SELECT 'n' || i, 'curiosity', now(), %s, %s, false, '{}', 'bus', "
                        "'turn-n' || i FROM generate_series(1, 3200) i",
                        (json.dumps(pick), json.dumps(ranked([{"key": k, "text": k} for k in "hgfedcba"]))))
            cur.execute("SET LOCAL statement_timeout = '40s'")
            assert verdict_after() == "ok"
            # The failure must also be found in time at this size, in the last choice read (Orion's review of PR #5686).
            order = "ORDER BY (o->>'key') COLLATE \"C\", (o->>'text') COLLATE \"C\""
            assert verdict_after((order, "ORDER BY CASE WHEN c.choice_id = 'n3200' THEN -ascii(o->>'key') ELSE ascii(o->>'key') END")) == "option order"
    finally:
        conn.rollback()
        conn.close()
