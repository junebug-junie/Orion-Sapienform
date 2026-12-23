"""Orion can see how their readings are compared with their beliefs: times, counts and coverage, never the words."""
from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SQL = (REPO / "scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())
COLUMNS = ["seed_id", "run_id", "created_at", "submitted_at", "completed_at", "offered_by_kind", "threads_eligible",
           "threads_not_indexed", "threads_near", "threads_dropped_stale", "concerns_without_words", "accepted", "decision",
           "rejected_for", "cited_by_kind", "bears_on_prior", "strained_prior_id", "cited_prior_ids", "confidence"]


def test_only_the_view_is_granted_and_the_table_stays_closed() -> None:
    assert re.findall(r"GRANT SELECT ON (\S+) TO (\w+);", BODY) == [
        ("orion_scope.reading_comparison", "orion_readonly"), ("orion_scope.reading_comparison", "orion_hub")]
    assert "REVOKE ALL ON public.reading_resonance FROM orion_readonly;" in BODY


def test_the_view_reads_only_the_named_fields() -> None:
    select = BODY.split("CREATE OR REPLACE VIEW", 1)[1].split("REVOKE", 1)[0]
    assert set(re.findall(r"\br\.(\w+)", select)) == {
        "seed_id", "run_id", "created_at", "submitted_at", "completed_at", "request_json", "result_json"}
    assert set(re.findall(r"->>?'(\w+)'", select)) == {
        "ref_kind", "ref_id", "eligible", "not_indexed", "near", "dropped_stale", "concerns_without_words", "accepted", "decision",
        "reasons", "check"}
    assert set(re.findall(r"#>>? '\{([\w,]+)\}'", select)) == {
        "brief,packet,candidates", "brief,retrieval_basis,open_threads", "judgment,citations",
        "judgment,bears_on_prior", "judgment,strained_prior_id", "judgment,confidence"}


def _gate():
    spec = importlib.util.spec_from_file_location("blind_live", REPO / "scripts/check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_label_lists_match_the_schema() -> None:
    from typing import get_args

    from orion.schemas import reading_resonance as schema

    gate, check = _gate(), schema.ReadingResonanceCheckV1.model_fields
    relation = schema.ReadingResonanceJudgmentV1.model_fields["bears_on_prior"].annotation
    assert set(gate.READING_KINDS) == set(get_args(schema.ResonanceRefKind))
    assert set(gate.READING_REJECTIONS) == set(get_args(schema.ResonanceRejectReason))
    assert set(gate.READING_DECISIONS) == set(get_args(check["decision"].annotation))
    assert set(gate.READING_RELATIONS) == {v for part in get_args(relation) for v in get_args(part)}


def test_against_the_real_table() -> None:
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    import psycopg2

    migration = (REPO / "services/orion-sql-db/manual_migration_reading_resonance.sql").read_text()
    table = re.search(r"CREATE TABLE IF NOT EXISTS reading_resonance \(.*?\n\);", migration, re.S).group(0)
    grant = re.sub(r"\b(BEGIN|COMMIT);", "", BODY)
    doc = lambda kind: {"ref_kind": kind, "ref_id": "SECRET", "excerpt": "SECRET", "how": "SECRET"}  # noqa: E731
    threads = {"eligible": 10, "not_indexed": 4, "near": 3, "dropped_stale": 1, "concerns_without_words": 2, "new": "SECRET"}
    request = {"brief": {"packet": {"candidates": [doc("self_prior"), doc("self_prior"), doc("dream")]},
                         "retrieval_basis": {"open_threads": threads}, "retained_texts": ["SECRET"]}}
    before = {"brief": {"packet": {"candidates": [doc("dream")]}, "retrieval_basis": {"mean": [1]}}}
    good = {"raw": "SECRET", "check": {"accepted": True, "decision": "note", "reasons": []},
            "judgment": {"connection": "SECRET", "citations": [{**doc("self_prior"), "ref_id": "my-belief"}, doc("dream")],
                         "bears_on_prior": "strains", "strained_prior_id": "my-belief", "confidence": 0.65}}
    bad = {"raw": "SECRET", "check": {"accepted": False, "decision": "none", "reasons": ["quote_not_in_read"]},
           "judgment": good["judgment"]}  # a rejected claim about a belief must not show
    conn = psycopg2.connect(uri)
    try:
        with conn.cursor() as cur:
            for role in ("orion_readonly", "orion_hub"):
                cur.execute(f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            cur.execute("DROP VIEW IF EXISTS orion_scope.reading_comparison")
            cur.execute("DROP TABLE IF EXISTS public.reading_resonance CASCADE")
            # The seed table is not needed here, so the reference to it is dropped.
            cur.execute(re.sub(r"\bREFERENCES\s+[\w.]+\s*(\([^)]*\))?(\s+ON DELETE \w+)?", "", table))
            for seed, req, res in (("1", request, good), ("2", request, bad), ("3", request, None), ("4", before, None)):
                cur.execute("INSERT INTO public.reading_resonance (seed_id, run_id, request_json, result_json, completed_at) "
                            "VALUES (%s, %s, %s, %s::jsonb, CASE WHEN %s::jsonb IS NULL THEN NULL ELSE now() END)",
                            (seed, f"run-{seed}", json.dumps(req), *(2 * [None if res is None else json.dumps(res)])))
            cur.execute(grant)
            cur.execute(grant)  # safe to run twice
            cur.execute("SELECT has_table_privilege('orion_readonly', 'public.reading_resonance', 'SELECT')")
            assert cur.fetchone() == (False,)
            cur.execute("SET LOCAL ROLE orion_readonly")
            cur.execute("SELECT * FROM orion_scope.reading_comparison ORDER BY seed_id")
            assert [d[0] for d in cur.description] == COLUMNS
            rows = cur.fetchall()
            assert "SECRET" not in str(rows)
            offered, coverage = {"self_prior": 2, "dream": 1}, (10, 4, 3, 1, 2)
            assert [r[5:] for r in rows] == [
                (offered, *coverage, True, "note", [], {"self_prior": 1, "dream": 1},
                 "strains", "my-belief", ["my-belief"], 0.65),
                (offered, *coverage, False, "none", ["quote_not_in_read"], *(5 * [None])),
                (offered, *coverage, *(8 * [None])),
                ({"dream": 1}, *(13 * [None]))]
            # The live check pins this definition: same names and types, but one column now shows the judgment's words.
            cur.execute("RESET ROLE")
            pin = _gate().READING_VIEW_SQL
            cur.execute(pin)
            assert cur.fetchone() == ("ok",)
            # Words in a label's place, with the view untouched: the hash stays, the values answer (review round 3).
            values = _gate().READING_VALUES_SQL
            cur.execute(values)
            assert cur.fetchone() == ("ok",)
            prose = "I am kind to people who ask me things. " * 5
            for column, path, value in (("decision", "{check,decision}", "a whole sentence"),
                                        ("rejected_for", "{check,reasons}", ["because it said so"]),
                                        ("rejected_for", "{check,reasons}", "because it said so"),
                                        ("bears_on_prior", "{judgment,bears_on_prior}", "it troubles me"),
                                        ("cited_by_kind", "{judgment,citations}", [{"ref_kind": "my own words", "ref_id": "x"}]),
                                        ("cited_prior_ids", "{judgment,citations}", [{"ref_kind": "self_prior", "ref_id": prose}]),
                                        ("strained_prior_id", "{judgment,strained_prior_id}", prose),
                                        (None, "{judgment,citations}", [{"ref_kind": "self_prior", "ref_id": "self:quiet hours"}])):
                cur.execute("SAVEPOINT words")
                cur.execute("UPDATE public.reading_resonance SET result_json = jsonb_set(result_json::jsonb, %s, %s::jsonb) "
                            "WHERE seed_id = '1'", (path, json.dumps(value)))
                cur.execute(values)
                assert cur.fetchone() == (f"values: {column}" if column else "ok",)
                cur.execute(pin)
                assert cur.fetchone() == ("ok",)
                cur.execute("ROLLBACK TO SAVEPOINT words")
            leaky = grant.replace("a.verdict->>'decision' AS decision", "r.result_json #>> '{judgment,connection}' AS decision")
            assert leaky != grant
            cur.execute(leaky)
            cur.execute("SELECT decision FROM orion_scope.reading_comparison WHERE seed_id = '1'")
            assert cur.fetchone() == ("SECRET",)
            cur.execute(pin)
            seen = cur.fetchone()[0]
            assert re.fullmatch(r"definition: md5 [0-9a-f]{32}, Postgres [\d.]+", seen), seen
            assert _gate().READING_VIEW_MD5 not in seen
            cur.execute(values)
            assert cur.fetchone() == ("values: decision",)
    finally:
        conn.rollback()
        conn.close()
