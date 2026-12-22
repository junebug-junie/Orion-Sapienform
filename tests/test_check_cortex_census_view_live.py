"""The census-view proof line (PR #4617, Orion round 3, q1). No database: the reader is faked."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts/check_cortex_census_view_live.py"
_spec = importlib.util.spec_from_file_location("check_cortex_census_view_live", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

STAMP = "2026-12-08T04:10:00Z"


def fake(exists: str, compare: str = "", rc_exists: int = 0, rc_compare: int = 0):
    def run(query: str):
        if query == mod.EXISTS_SQL:
            return rc_exists, exists
        assert query == mod.COMPARE_SQL
        return rc_compare, compare
    return run


def test_missing_view_is_not_ok():
    code, line = mod.verdict(fake("f"), STAMP)
    assert code == 1 and line.startswith(f"missing {STAMP} as orion_readonly:")
    assert "to_regclass('public.cortex_routing_census_7d') is null" in line


def test_matching_share_prints_the_dated_positive_line():
    code, line = mod.verdict(fake("t", "31|54796|0.189800|0.189800|t"), STAMP)
    assert code == 0
    assert line == (f"ok {STAMP} as orion_readonly: to_regclass not null, rows=31, calls=54796, "
                    "cortex_exec_call_share=0.189800 hand_count=0.189800 match=yes")


@pytest.mark.parametrize("compare,word", [
    ("31|54796|0.189800|0.189801|f", "mismatch"),
    ("0|0|||t", "empty"),
])
def test_mismatch_and_empty_fail(compare, word):
    code, line = mod.verdict(fake("t", compare), STAMP)
    assert code == 1 and line.startswith(word)


def test_permission_denied_is_a_read_failure():
    code, line = mod.verdict(fake("t", 'ERROR:  permission denied for view cortex_routing_census_7d',
                                  rc_compare=1), STAMP)
    assert code == 2 and line.startswith("failed") and "permission denied" in line


def test_deploy_applies_when_the_view_is_missing_and_not_when_it_matches():
    applied = {"n": 0}

    def apply():
        applied["n"] += 1

    missing = mod.deploy_step(fake("f"), STAMP, apply=apply, hosts_sql_db=lambda: True,
                              apply_held=lambda _sha: False)
    assert applied["n"] == 1
    assert missing.startswith("failed reason=still_wrong")
    # The fake reader stays missing, so the recheck is still wrong. A reader that
    # becomes ok after apply is the applied line.
    state = {"exists": "f"}

    def run(query: str):
        if query == mod.EXISTS_SQL:
            return 0, state["exists"]
        return 0, "14|55624|0.190403|0.190403|t"

    def apply_ok():
        state["exists"] = "t"

    line = mod.deploy_step(run, STAMP, apply=apply_ok, hosts_sql_db=lambda: True,
                           apply_held=lambda _sha: False)
    assert line.startswith(f"applied ok {STAMP} as orion_readonly:")
    assert "match=yes" in line
    again = mod.deploy_step(run, STAMP, apply=apply_ok, hosts_sql_db=lambda: True,
                            apply_held=lambda _sha: False)
    assert again.startswith(f"ok {STAMP}")


def test_deploy_does_not_replace_an_empty_or_mismatched_view():
    def boom():
        raise AssertionError("must not apply")

    empty = mod.deploy_step(fake("t", "0|0|||t"), STAMP, apply=boom, hosts_sql_db=lambda: True,
                            apply_held=lambda _sha: False)
    assert empty.startswith("failed reason=empty")
    bad = mod.deploy_step(fake("t", "31|54796|0.189800|0.189801|f"), STAMP, apply=boom,
                          hosts_sql_db=lambda: True, apply_held=lambda _sha: False)
    assert bad.startswith("failed reason=mismatch")


def test_deploy_skips_a_host_without_sql_db_and_holds_a_repeat_apply():
    def boom():
        raise AssertionError("must not apply")

    skipped = mod.deploy_step(fake("f"), STAMP, apply=boom, hosts_sql_db=lambda: False,
                              apply_held=lambda _sha: False)
    assert skipped == "skipped reason=no_sql_db_on_this_host"
    held = mod.deploy_step(fake("f"), STAMP, apply=boom, hosts_sql_db=lambda: True,
                           apply_held=lambda _sha: True)
    assert held.startswith("failed reason=still_wrong") and "apply=held" in held


def test_deploy_repairs_a_revoked_grant():
    calls = {"n": 0, "denied": True}

    def run(query: str):
        if calls["denied"]:
            if query == mod.EXISTS_SQL:
                return 0, "t"
            return 1, "ERROR:  permission denied for view cortex_routing_census_7d"
        if query == mod.EXISTS_SQL:
            return 0, "t"
        return 0, "14|55624|0.190403|0.190403|t"

    def apply():
        calls["n"] += 1
        calls["denied"] = False

    line = mod.deploy_step(run, STAMP, apply=apply, hosts_sql_db=lambda: True,
                           apply_held=lambda _sha: False)
    assert calls["n"] == 1 and line.startswith("applied ok")


def test_one_statement_shares_now_and_passes_the_reader_gate():
    import sys
    sys.path.insert(0, str(_PATH.parent))
    import orion_sql_read
    for q in (mod.EXISTS_SQL, mod.COMPARE_SQL):
        assert orion_sql_read.check(q) == q
    assert mod.COMPARE_SQL.count("now()") == 2 and "FROM cortex_routing_census_7d" in mod.COMPARE_SQL


def test_base_table_revoke_is_named_and_not_applied():
    """Orion r1 on PR #4689, q3: a revoked llm_call_usage grant is not something the view file fixes."""
    def run(query: str):
        if query == mod.EXISTS_SQL:
            return 0, "t"
        return 1, "ERROR:  permission denied for table llm_call_usage"

    def boom():
        raise AssertionError("must not apply the view file for a base-table grant")

    line = mod.deploy_step(run, STAMP, apply=boom, hosts_sql_db=lambda: True, apply_held=lambda _sha: False)
    assert line.startswith("failed reason=base_grant_missing")
    assert mod.BASE_GRANT_FILE in line


def test_other_permission_denied_is_a_read_failure_not_an_apply():
    def run(query: str):
        if query == mod.EXISTS_SQL:
            return 0, "t"
        return 1, "ERROR:  permission denied for schema public"

    def boom():
        raise AssertionError("must not apply")

    line = mod.deploy_step(run, STAMP, apply=boom, hosts_sql_db=lambda: True, apply_held=lambda _sha: False)
    assert line.startswith("failed reason=read_failed")


def test_apply_command_has_no_env_override(monkeypatch):
    """Orion r1 on PR #4689, q5: the superuser apply path is fixed, never from env."""
    monkeypatch.setenv("ORION_CENSUS_VIEW_PSQL", "psql -h elsewhere -U postgres")
    assert mod.psql_cmd()[:6] == ["docker", "exec", "-u", "postgres", "-i", "orion-athena-sql-db"]
