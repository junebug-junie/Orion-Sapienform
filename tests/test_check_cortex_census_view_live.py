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


def test_one_statement_shares_now_and_passes_the_reader_gate():
    import sys
    sys.path.insert(0, str(_PATH.parent))
    import orion_sql_read
    for q in (mod.EXISTS_SQL, mod.COMPARE_SQL):
        assert orion_sql_read.check(q) == q
    assert mod.COMPARE_SQL.count("now()") == 2 and "FROM cortex_routing_census_7d" in mod.COMPARE_SQL
