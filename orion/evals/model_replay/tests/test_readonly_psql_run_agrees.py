"""``ReadOnlyPsql.run`` and ``run_csv`` copy the same guards (PR #5956). They must agree on them.

For the same SQL and flags, both methods refuse the same input with the same code and reason,
keep the same flags, and send psql the same READ ONLY script. A change to one that the other
does not get fails here (Orion's review question 3).
"""
from __future__ import annotations

import subprocess

import pytest

from orion.evals.model_replay import sandbox
from orion.evals.model_replay.sandbox import ReadOnlyPsql

DSN = "postgresql://orion_readonly:unused@127.0.0.1:5432/conjourney"
FLAGS = ["--csv", "-q", "-At", "-x", "-H", "--html", "-f", "/etc/passwd", "-c", "--set=ON_ERROR_STOP=0", "-o", "-L"]
LOCALE = ["-e", "LC_ALL=C.utf8"]


def _both(monkeypatch, psql: ReadOnlyPsql, sql: str, flags: list[str], *, timeout: bool = False):
    """(run result, run_csv result, the subprocess calls each one made)."""
    seen: list[dict] = []

    def fake_run(argv, **kw):
        seen.append({"argv": list(argv), **kw})
        if timeout:
            raise subprocess.TimeoutExpired(argv, 1)
        return subprocess.CompletedProcess(argv, 0, stdout="BEGIN\nn\n1\nROLLBACK\n", stderr="")

    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
    joined = psql.run(sql, flags)
    n = len(seen)
    split = psql.run_csv(sql, flags)
    return joined, split, seen[:n], seen[n:]


def _without_locale(argv: list[str]) -> list[str]:
    out = list(argv)
    for i in range(len(out) - 1):
        if out[i:i + 2] == LOCALE:
            return out[:i] + out[i + 2:]
    return out


META = ["\\! id", "SELECT 1;\n\\copy t TO '/tmp/x'", "\\i /etc/passwd", "SELECT 1 \\gexec", "\\o /tmp/x\nSELECT 1"]


@pytest.mark.parametrize("dsn", ["", DSN])
@pytest.mark.parametrize("sql", META)
def test_both_refuse_the_same_meta_commands_and_never_start_psql(monkeypatch, sql, dsn):
    assert sandbox.psql_meta_refusal(sql) is not None  # the case really is a refused one
    (out, code), (stdout, stderr, csv_code), ran, csv_ran = _both(monkeypatch, ReadOnlyPsql(dsn=dsn), sql, FLAGS)
    assert ran == [] and csv_ran == []
    assert code == csv_code == 1
    assert stdout == "" and stderr == out


@pytest.mark.parametrize("dsn", ["", DSN])
@pytest.mark.parametrize("sql", ["SELECT 1 AS n", "SELECT 1 AS n;", "SELECT 1;\nSELECT 2;;  "])
def test_both_keep_the_same_flags_and_send_the_same_read_only_script(monkeypatch, sql, dsn):
    (out, code), (stdout, stderr, csv_code), ran, csv_ran = _both(monkeypatch, ReadOnlyPsql(dsn=dsn), sql, FLAGS)
    assert len(ran) == len(csv_ran) == 1
    assert code == csv_code == 0 and out == stdout == "n\n1\n" and stderr == ""
    assert ran[0]["input"] == csv_ran[0]["input"]
    assert ran[0]["input"].startswith("BEGIN READ ONLY;\n") and ran[0]["input"].endswith(";\nROLLBACK;\n")
    # the only argv difference is the locale run_csv adds; no refused flag reaches either
    assert _without_locale(csv_ran[0]["argv"]) == ran[0]["argv"]
    for good in ("--csv", "-q", "-At", "-x", "-H", "--html"):
        assert good in ran[0]["argv"] and good in csv_ran[0]["argv"]
    for bad in ("/etc/passwd", "-c", "--set=ON_ERROR_STOP=0", "-o", "-L"):
        assert bad not in ran[0]["argv"] and bad not in csv_ran[0]["argv"]
    assert ran[0]["timeout"] == csv_ran[0]["timeout"]
    if dsn:
        a, b = ran[0]["env"], csv_ran[0]["env"]
        assert {k: v for k, v in b.items() if k != "LC_ALL"} == {k: v for k, v in a.items() if k != "LC_ALL"}
        assert a["PGOPTIONS"] == b["PGOPTIONS"] == sandbox.READ_ONLY_PGOPTIONS
    else:
        assert ran[0]["env"] is None and csv_ran[0]["env"] is None


def test_both_refuse_a_role_the_dsn_does_not_log_in_as(monkeypatch):
    psql = ReadOnlyPsql(dsn=DSN, role="postgres")
    (out, code), (stdout, stderr, csv_code), ran, csv_ran = _both(monkeypatch, psql, "SELECT 1", ["--csv"])
    assert ran == [] and csv_ran == []
    assert code == csv_code == 2 and stdout == "" and stderr == out and "postgres" in out


@pytest.mark.parametrize("dsn", ["", DSN])
def test_both_report_a_timeout_the_same_way(monkeypatch, dsn):
    (out, code), (stdout, stderr, csv_code), _, _ = _both(monkeypatch, ReadOnlyPsql(dsn=dsn), "SELECT 1", ["--csv"],
                                                          timeout=True)
    assert code == csv_code == 1 and stdout == "" and stderr == out and "timeout" in out
