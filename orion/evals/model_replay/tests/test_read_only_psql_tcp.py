"""ReadOnlyPsql over TCP in Orion's container (spec 2026-12-03, A1): no exec into sql-db."""
from __future__ import annotations

import subprocess

import pytest

from orion.evals.model_replay import sandbox
from orion.evals.model_replay.sandbox import ReadOnlyPsql, dsn_env

DSN = "postgresql://orion_readonly:s3cr%40t@orion-athena-sql-db:5432/conjourney"


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    seen: list[dict] = []

    def fake_run(argv, **kw):
        seen.append({"argv": list(argv), **kw})
        return subprocess.CompletedProcess(argv, 0, stdout="BEGIN\n1\nROLLBACK\n", stderr="")

    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
    return seen


def test_dsn_set_runs_psql_over_tcp_with_no_secret_on_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORION_MESH_EDGE_PG_DSN", DSN)
    seen = _capture(monkeypatch)
    out, code = ReadOnlyPsql().run("select 1", ["-At"])
    assert code == 0 and out.strip() == "1"
    call = seen[0]
    assert call["argv"][0] == "psql" and "docker" not in call["argv"]
    assert not any("s3cr" in a or "orion-athena-sql-db" in a for a in call["argv"])
    env = call["env"]
    assert env["PGPASSWORD"] == "s3cr@t" and env["PGUSER"] == "orion_readonly"
    assert env["PGHOST"] == "orion-athena-sql-db" and env["PGDATABASE"] == "conjourney"
    assert env["PGOPTIONS"] == "-c default_transaction_read_only=on"
    assert call["input"].startswith("BEGIN READ ONLY;")


def test_meta_commands_are_still_refused_on_tcp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORION_MESH_EDGE_PG_DSN", DSN)
    seen = _capture(monkeypatch)
    out, code = ReadOnlyPsql().run("\\! id", [])
    assert code == 1 and out.startswith("psql:") and seen == []


def test_no_dsn_keeps_docker_exec_on_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORION_MESH_EDGE_PG_DSN", raising=False)
    seen = _capture(monkeypatch)
    ReadOnlyPsql().run("select 1", [])
    argv = seen[0]["argv"]
    assert argv[:3] == ["docker", "exec", "-i"] and "-U" in argv and argv[argv.index("-U") + 1] == "orion_readonly"
    assert seen[0]["env"] is None


def test_bad_dsn_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORION_MESH_EDGE_PG_DSN", "not-a-url")
    seen = _capture(monkeypatch)
    out, code = ReadOnlyPsql().run("select 1", [])
    assert code == 2 and seen == [] and "postgresql://" in out


def test_a_different_role_than_the_dsn_user_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORION_MESH_EDGE_PG_DSN", DSN)
    seen = _capture(monkeypatch)
    out, code = ReadOnlyPsql(role="postgres").run("select 1", [])
    assert code == 2 and seen == [] and "postgres" in out


def test_dsn_env_defaults() -> None:
    env = dsn_env("postgresql://u@h/db")
    assert env == {"PGHOST": "h", "PGPORT": "5432", "PGDATABASE": "db", "PGUSER": "u"}
