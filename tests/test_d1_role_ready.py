"""A deploy refuses to recreate a service until its limited role exists and the DSN has a password.

The migration gate does not see scripts/sql role files. This check runs before compose.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.dsn import require_role  # noqa: E402
from orion.postgres.role_ready import (  # noqa: E402
    grants_verdict,
    ledger_verdict,
    password_verdict,
    role_present_verdict,
    role_sql_files,
    unknown_verdict,
)
from scripts.check_service_role_ready import missing_privileges, run  # noqa: E402

ENTRY = {
    "current_role": "orion_gpu_pool",
    "role": "orion_gpu_pool",
    "dsn_env_keys": ["GPU_POOL_PG_DSN", "POSTGRES_URI"],
}


def test_a_service_without_a_role_file_is_not_checked(tmp_path: Path) -> None:
    verdict = password_verdict("orion-hub", {"current_role": "postgres"}, [], None)
    assert verdict is not None
    assert verdict.code == 0
    assert "nothing to check" in verdict.line
    assert role_sql_files(tmp_path, "orion_gpu_pool") == []


def test_an_empty_password_refuses_and_does_not_repeat_the_url(tmp_path: Path) -> None:
    sql = tmp_path / "scripts" / "sql"
    sql.mkdir(parents=True)
    path = sql / "2026-12-11_create_role_orion_gpu_pool.sql"
    path.write_text("-- role\n", encoding="utf-8")
    files = role_sql_files(tmp_path, "orion_gpu_pool")
    blank = password_verdict("orion-gpu-pool", ENTRY, files, "GPU_POOL_PG_DSN=\n")
    assert blank is not None and blank.code == 1
    assert "GPU_POOL_PG_DSN" in blank.line
    assert "no password" in blank.line or "is empty" in blank.line
    assert "postgresql://orion_gpu_pool:@" not in blank.line
    assert "<password>" in blank.line
    assert "stays up" in blank.line
    empty_pw = password_verdict(
        "orion-gpu-pool", ENTRY, files,
        "GPU_POOL_PG_DSN=postgresql://orion_gpu_pool:@orion-athena-sql-db:5432/conjourney\n",
    )
    assert empty_pw is not None and empty_pw.code == 1
    assert "postgresql://orion_gpu_pool:@" not in empty_pw.line
    assert "secret" not in empty_pw.line
    ready = password_verdict(
        "orion-gpu-pool", ENTRY, files,
        'GPU_POOL_PG_DSN="postgresql://orion_gpu_pool:secret@orion-athena-sql-db:5432/conjourney"\n',
    )
    assert ready is None
    for url in ("postgresql://postgres:secret@db:5432/conjourney", "secret"):
        other = password_verdict("orion-gpu-pool", ENTRY, files, f"GPU_POOL_PG_DSN={url}\n")
        assert other is not None and other.code == 1, url
        assert "orion_gpu_pool" in other.line and "stays up" in other.line and "secret" not in other.line


def test_a_missing_role_refuses_and_a_present_role_passes(tmp_path: Path) -> None:
    sql = tmp_path / "scripts" / "sql"
    sql.mkdir(parents=True)
    (sql / "2026-12-11_create_role_orion_gpu_pool.sql").write_text("-- role\n", encoding="utf-8")
    files = role_sql_files(tmp_path, "orion_gpu_pool")
    missing = role_present_verdict("orion-gpu-pool", "orion_gpu_pool", files, None)
    assert missing.code == 1
    assert "not in pg_roles" in missing.line
    assert "2026-12-11_create_role_orion_gpu_pool.sql" in missing.line
    assert "secret" not in missing.line
    present = role_present_verdict("orion-gpu-pool", "orion_gpu_pool", files, True)
    assert present.code == 0
    switched_off = role_present_verdict("orion-gpu-pool", "orion_gpu_pool", files, False)
    assert switched_off.code == 1
    assert "switched off" in switched_off.line and "stays up" in switched_off.line
    unknown = unknown_verdict("orion-gpu-pool", "could not connect")
    assert unknown.code == 2
    assert "UNKNOWN" in unknown.line
    assert "could not connect" in unknown.line


def test_a_checkpoint_ledger_off_the_pin_refuses_before_compose() -> None:
    match = ledger_verdict("orion-gpu-pool", present=True, version=9, latest=9)
    assert match is not None and match.code == 0
    ahead = ledger_verdict("orion-durable-runs", present=True, version=10, latest=9)
    assert ahead is not None and ahead.code == 1
    assert "ahead" in ahead.line
    assert "stays up" in ahead.line
    behind = ledger_verdict("orion-gpu-pool", present=True, version=8, latest=9)
    assert behind is not None and behind.code == 1 and "behind" in behind.line
    assert ledger_verdict("orion-prediction", present=True, version=1, latest=9) is None


def test_a_superuser_login_is_refused() -> None:
    require_role("orion_gpu_pool", "orion_gpu_pool")
    try:
        require_role("postgres", "orion_gpu_pool")
    except RuntimeError as exc:
        assert "postgres" in str(exc)
        assert "orion_gpu_pool" in str(exc)
        assert "postgresql://" not in str(exc)
    else:
        raise AssertionError("superuser login was accepted")


def test_a_role_that_lacks_a_registry_privilege_is_refused_with_the_command_to_run() -> None:
    files = [Path("scripts/sql/2026-12-11_create_role_orion_gpu_pool.sql")]
    held = grants_verdict("orion-gpu-pool", "orion_gpu_pool", files, [], 31)
    assert held.code == 0 and "holds all 31 privileges" in held.line
    short = grants_verdict("orion-gpu-pool", "orion_gpu_pool", files,
                           ["SELECT on public.person", "USAGE on schema gpu_pool"], 31)
    assert short.code == 1
    assert "missing 2 of 31" in short.line and "SELECT on public.person" in short.line
    assert "USAGE on schema gpu_pool" in short.line and "stays up" in short.line and "Juniper's yes" in short.line
    command = next(line for line in short.line.splitlines() if "docker exec" in line)
    assert files[0].as_posix() in command and "pw" not in command and ".env" not in command


class _Cursor:
    def __init__(self, lacks: str | None) -> None:
        self.lacks, self.rows = lacks, []

    def execute(self, sql: str, args: tuple) -> None:
        if "FROM pg_roles WHERE rolname" in sql:
            self.rows = [(True,)]
        elif "has_table_privilege" in sql:
            self.rows = [(t, p, True, t != self.lacks) for t, p in zip(args[1], args[2])]
        elif "has_schema_privilege" in sql:
            self.rows = [(name, True) for name in args[1]]
        else:
            self.rows = []

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows

    def close(self) -> None:
        pass


class _Conn:
    def __init__(self, lacks: str | None = None) -> None:
        self.lacks = lacks

    def cursor(self) -> _Cursor:
        return _Cursor(self.lacks)

    def close(self) -> None:
        pass


class _ColumnCursor(_Cursor):
    """Answers the column question too. held: the (table, column) pairs the role may UPDATE; None is no such column."""

    def __init__(self, held: dict) -> None:
        super().__init__(None)
        self.held, self.asked = held, []

    def execute(self, sql: str, args: tuple) -> None:
        if "has_column_privilege" in sql:
            self.rows = [(t, c, self.held.get((t, c)) is not None, self.held.get((t, c)))
                         for t, c in zip(args[1], args[2])]
        else:
            super().execute(sql, args)
            if "has_table_privilege" in sql:
                self.asked = list(zip(args[1], args[2]))


def test_an_update_limited_to_columns_is_asked_about_per_column() -> None:
    reg = {"services": {
        "orion-owner": {"role": "orion_owner", "tables": [{
            "name": "public.inputs", "privileges": ["INSERT", "SELECT"],
            "shared_writers": [{"service": "orion-marker", "privileges": ["UPDATE", "SELECT"],
                                "update_columns": ["used_at", "gone"]}]}]},
        "orion-marker": {"role": "orion_marker", "tables": []},
    }}

    def ask(held: dict) -> tuple[list[str], int, list]:
        cur = _ColumnCursor(held)
        conn = type("C", (), {"cursor": lambda self: cur})()
        missing, checked = missing_privileges(conn, reg, "orion-marker", "orion_marker")
        return missing, checked, cur.asked

    missing, checked, asked = ask({("public.inputs", "used_at"): True, ("public.inputs", "gone"): True})
    # The whole-table question is not asked for UPDATE: a column grant would answer no to it.
    assert asked == [("public.inputs", "SELECT")]
    assert missing == [] and checked == 4  # SELECT, two columns, USAGE on schema public
    missing, _, _ = ask({("public.inputs", "used_at"): False})
    assert missing == ["UPDATE (gone) on public.inputs (the column is not in the database)",
                       "UPDATE (used_at) on public.inputs"]


def test_the_gate_run_refuses_a_missing_grant_and_an_unreadable_database(tmp_path: Path, capsys) -> None:
    service = "orion-scan-fixture"
    for rel, text in {
        "config/integration/postgres_table_writers.yaml": yaml.safe_dump({"services": {service: {
            "role": "orion_fix", "current_role": "orion_fix", "dsn_env_keys": ["FIX_PG_DSN"],
            "tables": [{"name": "public.t_own", "privileges": ["INSERT"]}], "reads": ["public.t_read"]}}}),
        "scripts/sql/2026-12-16_create_role_orion_fix.sql": "-- role\n",
        f"services/{service}/.env": "FIX_PG_DSN=postgresql://orion_fix:hunter2@db:5432/conjourney\n",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")

    assert run(service, tmp_path, connect=lambda: _Conn()) == 0
    assert run(service, tmp_path, connect=lambda: _Conn(lacks="public.t_read")) == 1
    assert run(service, tmp_path, connect=lambda: 1 / 0) == 2
    out, err = capsys.readouterr()
    assert "SELECT on public.t_read" in err and "INSERT on public.t_own" not in err and "UNKNOWN" in err
    assert "hunter2" not in out + err


def test_probe_reads_runs_select_as_service_role_and_names_42501_failures(tmp_path: Path, capsys) -> None:
    """Issue #5573: --probe-reads executes SELECT 1 LIMIT 1 per SELECT relation as the service role."""
    service = "orion-probe-fixture"
    for rel, text in {
        "config/integration/postgres_table_writers.yaml": yaml.safe_dump({"services": {service: {
            "role": "orion_probe", "current_role": "orion_probe", "dsn_env_keys": ["PROBE_PG_DSN"],
            "tables": [{"name": "public.t_own", "privileges": ["INSERT", "SELECT"]}],
            "reads": ["public.t_read"]}}}),
        "scripts/sql/2026-12-16_create_role_orion_probe.sql": "-- role\n",
        f"services/{service}/.env": "PROBE_PG_DSN=postgresql://orion_probe:supersecret@orion-athena-sql-db:5432/conjourney\n",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")

    class _PermDenied(Exception):
        pgcode = "42501"

    class _ProbeCursor:
        def __init__(self, denied: str | None) -> None:
            self.denied = denied
            self.executed: list[str] = []

        def execute(self, sql: str) -> None:
            self.executed.append(sql)
            if self.denied and f'"{self.denied}"' in sql:
                raise _PermDenied(f"permission denied for table {self.denied}")

        def fetchone(self):
            return (1,)

        def close(self) -> None:
            pass

    class _ProbeConn:
        def __init__(self, denied: str | None = None) -> None:
            self.cur = _ProbeCursor(denied)

        def cursor(self):
            return self.cur

        def close(self) -> None:
            pass

    seen_dsns: list[str] = []

    def ok_connect(dsn: str):
        seen_dsns.append(dsn)
        return _ProbeConn()

    assert run(service, tmp_path, connect=lambda: _Conn(), probe_reads=True, probe_connect=ok_connect) == 0
    out, err = capsys.readouterr()
    assert "read probe passed on all 2 SELECT relations" in out
    assert "supersecret" not in out + err
    assert seen_dsns and "orion_probe:supersecret@" in seen_dsns[0]

    assert run(
        service,
        tmp_path,
        connect=lambda: _Conn(),
        probe_reads=True,
        probe_connect=lambda _dsn: _ProbeConn(denied="t_read"),
    ) == 1
    out, err = capsys.readouterr()
    assert "read probe failed on 1 of 2 SELECT relations" in err
    assert "public.t_read (42501: permission denied for table t_read)" in err
    assert "supersecret" not in out + err

    def auth_fail(_dsn: str):
        raise PermissionError("role orion_probe could not authenticate (28P01)")

    assert run(service, tmp_path, connect=lambda: _Conn(), probe_reads=True, probe_connect=auth_fail) == 1
    out, err = capsys.readouterr()
    assert "28P01" in err and "supersecret" not in out + err


def test_open_service_connection_guards_malformed_dsn_timeout_and_cleanup(monkeypatch) -> None:
    """Review findings: malformed DSN must not leak password, sets statement_timeout, closes on set_session error."""
    import types

    from scripts.check_service_role_ready import ConnectError, open_service_connection

    # 1. Malformed DSN with unencoded '#' in password must not echo password fragment in error text
    with pytest.raises(ConnectError) as exc_info:
        open_service_connection("postgresql://orion_probe:mysecret#123@orion-athena-sql-db:5432/conjourney")
    assert "mysecret" not in str(exc_info.value)

    # 2. Docker hostname rewrites to ORION_PG_HOST/PORT and sets statement_timeout=5000
    captured: dict = {}

    class _FakeConn:
        def __init__(self, fail_session: bool = False) -> None:
            self.fail_session = fail_session
            self.closed = False
            self.session_args: dict = {}

        def set_session(self, **kwargs) -> None:
            if self.fail_session:
                raise RuntimeError("set_session boom")
            self.session_args = kwargs

        def close(self) -> None:
            self.closed = True

    monkeypatch.setenv("ORION_PG_HOST", "127.0.0.1")
    monkeypatch.setenv("ORION_PG_PORT", "55432")
    created: list[_FakeConn] = []

    def fake_connect(**kwargs):
        captured.clear()
        captured.update(kwargs)
        c = _FakeConn(fail_session=kwargs.get("dbname") == "fail_session")
        created.append(c)
        return c

    monkeypatch.setitem(sys.modules, "psycopg2", types.SimpleNamespace(connect=fake_connect))
    conn = open_service_connection("postgresql://orion_probe:pw@orion-athena-sql-db:5432/conjourney")
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 55432
    assert captured["options"] == "-c statement_timeout=5000"
    assert conn.session_args == {"readonly": True, "autocommit": True}

    # 3. set_session failure closes the opened connection
    with pytest.raises(RuntimeError, match="set_session boom"):
        open_service_connection("postgresql://orion_probe:pw@orion-athena-sql-db:5432/fail_session")
    assert created[-1].closed is True

    # 4. 28P01 auth failure raises PermissionError without leaking password
    class _AuthErr(Exception):
        pgcode = "28P01"

    def auth_boom(**_kwargs):
        raise _AuthErr("password authentication failed for user orion_probe")

    monkeypatch.setitem(sys.modules, "psycopg2", types.SimpleNamespace(connect=auth_boom))
    with pytest.raises(PermissionError, match="28P01"):
        open_service_connection("postgresql://orion_probe:topsecret@localhost:5432/conjourney")


def test_is_permission_denied_and_statement_timeout_walk_orig_cause_and_ignore_context() -> None:
    """Issue #5407 + PR #5634 review Q9/Q10: walk .orig and __cause__, ignore __context__, detect 57014."""
    from orion.postgres.dsn import is_permission_denied, is_statement_timeout

    class _PgErr(Exception):
        def __init__(self, msg: str, *, pgcode: str | None = None, sqlstate: str | None = None) -> None:
            super().__init__(msg)
            self.pgcode = pgcode
            self.sqlstate = sqlstate

    class _Wrapper(Exception):
        def __init__(self, msg: str, *, orig: BaseException | None = None) -> None:
            super().__init__(msg)
            self.orig = orig

    # Direct pgcode / sqlstate for 42501 and 57014
    assert is_permission_denied(_PgErr("denied", pgcode="42501"))
    assert is_permission_denied(_PgErr("denied", sqlstate="42501"))
    assert not is_permission_denied(_PgErr("other", pgcode="23505"))
    assert is_statement_timeout(_PgErr("timeout", pgcode="57014"))
    assert is_statement_timeout(_PgErr("timeout", sqlstate="57014"))
    assert not is_statement_timeout(_PgErr("denied", pgcode="42501"))

    # Alternate explicit branch: .orig is non-42501 while __cause__ carries 42501 / 57014
    outer = _Wrapper("outer", orig=_PgErr("inner", pgcode="23505"))
    outer.__cause__ = _PgErr("real denial", pgcode="42501")
    assert is_permission_denied(outer)

    outer_to = _Wrapper("outer", orig=_PgErr("inner", pgcode="23505"))
    outer_to.__cause__ = _PgErr("canceled", sqlstate="57014")
    assert is_statement_timeout(outer_to)

    # Implicit __context__ from an unrelated prior exception must NOT mislabel a later failure (Q10)
    outer2 = _Wrapper("outer2", orig=_PgErr("inner", pgcode="08006"))
    outer2.__context__ = _PgErr("old unrelated denial", sqlstate="42501")
    assert not is_permission_denied(outer2)

    outer3 = _Wrapper("outer3", orig=_PgErr("inner", pgcode="08006"))
    outer3.__context__ = _PgErr("old unrelated timeout", pgcode="57014")
    assert not is_statement_timeout(outer3)

    # Cycle does not hang
    cyc1 = _Wrapper("a")
    cyc2 = _Wrapper("b", orig=cyc1)
    cyc1.orig = cyc2
    assert not is_permission_denied(cyc1)
    assert not is_statement_timeout(cyc1)


def test_orion_sql_read_marks_57014_statement_timeout_explicitly(monkeypatch, capsys) -> None:
    """PR #5634 review Q9: a 57014 timeout on orion_sql_read must print an explicit timeout marker."""
    import subprocess

    from scripts import orion_sql_read as reader

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["psql"],
            returncode=1,
            stdout="",
            stderr="ERROR:  canceling statement due to statement timeout\n",
        ),
    )
    assert reader.main(["SELECT count(*) FROM public.orion_metacog"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "statement_timeout sqlstate=57014" in err
