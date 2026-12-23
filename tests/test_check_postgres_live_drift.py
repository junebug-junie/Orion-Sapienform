"""Tests for scripts/check_postgres_live_drift.py (issue #4793): the registry against the live database.

The diff is pure, so these tests feed it fixture registries and fixture live catalogs. No database.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import check_postgres_live_drift as drift  # noqa: E402


def _reg() -> dict:
    return {
        "meta": {"live_census": {
            "dropped_tables": [{"table": "public.never_applied", "dropped_by": "x.sql"}],
            "known_roles": [{"role": "postgres", "why": "superuser"},
                            {"role": "orion_readonly", "why": "Orion's reader"}],
        }},
        "services": {
            "orion-pilot": {"writer": True, "role": "orion_pilot", "current_role": "orion_pilot",
                            "tables": [{"name": "public.pilot_rows", "privileges": ["INSERT", "SELECT"]}]},
            "orion-later": {"writer": True, "role": "orion_later",
                            "tables": [{"name": "public.later_rows"}, {"name": "gpu_pool.checkpoints"}]},
            "orion-reader": {"writer": False, "target_role": "orion_reader"},
            "orion-governor": {"writer": False, "target_role": "orion_readonly", "current_role": "orion_readonly"},
        },
        "unattributed": [{"table": "public.never_applied"}, {"table": "public.dead_rows"}],
        "operator_writes": [{"table": "public.eval_rows"}],
    }


LIVE_TABLES = ["public.pilot_rows", "public.later_rows", "gpu_pool.checkpoints", "public.dead_rows",
               "public.eval_rows"]
LIVE_ROLES = ["postgres", "orion_readonly", "orion_pilot"]


def test_a_matching_database_is_clean() -> None:
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES)
    assert not d.failed
    assert d.dropped_absent == ["public.never_applied"]
    assert d.planned_roles == ["orion_later", "orion_reader"]
    assert "ok" in drift.render(d, _reg())


def test_a_live_table_the_registry_does_not_name_is_new() -> None:
    d = drift.diff(_reg(), LIVE_TABLES + ["public.surprise", "analytics.daily"], LIVE_ROLES)
    assert d.failed
    assert d.new_tables == ["analytics.daily", "public.surprise"]


def test_a_registry_table_that_is_not_live_and_not_explained_is_missing() -> None:
    live = [t for t in LIVE_TABLES if t != "public.later_rows"]
    d = drift.diff(_reg(), live, LIVE_ROLES)
    assert d.failed
    assert d.missing_tables == ["public.later_rows"]


def test_a_dropped_table_that_turns_up_live_again_fails() -> None:
    # Retired on purpose by a DROP migration: back live means someone resurrected it.
    d = drift.diff(_reg(), LIVE_TABLES + ["public.never_applied"], LIVE_ROLES)
    assert d.failed
    assert d.resurrected == ["public.never_applied"]
    assert d.dropped_absent == []


def test_an_unknown_live_role_fails() -> None:
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES + ["orion_analytics_reader"])
    assert d.failed
    assert d.unknown_roles == ["orion_analytics_reader"]


def test_a_current_role_that_is_not_live_is_missing() -> None:
    # The pilot's DSN logs in as orion_pilot: the role must exist before the service deploys.
    d = drift.diff(_reg(), LIVE_TABLES, ["postgres", "orion_readonly"])
    assert d.failed
    assert d.missing_roles == ["orion_pilot"]


def test_a_known_role_that_is_not_live_is_missing() -> None:
    d = drift.diff(_reg(), LIVE_TABLES, ["postgres", "orion_pilot"])
    assert d.missing_roles == ["orion_readonly"]


def test_a_planned_role_created_early_is_a_note_not_a_failure() -> None:
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES + ["orion_later"])
    assert not d.failed
    assert d.planned_but_live == ["orion_later"]
    assert d.planned_roles == ["orion_reader"]


def test_dsn_comes_from_env_then_root_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(drift.DSN_ENV, raising=False)
    (tmp_path / ".env").write_text("A=1\nORION_READONLY_PG_DSN=postgresql://orion_readonly:pw@localhost:55432/conjourney\n",
                                   encoding="utf-8")
    assert drift.find_dsn(tmp_path) == "postgresql://orion_readonly:pw@localhost:55432/conjourney"
    monkeypatch.setenv(drift.DSN_ENV, "postgresql://from-env")
    assert drift.find_dsn(tmp_path) == "postgresql://from-env"


def test_no_dsn_exits_2_not_0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(drift.DSN_ENV, raising=False)
    reg_dir = tmp_path / "config" / "integration"
    reg_dir.mkdir(parents=True)
    (reg_dir / "postgres_table_writers.yaml").write_text("services: {}\n", encoding="utf-8")
    assert drift.main(["--root", str(tmp_path)]) == 2


def test_the_real_registry_lists_the_17_retired_tables() -> None:
    import yaml

    reg = yaml.safe_load((REPO / drift.REGISTRY).read_text(encoding="utf-8"))
    dropped = drift.dropped_tables(reg)
    assert len(dropped) == 17
    assert all(by.startswith("services/orion-sql-db/manual_migration_") for by in dropped.values())
    unattributed = {e["table"] for e in reg["unattributed"]}
    assert set(dropped) <= unattributed
    assert {"postgres", "orion_readonly", "orion_analytics_reader", "orion_analytics_transformer"} <= set(
        drift.known_roles(reg))


def test_a_query_error_after_connecting_is_cannot_check_not_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    psycopg2 = pytest.importorskip("psycopg2")

    class Cur:
        def execute(self, sql, *a):
            if "pg_class" in sql:
                raise psycopg2.errors.InsufficientPrivilege("permission denied")

        def fetchone(self):
            return ("orion_readonly", "conjourney")

        def fetchall(self):
            return []

    class Conn:
        autocommit = False
        closed = False

        def cursor(self):
            return Cur()

        def close(self):
            self.closed = True

    conn = Conn()
    monkeypatch.setattr(psycopg2, "connect", lambda *a, **k: conn)
    with pytest.raises(drift.CannotCheck, match="catalog read failed"):
        drift.read_live("postgresql://x")
    assert conn.closed


def test_a_wider_role_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    psycopg2 = pytest.importorskip("psycopg2")

    class Cur:
        def execute(self, *a):
            pass

        def fetchone(self):
            return ("postgres", "conjourney")

    class Conn:
        autocommit = False

        def cursor(self):
            return Cur()

        def close(self):
            pass

    monkeypatch.setattr(psycopg2, "connect", lambda *a, **k: Conn())
    with pytest.raises(drift.CannotCheck, match="only orion_readonly"):
        drift.read_live("postgresql://x")


def test_live_grants_must_equal_the_registry_for_a_live_writer_role() -> None:
    exact = [("orion_pilot", "public.pilot_rows", "INSERT"), ("orion_pilot", "public.pilot_rows", "SELECT")]
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES, live_grants=exact)
    assert not d.failed and d.grants_compared == ["orion_pilot"]
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES, live_grants=exact[1:])
    assert d.failed and d.missing_grants == ["orion_pilot: INSERT on public.pilot_rows"]
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES,
                   live_grants=exact + [("orion_pilot", "public.dead_rows", "DELETE")])
    assert d.failed and d.extra_grants == ["orion_pilot: DELETE on public.dead_rows"]


def test_a_writer_role_not_live_yet_is_not_grant_compared() -> None:
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES, live_grants=[])
    assert "orion_later" not in d.grants_compared


def test_shared_writer_privileges_count_for_the_shared_role() -> None:
    reg = _reg()
    reg["services"]["orion-pilot"]["tables"].append(
        {"name": "public.later_rows", "privileges": ["INSERT"], "shared_writers": []})
    reg["services"]["orion-later"]["tables"][0]["shared_writers"] = [
        {"service": "orion-pilot", "privileges": ["UPDATE"]}]
    want = drift.expected_grants(reg)["orion_pilot"]
    assert ("public.later_rows", "UPDATE") in want and ("public.later_rows", "INSERT") in want


def test_an_update_limited_to_columns_is_compared_column_by_column() -> None:
    reg = _reg()
    reg["services"]["orion-pilot"]["tables"][0].update(privileges=["UPDATE", "SELECT"], update_columns=["used_at"])
    assert drift.expected_grants(reg)["orion_pilot"] == {
        ("public.pilot_rows", "SELECT"), ("public.pilot_rows", "UPDATE (used_at)")}
    narrow = [("orion_pilot", "public.pilot_rows", "SELECT"), ("orion_pilot", "public.pilot_rows", "UPDATE (used_at)")]
    assert not drift.diff(reg, LIVE_TABLES, LIVE_ROLES, live_grants=narrow).failed
    # UPDATE on the whole table is more than the registry gives: both sides of the difference are named.
    whole = [narrow[0], ("orion_pilot", "public.pilot_rows", "UPDATE")]
    d = drift.diff(reg, LIVE_TABLES, LIVE_ROLES, live_grants=whole)
    assert d.missing_grants == ["orion_pilot: UPDATE (used_at) on public.pilot_rows"]
    assert d.extra_grants == ["orion_pilot: UPDATE on public.pilot_rows"]
    # A column grant the registry does not list is an extra grant.
    d = drift.diff(reg, LIVE_TABLES, LIVE_ROLES, live_grants=narrow + [("orion_pilot", "public.pilot_rows", "UPDATE (body)")])
    assert d.extra_grants == ["orion_pilot: UPDATE (body) on public.pilot_rows"]
    # A shared writer can carry the key too.
    reg = _reg()
    reg["services"]["orion-later"]["tables"][0]["shared_writers"] = [
        {"service": "orion-pilot", "privileges": ["UPDATE", "SELECT"], "update_columns": ["a", "b"]}]
    want = drift.expected_grants(reg)["orion_pilot"]
    assert {p for t, p in want if t == "public.later_rows"} == {"SELECT", "UPDATE (a)", "UPDATE (b)"}


def test_a_reads_list_is_select_on_that_role() -> None:
    reg = _reg()
    reg["services"]["orion-pilot"]["reads"] = ["public.other_rows"]
    want = drift.expected_grants(reg)["orion_pilot"]
    assert ("public.other_rows", "SELECT") in want
    assert ("public.other_rows", "INSERT") not in want


def test_sessions_are_a_note_unless_required() -> None:
    sessions = {"postgres": 117, "orion_readonly": 1}
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES, sessions=sessions)
    assert not d.failed and d.roles_without_sessions == ["orion_pilot"]
    assert "orion_pilot" in drift.render(d, _reg())
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES, sessions=sessions, require_sessions=True)
    assert d.failed
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES, sessions={**sessions, "orion_pilot": 2},
                   require_sessions=True)
    assert not d.failed


def test_a_service_that_names_itself_must_log_in_as_its_current_role() -> None:
    # orion-pilot's registry says current_role orion_pilot; a rollback to the superuser DSN shows as postgres.
    rows = [("postgres", "orion-pilot", 2), ("postgres", "", 80), ("postgres", "orion-hub", 15)]
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES, app_sessions=rows)
    assert d.failed
    assert d.wrong_login == ["orion-pilot: 2 session(s) log in as postgres, the registry's current_role is orion_pilot"]
    assert d.sessions == {"postgres": 97}
    # orion-hub is not swapped (no current_role): its superuser sessions are listed, not failed.
    d = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES, app_sessions=[("orion_pilot", "orion-pilot", 1),
                                                                ("postgres", "orion-hub", 15)])
    assert not d.failed and d.wrong_login == []
    assert "orion-pilot as orion_pilot: 1" in drift.render(d, _reg())
    bet = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES,
                     app_sessions=[("postgres", "orion-prediction-finding-bet", 1)])
    assert bet.failed
    assert any("orion-prediction-finding-bet" in line and "orion_prediction" in line for line in bet.wrong_login)
    ok = drift.diff(_reg(), LIVE_TABLES, LIVE_ROLES,
                    app_sessions=[("orion_prediction", "orion-prediction-finding-bet", 1)])
    assert ok.wrong_login == []


def test_a_known_role_must_read_its_listed_tables() -> None:
    reg = _reg()
    reg["meta"]["live_census"]["known_roles"][1]["must_read"] = ["public.pilot_rows"]
    exact = [("orion_pilot", "public.pilot_rows", "INSERT"), ("orion_pilot", "public.pilot_rows", "SELECT")]
    d = drift.diff(reg, LIVE_TABLES, LIVE_ROLES, live_grants=exact)
    assert d.failed and d.missing_reads == ["orion_readonly: SELECT on public.pilot_rows"]
    d = drift.diff(reg, LIVE_TABLES, LIVE_ROLES, live_grants=exact + [("orion_readonly", "public.pilot_rows", "SELECT")])
    assert not d.failed
