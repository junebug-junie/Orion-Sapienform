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
            "not_live_tables": ["public.never_applied"],
            "known_roles": [{"role": "postgres", "why": "superuser"},
                            {"role": "orion_readonly", "why": "Orion's reader"}],
        }},
        "services": {
            "orion-pilot": {"writer": True, "role": "orion_pilot", "current_role": "orion_pilot",
                            "tables": [{"name": "public.pilot_rows"}]},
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
    assert d.explained_not_live == ["public.never_applied"]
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


def test_an_explained_table_that_turns_up_live_is_stale_not_a_failure() -> None:
    d = drift.diff(_reg(), LIVE_TABLES + ["public.never_applied"], LIVE_ROLES)
    assert not d.failed
    assert d.stale_not_live == ["public.never_applied"]
    assert d.explained_not_live == []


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


def test_the_real_registry_explains_the_16_unapplied_tables() -> None:
    import yaml

    reg = yaml.safe_load((REPO / drift.REGISTRY).read_text(encoding="utf-8"))
    not_live = drift.not_live_tables(reg)
    assert len(not_live) == 16
    unattributed = {e["table"] for e in reg["unattributed"]}
    assert not_live <= unattributed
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
