"""Tests for scripts/check_postgres_table_writers.py (D1 patch 1): table-to-writer inventory gate."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import check_postgres_table_writers as gate  # noqa: E402

MIGRATION = """-- ORION-MIGRATION-REQUIRED-BY: orion-fixture
CREATE TABLE IF NOT EXISTS fixture_events (id TEXT PRIMARY KEY);
"""
WRITER_CODE = 'SQL = "INSERT INTO fixture_events (id) VALUES (%s)"\n'
MODEL = 'class M:\n    __tablename__ = "writer_rows"\n'


def _base_registry() -> dict:
    return {
        "services": {
            "orion-fixture": {
                "writer": True, "role": "orion_fixture", "dsn_env_keys": ["POSTGRES_URI"],
                "superuser_dsn": False,
                "tables": [{"name": "public.fixture_events", "privileges": ["INSERT", "SELECT"],
                            "ref": "services/orion-fixture/app/store.py"}],
            },
            "orion-sql-writer": {
                "writer": True, "role": "orion_sql_writer", "dsn_env_keys": ["DATABASE_URL"],
                "superuser_dsn": False,
                "tables": [{"name": "public.writer_rows", "privileges": ["INSERT", "UPDATE", "SELECT"],
                            "ref": "services/orion-sql-writer/app/models/rows.py"}],
            },
        },
        "operator_writes": [],
        "operator_superuser_env": [],
        "unattributed": [],
    }


def _repo(tmp_path: Path, *, extra_migration: str | None = None) -> Path:
    sqldb = tmp_path / "services" / "orion-sql-db"
    sqldb.mkdir(parents=True)
    (sqldb / "manual_migration_fixture_v1.sql").write_text(MIGRATION, encoding="utf-8")
    if extra_migration:
        (sqldb / "manual_migration_fixture_v2.sql").write_text(extra_migration, encoding="utf-8")
    fx = tmp_path / "services" / "orion-fixture"
    (fx / "app").mkdir(parents=True)
    (fx / "app" / "store.py").write_text(WRITER_CODE, encoding="utf-8")
    (fx / ".env_example").write_text("POSTGRES_URI=\n", encoding="utf-8")
    sw = tmp_path / "services" / "orion-sql-writer"
    (sw / "app" / "models").mkdir(parents=True)
    (sw / "app" / "models" / "rows.py").write_text(MODEL, encoding="utf-8")
    (sw / ".env_example").write_text("DATABASE_URL=\n", encoding="utf-8")
    return tmp_path


def _eval(root: Path, reg: dict, *, base=gate.SEEDING, dsn_files=None):
    reg = gate.load_registry_text(yaml.safe_dump(reg))
    return gate.evaluate(reg, root, base_registry=base, dsn_files=list(dsn_files or []))


def test_the_fixture_repo_passes(tmp_path: Path) -> None:
    res = _eval(_repo(tmp_path), _base_registry())
    assert res.failures == []


def test_a_new_migration_table_without_a_registry_entry_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path, extra_migration="-- ORION-MIGRATION-REQUIRED-BY: orion-fixture\n"
                                           "CREATE TABLE fixture_new (id INT);\n")
    res = _eval(root, _base_registry())
    assert any("public.fixture_new" in f and "rule 1" in f for f in res.failures), res.failures


def test_a_required_by_none_migration_table_is_not_required(tmp_path: Path) -> None:
    root = _repo(tmp_path, extra_migration="-- ORION-MIGRATION-REQUIRED-BY: none operator-only table\n"
                                           "CREATE TABLE fixture_operator (id INT);\n")
    assert _eval(root, _base_registry()).failures == []


def test_a_commented_out_create_table_does_not_count(tmp_path: Path) -> None:
    root = _repo(tmp_path, extra_migration="-- ORION-MIGRATION-REQUIRED-BY: orion-fixture\n"
                                           "-- CREATE TABLE fixture_ghost (id INT);\n")
    assert _eval(root, _base_registry()).failures == []


def test_a_duplicate_primary_writer_fails(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["services"]["orion-sql-writer"]["tables"].append(
        {"name": "public.fixture_events", "privileges": ["INSERT"], "ref": "services/orion-fixture/app/store.py"})
    res = _eval(_repo(tmp_path), reg)
    assert any("primary writer of both" in f and "public.fixture_events" in f for f in res.failures), res.failures


def test_a_primary_also_listed_unattributed_fails(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["unattributed"] = [{"table": "public.fixture_events", "evidence": "x"}]
    res = _eval(_repo(tmp_path), reg)
    assert any("also listed as unattributed" in f for f in res.failures), res.failures


def test_a_stale_registry_table_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    reg = _base_registry()
    reg["services"]["orion-fixture"]["tables"].append(
        {"name": "public.fixture_gone", "privileges": ["INSERT"], "ref": "services/orion-fixture/app/store.py"})
    res = _eval(root, reg)
    assert any("public.fixture_gone" in f and "stale" in f for f in res.failures), res.failures


def test_a_ref_that_no_longer_exists_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "services" / "orion-fixture" / "app" / "store.py").unlink()
    res = _eval(root, _base_registry())
    assert any("does not exist" in f and "stale" in f for f in res.failures), res.failures


def test_an_unknown_service_directory_fails(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["services"]["orion-ghost"] = {"writer": False, "access": "read_only", "dsn_env_keys": []}
    res = _eval(_repo(tmp_path), reg)
    assert any("orion-ghost" in f and "rule 4" in f for f in res.failures), res.failures


def test_an_unknown_shared_writer_fails(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["services"]["orion-fixture"]["tables"][0]["shared_writers"] = [
        {"service": "orion-ghost", "privileges": ["INSERT"], "ref": "services/orion-fixture/app/store.py"}]
    res = _eval(_repo(tmp_path), reg)
    assert any("orion-ghost" in f and "rule 4" in f for f in res.failures), res.failures


def test_a_bad_role_name_fails_and_a_decided_exception_passes(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    reg = _base_registry()
    reg["services"]["orion-fixture"]["role"] = "fixture_writer"
    res = _eval(root, reg)
    assert any("rule 5" in f and "orion_fixture" in f for f in res.failures), res.failures
    reg["services"]["orion-fixture"]["role_exception"] = {
        "status": "decided", "why": "legacy name", "ref": "#1", "decided_by": "Juniper", "decided_on": "2026-12-09"}
    assert _eval(root, reg).failures == []


def test_a_read_only_service_with_a_role_fails(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["services"]["orion-fixture"] = {"writer": False, "access": "read_only", "role": "orion_fixture",
                                        "dsn_env_keys": []}
    res = _eval(_repo(tmp_path), reg)
    assert any("read-only service has no writer role" in f for f in res.failures), res.failures


def test_a_sql_writer_model_without_a_sql_writer_entry_fails(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["services"]["orion-sql-writer"]["tables"] = []
    reg["unattributed"] = [{"table": "public.writer_rows", "evidence": "x"}]
    res = _eval(_repo(tmp_path), reg)
    assert any("public.writer_rows" in f and "rule 2" in f for f in res.failures), res.failures


def test_a_new_unattributed_entry_fails_against_the_base(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    base = gate.load_registry_text(yaml.safe_dump(_base_registry()))
    reg = _base_registry()
    reg["unattributed"] = [{"table": "public.mystery", "evidence": "no code writes it"}]
    res = _eval(root, reg, base=base)
    assert any("public.mystery" in f and "rule 7" in f for f in res.failures), res.failures
    base_with = copy.deepcopy(base)
    base_with["unattributed"] = [{"table": "public.mystery", "evidence": "no code writes it"}]
    assert _eval(root, reg, base=base_with).failures == []


def test_an_unclassified_superuser_env_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    other = root / "services" / "orion-other"
    other.mkdir(parents=True)
    (other / ".env_example").write_text("POSTGRES_URI=postgresql://postgres:x@db:5432/conjourney\n")
    res = _eval(root, _base_registry(), dsn_files=["services/orion-other/.env_example", ".env_example"])
    assert any("services/orion-other/.env_example" in f and "rule 8" in f for f in res.failures), res.failures
    assert any(f.startswith(".env_example") and "operator_superuser_env" in f for f in res.failures)


def test_a_wrong_superuser_flag_and_a_missing_dsn_key_fail(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["services"]["orion-fixture"]["superuser_dsn"] = True
    reg["services"]["orion-fixture"]["dsn_env_keys"] = ["NOT_A_KEY"]
    res = _eval(_repo(tmp_path), reg)
    assert any("superuser_dsn is True" in f for f in res.failures), res.failures
    assert any("NOT_A_KEY" in f for f in res.failures), res.failures


def test_a_bad_privilege_fails(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["services"]["orion-fixture"]["tables"][0]["privileges"] = ["INSERT", "OWN"]
    res = _eval(_repo(tmp_path), reg)
    assert any("unknown privilege" in f for f in res.failures), res.failures


def test_the_real_repo_passes_the_gate() -> None:
    assert gate.main(["--root", str(REPO)]) == 0


def test_the_report_runs_on_the_real_repo(capsys) -> None:
    assert gate.main(["--root", str(REPO), "--report"]) == 0
    out = capsys.readouterr().out
    assert "## Unattributed" in out and "orion-sql-writer" in out
