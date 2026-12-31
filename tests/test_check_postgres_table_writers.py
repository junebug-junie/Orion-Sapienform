"""Tests for scripts/check_postgres_table_writers.py (D1 patch 1): table-to-writer inventory gate."""
from __future__ import annotations

import copy
import os
import subprocess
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


def test_a_required_by_none_or_headerless_migration_table_still_needs_an_entry(tmp_path: Path) -> None:
    root = _repo(tmp_path, extra_migration="-- ORION-MIGRATION-REQUIRED-BY: none operator-only table\n"
                                           "CREATE TABLE fixture_operator (id INT);\n")
    res = _eval(root, _base_registry())
    assert any("public.fixture_operator" in f and "rule 1" in f for f in res.failures), res.failures
    (root / "services" / "orion-sql-db" / "manual_migration_fixture_v2.sql").write_text(
        "CREATE TABLE fixture_operator (id INT);\n")
    res = _eval(root, _base_registry())
    assert any("public.fixture_operator" in f and "rule 1" in f for f in res.failures), res.failures


def test_rollback_and_not_a_migration_files_do_not_count(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    sqldb = root / "services" / "orion-sql-db"
    (sqldb / "manual_migration_fixture_v1_rollback.sql").write_text("CREATE TABLE fixture_old (id INT);\n")
    (sqldb / "manual_migration_fixture_doc.sql").write_text(
        "-- ORION-MIGRATION-NOT-A-MIGRATION: a grant script\nCREATE TABLE fixture_doc (id INT);\n")
    assert _eval(root, _base_registry()).failures == []


def test_comments_and_strings_never_create_a_table_but_do_blocks_do() -> None:
    sql = ("-- CREATE TABLE ghost_a (id INT);\n/* CREATE TABLE ghost_b (id INT); */\n"
           "COMMENT ON TABLE fixture_events IS 'x -- y';\nCREATE TABLE real_z (id INT);\n"
           "SELECT 'CREATE TABLE ghost_c (id INT)';\n"
           "DO $ BEGIN CREATE TABLE IF NOT EXISTS \"Inside_Do\" (id INT); END $;\n"
           "CREATE TABLE gpu_pool.leases (id INT);\n")
    assert gate.created_tables(sql) == ["public.real_z", "public.inside_do", "gpu_pool.leases"]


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


def test_a_ref_that_names_the_table_only_in_a_comment_is_stale(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "services" / "orion-fixture" / "app" / "store.py").write_text("# fixture_events used to live here\n")
    res = _eval(root, _base_registry())
    assert any("public.fixture_events" in f and "stale" in f for f in res.failures), res.failures


def test_a_non_public_table_ref_must_name_its_schema(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    store = root / "services" / "orion-fixture" / "app" / "store.py"
    store.write_text(WRITER_CODE + 'Q = "DELETE FROM checkpoints"\n')
    reg = _base_registry()
    reg["services"]["orion-fixture"]["tables"].append(
        {"name": "gpu_pool.checkpoints", "privileges": ["DELETE"], "ref": "services/orion-fixture/app/store.py"})
    res = _eval(root, reg)
    assert any("gpu_pool.checkpoints" in f and "'gpu_pool'" in f for f in res.failures), res.failures
    store.write_text(WRITER_CODE + 'SCHEMA = "gpu_pool"\nQ = "DELETE FROM checkpoints"\n')
    assert _eval(root, reg).failures == []


def test_an_evidence_token_stands_in_for_the_table_name(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "services" / "orion-fixture" / "app" / "saver.py").write_text("saver = AsyncPostgresSaver(pool)\n")
    reg = _base_registry()
    reg["services"]["orion-fixture"]["tables"].append(
        {"name": "public.checkpoint_migrations", "privileges": ["INSERT"], "ref": "services/orion-fixture/app/saver.py",
         "evidence_token": "AsyncPostgresSaver"})
    reg["unattributed"] = []
    # not created by any migration here, but a ref with its token backs it
    assert _eval(root, reg).failures == []
    reg["services"]["orion-fixture"]["tables"][-1]["evidence_token"] = "PostgresSaverGone"
    res = _eval(root, reg)
    assert any("PostgresSaverGone" in f and "stale" in f for f in res.failures), res.failures


def test_an_unattributed_table_nothing_creates_must_say_live_only(tmp_path: Path) -> None:
    reg = _base_registry()
    reg["unattributed"] = [{"table": "public.ghost", "evidence": "only in the live DB"}]
    res = _eval(_repo(tmp_path), reg)
    assert any("unattributed[public.ghost]" in f and "live_only" in f for f in res.failures), res.failures
    reg["unattributed"][0]["live_only"] = True
    assert _eval(_repo(tmp_path / "again"), reg).failures == []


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


def test_a_writer_that_writes_nothing_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "services" / "orion-idle").mkdir(parents=True)
    reg = _base_registry()
    reg["services"]["orion-idle"] = {"writer": True, "role": "orion_idle", "dsn_env_keys": [], "superuser_dsn": False}
    res = _eval(root, reg)
    assert any("orion-idle" in f and "writes no table" in f for f in res.failures), res.failures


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
    reg["unattributed"] = [{"table": "public.mystery", "evidence": "no code writes it", "live_only": True}]
    res = _eval(root, reg, base=base)
    assert any("public.mystery" in f and "rule 7" in f for f in res.failures), res.failures
    base_with = copy.deepcopy(base)
    base_with["unattributed"] = [{"table": "public.mystery", "evidence": "no code writes it", "live_only": True}]
    assert _eval(root, reg, base=base_with).failures == []


def test_only_the_named_table_may_join_the_operator_list(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    base = gate.load_registry_text(yaml.safe_dump(_base_registry()))
    (root / "grant.py").write_text("INSERT INTO orion_read_grant_applied; INSERT INTO another_table", encoding="utf-8")
    reg = _base_registry()
    reg["operator_writes"] = [{"table": f"public.{t}", "ref": "grant.py", "why": "x"} for t in ("orion_read_grant_applied", "another_table")]
    failed = [f for f in _eval(root, reg, base=base).failures if "rule 7" in f]
    assert len(failed) == 1 and "public.another_table" in failed[0]
    reg["operator_writes"], reg["unattributed"] = [], [{"table": "public.orion_read_grant_applied", "evidence": "x", "live_only": True}]
    assert any("rule 7" in f for f in _eval(root, reg, base=base).failures)


def test_a_new_operator_write_and_a_silently_dropped_table_fail(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    base = gate.load_registry_text(yaml.safe_dump(_base_registry()))
    reg = _base_registry()
    reg["operator_writes"] = [{"table": "public.fixture_events", "ref": "services/orion-fixture/app/store.py",
                               "why": "moved out of the service"}]
    reg["services"]["orion-fixture"]["tables"] = []
    res = _eval(root, reg, base=base)
    assert any("operator_writes[public.fixture_events]" in f and "rule 7" in f for f in res.failures), res.failures
    reg["operator_writes"] = []
    res = _eval(root, reg, base=base)
    assert any(f.startswith("public.fixture_events: was in") and "rule 7" in f for f in res.failures), res.failures


def test_a_service_taking_the_root_superuser_url_must_be_registered(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    other = root / "services" / "orion-other"
    other.mkdir(parents=True)
    (other / "docker-compose.yml").write_text("services:\n  app:\n    environment:\n"
                                              "      - POSTGRES_URI=${POSTGRES_URI}\n")
    (other / ".env_example").write_text("POSTGRES_URI=\n")
    res = _eval(root, _base_registry())
    assert any("services/orion-other" in f and "dsn_from_root_env" in f for f in res.failures), res.failures
    reg = _base_registry()
    reg["services"]["orion-other"] = {"writer": False, "access": "read_only", "target_role": "orion_other",
                                      "dsn_env_keys": ["POSTGRES_URI"],
                                      "superuser_dsn": False}
    res = _eval(root, reg)
    assert any("services.orion-other: dsn_from_root_env is False" in f for f in res.failures), res.failures
    reg["services"]["orion-other"]["dsn_from_root_env"] = True
    assert _eval(root, reg).failures == []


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


def test_a_select_only_writer_entry_fails_rule_9(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    reg = _base_registry()
    reg["services"]["orion-fixture"]["tables"][0]["privileges"] = ["SELECT"]
    res = _eval(root, reg)
    assert any("public.fixture_events" in f and "rule 9" in f for f in res.failures), res.failures
    reg = _base_registry()
    reg["services"]["orion-fixture"]["tables"][0]["shared_writers"] = [
        {"service": "orion-sql-writer", "privileges": ["SELECT", "TRUNCATE"],
         "ref": "services/orion-fixture/app/store.py"}]
    res = _eval(root, reg)
    assert any("shared_writers[orion-sql-writer]" in f and "rule 9" in f for f in res.failures), res.failures
    reg["services"]["orion-fixture"]["tables"][0]["shared_writers"][0]["privileges"] = ["DELETE"]
    assert _eval(root, reg).failures == []
    reg = _base_registry()
    reg["services"]["orion-fixture"]["tables"][0]["privileges"] = ["SELECT"]
    reg["services"]["orion-fixture"]["tables"][0]["select_only"] = {
        "why": "the boot gate trusts this integer and the role must not write it"}
    assert _eval(root, reg).failures == []
    reg["services"]["orion-fixture"]["tables"][0]["select_only"] = {"why": "  "}
    assert any("select_only needs a why" in f for f in _eval(root, reg).failures)
    reg["services"]["orion-fixture"]["tables"][0]["select_only"] = {"why": "ledger"}
    reg["services"]["orion-fixture"]["tables"][0]["privileges"] = ["SELECT", "INSERT"]
    assert any("must be [SELECT]" in f for f in _eval(root, reg).failures)


def test_update_columns_needs_update_and_real_column_names(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    reg = _base_registry()
    entry = reg["services"]["orion-fixture"]["tables"][0]
    entry["privileges"] = ["INSERT", "UPDATE", "SELECT"]
    entry["update_columns"] = ["used_at"]
    assert _eval(root, reg).failures == []
    for bad in ([], "used_at", ["Used At"], [""], [1]):
        entry["update_columns"] = bad
        assert any("update_columns must be" in f for f in _eval(root, reg).failures), bad
    entry["update_columns"] = ["used_at"]
    entry["privileges"] = ["INSERT", "SELECT"]
    assert any("hold no UPDATE" in f for f in _eval(root, reg).failures)


def test_any_postgres_dsn_needs_a_registry_entry_and_a_current_role(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    gov = root / "services" / "orion-reader"
    gov.mkdir(parents=True)
    (gov / "docker-compose.yml").write_text(
        "services:\n  app:\n    environment:\n"
        "      # - OLD_DSN=postgresql://postgres:x@db/conjourney\n"
        "      - MESH_PG_DSN=${MESH_PG_DSN:-postgresql://orion_readonly@db:5432/conjourney}\n")
    res = _eval(root, _base_registry())
    assert any("services/orion-reader" in f and "orion_readonly" in f and "rule 8" in f
               for f in res.failures), res.failures
    reg = _base_registry()
    reg["services"]["orion-reader"] = {"writer": False, "access": "read_only", "target_role": "orion_reader",
                                       "dsn_env_keys": ["MESH_PG_DSN"],
                                       "superuser_dsn": False}
    res = _eval(root, reg)
    assert any("services.orion-reader" in f and "current_role" in f for f in res.failures), res.failures
    reg["services"]["orion-reader"]["current_role"] = "orion_readonly"
    reg["services"]["orion-reader"]["reads"] = ["self_concept_history"]
    res = _eval(root, reg)
    assert any("services.orion-reader: reads" in f for f in res.failures), res.failures
    reg["services"]["orion-reader"]["reads"] = ["public.self_concept_history"]
    assert _eval(root, reg).failures == []


def test_a_dsn_only_in_a_comment_does_not_count(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    other = root / "services" / "orion-quiet"
    other.mkdir(parents=True)
    (other / ".env_example").write_text("# OLD=postgresql://orion_readonly@db/conjourney\n")
    assert _eval(root, _base_registry()).failures == []


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "ORION_ALLOW_SHARED_CHECKOUT_WRITE": "1"})


def test_the_merge_base_ratchet_end_to_end(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    reg_path = root / gate.REGISTRY
    reg_path.parent.mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "core.hooksPath", "/dev/null")
    (root / "README").write_text("x\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base without registry")
    _git(root, "switch", "-q", "-c", "work")
    reg_path.write_text(yaml.safe_dump(_base_registry()))
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "seed")
    # seeding: no registry on main, so new-entry checks are skipped and the gate passes
    assert gate.main(["--root", str(root), "--base", "main"]) == 0
    # land the registry on main, then add an unattributed entry on the branch
    _git(root, "switch", "-q", "main")
    _git(root, "merge", "-q", "--ff-only", "work")
    _git(root, "switch", "-q", "work")
    reg = _base_registry()
    reg["unattributed"] = [{"table": "public.mystery", "evidence": "x", "live_only": True}]
    reg_path.write_text(yaml.safe_dump(reg))
    _git(root, "commit", "-q", "-am", "park a table")
    assert gate.main(["--root", str(root), "--base", "main"]) == 1
    # no merge base: a note normally, a failure under --require-base
    reg_path.write_text(yaml.safe_dump(_base_registry()))
    assert gate.main(["--root", str(root), "--base", "no-such-ref"]) == 0
    assert gate.main(["--root", str(root), "--base", "no-such-ref", "--require-base"]) == 1


def test_the_real_repo_passes_the_gate() -> None:
    assert gate.main(["--root", str(REPO)]) == 0


def test_the_report_runs_on_the_real_repo(capsys) -> None:
    assert gate.main(["--root", str(REPO), "--report"]) == 0
    out = capsys.readouterr().out
    assert "## Unattributed" in out and "orion-sql-writer" in out

# --- D1 patch 2: read-only services get their own read role (issue #4794) ----------------------

def _with_reader(root: Path, target_role, current_role=None) -> dict:
    (root / "services" / "orion-reader").mkdir(parents=True, exist_ok=True)
    reg = _base_registry()
    entry = {"writer": False, "access": "read_only", "target_role": target_role, "dsn_env_keys": [],
             "superuser_dsn": False}
    if current_role:
        entry["current_role"] = current_role
    reg["services"]["orion-reader"] = entry
    return reg


def test_a_read_only_service_gets_its_own_read_role(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert _eval(root, _with_reader(root, "orion_reader")).failures == []


def test_a_read_only_service_moved_onto_orion_readonly_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    res = _eval(root, _with_reader(root, "orion_readonly"))
    assert any("orion-reader" in f and "#4794" in f for f in res.failures), res.failures
    res = _eval(root, _with_reader(root, None))
    assert any("orion-reader" in f and "target_role" in f for f in res.failures), res.failures


def test_a_service_already_on_orion_readonly_may_keep_it(tmp_path: Path) -> None:
    # orion-harness-governor: Orion's own reader, already logs in as orion_readonly.
    root = _repo(tmp_path)
    assert _eval(root, _with_reader(root, "orion_readonly", current_role="orion_readonly")).failures == []


def test_a_dropped_table_needs_a_registry_entry_and_a_real_drop(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    drop = root / "services" / "orion-sql-db" / "manual_migration_fixture_drop.sql"
    drop.write_text("-- DROP TABLE fixture_events; (a comment does not count)\nSELECT 1;\n", encoding="utf-8")
    rel = drop.relative_to(root).as_posix()
    reg = _base_registry()
    reg["meta"] = {"live_census": {
        "dropped_tables": [{"table": "public.fixture_events", "dropped_by": rel},
                           {"table": "public.gone_table", "dropped_by": rel}],
        "known_roles": [{"role": "postgres", "why": "superuser"}, {"role": "x"}]}}
    res = _eval(root, reg)
    assert any("public.gone_table" in f and "not a registry table" in f for f in res.failures), res.failures
    assert any("fixture_events" in f and "no DROP TABLE" in f for f in res.failures), res.failures
    assert any("known_roles" in f and "'x'" in f for f in res.failures), res.failures
    drop.write_text("DROP TABLE IF EXISTS public.other_t, fixture_events CASCADE;\n", encoding="utf-8")
    res = _eval(root, reg)
    assert not any("fixture_events" in f for f in res.failures), res.failures
    reg["meta"]["live_census"]["not_live_tables"] = []
    assert any("renamed to dropped_tables" in f for f in _eval(root, reg).failures)


def test_the_real_registry_keeps_read_only_services_off_orion_readonly() -> None:
    reg = yaml.safe_load((REPO / gate.REGISTRY).read_text(encoding="utf-8"))
    for svc in ("orion-actions", "orion-equilibrium-service", "orion-pageindex", "orion-state-service",
                "orion-world-pulse"):
        assert reg["services"][svc]["target_role"] == gate.expected_role(svc)
    assert reg["services"]["orion-harness-governor"]["target_role"] == "orion_readonly"
