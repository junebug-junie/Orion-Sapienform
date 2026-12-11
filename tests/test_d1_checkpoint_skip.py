"""Boot DDL skips objects that already exist. A missing or behind checkpoint set refuses boot."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.checkpoint_setup import (  # noqa: E402
    PINNED_CHECKPOINT_LATEST,
    decide,
    refusal,
    schema_is_present,
    version_sql,
)
from orion.postgres.dsn import require_nonempty, with_application_name  # noqa: E402


def test_a_current_checkpoint_set_is_skipped() -> None:
    assert decide(True, 9, 9) == "skip"


def test_the_pinned_index_matches_the_library_when_it_is_installed() -> None:
    try:
        from langgraph.checkpoint.postgres.base import MIGRATIONS
    except ImportError:
        return
    assert PINNED_CHECKPOINT_LATEST == len(MIGRATIONS) - 1


def test_a_ledger_ahead_of_the_library_is_refused() -> None:
    assert decide(True, 10, 9) == "ahead"
    text = refusal("ahead", "public", 10, 9)
    assert "ahead" in text
    assert "library wants 9" in text


def test_a_missing_or_behind_checkpoint_set_is_refused() -> None:
    assert decide(False, None, 9) == "missing"
    assert decide(True, None, 9) == "behind"
    assert decide(True, 8, 9) == "behind"
    text = refusal("behind", "public", 8, 9)
    assert "no CREATE" in text
    assert "public.checkpoint_migrations" in text


def test_version_sql_only_names_the_two_checkpoint_schemas() -> None:
    assert version_sql("public") == "SELECT max(v) AS v FROM public.checkpoint_migrations"
    assert version_sql("gpu_pool") == "SELECT max(v) AS v FROM gpu_pool.checkpoint_migrations"
    try:
        version_sql("other")
    except ValueError as exc:
        assert "other" in str(exc)
    else:
        raise AssertionError("other schema was accepted")


def test_an_empty_dsn_fails_and_a_name_is_appended_once() -> None:
    try:
        require_nonempty("  ", "DURABLE_RUNS_PG_DSN", "orion_durable_runs")
    except ValueError as exc:
        assert "DURABLE_RUNS_PG_DSN" in str(exc)
        assert "orion_durable_runs" in str(exc)
    else:
        raise AssertionError("empty DSN was accepted")
    empty_pw = "postgresql://orion_durable_runs:@orion-athena-sql-db:5432/conjourney"
    try:
        require_nonempty(empty_pw, "DURABLE_RUNS_PG_DSN", "orion_durable_runs")
    except ValueError as exc:
        assert "no password" in str(exc)
        assert "secret" not in str(exc)
    else:
        raise AssertionError("empty password was accepted")
    kept = require_nonempty(
        "postgresql://orion_durable_runs:secret@orion-athena-sql-db:5432/conjourney",
        "DURABLE_RUNS_PG_DSN",
        "orion_durable_runs",
    )
    assert "secret" in kept
    dsn = "postgresql://orion_gpu_pool:@orion-athena-sql-db:5432/conjourney"
    named = with_application_name(dsn, "orion-gpu-pool")
    assert named.endswith("?application_name=orion-gpu-pool")
    assert with_application_name(named, "other") == named
    assert "application_name=kept" in with_application_name(dsn + "?application_name=kept", "x")


def test_schema_present_reads_a_tuple_or_a_dict() -> None:
    assert schema_is_present({"present": True}) is True
    assert schema_is_present({"present": False}) is False
    assert schema_is_present((True,)) is True
    assert schema_is_present((None,)) is False
    assert schema_is_present(None) is False


def test_shed_boot_runs_only_the_missing_statements() -> None:
    path = REPO / "services" / "orion-gpu-pool" / "app" / "orion_shed_store.py"
    spec = importlib.util.spec_from_file_location("orion_shed_store_swing1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    present = {name: True for name, _sql in mod.BOOT_OBJECTS}
    assert mod.statements_to_run(present) == []
    missing = dict(present)
    first = mod.BOOT_OBJECTS[0][0]
    missing[first] = False
    ran = mod.statements_to_run(missing)
    assert len(ran) == 1
    assert "CREATE TABLE IF NOT EXISTS" in ran[0]
