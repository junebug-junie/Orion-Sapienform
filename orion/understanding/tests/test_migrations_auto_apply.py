"""A pull applies these files by itself, or the services that need their tables stay refused (orion/sql_migration_drift.py)."""
from pathlib import Path

import pytest

from orion.sql_migration_drift import auto_apply_refusals

SQL = Path(__file__).resolve().parents[3] / "services/orion-sql-db"


@pytest.mark.parametrize("name", ["manual_migration_understanding_v2_expecting.sql", "manual_migration_understanding_claim_text_idx_v1.sql",
                                  "manual_migration_mind_expectation_v1.sql"])
def test_the_pull_applies_it_on_a_database_that_already_holds_claims(name):
    """2026-12-25: a plain index on understanding_claim, which holds rows, made the pull refuse the whole file."""
    live = {"understanding_version", "understanding_claim", "understanding_miss"}
    assert auto_apply_refusals((SQL / name).read_text(encoding="utf-8"), live) == []
