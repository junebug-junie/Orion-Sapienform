"""Shape of the body_change_review_event migration (Patch 1). No Postgres.

Hub upserts a pending row; durable-runs later fills the mirror columns.
The file must be auto-applicable additive DDL, required by both services.
"""

from __future__ import annotations

from pathlib import Path

import orion.sql_migration_drift as drift

REPO_ROOT = Path(__file__).resolve().parents[3]
SQL = REPO_ROOT / "services/orion-sql-db/manual_migration_body_change_review_event_v1.sql"

COLUMNS = (
    "turn_id",
    "brief_id",
    "pr_number",
    "thread_id",
    "roundup_id",
    "round_index",
    "status",
    "correlation_id",
    "mapped_head_sha",
    "prompt_body_map",
    "prompt_organ_ids",
    "prompt_files",
    "atlas_unavailable",
    "reason",
    "fence_json",
    "payload_json",
    "written_at",
    "occurred_at",
    "created_at",
    "updated_at",
)


def test_body_change_review_event_migration_creates_the_table() -> None:
    text = SQL.read_text()
    assert text.startswith("-- ORION-MIGRATION-REQUIRED-BY: orion-hub,orion-durable-runs")
    assert "CREATE TABLE IF NOT EXISTS body_change_review_event" in text
    rb = drift.parse_required_by(text)
    assert rb is not None and not rb.errors
    assert rb.services == ("orion-hub", "orion-durable-runs")
    assert drift.auto_apply_refusals(text, set()) == []
    block = text.split("CREATE TABLE IF NOT EXISTS body_change_review_event", 1)[1]
    block = block.split(");", 1)[0]
    for name in COLUMNS:
        assert name in block, name
    assert "PRIMARY KEY" in block
    for cols in ("(pr_number)", "(status)", "(occurred_at)"):
        assert cols in text, cols
    assert "ADD COLUMN IF NOT EXISTS reason TEXT" in text
    assert "ADD COLUMN IF NOT EXISTS prompt_files JSONB" in text
    assert "ADD COLUMN IF NOT EXISTS atlas_unavailable BOOLEAN NOT NULL DEFAULT false" in text
