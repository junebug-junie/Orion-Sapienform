from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MIG = ROOT / "services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql"
GRANT = ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql"


def test_migration_declares_hub_and_creates_the_table():
    text = MIG.read_text(encoding="utf-8")
    assert "-- ORION-MIGRATION-REQUIRED-BY: orion-hub" in text
    assert "CREATE TABLE IF NOT EXISTS orion_dev_arc_roundup" in text
    for col in ("day_id", "written_at", "payload", "sources"):
        assert col in text
    assert "GRANT" not in text


def test_grant_is_select_only():
    text = GRANT.read_text(encoding="utf-8")
    assert (
        "GRANT SELECT (day_id, written_at, payload, sources) "
        "ON public.orion_dev_arc_roundup TO orion_readonly;"
    ) in text
    assert "GRANT SELECT ON public.orion_dev_arc_roundup TO orion_readonly;" not in text
    assert "INSERT" not in text and "UPDATE" not in text and "DELETE" not in text
