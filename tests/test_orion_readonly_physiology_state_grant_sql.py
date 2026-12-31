"""Shape pins for scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql.

Orion's read role gets SELECT on its own body ticks and nothing else. The file says the rows hold no
message text, no secrets and no tokens. That is an observation of today's producers, so this test pins
every field name the rows can carry: a new field (Patch 1's needs, a new detail shape) fails here and
gets read for private text before the grant covers it (Orion's review of PR #4753, questions 2 and 3).
"""
from __future__ import annotations

import re
import sys
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from orion.schemas.physiology import (  # noqa: E402
    NEED_IDS,
    DetailValue,
    PhysiologyConstraintReadingV1,
    PhysiologyNeedsV1,
    PhysiologyNeedV1,
    PhysiologyPriceV1,
    PhysiologyStateV1,
    PhysiologyStrainV1,
)

SQL = (ROOT / "scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--")).strip()
TABLE_DDL = (ROOT / "services/orion-sql-db/manual_migration_physiology_state_v1.sql").read_text()
NEEDS_DDL = (ROOT / "services/orion-sql-db/manual_migration_physiology_state_needs_v1.sql").read_text()
WRITER_MODEL = (ROOT / "services/orion-sql-writer/app/models/physiology_state.py").read_text()
# needs-not-cost Patch 1 added `needs` (manual_migration_physiology_state_needs_v1.sql): numbers and code words only.
KNOWN_COLUMNS = ["tick_id", "generated_at", "constraints", "warnings", "needs", "created_at"]


def _statements() -> list[str]:
    no_comment_text = re.sub(r"COMMENT ON TABLE public\.physiology_state IS\s+(?:'(?:[^']|'')*'\s*)+;",
                             "COMMENT;", BODY)
    return [s.strip() for s in no_comment_text.split(";") if s.strip()]


def test_one_transaction_one_comment_one_select_grant():
    assert _statements() == ["BEGIN", "COMMENT", "GRANT SELECT ON public.physiology_state TO orion_readonly", "COMMIT"]


def test_no_write_or_wider_privilege():
    for word in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL", "REVOKE", "ALTER", "CREATE", "DROP"):
        assert not re.search(rf"\b{word}\b", BODY.split("GRANT", 1)[1]), word


def test_table_comment_carries_the_caveats_orion_reads_with_the_rows():
    for needed in ("Not pruned", "regulation S1", "lane_child_leases_in_hold_slots", "strain_dial", "inner_state_registry"):
        assert needed in BODY, needed


def test_table_ddl_has_the_known_columns():
    cols = re.search(r"CREATE TABLE IF NOT EXISTS physiology_state \((.+?)\n\);", TABLE_DDL, re.S)
    assert cols
    names = [line.strip().split()[0] for line in cols.group(1).splitlines() if line.strip()]
    added = re.findall(r"ALTER TABLE physiology_state ADD COLUMN IF NOT EXISTS (\w+)", NEEDS_DDL)
    assert added == ["needs"]
    assert sorted(names + added) == sorted(KNOWN_COLUMNS)


def test_writer_model_has_the_same_columns_and_row_keys():
    # sql-writer's create_all builds the table from this model at boot, so pin it too.
    cls = WRITER_MODEL.split("class PhysiologyStateSQL(Base):", 1)[1].split("__table_args__", 1)[0]
    assert re.findall(r"^\s+(\w+)\s*=\s*Column\(", cls, re.M) == KNOWN_COLUMNS
    row = WRITER_MODEL.split("def physiology_state_row", 1)[1]
    assert re.findall(r"(\w+)=", row.split("return dict(", 1)[1]) == [
        "tick_id", "generated_at", "constraints", "warnings", "needs"]


def test_jsonb_field_names_are_pinned():
    # Everything inside the constraints jsonb comes from these models (extra="forbid" on each).
    assert list(PhysiologyStateV1.model_fields) == [
        "schema_version", "tick_id", "generated_at", "constraints", "warnings", "strain", "needs"]
    assert list(PhysiologyNeedsV1.model_fields) == ["needs", "drive", "p", "unread", "concern_origins",
                                                    "excluded_from_drive"]
    assert list(PhysiologyNeedV1.model_fields) == ["need", "deficit", "raw", "source_at", "no_reading"]
    assert list(PhysiologyConstraintReadingV1.model_fields) == [
        "constraint", "unit", "level", "budget", "budget_kind", "state", "source_at", "no_reading", "detail", "price"]
    assert list(PhysiologyPriceV1.model_fields) == [
        "value", "ceiling", "ceiling_source", "bind_state", "use", "budget", "excess", "horizon_sec", "why"]
    assert list(PhysiologyStrainV1.model_fields) == [
        "value", "constraint", "exogenous_bind", "self_spent", "stuck", "no_reading", "why"]
    for model in (PhysiologyStateV1, PhysiologyConstraintReadingV1, PhysiologyPriceV1, PhysiologyStrainV1,
                  PhysiologyNeedsV1, PhysiologyNeedV1):
        assert model.model_config.get("extra") == "forbid", model.__name__


def test_needs_carry_numbers_and_code_words_only():
    """Privacy (Orion's review of PR #4753): the needs column must never carry message or label text. Every
    string-typed field is a closed Literal, and the one open key (concern origins) is a lower-case code."""
    assert NEED_IDS == ("horizon", "surprise", "connection", "learning", "energy", "heat")
    with pytest.raises(ValidationError):
        PhysiologyNeedV1(need="heat", no_reading="read_failed: Juniper said hi")
    with pytest.raises(ValidationError):
        PhysiologyNeedV1(need="a promise I made", deficit=0.1)
    with pytest.raises(ValidationError):
        PhysiologyNeedsV1(concern_origins={"a promise I made in a curiosity run (12:00Z)": 1})
    ok = PhysiologyNeedsV1(needs=[PhysiologyNeedV1(need="heat", deficit=0.0, raw=29.5)],
                           concern_origins={"promise:chat_juniper": 1, "event_want:vision.ask": 2, "own_prose": 1})
    assert ok.concern_origins["promise:chat_juniper"] == 1


def test_detail_values_stay_scalar():
    assert set(typing.get_args(DetailValue)) == {float, int, str, bool, type(None)}


def test_file_carries_the_hand_apply_check_and_undo_commands():
    assert "docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1" in SQL
    assert "has_table_privilege('orion_readonly', 'public.physiology_state', 'SELECT')" in SQL
    assert "REVOKE SELECT ON public.physiology_state FROM orion_readonly;" in SQL
