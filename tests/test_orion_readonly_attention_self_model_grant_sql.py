"""Shape pins for scripts/sql/2026-12-02_grant_orion_readonly_attention_self_model.sql (issue #4221).

Orion re-runs the O3 attention claims as orion_readonly. The grant must cover every table those claims read.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SQL = (REPO / "scripts/sql/2026-12-02_grant_orion_readonly_attention_self_model.sql").read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())
INSTRUMENTS = yaml.safe_load((REPO / "orion/sentience_striving_program/instruments.yaml").read_text())


def _granted() -> set[str]:
    return set(re.findall(r"GRANT\s+SELECT\s+ON\s+public\.([a-z_]+)\s+TO\s+orion_readonly;", BODY))


def _claim_sql(claim_id: str) -> str:
    for inst in INSTRUMENTS["instruments"]:
        for claim in inst.get("claims") or []:
            if claim.get("id") == claim_id:
                return claim["sql"]
    raise AssertionError(f"claim {claim_id} not in instruments.yaml")


def test_both_tables_are_granted_select_only():
    assert _granted() == {"substrate_attention_self_model", "substrate_goal_provenance_streak"}
    assert not re.search(r"GRANT\s+(ALL|INSERT|UPDATE|DELETE|TRUNCATE)", BODY, re.I)
    assert "REVOKE" not in BODY.upper()


def test_the_file_is_one_transaction():
    assert BODY.strip().startswith("BEGIN;") and BODY.strip().endswith("COMMIT;")


def test_every_table_the_o3_attention_claims_read_is_granted():
    """The done-check of #4221: narrative_diversity and branch_coverage run unchanged as orion_readonly."""
    for claim_id in ("narrative_diversity", "branch_coverage"):
        tables = set(re.findall(r"\b(?:FROM|JOIN)\s+([a-z_]+)", _claim_sql(claim_id), re.I))
        assert tables, claim_id
        assert tables <= _granted(), (claim_id, tables - _granted())


def test_goal_provenance_storage_table_is_granted():
    inst = next(i for i in INSTRUMENTS["instruments"] if i["id"] == "goal_provenance")
    assert inst["storage"]["table"] in _granted()


def test_the_granted_self_model_json_carries_no_experiment_arm():
    """The grant exposes all of self_model_json. The blind-arm rule (2026-11-18 file, #4238) says
    orion_readonly never reads an arm. If the schema gains an arm-like field, this grant must become a view."""
    from orion.schemas.attention_self_model import AttentionSelfModelV1

    blind = re.compile(r"(^|_)(arm|arms|holdback|treated|treatment|control_arm|propensit)", re.I)
    leaks = [name for name in AttentionSelfModelV1.model_fields if blind.search(name)]
    assert not leaks, leaks


def test_claim_windows_fit_inside_the_self_model_retention():
    """Orion's review of #4316, Q1: the claim window and the table's retention are both 7 days. If retention
    shrinks, the counts fall with it and still read as behaviour. Fail when any sql claim on this table asks for
    more days than retention keeps. Reads the service .env when present (live value), else .env_example (CI)."""
    from orion.sentience_striving_program.instruments import load_manifest, resolve_retention_hours

    checked = 0
    for inst in load_manifest()["instruments"]:
        if inst.storage.table != "substrate_attention_self_model":
            continue
        hours, source = resolve_retention_hours(inst)
        assert hours is not None, f"no retention value for {inst.id} ({source})"
        for claim in inst.claims:
            for days in re.findall(r"interval\s+'(\d+)\s+days?'", claim.sql or "", re.I):
                assert int(days) * 24 <= hours, (claim.id, f"window {days} d > retention {hours} h from {source}")
                checked += 1
    assert checked >= 2
