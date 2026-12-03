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


_PRIV_RE = re.compile(
    r"\b(GRANT\s+SELECT|REVOKE\s+(?:ALL|SELECT))\s+ON\s+(?:TABLE\s+)?([^;]+?)\s+(?:TO|FROM)\s+[^;]*?\borion_readonly\b",
    re.I)


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return "\n".join(line.split("--", 1)[0] for line in sql.splitlines())


def readable_by_grant_files(root: Path = REPO) -> set[str]:
    """Relations some repo SQL file leaves readable to orion_readonly, schema-qualified.

    Orion's review of #4316, round 2, Q2: a claim may read a table another file grants (field_dominance_run comes
    from #4238's file), so the check asks every grant file, not just this one. Migrations first, then
    scripts/sql in date order; a later REVOKE removes an earlier GRANT (the blind re-close files do this)."""
    files = sorted(root.glob("services/*/*.sql")) + sorted(root.glob("scripts/sql/*.sql"))
    readable: set[str] = set()
    for f in files:
        for verb, names in _PRIV_RE.findall(_strip_comments(f.read_text(errors="ignore"))):
            for name in names.split(","):
                name = name.strip().strip('"').lower()
                if not re.fullmatch(r"[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)?", name):
                    continue
                name = name if "." in name else f"public.{name}"
                (readable.add if verb.upper().startswith("GRANT") else readable.discard)(name)
    return readable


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
        readable = readable_by_grant_files()
        # orion_readonly's search_path is orion_scope, public: an unqualified name resolves to either.
        missing = {t for t in tables if f"orion_scope.{t}" not in readable and f"public.{t}" not in readable}
        assert not missing, (claim_id, missing)


def test_readable_by_grant_files_follows_revokes_and_other_files(tmp_path):
    (tmp_path / "scripts/sql").mkdir(parents=True)
    (tmp_path / "scripts/sql/2026-01-01_a.sql").write_text(
        "GRANT SELECT ON public.t1, t2 TO orion_readonly;\n-- GRANT SELECT ON public.t9 TO orion_readonly;\n")
    (tmp_path / "scripts/sql/2026-01-02_b.sql").write_text(
        "REVOKE ALL ON public.t2 FROM orion_readonly;\nGRANT SELECT ON orion_scope.t2 TO orion_readonly;\n")
    assert readable_by_grant_files(tmp_path) == {"public.t1", "orion_scope.t2"}


def test_live_repo_view_of_this_grant():
    readable = readable_by_grant_files()
    assert {"public.substrate_attention_self_model", "public.substrate_goal_provenance_streak"} <= readable
    # Granted 11-16, revoked 11-18 in favour of the arm-free view: the order of files must decide.
    assert "public.temporal_self_event" not in readable
    assert "orion_scope.temporal_self_event" in readable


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


def test_compose_passes_the_retention_value_through_from_the_env_file():
    """Orion's review of #4316, round 2, Q2: the pin above reads the service .env. That is the value in force only
    while compose interpolates it (`KEY=${KEY:-default}`). If someone writes a literal number into compose, the pin
    would check a file nothing uses. Fail then, and also fail when compose's own fallback is shorter than 7 days."""
    key = "SUBSTRATE_ATTENTION_SELF_MODEL_LOG_RETENTION_HOURS"
    compose = (REPO / "services/orion-substrate-runtime/docker-compose.yml").read_text()
    lines = [line.strip() for line in compose.splitlines() if key in line and not line.strip().startswith("#")]
    assert lines, f"{key} is no longer set in compose; re-point the retention pin at wherever it moved"
    for line in lines:
        m = re.fullmatch(rf"-\s*{key}=\$\{{{key}:-([0-9.]+)\}}", line)
        assert m, f"compose no longer passes {key} through from the env file: {line!r}; re-point the pin"
        assert float(m.group(1)) >= 7 * 24, line
