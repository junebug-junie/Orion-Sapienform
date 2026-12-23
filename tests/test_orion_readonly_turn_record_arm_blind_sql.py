"""Shape pins for scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql (issue #4958)."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))

COCKPIT_COLS = (
    "correlation_id", "seq", "ts", "stage", "visor_line", "status", "summary", "raw", "producer", "created_at",
)
HARNESS_COLS = (
    "correlation_id", "created_at", "updated_at", "run_artifact", "verdict_molecule", "outcome_molecule",
    "closure", "workflow", "chat_correlation_id",
)
STRIPPED = {
    "cockpit_turn_sighting": ("summary", "raw"),
    "harness_turn_trace": ("run_artifact", "verdict_molecule", "outcome_molecule", "closure"),
}


def _view(name: str) -> str:
    m = re.search(rf"CREATE OR REPLACE VIEW orion_scope\.{name} AS\s+SELECT (.+?)\s+FROM public\.{name};", BODY, re.S)
    assert m, name
    return m.group(1)


def _cols(select: str) -> list[str]:
    out = []
    for part in select.split(","):
        part = part.strip()
        out.append(part.split()[-1])
    return out


def _gate():
    spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts/check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_one_transaction_revokes_the_tables_and_grants_the_views():
    assert BODY.strip().startswith("BEGIN;") and BODY.strip().endswith("COMMIT;")
    for name in ("cockpit_turn_sighting", "harness_turn_trace"):
        assert f"REVOKE ALL ON public.{name} FROM orion_readonly;" in BODY
        assert f"GRANT SELECT ON orion_scope.{name} TO orion_readonly;" in BODY
        assert not re.search(rf"GRANT\s+SELECT\s+ON\s+public\.{name}\b", BODY)


def test_every_json_column_is_stripped_and_the_column_list_matches_the_table():
    assert _cols(_view("cockpit_turn_sighting")) == list(COCKPIT_COLS)
    assert _cols(_view("harness_turn_trace")) == list(HARNESS_COLS)
    for name, cols in STRIPPED.items():
        select = _view(name)
        for col in cols:
            assert f"orion_scope.strip_arm_keys({col}) AS {col}" in select
    cockpit = (ROOT / "services/orion-sql-writer/app/models/cockpit_turn_sighting.py").read_text()
    harness = (ROOT / "services/orion-sql-writer/app/models/harness_turn_trace.py").read_text()
    for col in COCKPIT_COLS:
        assert f"{col} = Column(" in cockpit
    for col in HARNESS_COLS:
        assert f"{col} = Column(" in harness


def test_later_revoke_wins_over_the_older_grants():
    spec = importlib.util.spec_from_file_location(
        "grant_files", ROOT / "tests/test_orion_readonly_attention_self_model_grant_sql.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    readable = mod.readable_by_grant_files()
    assert "public.cockpit_turn_sighting" not in readable
    assert "public.harness_turn_trace" not in readable
    assert "orion_scope.cockpit_turn_sighting" in readable
    assert "orion_scope.harness_turn_trace" in readable


def test_the_sweep_treats_the_views_as_transcripts_and_a_heavy_view_does_not_tablesample():
    g = _gate()
    for col in (
        "orion_scope.cockpit_turn_sighting.raw",
        "orion_scope.harness_turn_trace.run_artifact",
        "orion_scope.harness_turn_trace.outcome_molecule",
        "public.harness_turn_trace.outcome_molecule",
        "public.orion_turn_step.step",
    ):
        assert col in g.TRANSCRIPT_COLUMNS
    for col in (
        "public.cockpit_turn_sighting.summary",
        "orion_scope.cockpit_turn_sighting.summary",
        "public.harness_turn_trace.verdict_molecule",
        "orion_scope.harness_turn_trace.verdict_molecule",
        "public.harness_turn_trace.closure",
        "orion_scope.harness_turn_trace.closure",
        "public.orion_day_letter.material",
        "public.orion_session_turn.meta",
    ):
        assert col not in g.TRANSCRIPT_COLUMNS
    summary = g.section_sql(("public.cockpit_turn_sighting", "summary", "created_at", "table"))
    assert g.KEY_RE_STRUCTURAL not in summary
    sql = g.section_sql(("orion_scope.cockpit_turn_sighting", "raw", "created_at", "view", "heavy"))
    assert g.KEY_RE_STRUCTURAL in sql
    assert "TABLESAMPLE" not in sql and "LIMIT 300" in sql
    table = g.section_sql(("public.cockpit_turn_sighting", "raw", "created_at", "table", "heavy"))
    assert "TABLESAMPLE SYSTEM (1)" in table
    assert "pg_rewrite" in g.JSON_COLS_SQL and "pg_total_relation_size(base.oid)" in g.JSON_COLS_SQL
    assert any(p.name == "2026-12-11_blind_turn_record_arm_keys.sql" for p in g.GRANT_FILES)
    assert "2026-12-11_blind_turn_record_arm_keys.sql" not in g.APPLY
    assert "docker exec" not in g.APPLY_NOTE and "4958" in g.APPLY_NOTE
    # Live pg_get_viewdef prints strip_arm_keys(relation.column), not strip_arm_keys(column).
    assert r"([A-Za-z_][A-Za-z0-9_]*\.)*" in g.VIEW_STRIP_SQL
    qualified = re.compile(r"strip_arm_keys\s*\(\s*(?:[A-Za-z_][A-Za-z0-9_]*\.)*meta\s*\)")
    assert qualified.search("strip_arm_keys(personality_evidence.meta)")
    assert qualified.search("orion_scope.strip_arm_keys(meta)")
    assert not qualified.search("strip_arm_keys(other)")


def _keys_in_python(pattern: str, doc) -> list[str]:
    return [m.group(1) for m in re.finditer(pattern, json.dumps(doc))]


def _keys_in_postgres(pattern: str, doc) -> list[str]:
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        # The blind-guard workflow runs this file and has a database. A skip there would hide the Postgres half.
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    import psycopg2

    with psycopg2.connect(uri) as conn, conn.cursor() as cur:
        cur.execute("SELECT m[1] FROM regexp_matches(%s::jsonb::text, %s, 'g') m", (json.dumps(doc), pattern))
        return [r[0] for r in cur.fetchall()]


def _swept_with(g, rel: str, col: str) -> str:
    """The pattern this column is really swept with."""
    return re.search(r"regexp_matches\(s\.t, '(.*)', 'g'\)", g.section_sql((rel, col, "", "table"))).group(1)


@pytest.mark.parametrize("keys_in", [_keys_in_python, _keys_in_postgres])
def test_a_quoted_arm_in_orions_own_text_passes_and_a_real_key_still_fails(keys_in):
    """Issue #5192: the gate went red now and then because Orion had quoted source code or the gate itself."""
    g = _gate()
    quoted = {"type": "user", "content": 'the code says {"arm": "control"}'}
    for rel, col in (("public.orion_turn_step", "step"), ("public.orion_day_letter", "material"),
                     ("public.orion_session_turn", "meta")):
        rx = _swept_with(g, rel, col)
        assert keys_in(rx, quoted) == [], (rel, col)
        assert keys_in(rx, {"content": {"arm": "control"}}) == ["arm"], (rel, col)
    assert keys_in(_swept_with(g, "public.t", "doc"), quoted) == ["arm"], "every other column stays strict"


@pytest.mark.parametrize("keys_in", [_keys_in_python, _keys_in_postgres])
def test_mixed_records_ignore_prose_but_not_an_arm_stored_as_json_text(keys_in):
    """Issue #5192: these columns hold program-written records too, so a label kept as JSON text must still fail."""
    g = _gate()
    assert len(g.STORED_JSON_COLUMNS) == 6 and not g.STORED_JSON_COLUMNS & g.TRANSCRIPT_COLUMNS
    arm = {"x": "caf\xe9", "arm": "control"}
    for name in sorted(g.STORED_JSON_COLUMNS):
        rx = _swept_with(g, *name.rsplit(".", 1))
        assert keys_in(rx, {"finding_text": 'each pair has `"arm": "dream"` on it', "n": [1]}) == []
        assert keys_in(rx, {"steps": [{"text": 'it tolerates ("arm": "self_inquiry")'}, {"alarm": 1}]}) == []
        assert keys_in(rx, {"a": arm}) == ["arm"]
        for text in (json.dumps(arm), json.dumps(arm, indent=2), "\n\t\f " + json.dumps(arm),
                     json.dumps({"b": json.dumps(arm)})):
            assert keys_in(rx, {"a": text}) == ["arm"], text
        assert keys_in(rx, {"a": "prose", "b": json.dumps([{"curiosity_arm": "on"}])}) == ["curiosity_arm"]


def test_the_bus_tract_grant_is_written_down_and_checked_forward():
    """Issue #4918: the grant was live with no file naming it."""
    g = _gate()
    path = ROOT / "scripts/sql/2026-12-16_grant_orion_readonly_bus_tract.sql"
    assert g.granted_relations(path.read_text()) == ["public.bus_tract"]
    assert path in g.GRANT_FILES


def test_a_regranted_public_table_fails_the_gate_without_a_content_sample():
    g = _gate()
    views = {"orion_scope.cockpit_turn_sighting", "orion_scope.harness_turn_trace"}
    granted = {r for f in g.GRANT_FILES for r in g.granted_relations(f.read_text())}
    readable = sorted(granted | {"public.cockpit_turn_sighting"})

    def read(q: str) -> list[str]:
        if "#statement_timeout" in q:
            return ["statement_timeout=5min"]
        if "#hidden" in q or "#uncovered" in q or "#scope_ungranted" in q or "#targetlist" in q:
            return []
        if "pg_get_viewdef" in q:
            return []
        if "has_column_privilege('orion_readonly', format" in q or "'json'::regtype" in q:
            return []
        if "pg_default_acl" in q:
            return ["0"]
        return readable

    found = g.problems(read, lambda _s, full=False: (True, ["#rows|0"]), named=granted | views)
    assert any(kind == "table_reopened" and "public.cockpit_turn_sighting" in text for kind, text in found)
    assert not any(kind == "view_unstripped" for kind, _ in found)


def test_a_live_view_that_skips_strip_fails_and_does_not_lead_while_arm_keys_remain():
    g = _gate()
    granted = {r for f in g.GRANT_FILES for r in g.granted_relations(f.read_text())}

    def read(q: str) -> list[str]:
        if "#statement_timeout" in q:
            return ["statement_timeout=5min"]
        if "#hidden" in q or "#uncovered" in q or "#scope_ungranted" in q or "#targetlist" in q:
            return []
        if "pg_get_viewdef" in q:
            return ["orion_scope.harness_turn_trace.run_artifact"]
        if "'json'::regtype" in q:
            return ["public.harness_turn_trace|run_artifact|created_at|table"]
        if "has_column_privilege('orion_readonly', format" in q:
            return []
        if "pg_default_acl" in q:
            return ["0"]
        return sorted(granted)

    found = g.problems(read, lambda _s, full=False: (True, ["#rows|1", "arm|2"]), named=granted)
    kinds = [kind for kind, _ in found]
    assert "view_unstripped" in kinds
    assert kinds.index("arm_key") < kinds.index("view_unstripped")


def test_a_red_run_does_not_hand_out_the_turn_record_revoke(capsys):
    g = _gate()
    granted = {r for f in g.GRANT_FILES for r in g.granted_relations(f.read_text())}

    def read(q: str) -> list[str]:
        if "#statement_timeout" in q:
            return ["statement_timeout=5min"]
        if "#hidden" in q or "#uncovered" in q or "#scope_ungranted" in q or "#targetlist" in q:
            return []
        if "pg_get_viewdef" in q or "'json'::regtype" in q:
            return []
        if "has_column_privilege('orion_readonly', format" in q:
            return ["public.dream_hypothesis.arm"]
        if "pg_default_acl" in q:
            return ["0"]
        return sorted(granted)

    assert g.main([], read, lambda _s, full=False: (True, ["#rows|0"]), named=granted) == 1
    out = capsys.readouterr().out
    for line in out.splitlines():
        if "docker exec" in line:
            assert "2026-12-11_blind_turn_record_arm_keys.sql" not in line
    assert "Issue #4958" in out


def test_a_reopened_public_table_fails_the_self_inquiry_check_and_a_view_alone_passes():
    from orion.curiosity.self_inquiry import SELF_INQUIRY_GRANTS_SQL

    check = SELF_INQUIRY_GRANTS_SQL.replace("$2::text[]", "ARRAY['zz_blind_probe']::text[]").replace(
        "$1", "'orion_readonly'")
    script = f"""
BEGIN;
CREATE TABLE public.zz_blind_probe (n int);
GRANT SELECT ON public.zz_blind_probe TO orion_readonly;
SELECT 'public_only_missing' FROM ({check}) q;
CREATE VIEW orion_scope.zz_blind_probe AS SELECT n FROM public.zz_blind_probe;
GRANT SELECT ON orion_scope.zz_blind_probe TO orion_readonly;
SELECT 'reopened_missing' FROM ({check}) q;
REVOKE ALL ON public.zz_blind_probe FROM orion_readonly;
SELECT 'view_only_missing' FROM ({check}) q;
ROLLBACK;
"""
    run = subprocess.run(
        ["docker", "exec", "-u", "postgres", "-i", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney",
         "-q", "-v", "ON_ERROR_STOP=1", "-At"],
        input=script, capture_output=True, text=True, timeout=60)
    if run.returncode != 0 and "No such container" in (run.stderr + run.stdout):
        pytest.skip("no live sql database")
    if run.returncode != 0 and "Cannot connect" in (run.stderr + run.stdout):
        pytest.skip("no live sql database")
    assert run.returncode == 0, run.stderr
    lines = [line for line in run.stdout.splitlines() if line.strip()]
    assert lines == ["reopened_missing"], lines


def test_a_later_add_column_must_be_on_the_view():
    added = re.compile(r"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:public\.)?(\w+)\s+ADD\s+COLUMN(?:\s+IF\s+NOT\s+EXISTS)?\s+(\w+)", re.I)
    found: dict[str, set[str]] = {"cockpit_turn_sighting": set(), "harness_turn_trace": set()}
    for path in (ROOT / "services/orion-sql-db").glob("*.sql"):
        for table, col in added.findall(path.read_text(errors="ignore")):
            if table in found:
                found[table].add(col)
    assert found["harness_turn_trace"] == {"workflow", "chat_correlation_id"}
    assert found["harness_turn_trace"] <= set(_cols(_view("harness_turn_trace")))
    for col in found["cockpit_turn_sighting"]:
        assert col in _cols(_view("cockpit_turn_sighting"))
