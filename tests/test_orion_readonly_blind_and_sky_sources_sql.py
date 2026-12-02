"""Shape pins for scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql and its live gate
(issues #4190, #4085, #4123)."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))
EXPERIMENT_TABLES = ("dream_hypothesis", "dream_cycle", "prediction_intervention", "substrate_world_action_episodes",
                     "curiosity_offer_decisions", "substrate_signal_control_cells")


def _view(name: str) -> str:
    m = re.search(rf"CREATE OR REPLACE VIEW orion_scope\.{name} AS\s+SELECT (.+?)\s+FROM public\.{name};", BODY, re.S)
    assert m, name
    return m.group(1)


def _gate():
    spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts/check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_one_transaction_and_the_default_privilege_is_removed():
    assert BODY.strip().startswith("BEGIN;") and BODY.strip().endswith("COMMIT;")
    assert "ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public REVOKE SELECT ON TABLES FROM orion_readonly;" in BODY


def test_experiment_tables_are_revoked_and_never_granted_whole():
    for t in EXPERIMENT_TABLES:
        assert f"REVOKE ALL ON public.{t} FROM orion_readonly;" in BODY
        assert not re.search(rf"GRANT\s+SELECT\s+ON\s+public\.{t}\b", BODY)
    assert "temporal_self_event" not in BODY


def test_views_leave_the_arm_out():
    for name in ("personality_evidence", "attention_loop_outcome", "dream_day"):
        cols = [c.strip() for c in _view(name).split(",")]
        assert "arm" not in cols and "*" not in cols, name
        assert f"GRANT SELECT ON orion_scope.{name} TO orion_readonly;" in BODY
        assert f"REVOKE ALL ON public.{name} FROM orion_readonly;" in BODY
    assert "material" not in _view("dream_day")
    assert "features_at_close - 'arm' AS features_at_close" in _view("attention_loop_outcome")
    # A view without arm still leaked it (settlement_state); these two get no view at all.
    for name in ("prediction_intervention", "substrate_world_action_episodes"):
        assert f"DROP VIEW IF EXISTS orion_scope.{name};" in BODY
        assert f"VIEW orion_scope.{name} AS" not in BODY


def test_the_town_hold_plan_and_the_nested_curiosity_arm_are_closed():
    """#4278, #4302."""
    assert "REVOKE ALL ON public.prediction_experiment FROM orion_readonly;" in BODY
    assert "(meta - 'arm') #- '{choice_situation,curiosity_arm}' AS meta" in _view("personality_evidence")
    mig = (ROOT / "services/orion-sql-db/manual_migration_prediction_v1.sql").read_text()
    grants = " ".join(_gate().granted_relations(mig))
    assert "prediction_experiment" not in grants and "prediction_intervention" not in grants


def test_no_grant_anywhere_opens_an_experiment_table():
    named = _gate().named_anywhere()
    for t in (*EXPERIMENT_TABLES, "prediction_experiment"):
        assert f"public.{t}" not in named, t


def test_gate_reads_every_grant_in_the_file():
    rels = _gate().granted_relations(SQL)
    assert "public.orion_metacog" in rels and "orion_scope.dream_day" in rels
    ws = _gate().granted_relations((ROOT / "scripts/sql/2026-12-02_grant_orion_readonly_working_set.sql").read_text())
    assert "public.journal_entries" in ws and len(ws) == 17


def test_the_sweep_finds_a_nested_or_renamed_arm_key_and_keeps_the_allowed_ones():
    g = _gate()
    cols = [("public.t", "doc", "created_at", "table"), ("orion_scope.u", "j", "", "view"),
            ("public.prediction_reachable_forecast", "fit", "", "table")]
    script = g.sweep_script(cols)
    assert "\\echo @@0" in script and "now() - interval '1 day'" in script and "TABLESAMPLE SYSTEM (1)" in script
    assert "FROM orion_scope.u LIMIT 2000" in script and "\\if :ERROR" in script
    assert "interval" not in g.sweep_script(cols, full=True)
    # The SQL regex is POSIX ARE; Python's re reads this pattern the same way.
    rx = re.compile(g.KEY_RE)
    doc = ('{"choice_situation": {"curiosity_arm": "value_order"}, "design": {"arms": ["on"]}, "alarm": 1, '
           '"warm": 2, "payload": "{\\"arm\\": \\"control\\"}"}')
    assert sorted(m.group(1) for m in rx.finditer(doc)) == ["arm", "arms", "curiosity_arm"]
    # Section 1 failed (its error went to stderr, which is not read): it is unswept, never a pass.
    out = "@@0\ncuriosity_arm|3\n@@end 0 ok\n@@1\n@@end 1 err\n@@2\narm|17\n@@end 2 ok\n"
    found, unswept = g.parse_sweep(out, cols)
    assert found == ["public.t.doc key curiosity_arm (3 rows)"] and unswept == ["orion_scope.u.j"]
    # A section with no end marker (psql died) is unswept too.
    assert g.parse_sweep("@@0\n", cols)[1] == ["public.t.doc", "orion_scope.u.j", "public.prediction_reachable_forecast.fit"]


def test_the_grant_parser_stops_at_each_statement_and_skips_comments():
    g = _gate()
    sql = ("GRANT SELECT ON a, b TO writer;\nGRANT SELECT ON c TO orion_readonly;\n"
           "/* GRANT SELECT ON d TO orion_readonly; */\n-- GRANT SELECT ON e TO orion_readonly;\n"
           "GRANT SELECT ON TABLE orion_scope.f, g TO orion_readonly, other;")
    assert g.granted_relations(sql) == ["public.c", "orion_scope.f", "public.g"]


def _fake(arm_cols, default="0", readable=(), sweep="@@0\n@@end 0 ok\n"):
    def read(q: str) -> list[str]:
        if "has_column_privilege('orion_readonly', format" in q:
            return list(arm_cols)
        if "'json'::regtype" in q:
            return ["public.t|doc|created_at|table"]
        if "pg_default_acl" in q:
            return [default]
        return list(readable)
    return read, (lambda _s: sweep)


def _all_granted():
    g = _gate()
    return {r for f in g.GRANT_FILES for r in g.granted_relations(f.read_text())}


def test_gate_passes_when_all_clear(capsys):
    g = _gate()
    rel = _all_granted()
    read, run = _fake([], readable=sorted(rel))
    assert g.main([], read, run, named=rel, host_runs_sql_db=lambda: True) == 0
    assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "ok"


def test_gate_skips_only_where_no_sql_db_should_run(capsys):
    g = _gate()
    assert g.main(["--line"], *_fake([]), named=set(), host_runs_sql_db=lambda: False) == 0
    assert capsys.readouterr().out.strip() == "skipped reason=no_sql_db_on_this_host"


def test_gate_fails_on_each_kind_of_problem(capsys):
    g = _gate()
    rel = _all_granted()
    cases = {
        "arm_column": _fake(["public.dream_hypothesis.arm"], readable=sorted(rel)),
        "arm_key": _fake([], readable=sorted(rel), sweep="@@0\narms|1\n@@end 0 ok\n"),
        "default_grant": _fake([], default="1", readable=sorted(rel)),
        "grant_missing": _fake([], readable=sorted(rel - {"public.orion_metacog"})),
        "unnamed_grant": _fake([], readable=sorted(rel | {"public.secret_table"})),
        "unswept": _fake([], readable=sorted(rel), sweep="@@0\n@@end 0 err\n"),
    }
    for kind, (read, run) in cases.items():
        assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1, kind
        assert f"failed reason={kind}" in capsys.readouterr().out, kind
