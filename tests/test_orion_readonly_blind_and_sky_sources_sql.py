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
    assert "meta - 'arm' AS meta" in _view("personality_evidence")
    assert "features_at_close - 'arm' AS features_at_close" in _view("attention_loop_outcome")
    # A view without arm still leaked it (settlement_state); these two get no view at all.
    for name in ("prediction_intervention", "substrate_world_action_episodes"):
        assert f"DROP VIEW IF EXISTS orion_scope.{name};" in BODY
        assert f"VIEW orion_scope.{name} AS" not in BODY


def test_gate_reads_every_grant_in_the_file():
    rels = _gate().granted_relations(SQL)
    assert "public.orion_metacog" in rels and "orion_scope.dream_day" in rels
    assert not any(r.split(".")[1] in EXPERIMENT_TABLES and r.startswith("public.") for r in rels)


def _fake(arms: list[str], default: str, flags: str):
    def read(q: str) -> list[str]:
        if "has_column_privilege" in q:
            return arms
        if "pg_default_acl" in q:
            return [default]
        return [flags]
    return read


def test_gate_passes_when_all_clear(capsys):
    g = _gate()
    n = len(g.granted_relations(SQL))
    assert g.main(_fake([], "0", "|".join(["t"] * n))) == 0


def test_gate_fails_on_a_readable_arm_a_default_grant_or_a_missing_grant(capsys):
    g = _gate()
    n = len(g.granted_relations(SQL))
    assert g.main(_fake(["public.dream_hypothesis.arm"], "0", "|".join(["t"] * n))) == 1
    assert g.main(_fake([], "1", "|".join(["t"] * n))) == 1
    assert g.main(_fake([], "0", "|".join(["f"] + ["t"] * (n - 1)))) == 1
    out = capsys.readouterr().out
    assert "public.dream_hypothesis.arm" in out and "default privilege" in out and "cannot read" in out
