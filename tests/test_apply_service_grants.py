"""What a pull may grant to a service login, and what it may not (Juniper, 2026-12-23). No database."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import apply_service_grants as g  # noqa: E402
from check_service_role_ready import Missing  # noqa: E402


@pytest.mark.parametrize("item, sql", [
    (Missing("table", "public.t", "SELECT"), "GRANT SELECT ON public.t TO orion_hub;"),
    (Missing("table", "gpu_pool.t", "DELETE"), "GRANT DELETE ON gpu_pool.t TO orion_hub;"),
    (Missing("column", "public.t", "UPDATE", column="used_at"), 'GRANT UPDATE ("used_at") ON public.t TO orion_hub;'),
    (Missing("schema", "orion_scope", "USAGE"), "GRANT USAGE ON SCHEMA orion_scope TO orion_hub;"),
    (Missing("sequence", "public.t_id_seq", "USAGE"), "GRANT USAGE, SELECT ON SEQUENCE public.t_id_seq TO orion_hub;"),
])
def test_ordinary_rights_are_granted(item, sql):
    assert g.grant_statement(item, "orion_hub") == (sql, "")


@pytest.mark.parametrize("item, role", [
    (Missing("table", "public.t", "SELECT"), "orion_readonly"),
    (Missing("table", "public.t", "SELECT"), "postgres"),
    (Missing("table", "public.t", "SELECT"), "orion_hub; DROP TABLE t"),
    (Missing("table", "public.t", "TRUNCATE"), "orion_hub"),
    (Missing("table", "public.t", "ALL"), "orion_hub"),
    (Missing("table", "public.t", "SELECT", present=False), "orion_hub"),
    (Missing("table", "pg_catalog.pg_authid", "SELECT"), "orion_hub"),
    (Missing("table", "public.t TO public; --", "SELECT"), "orion_hub"),
    (Missing("column", "public.t", "UPDATE", present=False, column="gone"), "orion_hub"),
    (Missing("column", "public.t", "SELECT", column="a"), "orion_hub"),
    (Missing("column", "public.t", "UPDATE", column='a") ON public.t TO public; --'), "orion_hub"),
    (Missing("column", "public.t", "UPDATE"), "orion_hub"),
    (Missing("schema", "secret", "USAGE"), "orion_hub"),
    (Missing("member", "orion_readonly", "MEMBER"), "orion_prediction"),
])
def test_everything_else_is_left_for_a_person(item, role):
    sql, why = g.grant_statement(item, role)
    assert sql == "" and why


def test_a_service_that_logs_in_as_orion_readonly_is_not_touched(tmp_path):
    """orion-harness-governor does. Even with a role file on disk, nothing connects."""
    (tmp_path / g.REGISTRY).parent.mkdir(parents=True)
    (tmp_path / g.REGISTRY).write_text("services: {orion-x: {current_role: orion_readonly, reads: [public.t]}}")
    (tmp_path / "scripts/sql").mkdir(parents=True)
    (tmp_path / "scripts/sql/1_create_role_orion_readonly.sql").write_text("")

    def connect():
        raise AssertionError("connected")
    assert g.run(["orion-x", "orion-unknown"], repo=tmp_path, env={}, connect_fn=connect) == "ok services=0"


def test_the_kill_switch(tmp_path):
    assert g.run(["orion-hub"], repo=tmp_path, env={g.KILL_SWITCH: "0"}).startswith("skipped reason=disabled")


def test_the_real_registry_never_leads_to_orion_readonly():
    """A dry look at every service: the only roles this step would ever grant to."""
    import yaml
    reg = yaml.safe_load((REPO / g.REGISTRY).read_text())
    roles = {str((e or {}).get("current_role") or "") for e in reg["services"].values()}
    allowed = {r for r in roles if g.role_sql_files(REPO, r) and r not in g.NEVER}
    assert "orion_readonly" in roles and "orion_readonly" not in allowed and len(allowed) > 10
    assert all(g.ROLE.match(r) for r in allowed)


@pytest.mark.parametrize("files, want", [
    (["GRANT SELECT ON public.a, b TO orion_readonly;"], {("public.a", ""), ("public.b", "")}),
    (["GRANT SELECT (x, y) ON TABLE public.a TO orion_other, orion_readonly;"], {("public.a", "x"), ("public.a", "y")}),
    (["-- GRANT SELECT ON a TO orion_readonly;\nGRANT SELECT ON b TO orion_hub;"], set()),
    (["GRANT SELECT ON a TO orion_readonly;", "REVOKE SELECT ON a FROM orion_readonly;"], set()),
    (["GRANT SELECT ON a TO orion_readonly;", "REVOKE SELECT ON a FROM orion_hub;"], {("public.a", "")}),
    (["GRANT SELECT (x, y) ON a TO orion_readonly;", "REVOKE SELECT (x) ON a FROM orion_readonly;"], {("public.a", "y")}),
    (["GRANT SELECT ON a TO orion_readonly;", "REVOKE SELECT (x) ON a FROM orion_readonly;"], {("public.a", "")}),
    (["GRANT SELECT ON a, gpu_pool.b TO orion_readonly;", "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM orion_readonly;"],
     {("gpu_pool.b", "")}),
    (["GRANT SELECT ON a TO orion_readonly;", "REVOKE INSERT, UPDATE ON a FROM orion_readonly;"], {("public.a", "")}),
    (["GRANT SELECT ON a TO orion_readonly;", "REVOKE ALL PRIVILEGES ON a FROM orion_readonly CASCADE;"], set()),
    (["REVOKE ALL ON a FROM orion_readonly;", "GRANT SELECT (x) ON a TO orion_readonly;"], {("public.a", "x")}),
])
def test_readonly_expected(files, want):
    assert set(g.readonly_expected([(str(i), t) for i, t in enumerate(files)])) == want
