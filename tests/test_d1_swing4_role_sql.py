"""Swing 4 role SQL matches the registry, and the last three service writers stop shipping a superuser URL.

The SQL files are hand-applied. They are not applied by this test. The ceiling drops to 1:
only the root .env_example (host-side migration and drift tooling) keeps a superuser URL.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.role_sql import (  # noqa: E402
    SERIAL_BY_TABLE,
    grants_for,
    pg_dsn_env_key,
    render_role_sql,
    sequences_for,
)

REGISTRY = REPO / "config" / "integration" / "postgres_table_writers.yaml"
HOST_REACH = REPO / "config" / "integration" / "host_reach.yaml"

SERVICES = (
    "orion-topic-foundry",
    "orion-sql-writer",
    "orion-hub",
)

DSN_HOST_PORT = {
    "orion-topic-foundry": "orion-athena-sql-db:5432",
    "orion-sql-writer": "orion-athena-sql-db:5432",
    # Hub runs with network_mode: host, so it reaches Postgres on localhost:55432.
    "orion-hub": "127.0.0.1:55432",
}

SETTINGS_FILES = (
    "services/orion-topic-foundry/app/settings.py",
    "services/orion-sql-writer/app/settings.py",
    "services/orion-hub/scripts/reading_reread_backfill.py",
)

# Issue #5489 live pg_depend census: 15 serial/identity sequences owned by orion-sql-writer,
# plus 1 owned by orion-hub.
SQL_WRITER_SEQUENCES = (
    "public.bus_fallback_alert_state_id_seq",
    "public.bus_fallback_log_id_seq",
    "public.closet_env_sample_id_seq",
    "public.dreams_id_seq",
    "public.endogenous_runtime_audit_id_seq",
    "public.energy_bill_actual_id_seq",
    "public.energy_bill_forecast_id_seq",
    "public.energy_cost_accrued_id_seq",
    "public.energy_importer_status_id_seq",
    "public.energy_reconcile_id_seq",
    "public.energy_run_cost_id_seq",
    "public.energy_stakes_snapshot_id_seq",
    "public.energy_usage_interval_id_seq",
    "public.home_cooling_sample_id_seq",
    "public.office_env_sample_id_seq",
    "public.substrate_action_outcomes_id_seq",
)

HUB_SEQUENCES = (
    "public.orion_session_turn_seq_seq",
)

# The optional column list is a registry update_columns grant (test_d1_swing1_role_sql.py tests its exact lines).
GRANT_RE = re.compile(r'^GRANT ([A-Z, ]+?)(?: \("[a-z0-9_]+"(?:, "[a-z0-9_]+")*\))? '
                      r"ON ((?:public|gpu_pool|orion_scope)\.\w+) TO (\w+);$", re.M)
SEQ_RE = re.compile(r"^GRANT USAGE, SELECT ON SEQUENCE (\S+) TO (\w+);$", re.M)


def _reg() -> dict:
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))


def _sql_path(role: str) -> Path:
    return REPO / "scripts" / "sql" / f"2026-12-11_create_role_{role}.sql"


def _code(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("--"))


def _superuser_examples() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "*.env_example"], cwd=REPO, check=True, capture_output=True, text=True,
    )
    return [
        rel for rel in listed.stdout.splitlines()
        if "postgresql://postgres:" in (REPO / rel).read_text(encoding="utf-8")
    ]


def test_each_role_file_equals_the_renderer_and_the_registry() -> None:
    reg = _reg()
    for service in SERVICES:
        entry = reg["services"][service]
        role = entry["role"]
        text = _sql_path(role).read_text(encoding="utf-8")
        assert text == render_role_sql(reg, service)
        assert "D1 swing 4" in text
        assert pg_dsn_env_key(service) in text
        want = grants_for(reg, service)
        got: dict[str, set[str]] = {}
        for privs, table, who in GRANT_RE.findall(_code(text)):
            assert who == role
            got.setdefault(table, set()).update(p.strip() for p in privs.split(","))
        assert got == want
        seqs = SEQ_RE.findall(_code(text))
        assert [name for name, who in seqs] == sequences_for(want)
        assert all(who == role for _name, who in seqs)
        assert entry["current_role"] == role
        assert entry["superuser_dsn"] is False
        assert entry.get("dsn_from_root_env") is not True
        assert entry["dsn_env_keys"] == [pg_dsn_env_key(service)]


def test_topic_foundry_uses_a_new_key_so_the_live_superuser_url_is_not_overwritten() -> None:
    assert pg_dsn_env_key("orion-topic-foundry") == "TOPIC_FOUNDRY_SERVICE_PG_DSN"


def test_the_role_is_limited_and_the_password_is_never_in_the_file() -> None:
    reg = _reg()
    for service in SERVICES:
        role = reg["services"][service]["role"]
        code = _code(_sql_path(role).read_text(encoding="utf-8"))
        assert f"GRANT CONNECT ON DATABASE conjourney TO {role};" in code
        assert "GRANT CREATE" not in code
        assert "ALL PRIVILEGES" not in code
        assert "CREATE TABLE" not in code
        assert "GRANT orion_readonly" not in code
        for flag in ("NOSUPERUSER", "NOCREATEDB", "NOCREATEROLE", "NOBYPASSRLS"):
            assert code.count(flag) == 2
        assert ":'pw'" in code
        assert "PASSWORD '" not in code
        assert "postgresql://postgres:" not in code


def test_issue_5489_sequences_are_granted_on_sql_writer_and_hub() -> None:
    sql_writer = _code(_sql_path("orion_sql_writer").read_text(encoding="utf-8"))
    for seq in SQL_WRITER_SEQUENCES:
        assert f"GRANT USAGE, SELECT ON SEQUENCE {seq} TO orion_sql_writer;" in sql_writer
    hub = _code(_sql_path("orion_hub").read_text(encoding="utf-8"))
    for seq in HUB_SEQUENCES:
        assert f"GRANT USAGE, SELECT ON SEQUENCE {seq} TO orion_hub;" in hub
    # Unattributed serial tables also stay in SERIAL_BY_TABLE for future promotion.
    assert SERIAL_BY_TABLE["public.reference_library_receipt"] == "public.reference_library_receipt_receipt_id_seq"
    assert SERIAL_BY_TABLE["public.substrate_action_ratings"] == "public.substrate_action_ratings_id_seq"


def test_dynamic_and_orm_tables_are_granted() -> None:
    """Tables referenced via settings, YAML manifests, SQLAlchemy ORM, or f-strings
    cannot be seen by the static SQL grant scan; pin them here."""
    reg = _reg()

    tf_grants = grants_for(reg, "orion-topic-foundry")
    for table in ("public.aitown_chat_history_log", "public.chat_history_log", "public.self_knowledge_items"):
        assert tf_grants[table] == {"SELECT"}

    hub_grants = grants_for(reg, "orion-hub")
    for table in (
        "public.chat_stance_belief_log",
        "public.self_knowledge_items",
        "public.substrate_active_node_pressure_projection",
        "public.substrate_episode_summaries",
        "public.substrate_goal_provenance_streak",
        "public.substrate_node_biometrics_projection",
        "public.substrate_node_prediction_error_history",
        "public.substrate_node_signal_history",
        "public.substrate_reverie_chain",
        "public.substrate_reverie_thought",
        "public.grammar_atoms",
        "public.grammar_compactions",
        "public.grammar_edges",
        "public.grammar_projections",
        "public.grammar_temporal_hops",
        "public.grammar_traces",
    ):
        assert hub_grants[table] == {"SELECT"}, table
    assert {"SELECT", "UPDATE"} <= hub_grants["public.vision_motion_story"]

    # Every orion_scope.* view in SCOPED_VIEWS must be readable by orion_hub (plus schema USAGE),
    # or SELF_INQUIRY_GRANTS_SQL and /api/inner-sky/explain fail with permission denied for schema orion_scope.
    from orion.sky_trail.relations import SCOPED_VIEWS

    hub_sql = _code(_sql_path("orion_hub").read_text(encoding="utf-8"))
    assert "GRANT USAGE ON SCHEMA orion_scope TO orion_hub;" in hub_sql
    for view in sorted(SCOPED_VIEWS):
        assert hub_grants[f"orion_scope.{view}"] == {"SELECT"}, view
        assert f"GRANT SELECT ON orion_scope.{view} TO orion_hub;" in hub_sql

    hub_inc = (REPO / "scripts/sql/2026-12-20_grant_orion_hub_scoped_views_act_links_and_budget.sql").read_text(
        encoding="utf-8"
    )
    assert "WAITS FOR JUNIPER'S YES" in hub_inc
    assert "GRANT SELECT ON orion_scope.act_links TO orion_hub;" in hub_inc
    assert "GRANT SELECT ON orion_scope.model_call_budget_event TO orion_hub;" in hub_inc
    assert "GRANT SELECT ON orion_scope.model_call_budget_status TO orion_hub;" in hub_inc
    refusal_inc = _code(
        (REPO / "scripts/sql/2026-12-22_grant_model_call_budget_refusal_services.sql").read_text(encoding="utf-8")
    )
    assert "GRANT SELECT ON orion_scope.model_call_budget_refusal TO orion_hub;" in refusal_inc
    durable_line = "GRANT SELECT, INSERT, UPDATE, DELETE ON public.model_call_budget_refusal TO orion_durable_runs;"
    assert durable_line in refusal_inc
    assert durable_line in _code(_sql_path("orion_durable_runs").read_text(encoding="utf-8"))
    # act_links moved to orion-durable-runs (PR #5583): sql-writer's live grant is revoked, not granted.
    assert not (REPO / "scripts/sql/2026-12-20_grant_orion_sql_writer_act_links.sql").exists()
    sw_rev = (REPO / "scripts/sql/2026-12-21_revoke_orion_sql_writer_act_links.sql").read_text(encoding="utf-8")
    assert "WAITS FOR JUNIPER'S YES" in sw_rev
    assert "REVOKE ALL ON public.act_links FROM orion_sql_writer;" in sw_rev

    sw_bus_del = (REPO / "scripts/sql/2026-12-21_grant_orion_sql_writer_bus_fallback_log_delete.sql").read_text(
        encoding="utf-8"
    )
    assert "WAITS FOR JUNIPER'S YES" in sw_bus_del
    assert "GRANT DELETE ON public.bus_fallback_log TO orion_sql_writer;" in sw_bus_del

    sw_grants = grants_for(reg, "orion-sql-writer")
    assert "DELETE" in sw_grants["public.bus_fallback_log"]
    assert "DELETE" in sw_grants["public.causal_geometry_snapshots"]
    assert "UPDATE" in sw_grants["public.whole_body_structure_hourly"]
    assert "UPDATE" in sw_grants["public.mind_atlas_window"]
    assert "DELETE" in sw_grants["public.vision_motion_story_parts"]
    assert {"DELETE", "SELECT"} <= sw_grants["public.vision_motion_story_part_verdict"]
    assert {"DELETE", "SELECT"} <= sw_grants["public.vision_motion_story_verdict_source"]
    assert {"UPDATE", "SELECT"} <= sw_grants["public.substrate_world_action_episodes"]


def test_env_examples_name_the_role_with_an_empty_password() -> None:
    reg = _reg()
    for service in SERVICES:
        role = reg["services"][service]["role"]
        env = (REPO / "services" / service / ".env_example").read_text(encoding="utf-8")
        line = f"{pg_dsn_env_key(service)}=postgresql://{role}:@{DSN_HOST_PORT[service]}/conjourney"
        assert line in env
        assert "postgresql://postgres:" not in env


def test_compose_stops_shipping_a_superuser_default() -> None:
    tf_ref = "${TOPIC_FOUNDRY_SERVICE_PG_DSN:?set TOPIC_FOUNDRY_SERVICE_PG_DSN in services/orion-topic-foundry/.env}"
    tf = (REPO / "services" / "orion-topic-foundry" / "docker-compose.yml").read_text(encoding="utf-8")
    assert tf.count(f"TOPIC_FOUNDRY_PG_DSN={tf_ref}") >= 2

    sw_ref = "${SQL_WRITER_PG_DSN:?set SQL_WRITER_PG_DSN in services/orion-sql-writer/.env}"
    sw = (REPO / "services" / "orion-sql-writer" / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"DATABASE_URL={sw_ref}" in sw
    assert f"POSTGRES_URI={sw_ref}" in sw

    hub_ref = "${HUB_PG_DSN:?set HUB_PG_DSN in services/orion-hub/.env}"
    hub = (REPO / "services" / "orion-hub" / "docker-compose.yml").read_text(encoding="utf-8")
    for line in (
        f"RECALL_PG_DSN={hub_ref}",
        f"DATABASE_URL={hub_ref}",
        f"POSTGRES_URI={hub_ref}",
        f"SUBSTRATE_FELT_STATE_DATABASE_URL={hub_ref}",
        f"GRAMMAR_ATLAS_POSTGRES_URI={hub_ref}",
        f"SUBSTRATE_CONTROL_PLANE_POSTGRES_URL={hub_ref}",
        f"SUBSTRATE_POLICY_POSTGRES_URL={hub_ref}",
    ):
        assert line in hub

    for service in SERVICES:
        text = (REPO / "services" / service / "docker-compose.yml").read_text(encoding="utf-8")
        assert "postgresql://postgres:" not in text
        assert "${POSTGRES_URI}" not in text


def test_settings_defaults_are_not_the_superuser(monkeypatch) -> None:
    for rel in SETTINGS_FILES:
        text = (REPO / rel).read_text(encoding="utf-8")
        assert "postgresql://postgres:" not in text, rel
    sw = (REPO / "services/orion-sql-writer/app/settings.py").read_text(encoding="utf-8")
    assert "postgresql://orion_sql_writer:@orion-athena-sql-db:5432/conjourney" in sw

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "reading_reread_backfill_swing4_test",
        REPO / "services/orion-hub/scripts/reading_reread_backfill.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k in ("HUB_PG_DSN", "RECALL_PG_DSN", "POSTGRES_URI", "DATABASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HUB_PG_DSN", "postgresql://orion_hub:secret@127.0.0.1:55432/conjourney")
    assert mod.resolve_dsn(None) == "postgresql://orion_hub:secret@127.0.0.1:55432/conjourney"


def test_the_ceiling_is_1_and_only_root_env_example_remains() -> None:
    doc = yaml.safe_load(HOST_REACH.read_text(encoding="utf-8"))
    files = _superuser_examples()
    assert doc["superuser_dsn_ceiling"]["count"] == 1
    assert doc["superuser_dsn_ceiling"]["decided_on"] == "2026-12-03"
    assert files == [".env_example"]
    for service in SERVICES:
        assert f"services/{service}/.env_example" not in files


def test_hub_may_update_only_the_return_columns_of_a_finding_bet() -> None:
    """The clause a run stated is never rewritten: Hub's UPDATE reaches the three returned_* columns, nothing else."""
    code = _code(render_role_sql(_reg(), "orion-hub"))
    assert [line for line in code.splitlines() if " ON public.curiosity_finding_bet " in line] == [
        "GRANT SELECT, INSERT ON public.curiosity_finding_bet TO orion_hub;",
        "REVOKE UPDATE ON public.curiosity_finding_bet FROM orion_hub;",
        'GRANT UPDATE ("returned_at", "returned_prior_ids", "returned_run_id") ON public.curiosity_finding_bet TO orion_hub;',
    ]
