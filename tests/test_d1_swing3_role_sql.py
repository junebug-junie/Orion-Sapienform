"""Swing 3 role SQL matches the registry, and fourteen writers stop shipping a superuser URL.

The SQL files are hand-applied. They are not applied by this test.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.postgres.role_ready import role_sql_files  # noqa: E402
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
    "orion-attention-runtime",
    "orion-cortex-exec",
    "orion-cortex-orch",
    "orion-dream",
    "orion-field-digester",
    "orion-graph-compression",
    "orion-graphiti-adapter",
    "orion-memory-crystallizer",
    "orion-mind",
    "orion-recall",
    "orion-social-memory",
    "orion-substrate-runtime",
    "orion-substrate-telemetry",
    "orion-thought",
)

COMPOSE_LINE = {
    "orion-attention-runtime": "POSTGRES_URI=${ATTENTION_RUNTIME_PG_DSN}",
    "orion-cortex-exec": "POSTGRES_URI: ${CORTEX_EXEC_PG_DSN:?set CORTEX_EXEC_PG_DSN in services/orion-cortex-exec/.env}",
    "orion-cortex-orch": "SUBSTRATE_CONTROL_PLANE_POSTGRES_URL: ${CORTEX_ORCH_PG_DSN}",
    "orion-dream": "POSTGRES_URI=${DREAM_PG_DSN}",
    "orion-field-digester": "FIELD_DIGESTER_PG_DSN=${FIELD_DIGESTER_PG_DSN}",
    "orion-graph-compression": "POSTGRES_URI=${GRAPH_COMPRESSION_PG_DSN}",
    "orion-graphiti-adapter": "POSTGRES_URI=${GRAPHITI_ADAPTER_PG_DSN}",
    "orion-memory-crystallizer": "POSTGRES_URI=${MEMORY_CRYSTALLIZER_PG_DSN}",
    "orion-mind": "PRIME_ATTENTION_SCHEMA_PG_DSN: ${MIND_PG_DSN}",
    "orion-recall": "RECALL_PG_DSN=${RECALL_SERVICE_PG_DSN}",
    "orion-social-memory": "DATABASE_URL: ${SOCIAL_MEMORY_PG_DSN}",
    "orion-substrate-runtime": "POSTGRES_URI=${SUBSTRATE_RUNTIME_PG_DSN}",
    "orion-substrate-telemetry": "POSTGRES_URI=${SUBSTRATE_TELEMETRY_PG_DSN}",
    "orion-thought": "POSTGRES_URI=${THOUGHT_PG_DSN}",
}

SETTINGS_FILES = (
    "services/orion-cortex-exec/app/settings.py",
    "services/orion-dream/app/settings.py",
    "services/orion-graph-compression/app/settings.py",
    "services/orion-recall/app/settings.py",
    "services/orion-social-memory/app/settings.py",
    "services/orion-substrate-telemetry/app/settings.py",
    "services/orion-thought/app/store.py",
)

GRANT_RE = re.compile(r"^GRANT ([A-Z, ]+) ON ((?:public|gpu_pool|orion_scope)\.\w+) TO (\w+);$", re.M)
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
        assert "D1 swing 3" in text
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


def test_cortex_exec_never_reads_the_blinded_experiment_arm() -> None:
    """It builds Orion's prompts, so it reads their record through the view that leaves the arm out (PR #5856)."""
    grants = grants_for(_reg(), "orion-cortex-exec")
    assert grants["orion_scope.temporal_self_event"] == {"SELECT"} and "public.temporal_self_event" not in grants


def test_recall_uses_a_new_key_so_the_live_superuser_url_is_not_overwritten() -> None:
    assert pg_dsn_env_key("orion-recall") == "RECALL_SERVICE_PG_DSN"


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


def test_crystallizer_can_read_the_schema_fingerprint() -> None:
    reads = _reg()["services"]["orion-memory-crystallizer"]["reads"]
    assert "public.orion_schema_fingerprints" in reads


def test_cortex_exec_reads_every_felt_state_lane_table() -> None:
    """Issue #5539: every table in felt_state_reader._LANES must be granted SELECT to orion_cortex_exec."""
    from orion.substrate.felt_state_reader import _LANES

    grants = grants_for(_reg(), "orion-cortex-exec")
    lane_tables = sorted({f"public.{lane.table}" for lane in _LANES})
    for table in lane_tables:
        assert "SELECT" in grants.get(table, set()), f"orion-cortex-exec missing SELECT on {table}"

    inc_sql = (REPO / "scripts/sql/2026-12-21_grant_orion_cortex_exec_felt_state_tables.sql").read_text(
        encoding="utf-8"
    )
    assert "WAITS FOR JUNIPER'S YES" in inc_sql
    assert "docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney" in inc_sql
    for table in (
        "public.substrate_active_node_pressure_projection",
        "public.substrate_attention_broadcast_projection",
        "public.substrate_endogenous_curiosity_candidates",
        "public.substrate_episode_summaries",
        "public.substrate_execution_trajectory_projection",
        "public.substrate_transport_bus_projection",
    ):
        assert f"GRANT SELECT ON {table} TO orion_cortex_exec;" in inc_sql


def test_attention_runtime_reads_the_signal_history_tables() -> None:
    """Issue #5504: fetch_node_prediction_error_history uses HISTORY_WITH_MOVED_SOURCE_SQL."""
    grants = grants_for(_reg(), "orion-attention-runtime")
    for table in (
        "public.substrate_node_prediction_error_history",
        "public.substrate_node_signal_history",
    ):
        assert grants[table] == {"SELECT"}


def test_cortex_orch_only_reads_the_control_surface() -> None:
    """Issue #5502: cortex-orch reads the control surface; Hub is the writer."""
    reg = _reg()
    grants = grants_for(reg, "orion-cortex-orch")
    for table in (
        "public.substrate_runtime_control_surface",
        "public.substrate_runtime_control_surface_history",
    ):
        assert grants[table] == {"SELECT"}
    hub_tables = {t["name"] for t in reg["services"]["orion-hub"]["tables"]}
    assert "public.substrate_runtime_control_surface" in hub_tables
    assert "public.substrate_runtime_control_surface_history" in hub_tables


def test_recall_reads_the_tables_its_settings_name() -> None:
    """Table names come from settings defaults, so the SQL grant scan cannot see them."""
    settings = (REPO / "services/orion-recall/app/settings.py").read_text(encoding="utf-8")
    grants = grants_for(_reg(), "orion-recall")
    for table in (
        "aitown_chat_history_log",
        "chat_history_log",
        "collapse_enrichment",
        "collapse_mirror",
    ):
        assert f'default="{table}"' in settings
        assert "SELECT" in grants[f"public.{table}"]
    chat = (REPO / "services/orion-recall/app/sql_chat.py").read_text(encoding="utf-8")
    assert "sql_chat_pairs_query_failed" in chat
    assert "sql_chat_messages_query_failed" in chat


def test_env_examples_name_the_role_with_an_empty_password() -> None:
    reg = _reg()
    for service in SERVICES:
        role = reg["services"][service]["role"]
        env = (REPO / "services" / service / ".env_example").read_text(encoding="utf-8")
        line = f"{pg_dsn_env_key(service)}=postgresql://{role}:@orion-athena-sql-db:5432/conjourney"
        assert line in env
        assert "postgresql://postgres:" not in env


def test_compose_stops_shipping_a_superuser_default() -> None:
    exec_compose = (REPO / "services" / "orion-cortex-exec" / "docker-compose.yml").read_text(encoding="utf-8")
    for key in (
        "ENDOGENOUS_RUNTIME_SQL_DATABASE_URL: ${CORTEX_EXEC_PG_DSN:?set CORTEX_EXEC_PG_DSN in services/orion-cortex-exec/.env}",
        "SUBSTRATE_FELT_STATE_DATABASE_URL: ${CORTEX_EXEC_PG_DSN:?set CORTEX_EXEC_PG_DSN in services/orion-cortex-exec/.env}",
        "ORION_AUTONOMY_STATE_DB_URL: ${CORTEX_EXEC_PG_DSN:?set CORTEX_EXEC_PG_DSN in services/orion-cortex-exec/.env}",
        "ORION_ACTION_OUTCOME_DB_URL: ${CORTEX_EXEC_PG_DSN:?set CORTEX_EXEC_PG_DSN in services/orion-cortex-exec/.env}",
    ):
        assert key in exec_compose
    orch = (REPO / "services" / "orion-cortex-orch" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "RECALL_PG_DSN: ${CORTEX_ORCH_PG_DSN}" in orch
    digest = (REPO / "services" / "orion-field-digester" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "SUBSTRATE_CONTROL_PLANE_POSTGRES_URL=${FIELD_DIGESTER_PG_DSN}" in digest
    recall = (REPO / "services" / "orion-recall" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "RECALL_COMPRESSION_PG_DSN=${RECALL_SERVICE_PG_DSN}" in recall
    mind = (REPO / "services" / "orion-mind" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "SELF_MONITOR_LEDGER_PG_DSN: ${MIND_PG_DSN}" in mind
    assert "CURIOSITY_REPLICA_PG_DSN: ${MIND_PG_DSN}" in mind
    for service in SERVICES:
        text = (REPO / "services" / service / "docker-compose.yml").read_text(encoding="utf-8")
        assert "postgresql://postgres:" not in text
        assert "${POSTGRES_URI}" not in text
        assert COMPOSE_LINE[service] in text


def test_settings_defaults_are_not_the_superuser() -> None:
    for rel in SETTINGS_FILES:
        text = (REPO / rel).read_text(encoding="utf-8")
        assert "postgresql://postgres:" not in text, rel
    social = (REPO / "services/orion-social-memory/app/settings.py").read_text(encoding="utf-8")
    assert "postgresql://orion_social_memory:@orion-athena-sql-db:5432/conjourney" in social


def test_these_fourteen_files_stay_off_the_ceiling() -> None:
    doc = yaml.safe_load(HOST_REACH.read_text(encoding="utf-8"))
    files = _superuser_examples()
    assert len(files) == doc["superuser_dsn_ceiling"]["count"]
    assert ".env_example" in files
    for service in SERVICES:
        assert f"services/{service}/.env_example" not in files


_CREATE_TABLE = re.compile(
    r"CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?\s+(?:ONLY\s+)?"
    r"(?:(?P<schema>public|gpu_pool)\s*\.\s*)?(?P<name>[a-zA-Z_][a-zA-Z0-9_]*)\s*\(",
    re.IGNORECASE,
)
_SERIAL_MARK = re.compile(r"\b(?:BIG)?SERIAL\b|nextval\s*\(|\bAS\s+IDENTITY\b", re.IGNORECASE)


def _column_body(text: str, open_at: int) -> str:
    depth = 0
    for index in range(open_at, len(text)):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[open_at:index]
    return ""


def test_a_serial_insert_target_is_granted_its_sequence() -> None:
    """The sequence map is not the oracle. CREATE TABLE text is.

    sequences_for only walks SERIAL_BY_TABLE, so a test that compares the file
    to sequences_for stays green when the map forgets a serial. This one fails
    instead. The 2026-12-18 live census (pg_attrdef, read-only) found one such
    table on a role this pull request renders: public.stale_queue.
    """
    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    insert_tables: set[str] = set()
    for service, entry in (reg.get("services") or {}).items():
        role = str((entry or {}).get("current_role") or "")
        if not role_sql_files(REPO, role):
            continue
        for table, privs in grants_for(reg, service).items():
            if "INSERT" in privs:
                insert_tables.add(table)
    found: dict[str, Path] = {}
    for root in (REPO / "services", REPO / "orion", REPO / "scripts" / "sql"):
        for path in root.rglob("*"):
            if path.suffix not in {".py", ".sql"} or "tests" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in _CREATE_TABLE.finditer(text):
                schema = (match.group("schema") or "public").lower()
                qualified = f"{schema}.{match.group('name').lower()}"
                if qualified not in insert_tables:
                    continue
                if _SERIAL_MARK.search(_column_body(text, match.end() - 1)):
                    found.setdefault(qualified, path)
    missing = sorted(table for table in found if table not in SERIAL_BY_TABLE)
    assert missing == []
    assert found["public.stale_queue"] == REPO / "services/orion-graph-compression/app/store.py"
    assert SERIAL_BY_TABLE["public.stale_queue"] == "public.stale_queue_id_seq"
    sql = (REPO / "scripts/sql/2026-12-11_create_role_orion_graph_compression.sql").read_text(encoding="utf-8")
    assert "GRANT USAGE, SELECT ON SEQUENCE public.stale_queue_id_seq TO orion_graph_compression;" in sql
