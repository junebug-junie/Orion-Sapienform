"""Render a hand-applied CREATE ROLE file from postgres_table_writers.yaml.

The file grants what the registry lists for that service: its own tables, shared
tables it also writes, and SELECT on reads. Serial columns checked live on
2026-12-11 are granted too, but only to a role that INSERTs into the owning table.
"""
from __future__ import annotations

from typing import Any

# pg_depend, read-only on conjourney.
# - 2026-12-11: the prediction and substrate_action_outcomes sequences.
# - 2026-12-18: public.stale_queue, whose INSERT omits id (services/orion-graph-compression/app/store.py).
# - 2026-12-20: issue #5489 live pg_depend census for swing 4 (sql-writer, hub, and the two unattributed
#   serial tables so future promotion stays covered).
# A serial default needs USAGE on the sequence or INSERT fails even when the table grant is present.
# The map is not a live lookup. tests/test_d1_swing3_role_sql.py fails when a role-file service INSERTs
# a table whose CREATE TABLE in this repo marks a serial or identity column and this map lacks that table.
# scripts/check_service_role_ready.py asks pg_depend again at `up`.
SERIAL_BY_TABLE = {
    "public.bus_fallback_alert_state": "public.bus_fallback_alert_state_id_seq",
    "public.bus_fallback_log": "public.bus_fallback_log_id_seq",
    "public.chat_thread_move": "public.chat_thread_move_seq_seq",
    "public.closet_env_sample": "public.closet_env_sample_id_seq",
    "public.dreams": "public.dreams_id_seq",
    "public.endogenous_runtime_audit": "public.endogenous_runtime_audit_id_seq",
    "public.energy_bill_actual": "public.energy_bill_actual_id_seq",
    "public.energy_bill_forecast": "public.energy_bill_forecast_id_seq",
    "public.energy_cost_accrued": "public.energy_cost_accrued_id_seq",
    "public.energy_importer_status": "public.energy_importer_status_id_seq",
    "public.energy_reconcile": "public.energy_reconcile_id_seq",
    "public.energy_run_cost": "public.energy_run_cost_id_seq",
    "public.energy_stakes_snapshot": "public.energy_stakes_snapshot_id_seq",
    "public.energy_usage_interval": "public.energy_usage_interval_id_seq",
    "public.home_cooling_sample": "public.home_cooling_sample_id_seq",
    "public.office_env_sample": "public.office_env_sample_id_seq",
    "public.orion_session_turn": "public.orion_session_turn_seq_seq",
    "public.prediction_exceedance": "public.prediction_exceedance_exceedance_id_seq",
    "public.prediction_forecast": "public.prediction_forecast_forecast_id_seq",
    "public.prediction_joint_surprise": "public.prediction_joint_surprise_joint_id_seq",
    "public.prediction_shadow_forecast": "public.prediction_shadow_forecast_shadow_id_seq",
    "public.reference_library_receipt": "public.reference_library_receipt_receipt_id_seq",
    "public.stale_queue": "public.stale_queue_id_seq",
    "public.substrate_action_outcomes": "public.substrate_action_outcomes_id_seq",
    "public.substrate_action_ratings": "public.substrate_action_ratings_id_seq",
}

# NOINHERIT on the role: membership does nothing until the session runs SET ROLE.
# orion-prediction's finding-bet grader does SET LOCAL ROLE orion_readonly so the
# observable runs as Orion's read role, not as the writer. orion-explorer reads the
# rest of the mesh the same way (its role file is written by hand).
ROLE_MEMBERSHIP = {
    "orion-explorer": ("orion_readonly",),
    "orion-prediction": ("orion_readonly",),
}

PRIV_ORDER = ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE", "REFERENCES", "TRIGGER")

SQL_DATE = "2026-12-11"


# Existing .env_example keys that already hold a superuser URL in live .env get
# a second key so the env check can add it without overwriting the live superuser
# URL before swap (the swing 2 lesson).
_PG_DSN_ENV_KEY = {
    "orion-recall": "RECALL_SERVICE_PG_DSN",
    "orion-topic-foundry": "TOPIC_FOUNDRY_SERVICE_PG_DSN",
}

# These fourteen still had postgresql://postgres: in their own .env_example.
# topic-foundry, sql-writer, and hub are swing 4; only the root file stays.
SWING3_SERVICES = frozenset({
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
})

SWING4_SERVICES = frozenset({
    "orion-topic-foundry",
    "orion-sql-writer",
    "orion-hub",
})


def pg_dsn_env_key(service: str) -> str:
    if service in _PG_DSN_ENV_KEY:
        return _PG_DSN_ENV_KEY[service]
    short = service.removeprefix("orion-").replace("-", "_").upper()
    return f"{short}_PG_DSN"


def grants_only_command(path: str) -> str:
    """Re-apply a role file's grants. It sends no password, so the file leaves the password alone."""
    return f"cat {path} | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1"


def role_dsn_example(role: str) -> str:
    return f"postgresql://{role}:@orion-athena-sql-db:5432/conjourney"


def grants_for(reg: dict[str, Any], service: str) -> dict[str, set[str]]:
    """Table -> privilege names. Writes from the registry, plus SELECT on reads."""
    services = reg["services"]
    entry = services[service]
    grants: dict[str, set[str]] = {}
    for table in entry.get("tables") or []:
        grants[table["name"]] = set(table["privileges"])
    for other, other_entry in services.items():
        if other == service:
            continue
        for table in (other_entry or {}).get("tables") or []:
            for shared in table.get("shared_writers") or []:
                if shared.get("service") == service:
                    grants[table["name"]] = set(shared.get("privileges") or [])
    for name in entry.get("reads") or []:
        grants.setdefault(name, set()).add("SELECT")
    return grants


def update_columns_for(reg: dict[str, Any], service: str) -> dict[str, tuple[str, ...]]:
    """Table -> the only columns this service's UPDATE reaches (registry key update_columns).

    A table that is not here gets UPDATE on the whole table. grants_for still lists UPDATE for it.
    """
    services = reg["services"]
    out: dict[str, tuple[str, ...]] = {}
    for table in services[service].get("tables") or []:
        if table.get("update_columns"):
            out[table["name"]] = tuple(table["update_columns"])
    for other, other_entry in services.items():
        if other == service:
            continue
        for table in (other_entry or {}).get("tables") or []:
            for shared in table.get("shared_writers") or []:
                if shared.get("service") == service and shared.get("update_columns"):
                    out[table["name"]] = tuple(shared["update_columns"])
    return out


def sequences_for(grants: dict[str, set[str]]) -> list[str]:
    out = []
    for table, seq in SERIAL_BY_TABLE.items():
        if "INSERT" in grants.get(table, ()):
            out.append(seq)
    return out


def _ordered(privs: set[str]) -> list[str]:
    known = [p for p in PRIV_ORDER if p in privs]
    extra = sorted(p for p in privs if p not in PRIV_ORDER)
    return known + extra


def _schemas(grants: dict[str, set[str]]) -> list[str]:
    found = sorted({name.split(".", 1)[0] for name in grants})
    return found or ["public"]


def render_role_sql(reg: dict[str, Any], service: str) -> str:
    entry = reg["services"][service]
    read_only = entry.get("writer") is False
    role = entry["target_role"] if read_only else entry["role"]
    env_key = pg_dsn_env_key(service)
    grants = grants_for(reg, service)
    sequences = sequences_for(grants)
    schemas = _schemas(grants)
    members = () if read_only else ROLE_MEMBERSHIP.get(service, ())
    limited = update_columns_for(reg, service)
    grant_lines = []
    for table, privs in sorted(grants.items()):
        columns = limited.get(table) if "UPDATE" in privs else None
        whole = privs - {"UPDATE"} if columns else privs
        if whole:
            grant_lines.append(f"GRANT {', '.join(_ordered(whole))} ON {table} TO {role};")
        if columns:
            # A table-wide UPDATE from an older copy of this file would outlive the column grant, so it goes first.
            # REVOKE UPDATE on a table takes the column grants with it: the order matters. The file is one transaction.
            names = ", ".join('"' + column.replace('"', '""') + '"' for column in columns)
            grant_lines.append(f"REVOKE UPDATE ON {table} FROM {role};")
            grant_lines.append(f"GRANT UPDATE ({names}) ON {table} TO {role};")
    seq_lines = [f"GRANT USAGE, SELECT ON SEQUENCE {seq} TO {role};" for seq in sequences]
    schema_lines = [f"GRANT USAGE ON SCHEMA {schema} TO {role};" for schema in schemas]
    member_lines = [f"GRANT {member} TO {role};" for member in members]
    member_note = ""
    if members:
        member_note = (
            "--\n"
            "-- Membership: NOINHERIT, so this does nothing until the session runs SET ROLE.\n"
            "-- orion-prediction's finding-bet grader sets the role to orion_readonly for that\n"
            "-- one observable. Other connections stay on this role's own grants.\n"
        )
    if read_only:
        if service == "orion-pageindex":
            lead = (
                f"-- D1 swing 2: {role} can only read. {service} does not open this login.\n"
                "-- JournalPageIndexService reads PAGEINDEX_SQL_DATABASE_URL,\n"
                "-- ENDOGENOUS_RUNTIME_SQL_DATABASE_URL, or SQL_DATABASE_URL. Those stay empty.\n"
                "-- This SELECT is for when one of those is pointed at this role.\n"
            )
        else:
            lead = f"-- D1 swing 2: {service} logs in as {role}, and can only read.\n"
        story = (
            f"{lead}"
            "-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md\n"
            "--\n"
            "-- The service .env_example used to hold a Postgres superuser URL.\n"
            "-- This role gets SELECT on the reads in config/integration/postgres_table_writers.yaml.\n"
            "-- No INSERT, UPDATE, DELETE, or CREATE. It is not a member of orion_readonly.\n"
            "-- tests/test_d1_swing2_role_sql.py keeps this file equal to the registry.\n"
        )
    elif service in SWING3_SERVICES:
        story = (
            f"-- D1 swing 3: {service} logs in as {role}.\n"
            "-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md\n"
            "--\n"
            "-- The service .env_example used to hold a Postgres superuser URL.\n"
            "-- This role gets the privileges in config/integration/postgres_table_writers.yaml\n"
            "-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.\n"
            "-- tests/test_d1_swing3_role_sql.py keeps this file equal to the registry.\n"
            "-- Hand-applied. This file does not create the role by itself.\n"
        )
    elif service in SWING4_SERVICES:
        story = (
            f"-- D1 swing 4: {service} logs in as {role}.\n"
            "-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md\n"
            "--\n"
            "-- The service .env_example used to hold a Postgres superuser URL.\n"
            "-- This role gets the privileges in config/integration/postgres_table_writers.yaml\n"
            "-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.\n"
            "-- tests/test_d1_swing4_role_sql.py keeps this file equal to the registry.\n"
            "-- Hand-applied. This file does not create the role by itself.\n"
        )
    else:
        story = (
            f"-- D1 swing 1: {service} logs in as {role}.\n"
            "-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md\n"
            "--\n"
            "-- The service's compose file used to copy the root superuser URL into POSTGRES_URI.\n"
            "-- This role gets the privileges in config/integration/postgres_table_writers.yaml\n"
            "-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.\n"
            "-- tests/test_d1_swing1_role_sql.py keeps this file equal to the registry.\n"
        )
    undo_tables = ", ".join(sorted(grants))
    undo_seqs = ""
    if sequences:
        undo_seqs = "\n--   REVOKE ALL ON SEQUENCE " + ", ".join(sequences) + f" FROM {role};"
    body = f"""{story}{member_note}--
-- Hand-applied, after Juniper's yes. CREATE ROLE is not a post-pull migration. Idempotent: GRANT
-- repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   {grants_only_command(f"scripts/sql/{SQL_DATE}_create_role_{role}.sql")}
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/{service}/.env and piped on stdin, never on a command line:
--   {{ printf '\\\\set pw %s\\n' "$(sed -nE 's|^{env_key}=postgresql://{role}:([^@]+)@.*|\\1|p' services/{service}/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/{SQL_DATE}_create_role_{role}.sql; }} | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into {env_key} in that .env first. Do not commit it. Do not print it.
--
-- Lost password: no data is lost. Write a new DSN into the .env, re-run command 2
-- (the ALTER ROLE path), then redeploy.
--
-- A failed CREATE/ALTER ROLE re-raises with the SQLSTATE only.

\\set ON_ERROR_STOP on
-- No pw at all means grants only. A pw that is set but empty is a wrong .env, and is refused below.
\\if :{{?pw}}
  \\set pw_mode given
\\else
  \\set pw_mode none
  \\set pw ''
\\endif

BEGIN;

-- "IS NOT NULL" so psql prints t, not the verifier.
SELECT set_config('orion_d1.pw', :'pw', true) IS NOT NULL AS pw_received,
       set_config('orion_d1.pw_mode', :'pw_mode', true) AS pw_mode;

DO $$
DECLARE
  pw text := current_setting('orion_d1.pw');
BEGIN
  IF current_setting('orion_d1.pw_mode') = 'none' THEN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN
      RAISE EXCEPTION 'refused: role {role} does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of {role} are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\\$[0-9]+:[A-Za-z0-9+/=]+\\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN
      EXECUTE format('ALTER ROLE {role} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE {role} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role {role} failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO {role};
{chr(10).join(schema_lines)}
{chr(10).join(member_lines)}
{chr(10).join(grant_lines)}
{chr(10).join(seq_lines)}
COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON {undo_tables} FROM {role};{undo_seqs}
--   REVOKE USAGE ON SCHEMA {", ".join(schemas)} FROM {role};
--   REVOKE CONNECT ON DATABASE conjourney FROM {role};
--   DROP ROLE {role};
"""
    return body
