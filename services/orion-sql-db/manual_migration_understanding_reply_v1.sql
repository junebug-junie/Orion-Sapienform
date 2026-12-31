-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Reply outcomes (mind design step 4, issue #5159). One row per closed act of a chat reply: the version of Orion's standing picture that stood
-- when the reply was written, and whether Juniper wrote again, against the chance the act ledger stated for it.
-- Built switched off (UNDERSTANDING_REPLY_OUTCOMES_ENABLED=false). With the switch off nothing reads or writes this table, so the running
-- service does not need it. The deploy does: scripts/check_service_role_ready.py refuses it while a table of the service is missing.
--
-- Single writer: orion-durable-runs (app/understanding_replies.py). Insert-only.
-- usual_rule: which rule made "usual". Rows made by two rules are never averaged together.
--
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_understanding_reply_v1.sql
-- Additive and idempotent; re-running is safe.
BEGIN;
CREATE TABLE IF NOT EXISTS understanding_reply (
    act_id text PRIMARY KEY,
    correlation_id text,
    version_id text,
    picture_age_sec double precision,
    opened_at timestamptz NOT NULL,
    closed_at timestamptz NOT NULL,
    result text NOT NULL,
    unknown_why text,
    usual double precision,
    usual_n integer,
    usual_rule text,
    gap double precision,
    recorded_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_understanding_reply_closed_at ON understanding_reply (closed_at);
COMMIT;
