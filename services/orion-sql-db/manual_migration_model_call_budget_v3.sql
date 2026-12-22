-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Shared model-call budget counter v3 (issue #5620, Step 7b): count refused work, not retries.
-- Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, section "Model calls".
-- Code: orion/exploration/call_budget.py.
--
-- A call that waits for the Denver hour asks again and again. v2 wrote one row per try. From v3 on there is
-- one row per piece of work, op, reason, share and UTC clock hour:
--   work_key         caller_ref, else call_id, else the row's own refusal_id
--   attempts         how many times it was refused in that hour
--   last_refused_at  the newest of those refusals (refused_at stays the first)
-- requested_count holds the largest ask. Rows older than 7 days are deleted by the sweeper in
-- orion-durable-runs; the newest row always stays, because it carries the latest share stamp.
-- Readers use COALESCE(work_key, refusal_id) and COALESCE(last_refused_at, refused_at) for v2 rows.
--
-- Apply AFTER manual_migration_model_call_budget_v2.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_model_call_budget_v3.sql
-- Additive and idempotent.
ALTER TABLE model_call_budget_refusal ADD COLUMN IF NOT EXISTS work_key text;
ALTER TABLE model_call_budget_refusal ADD COLUMN IF NOT EXISTS attempts integer NOT NULL DEFAULT 1;
ALTER TABLE model_call_budget_refusal ADD COLUMN IF NOT EXISTS last_refused_at timestamptz;
