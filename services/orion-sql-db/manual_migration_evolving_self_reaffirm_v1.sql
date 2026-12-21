-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub
-- One self that changes, issue #5527 (docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md).
-- Three nullable columns on self_concept_history, no backfill:
--   * reaffirmed_at: timestamp of the latest unchanged self.now sitting that reaffirmed this
--     standing self:definition row in place instead of minting a photocopy version.
--   * reaffirmed_count: how many distinct unchanged sittings have reaffirmed this row.
--   * reaffirmed_run_id: run_id of the latest reaffirming sitting (keeps duplicate finish
--     deliveries idempotent so reaffirmed_count never double-increments).
--   * reaffirmed_run_ids: every distinct run_id that reaffirmed this row, so anatomy.made_of
--     can still exclude those graph nodes after a Redis flush.
-- Apply before restarting orion-sql-writer and orion-hub.
-- Apply (the post-pull rebuild applies it automatically: additive DDL only):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_evolving_self_reaffirm_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_evolving_self_reaffirm_v1.sql
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS reaffirmed_at timestamptz;
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS reaffirmed_count integer;
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS reaffirmed_run_id text;
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS reaffirmed_run_ids text[];
