-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Authored self-claims, seam 2 (docs/superpowers/specs/2026-12-02-authored-self-claims-design.md).
-- Two nullable columns on self_concept_history. No backfill. Old rows stay NULL, which means
-- that writer never adopted the fields. Only new self:definition rows set them.
-- prior_entry_id points backward. Nothing updates or deletes an existing row.
-- Apply before restarting orion-sql-writer. Restart Hub after the writer, or the writer
-- rejects a definition row that carries the new fields.
-- Apply (the post-pull rebuild applies it automatically: additive DDL only):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_self_concept_supersede_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_self_concept_supersede_v1.sql
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS prior_entry_id text;
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS retest_outcome text;
