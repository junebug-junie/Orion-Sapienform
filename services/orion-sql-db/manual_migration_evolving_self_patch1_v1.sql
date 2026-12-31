-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub, orion-cortex-exec, orion-thought, orion-durable-runs
-- One self that changes, Patch 1 (docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md).
-- Three nullable columns, no backfill:
--   * self_concept_history.change_note: Orion's note (or code's split note on the first self.now row)
--     saying what moved and why. Also distinguishes post-split self.now self:definition rows from
--     pre-split anatomy.made_of rows (prior_entry_id and retest_outcome were added earlier by PR #5397
--     and already populated on anatomy.made_of rows).
--   * self_concept_history.change_note_by: who wrote change_note ("orion" or "hub"), structural
--     discriminator so Hub-generated split/fallback notes cannot be confused with Orion's prose.
--   * curiosity_self_questions.words_by: who wrote the question's words ("orion" or "juniper"),
--     separate from minted_by (who put the question in the pool).
-- Apply before restarting orion-sql-writer, readers (orion-cortex-exec, orion-thought,
-- orion-durable-runs), and finally orion-hub.
-- Apply (the post-pull rebuild applies it automatically: additive DDL only):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_evolving_self_patch1_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_evolving_self_patch1_v1.sql
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS change_note text;
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS change_note_by text;
ALTER TABLE curiosity_self_questions ADD COLUMN IF NOT EXISTS words_by text;
