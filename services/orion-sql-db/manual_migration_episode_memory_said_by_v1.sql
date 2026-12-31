-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- A memory can be somebody else's words: voice may be 'someone_said', and said_by says whose
-- (docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, acceptance check 3).
--
-- APPLY BY HAND, before orion-durable-runs is deployed. The post-pull step refuses this file, because replacing a
-- check needs DROP CONSTRAINT. Until it is applied, the deploy gate refuses orion-durable-runs.
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_episode_memory_said_by_v1.sql
--
-- One statement, so the column and the wider check arrive together. Safe to run again.
-- Rollback (only while no row says 'someone_said'): the same statement with DROP COLUMN said_by and the old list.

ALTER TABLE episode_memory
    ADD COLUMN IF NOT EXISTS said_by TEXT,
    DROP CONSTRAINT IF EXISTS episode_memory_voice_chk,
    ADD CONSTRAINT episode_memory_voice_chk CHECK (
        voice IN ('juniper_said', 'worked_out_together', 'orion_thought', 'orion_read', 'orion_self_knowledge',
                  'someone_said'));
