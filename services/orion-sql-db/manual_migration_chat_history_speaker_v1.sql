-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-sql-writer, orion-memory-consolidation, orion-durable-runs, orion-dream, orion-thought, orion-prediction, orion-cortex-exec, orion-attention-runtime, orion-substrate-runtime, orion-harness-governor, orion-notify, orion-recall, orion-topic-foundry
-- Who spoke a stored chat row, how we know, and through which door (orion/schemas/said.py;
-- docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, "Said").
--
-- NULL means "not recorded" and reads as it did before: old rows are not rewritten.
-- Every service named above has SQL that reads these columns, and fails without them. orion-sql-writer is the
-- exception: it would keep the turn and lose the speaker for good. The AI Town mirror does not get the columns.
--
-- The post-pull step applies this file by itself. Checks are NOT VALID so that the live table is not scanned under a
-- lock; new writes are still checked. speaker has no check: later it holds the id of a someone.
-- Runs once: a second run stops at the existing constraint and changes nothing.
-- Rollback: ALTER TABLE chat_history_log DROP COLUMN speaker, DROP COLUMN speaker_basis, DROP COLUMN door;

ALTER TABLE chat_history_log
    ADD COLUMN IF NOT EXISTS speaker TEXT,
    ADD COLUMN IF NOT EXISTS speaker_basis TEXT,
    ADD COLUMN IF NOT EXISTS door TEXT,
    ADD CONSTRAINT chat_history_log_speaker_basis_chk CHECK (
        speaker_basis IN ('login', 'said_so', 'carrier_said', 'orion_asked', 'assumed', 'none')) NOT VALID,
    ADD CONSTRAINT chat_history_log_door_chk CHECK (
        door IN ('hub', 'car', 'reddit', 'game', 'town', 'other')) NOT VALID;
