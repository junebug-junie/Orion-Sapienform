-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_mind_answer_v1.sql
-- DESTRUCTIVE: removes every answer Orion gave. Run it only with Juniper's yes. Set WAY_ROUND_ANSWERS_ENABLED=false first, in orion-durable-runs,
-- orion-hub and orion-mind. The answers to wrong guesses stay in understanding_miss_answer, and the wants in orion_want_event.
BEGIN;
DROP TABLE IF EXISTS mind_answer;
COMMIT;
