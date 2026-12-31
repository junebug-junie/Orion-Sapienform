-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_prime_choice_value_v1.sql
-- DESTRUCTIVE: removes every value Prime named after a choice. Run it only with Juniper's yes. Set PRIME_VALUES_ENABLED=false in orion-mind first.
-- orion-durable-runs goes on without the table: POST /prime/choice-value answers 503, and no thought is affected.
BEGIN;
DROP TABLE IF EXISTS prime_choice_value;
COMMIT;
