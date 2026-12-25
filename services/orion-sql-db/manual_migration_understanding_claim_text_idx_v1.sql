-- ORION-MIGRATION-REQUIRED-BY: none it only makes a lookup faster; every service works without it
-- The lookup of a claim by its exact words (issue #5159): orion-durable-runs finds the first claim with the same text.
-- It stood in manual_migration_understanding_v2_expecting.sql, and the post-pull auto-apply refused that whole file for it:
-- understanding_claim holds rows already, and an index on such a table must be built CONCURRENTLY, outside a transaction.
--
-- Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_understanding_claim_text_idx_v1.sql
-- Rollback: DROP INDEX CONCURRENTLY idx_understanding_claim_claim_text;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_understanding_claim_claim_text ON understanding_claim USING hash (claim_text);
