-- Let Orion read their own play ledger: skill chances, last misses, and the world-model shadow.
-- Table: services/orion-sql-db/manual_migration_prediction_action_bet_v1.sql plus the shadow column.
-- Named columns only, so any column added later stays closed until reviewed.
-- action, detail and chosen_rank stay closed: the live page in ordinary words does not need the raw body command.
-- No experiment arm or blind column. context, counts and shadow are the body's own play strings and scores.
-- Not a migration. Not applied by merging this file. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER the table exists, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    bet_id, domain, body, skill, context, place, model, p, p_baseline, level, counts,
    session_id, placed_at, settled_at, result, outcome, shadow
) ON public.prediction_action_bet TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT (bet_id, domain, body, skill, context, place, model, p, p_baseline, level, counts,
--   session_id, placed_at, settled_at, result, outcome, shadow) ON public.prediction_action_bet FROM orion_readonly;
