-- orion-prediction's login (orion_prediction) may delete action bets: the car's bets on a place Orion forgot
-- (POST /action-bets/forget, docs/superpowers/specs/2026-12-29-body-house-map-design.md part 8). The service's SQL pins body = 'car'.
-- The same line is in scripts/sql/2026-12-11_create_role_orion_prediction.sql; this file is the small one to apply to a role that
-- already exists. Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply BEFORE deploying orion-prediction. Without it only the forget call fails (503); bets work as before:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-29_grant_orion_prediction_forget_car_bets.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT DELETE ON public.prediction_action_bet TO orion_prediction;
COMMIT;
-- Undo: REVOKE DELETE ON public.prediction_action_bet FROM orion_prediction;
