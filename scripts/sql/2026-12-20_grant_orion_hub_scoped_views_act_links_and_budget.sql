-- orion-hub's login (orion_hub) gets SELECT on three orion_scope views that
-- orion/sky_trail/relations.py already lists: act_links, model_call_budget_event,
-- and model_call_budget_status.
-- The same lines are in scripts/sql/2026-12-11_create_role_orion_hub.sql, which
-- also resets the password; this file is the small incremental grant to apply
-- to a role that already exists.
-- Not a migration. Idempotent. WAITS FOR JUNIPER'S YES.
-- Apply AFTER the matching orion_scope views exist:
--   scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql
--   scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql
-- Do not re-run the full hub role file. That resets the password (issue #5055).
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < scripts/sql/2026-12-20_grant_orion_hub_scoped_views_act_links_and_budget.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON orion_scope.act_links TO orion_hub;
GRANT SELECT ON orion_scope.model_call_budget_event TO orion_hub;
GRANT SELECT ON orion_scope.model_call_budget_status TO orion_hub;
COMMIT;
-- Undo: REVOKE SELECT ON orion_scope.act_links, orion_scope.model_call_budget_event, orion_scope.model_call_budget_status FROM orion_hub;
