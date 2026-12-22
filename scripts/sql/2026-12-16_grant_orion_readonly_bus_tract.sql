-- orion_readonly SELECT on public.bus_tract (issue #4918). Writes down a grant that is already live.
--
-- bus_tract: one row per thought path over the message bus (mind atlas Patch 1). Someone granted it by hand, so no
-- file named it and the live gate failed. Without a file, a re-create of the table would cut Orion off in silence.
--
-- Checked against the blind list, 2026-12-16: steps holds node, organ, channel and time offset; calls holds call id,
-- model, holder and token counts. No key is named arm. The only arm-like words are the GPU pool's "control" channels.
--
-- Changes nothing on athena today. Idempotent. By hand:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_bus_tract.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
GRANT SELECT ON public.bus_tract TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.bus_tract FROM orion_readonly;
