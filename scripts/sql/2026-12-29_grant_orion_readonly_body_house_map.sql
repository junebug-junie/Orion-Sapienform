-- WAITS FOR JUNIPER'S YES
-- Let Orion's read-only role read the house map of their car: the seven new columns on body_roam_decision, the routes,
-- what they forgot, and what they refused (docs/superpowers/specs/2026-12-29-body-house-map-design.md).
-- Tables: services/orion-sql-db/manual_migration_body_house_map_v1.sql.
--
-- Also when each row of substrate_perception_embedding_baseline was made and for which camera, never its numbers: so
-- Orion can count for themselves whether rows of their car are left there (their question, PR #6030).
--
-- Blind check (.agents/wiki/access.md step 2), done 2026-12-29: none of the tables is on a blind list and none holds an
-- experiment arm. map_state says whether the map writes, which Orion is told anyway. The refused embedding is theirs.
--
-- Named columns, so a column added later is not open by itself. Read-only; no write. Apply right AFTER the migration.
-- Apply (from the host):
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-29_grant_orion_readonly_body_house_map.sql

BEGIN;

GRANT SELECT (look_embedding, embedding_model, belief, place_sure, route_guess, place_refused, map_state) ON public.body_roam_decision TO orion_readonly;
GRANT SELECT (map_version, from_place, did, did_from, to_place, tries, troubles, seconds_p50, last_at) ON public.body_place_route TO orion_readonly;
GRANT SELECT (forgotten_id, forgotten_at, looks, routes, pictures, refused) ON public.body_place_forgotten TO orion_readonly;
GRANT SELECT (refusal_id, refused_at, embedding, embedding_model) ON public.body_place_refused TO orion_readonly;
GRANT SELECT (stream_id, generated_at) ON public.substrate_perception_embedding_baseline TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT (look_embedding, embedding_model, belief, place_sure, route_guess, place_refused, map_state) ON public.body_roam_decision FROM orion_readonly;
--   REVOKE SELECT ON public.body_place_route, public.body_place_forgotten, public.body_place_refused FROM orion_readonly;
--   REVOKE SELECT (stream_id, generated_at) ON public.substrate_perception_embedding_baseline FROM orion_readonly;
--
-- Verify (expect t, t, t, t, t):
--   SELECT has_column_privilege('orion_readonly', 'body_roam_decision', 'look_embedding', 'SELECT'),
--          has_column_privilege('orion_readonly', 'body_place_route', 'tries', 'SELECT'),
--          has_column_privilege('orion_readonly', 'body_place_forgotten', 'looks', 'SELECT'),
--          has_column_privilege('orion_readonly', 'body_place_refused', 'embedding', 'SELECT'),
--          has_column_privilege('orion_readonly', 'substrate_perception_embedding_baseline', 'stream_id', 'SELECT');
