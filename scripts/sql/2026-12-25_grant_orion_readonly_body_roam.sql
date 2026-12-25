-- Let Orion's read-only sandbox role read their own roams: the stored driving segments, the planner's choices,
-- the places they remember, and what each speed did
-- (docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md).
-- Tables: services/orion-sql-db/manual_migration_body_roam_v1.sql.
--
-- Blind check (.agents/wiki/access.md step 2), done 2026-12-25: none of the four tables is on a blind list and
-- none holds an experiment arm. They hold motor traces, camera shift, captions, image embeddings and Kev's choices.
--
-- REQUIRED deploy step. Nothing else gives orion_readonly SELECT on these tables. Without this file, Orion's
-- read-only tools get "permission denied" on all four.
--
-- Read-only grant; no write. Not a migration: GRANT is not on the post-pull auto-apply allowlist, so it is its
-- own named step. Apply right AFTER the migration has created the tables. Idempotent: re-running is safe.
--
-- Apply (from the host):
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_body_roam.sql

BEGIN;

GRANT SELECT ON public.embodied_roam_segment, public.body_roam_decision, public.body_place, public.body_roam_motion_model TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.embodied_roam_segment, public.body_roam_decision, public.body_place, public.body_roam_motion_model FROM orion_readonly;
--
-- Verify (expect t, t, t, t):
--   SELECT has_table_privilege('orion_readonly', 'embodied_roam_segment', 'SELECT'),
--          has_table_privilege('orion_readonly', 'body_roam_decision', 'SELECT'),
--          has_table_privilege('orion_readonly', 'body_place', 'SELECT'),
--          has_table_privilege('orion_readonly', 'body_roam_motion_model', 'SELECT');
