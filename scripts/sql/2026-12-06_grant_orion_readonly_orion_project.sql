-- Hand-applied after manual_migration_orion_project_v1.sql (Swing B).
-- After PR #4465: dig project writes go bus → sql-writer; dig only SELECTs as orion_readonly.
-- INSERT/UPDATE on this role were for the #4461 dig-direct path and are not needed.
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent.
--
-- Juniper (from the host — the A1 wall only blocks Orion's door path, not host docker):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
--     < scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql

GRANT SELECT ON public.orion_project TO orion_readonly;
-- Slice 2: Hub's notes_only close inserts orion_project_step, reads it back, and stamps
-- last_step_corr. Open and close of the project row still go bus → sql-writer, so this
-- role does not get INSERT or a full-row UPDATE on orion_project.
GRANT UPDATE (last_step_corr) ON public.orion_project TO orion_readonly;
GRANT SELECT, INSERT ON public.orion_project_step TO orion_readonly;
