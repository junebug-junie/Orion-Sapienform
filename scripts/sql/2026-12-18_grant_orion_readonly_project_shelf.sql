-- Let Orion read the idea shelf and the choosing record (issue #5380).
-- Juniper said yes ("grant thee") on 2026-12-18, before the tables existed.
-- Applied after PR #5378 deployed and manual_migration_orion_project_v6.sql created them.
--
-- Checked before writing this file:
--   * No earlier file in scripts/sql withholds these tables. The migration says it grants nobody.
--   * BLIND_FORBIDDEN_COLUMNS (orion/dream/introspect_sql.py) and orion/sky_trail/blind.py
--     name none of these columns. Neither table has arm, ref_a, ref_b, or cycle_json.
--   * Dig reads every column that exists today (orion/dig/project_shelf.py IDEAS_READ_SQL,
--     CHOICES_READ_SQL). Prime's choosing clock reads a subset of the idea columns.
--   * Named columns only, so a column added later stays closed until somebody looks at it.
--   * orion_project.idea_id, close_note, and close_corr are already readable: the 2026-12-06
--     table grant covers columns added later. This file does not touch orion_project.
--
-- Not a migration. Idempotent. No row changes. Apply from the host:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-18_grant_orion_readonly_project_shelf.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
SET LOCAL lock_timeout = '10s';
-- A table-level SELECT would open a column added later. Take that off, then name today's columns.
REVOKE SELECT ON public.orion_project_idea, public.orion_project_choice FROM orion_readonly;
GRANT SELECT (idea_id, title, why, from_want_id, created_at, created_corr, first_step, done_when,
              stop_when, needs_hecate, started_project_id, card_corr, started_corr)
  ON public.orion_project_idea TO orion_readonly;
GRANT SELECT (choice_id, shown_full, shown_title, rank_order, unranked, pick, reason, correlation_id,
              started_by, created_at, changed)
  ON public.orion_project_choice TO orion_readonly;
COMMIT;
-- Undo. A table-level REVOKE clears the column grants too (checked 2026-12-18 on
-- orion-athena-sql-db: after REVOKE SELECT ON the table, both columns' attacl were
-- null and has_column_privilege was false. The probe table was rolled back).
--   REVOKE SELECT ON public.orion_project_idea, public.orion_project_choice FROM orion_readonly;
