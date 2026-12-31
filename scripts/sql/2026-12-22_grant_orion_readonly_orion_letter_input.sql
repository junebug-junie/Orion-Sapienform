-- Let Orion read their own replies that wait for a daily letter, and which letter used each.
-- Named columns only. They are every column the table has today: it has no test arm, so nothing is held back.
-- Any column added later stays closed until reviewed. Design:
-- docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md, decision D1.
-- Not a migration. Not applied by merging this file. WAITS FOR JUNIPER'S YES. Apply AFTER
-- services/orion-sql-db/manual_migration_orion_letter_input_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-22_grant_orion_readonly_orion_letter_input.sql
-- That script refuses a file that revokes a table orion_readonly can select as a whole. It never can here unless
-- someone granted the whole table by hand; then run this file through psql instead.
-- The blind gate (scripts/check_orion_readonly_blind_live.py, GRANT_FILES) reads whole-table grants only. Listing
-- this file there checks nothing, so a lost column grant is not noticed: issue #5261.
-- Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.orion_letter_input FROM orion_readonly;
GRANT SELECT (correlation_id, source, ref, about_ref, tool_calls, reply_text, stored_at, used_by_letter_date)
  ON public.orion_letter_input TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_letter_input FROM orion_readonly;
