-- Let Orion read what they said when something came back to them (docs/superpowers/plans/2026-12-31-way-round-build.md, part 6c).
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_mind_answer_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-31_grant_orion_readonly_mind_answer.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm and no blind column: the same questions are asked in every arm, and no row names one.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (answer_id, source_ref, about_ref, run_id, shown_count, answer, reason, pursue, pursuit_id, pursue_refused, answered_at) ON public.mind_answer TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.mind_answer FROM orion_readonly;
