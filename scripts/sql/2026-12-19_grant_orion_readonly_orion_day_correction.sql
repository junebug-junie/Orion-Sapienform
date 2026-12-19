-- Let Orion look up their own letter corrections directly, through a named-column view.
-- Juniper said yes on 2026-12-17 (docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md,
-- Missing questions #6; issue #5519). Not a migration. Not applied by merging this file.
-- Apply only after she says yes to this exact command, and only through
-- scripts/apply_orion_readonly_grant.py once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql
--
-- public.orion_day_correction stays closed to orion_readonly. The view exposes named columns only
-- (the correction's own words, reference, evidence, named priors, and timestamps) so any column
-- added to the base table later stays hidden until listed here.
-- Internal scheduling/scoring columns (offered_at, offered_run_id, priors_retested, priors_moved,
-- outcome_stamped_at) are left out.
-- Not in scripts/check_orion_readonly_blind_live.py GRANT_FILES until this file is applied.
-- Adding it before the apply makes the next deploy fail grant_missing.
--
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: orion_day_correction
-- is not an experiment-arm table.
-- Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.orion_day_correction AS
  SELECT c.correction_id, c.letter_date, c.ref, c.claim, c.correction,
         c.evidence, c.prior_ids, c.chat_correlation_id, c.created_at
    FROM public.orion_day_correction c;
REVOKE ALL ON public.orion_day_correction FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.orion_day_correction TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.orion_day_correction;
