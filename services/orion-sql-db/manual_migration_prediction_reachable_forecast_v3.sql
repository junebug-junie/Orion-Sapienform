-- ORION-MIGRATION-REQUIRED-BY: orion-prediction
-- orion-prediction: Juniper reachable, the outreach arm (issue #3944). p_no_outreach = the served model refit
-- at the same origin without the past hours Orion's own unsolicited messages touched ([h - 65 min,
-- h + 1 h)), so replies inside that window do not teach the number that would time outreach; later ones still do. Set only when fit->>'outreach_arm' is
-- 'excluded_train'; NULL when that fit did not run (the arm says why) and on rows issued before this column.
-- Spec: docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md.
--
-- Additive only (post-pull auto-apply allowlist): one nullable column.

ALTER TABLE prediction_reachable_forecast ADD COLUMN IF NOT EXISTS p_no_outreach real;

-- Undo: ALTER TABLE prediction_reachable_forecast DROP COLUMN p_no_outreach;
