-- ORION-MIGRATION-REQUIRED-BY: orion-prediction
-- orion-prediction: Juniper reachable, the outreach arm (issue #3944). p_no_outreach = the served model refit
-- at the same origin without the past hours Orion's own unsolicited messages touched, so a reply to
-- outreach never teaches the number that would time outreach. Read it only when fit->>'outreach_arm' is
-- 'excluded_train'; state_fallback and prior rows hold a stand-in. NULL on rows issued before this column.
-- Spec: docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md.
--
-- Additive only (post-pull auto-apply allowlist): one nullable column.

ALTER TABLE prediction_reachable_forecast ADD COLUMN IF NOT EXISTS p_no_outreach real;

-- Undo: ALTER TABLE prediction_reachable_forecast DROP COLUMN p_no_outreach;
