-- ORION-MIGRATION-REQUIRED-BY: orion-prediction
-- orion-prediction: Juniper reachable, the no-Hub arm (#3945). p_no_hub = the served model refit at the
-- same origin without the three Hub attention inputs, so the live grade can test whether the Hub inputs
-- help (verdict()["hub_vs_no_hub"]). NULL on rows issued before this column existed, and when the no-Hub
-- fit itself fails.
-- Spec: docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md.
--
-- Additive only (post-pull auto-apply allowlist): one nullable column.

ALTER TABLE prediction_reachable_forecast ADD COLUMN IF NOT EXISTS p_no_hub real;

-- Undo: ALTER TABLE prediction_reachable_forecast DROP COLUMN p_no_hub;
