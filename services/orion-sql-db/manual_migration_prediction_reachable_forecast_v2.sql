-- ORION-MIGRATION-REQUIRED-BY: orion-prediction
-- orion-prediction: Juniper reachable, the no-Hub arm (#3945). p_no_hub = the served model refit at the
-- same origin without the two Hub looking inputs (hub_lt15m, hub_15_60m; the era flag hub_unknown stays
-- in both arms), so the live grade can test whether the Hub inputs help (verdict()["hub_vs_no_hub"]). NULL on rows issued before this column existed, and when the no-Hub
-- fit itself fails. fit = how this row was made: Hub window version (v2 = both windows end 5 min before
-- the origin), arm (rules / state_fallback / prior: the last two make p = p_no_hub by construction),
-- typing_log_covered, and both arms' fitted coefficients. NULL on older rows.
-- Spec: docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md.
--
-- Additive only (post-pull auto-apply allowlist): two nullable columns.

ALTER TABLE prediction_reachable_forecast ADD COLUMN IF NOT EXISTS p_no_hub real;
ALTER TABLE prediction_reachable_forecast ADD COLUMN IF NOT EXISTS fit jsonb;

-- Undo: ALTER TABLE prediction_reachable_forecast DROP COLUMN p_no_hub, DROP COLUMN fit;
