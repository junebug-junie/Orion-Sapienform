-- ORION-MIGRATION-REQUIRED-BY: orion-prediction
-- prediction_bill_forecast.regrades: what a settled power-bill guess said before its bill was corrected.
--
-- One entry per change, oldest first: {"at": when it was graded again, "was": the bill dates, billed kWh and $,
-- basis and kwh_in_80 / usd_in_80 it replaced}. settled_at keeps the first grading time. NULL: never changed.
-- Must land before the new orion-prediction image: its UPDATE names this column.
-- Additive and idempotent.
ALTER TABLE prediction_bill_forecast ADD COLUMN IF NOT EXISTS regrades jsonb;
-- Undo: ALTER TABLE prediction_bill_forecast DROP COLUMN regrades;
