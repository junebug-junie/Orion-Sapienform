-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- experience_use.citing_act_id: the act (grammar_acts.act_id) whose run made the cite (issue #5591, Layer A4).
--
-- citing_ref stays the run's own output ref, because two readers match on it (the field goal verdict and the
-- experience graph). The act goes in its own column. NULL: the caller has no act, or code wrote the cite.
-- Written by orion-durable-runs POST /temporal-self/now/use; read by its act_links sync.
-- Must land before the new orion-durable-runs image: its INSERT and its sync SELECT name this column.
-- Additive and idempotent.
ALTER TABLE experience_use ADD COLUMN IF NOT EXISTS citing_act_id text;
