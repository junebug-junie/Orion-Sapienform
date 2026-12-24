-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- A curiosity run Prime asks for now (design docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md, revision 4).
-- Its name sorts after manual_migration_prime_gate_v1.sql, which makes the table: files new in one pull are applied in name order.
-- No index: on a table already live the pull would refuse the file, and the table gets a few rows a day. Written and read by orion-hub (services/orion-hub/scripts/prime_gate_run_now.py).
--
-- Only rows with kind 'curiosity_now' fill these. Without them a take-on and a message are still recorded.
--   focus_id   the question's row in curiosity_focus_request, known before any run exists. With run_id it joins the thought, the
--              question, the run and what the run did with it (JOINED_SQL in prime_gate_run_now.py).
--   question   the question, in Orion's words, whole. refs: what it cites, [{kind, id}].
--
-- "Held back from" in the first migration's comment means a hold of the body or a used-up count: the row waits. A question that the random
-- comparison holds back is never sent to Hub, so it has no row here, and it is never counted as refused.
--
-- The readers' grants on prime_gate_event are for the whole table, so they cover these. Additive and idempotent.
ALTER TABLE prime_gate_event ADD COLUMN IF NOT EXISTS focus_id uuid;
ALTER TABLE prime_gate_event ADD COLUMN IF NOT EXISTS question text;
ALTER TABLE prime_gate_event ADD COLUMN IF NOT EXISTS refs jsonb;
