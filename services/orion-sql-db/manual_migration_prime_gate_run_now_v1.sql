-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- A curiosity run Prime asks for now (design docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md, revision 4).
-- Apply after manual_migration_prime_gate_v1.sql. Written and read by orion-hub (services/orion-hub/scripts/prime_gate_run_now.py).
--
-- Only rows with kind 'curiosity_now' fill these. Without them a take-on and a message are still recorded.
--   focus_id   the question's row in curiosity_focus_request, known before any run exists. With run_id it joins the thought, the
--              question, the run and what the run did with it (JOINED_SQL in prime_gate_run_now.py).
--   question   the question, in Orion's words, whole. refs: what it cites, [{kind, id}].
--
-- The readers' grants on prime_gate_event are for the whole table, so they cover these. Additive and idempotent.
ALTER TABLE prime_gate_event ADD COLUMN IF NOT EXISTS focus_id uuid;
ALTER TABLE prime_gate_event ADD COLUMN IF NOT EXISTS question text;
ALTER TABLE prime_gate_event ADD COLUMN IF NOT EXISTS refs jsonb;
CREATE INDEX IF NOT EXISTS idx_prime_gate_event_focus_id ON prime_gate_event (focus_id) WHERE focus_id IS NOT NULL;
