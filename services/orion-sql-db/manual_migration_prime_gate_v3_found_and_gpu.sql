-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- What a run Prime started found, when it got the GPU, and the two emails that tell Juniper so (report
-- docs/superpowers/pr-reports/2026-12-24-prime-carry-findings-pr.md). Written and read by orion-hub (services/orion-hub/scripts/prime_gate.py).
--
-- The pull does not apply this file by itself, because it replaces a CHECK. Apply it by hand after the pull and before orion-hub is rebuilt:
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 -1 < services/orion-sql-db/manual_migration_prime_gate_v3_found_and_gpu.sql
-- It changes no row, and the CHECK only gets wider, so an older orion-hub keeps working with it.
--
--   prime_gate_event.gpu_at   when orion-durable-runs first gave the run the GPU. started_at is when it accepted the run. NULL: not yet, or not seen.
--   prime_gate_event.found    what the run found, in Orion's own words: the FOUND line of its reply. Without one, the start of the reply, and it says so.
--   prime_gate_email.step     'starting' is the email that the run was accepted and waits for the GPU (title "Orion (queued)"),
--                             'working' that it got the GPU (title "Orion (starting)"), 'done' that it finished, with what it found.
-- Idempotent.
SET lock_timeout = '10s';
ALTER TABLE prime_gate_event ADD COLUMN IF NOT EXISTS gpu_at timestamptz;
ALTER TABLE prime_gate_event ADD COLUMN IF NOT EXISTS found text;
ALTER TABLE prime_gate_email DROP CONSTRAINT IF EXISTS prime_gate_email_step_check;
ALTER TABLE prime_gate_email ADD CONSTRAINT prime_gate_email_step_check
  CHECK (step IN ('starting', 'waiting', 'working', 'needs_juniper', 'did_not_work', 'done', 'message')) NOT VALID;
COMMENT ON COLUMN prime_gate_email.step IS 'Which email this is, not how the act ended. starting has always meant: the run was accepted. Only its subject changed (title: Orion (starting) before, Orion (queued) now), and working is new: it got the GPU. How it ended is prime_gate_event.state: did_not_work here is also the email for not_confirmed (it may have worked) and lost (nobody knows).';
