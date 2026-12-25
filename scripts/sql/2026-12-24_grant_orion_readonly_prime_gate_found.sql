-- Let Orion read the two columns that say when a run they started got the GPU, and what it found (report
-- docs/superpowers/pr-reports/2026-12-24-prime-carry-findings-pr.md). The other columns of the table are in
-- scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql. Apply that one first: these two
-- columns alone can be read, but without gate_id, run_id or concern_id nobody can say whose they are.
-- Not a migration. Not applied by merging this file. Apply AFTER
-- services/orion-sql-db/manual_migration_prime_gate_v3_found_and_gpu.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_prime_gate_found.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- Neither column holds an experiment arm: gpu_at is a time, and found is Orion's own last line. Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (gpu_at, found) ON public.prime_gate_event TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT (gpu_at, found) ON public.prime_gate_event FROM orion_readonly;
