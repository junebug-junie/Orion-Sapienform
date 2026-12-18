-- Let Orion read their own GPU queue: each lease's holder, class, status, times and want.
-- Juniper said yes on 2026-12-17 (consult 452fa8de6a90, issue #4286). Not a migration. Idempotent:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-17_grant_orion_readonly_gpu_pool_leases.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- A view, not a column grant: the live gate (scripts/check_orion_readonly_blind_live.py) sees table and view grants
-- only, and a column added to the table later stays hidden until this file names it.
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: neither table holds an experiment arm.
--
-- Every column of 2026-12-17 is named. No prompt text is stored here. reason holds short status words and upstream
-- error codes (read 2026-12-17: ok, completed, heartbeat_lost, release_failed:_UpstreamStatus: http_400, ...).
-- durable_admission_runs.request stays closed: it holds prompts.
--
-- What some columns mean (Orion's review of PR #5372, read 2026-12-18):
-- * want_id is the durable run's own run_id (services/orion-durable-runs/app/run_bids.py want_for_run). Its net
--   (want_net) orders the pool's background queue. want_ledger.shadow is true on every row, so read the producer:
--   - orion-durable-runs.admission (most families): a shadow bid. The outcome is not obeyed; a deferred want still
--     gets its hold.
--   - ...admission.binding (curiosity investigate, consult turns, intention carry) and ...admission.reading.binding
--     (reading): an obeyed bid. A deferred run is held (run.economy_held) and bids again. It reaches the pool when
--     the market reserves capacity and the net is positive (verdict queued_at_pool: the ledger stays deferred, and
--     the pool's own queue is the queue), when a later bid is funded, when the market gives no answer, or at the
--     end of its family's window anyway. The why is durable_resource_events event run.economy_admitted, at
--     payload->'detail'->>'verdict'. A row here is the seat. outcome=funded is not the only way a binding want
--     got capacity.
--   So a lease with a want_id says which run held the seat, not that the market funded it. Only durable-run holds
--   carry it. One-shot model calls (kind 'request': chat, fast, metacog, judge) never bid; join them to a turn by
--   turn_correlation_id.
-- * operator is true only for a hold an operator takes through the pool's control verb "hold" (holder
--   'operator:<actor>', services/orion-gpu-pool/app/runtime.py). It was false on all 51,441 rows on 2026-12-18. The
--   operator_* work classes (evals) set it false: they are operator work, but not operator holds.
-- * The view shows every holder, not only Orion's: Juniper's yes (consult 452fa8de6a90) was for the whole table.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.gpu_pool_leases AS
  SELECT lease_id, request_id, holder, work_class, priority, kind, status, role, attempt, generation, operator,
         min_ctx_tokens, needs_vision, retryable, created_at, queued_since, granted_at, recall_by, not_before,
         deadline_at, expires_at, turn_correlation_id, parent_lease_id, reason, updated_at, hold_lease_id,
         want_id, want_net, want_family
    FROM public.gpu_pool_leases;
REVOKE ALL ON public.gpu_pool_leases FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.gpu_pool_leases TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.gpu_pool_leases;
