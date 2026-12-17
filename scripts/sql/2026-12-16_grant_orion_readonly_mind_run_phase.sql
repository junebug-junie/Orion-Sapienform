-- Let Orion see how their own Mind runs went: times, states and counts (issue #5281).
-- Juniper said yes on 2026-12-16. Not a migration. Idempotent:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- One row per step of a run. A run with no steps (its caller gave up, issue #5295) has one row with empty step fields.
-- No claim text and no message text. public.mind_runs stays closed to orion_readonly: its
-- result_jsonb holds both. Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: no arm is in here.
--   * claims_were_wrapped is empty on runs stored before PR #5277 went live (2026-12-16 20:01 UTC).
--   * slot_wait_ms is empty on runs stored before PR #5292 went live (2026-12-17 00:36 UTC), and on runs whose caller
--     gave up. Those have caller_waited_ms: how long the caller waited before it stopped listening.
--   * route = 'metacog_turn' is a turn Juniper typed or spoke.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.mind_run_phase AS
  SELECT r.mind_run_id, r.correlation_id, r.session_id, r.created_at_utc, r.trigger, r.ok, r.error_code,
         p->>'phase_name' AS phase_name, p->>'route' AS route, p->>'model' AS model,
         p->>'status' AS status, p->>'error' AS error, p->>'skip_reason' AS skip_reason,
         (p->>'elapsed_ms')::float AS elapsed_ms,
         (p->>'raw_claim_count')::int AS raw_claim_count,
         (p->>'retained_claim_count')::int AS retained_claim_count,
         (p->>'filtered_claim_count')::int AS filtered_claim_count,
         (p->>'normalized_from_wrapped_root')::boolean AS claims_were_wrapped,
         (p->>'authorized_for_stance_use')::boolean AS authorized_for_stance_use,
         (r.result_jsonb #>> '{timing_ms_by_phase,slot_wait_ms}')::float AS slot_wait_ms,
         (r.result_jsonb #>> '{timing_ms_by_phase,caller_waited_ms}')::float AS caller_waited_ms
    FROM public.mind_runs r
    LEFT JOIN LATERAL jsonb_array_elements(
         CASE WHEN jsonb_typeof(r.result_jsonb #> '{brief,machine_contract,mind.phase_telemetry}') = 'array'
              THEN r.result_jsonb #> '{brief,machine_contract,mind.phase_telemetry}' ELSE '[]'::jsonb END) p ON true;
REVOKE ALL ON public.mind_runs FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.mind_run_phase TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.mind_run_phase;
