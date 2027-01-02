-- Let Hub open a finished chat turn in Grafana after its five-minute cognition-trace cache drops the turn.
-- The view shows only the correlation id, the Tempo id, and the turn time. Hub does not read the rest of public.cognition_traces.
-- Not a migration. Idempotent. Needs Juniper's yes before it is applied.
-- Apply BEFORE marking the pull request ready, and before the next orion-hub deploy that reads this view.
-- ready-to-pull refuses gh pr ready until the view is live. Apply this file before re-running the Hub role SQL,
-- because that file now grants SELECT on this view and fails the whole transaction if the view is missing:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-31_orion_scope_cognition_trace_otel.sql
-- The SELECT grant to orion_hub also comes from the next pull, once config/integration/postgres_table_writers.yaml lists the view.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.cognition_trace_otel
  WITH (security_barrier = true) AS
  SELECT correlation_id,
         metadata->>'otel_trace_id' AS otel_trace_id,
         "timestamp"
    FROM public.cognition_traces;
GRANT SELECT ON orion_scope.cognition_trace_otel TO orion_hub;
COMMIT;
-- Undo: DROP VIEW orion_scope.cognition_trace_otel;
