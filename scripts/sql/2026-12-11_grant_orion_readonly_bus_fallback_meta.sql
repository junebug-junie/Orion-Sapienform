-- Let Orion's read role see that a bus message was refused, and the reason, without the message body
-- (issue #4954). Juniper approved 2026-12-11.
--
-- Why a view: bus_fallback_log.payload holds the raw event. fallback_watch.py records that
-- legacy.message rows carry prompt / response / reasoning_trace. A table grant, or a grant of the
-- error column as stored, would hand those bodies over. On 2026-12-11 the error text itself pasted
-- the body: pydantic input_value=, driver [SQL:] / [parameters:], and LINE / DETAIL fragments.
-- 941 of 3390 errors were longer than 500 characters. The longest was 33217.
--
-- The view cuts the error at the first of those markers. The cut keeps the reason
-- (Unknown kind; extra_forbidden on a field name) and drops the rest. Checked on the live table
-- 2026-12-11 (3390 rows, 22 kinds, newest created_at_ts 2026-12-09 18:28:57Z):
--   * after the cut, 0 rows still contain input_value=, [SQL:, [parameters:], prompt,
--     reasoning_trace, a "response" key, or a quoted JSON object
--   * 0 errors contain a dream arm key ("arm": "dream" or "control")
--   * extra_forbidden survives on all 8 rows that had it; Unknown kind survives on all 2207
--   * the longest remaining error is 285 characters
--   * 98 legacy.message rows: error is Unknown kind; the prompts stay in payload, which this view
--     does not select
--   * correlation_id is at most 36 characters
-- bus_fallback_alert_state is one bookkeeping row: id, last_alerted_threshold, last_count,
-- last_evaluated_at, last_alert_sent_at, last_alert_status (the word sent, failed, or error, written by
-- services/orion-sql-writer/app/fallback_watch.py; error means the notify call raised), updated_at. The alert body (kinds and counts)
-- is not stored here. Neither table is on orion/sky_trail/blind.py BLIND_COLUMNS. dream_cycle
-- stays revoked by scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql.
--
-- The view is security_barrier and security_invoker=false, so it reads as its owner (postgres)
-- and a filter cannot pull payload out through a function. orion_readonly is revoked on the base
-- table, including each column, so payload stays denied.
--
-- Do not add the flag n to regexp_replace. n stops the cut at the first newline, and the body
-- continues on the next line.
-- CREATE OR REPLACE VIEW can add a column at the end. It cannot drop or reorder one. To narrow
-- the view, drop it in the undo and create it again.
--
-- Hand-applied. Not a migration: CREATE VIEW, GRANT, and REVOKE are not on the post-pull
-- auto-apply allowlist (scripts/apply_post_pull_migrations.py). A rebuilt database gets the
-- table back from sql-writer at boot, and this view only by re-running this file.
-- Apply only after this file is on main. The blind gate treats a readable relation this file
-- does not yet name as residue (scripts/check_orion_readonly_blind_live.py).
-- Idempotent.
--
-- Census re-run (numbers age; the table is not growing while the watcher holds last_count at 0):
--   docker exec orion-athena-sql-db psql -U postgres -d conjourney -c "SELECT count(*), count(DISTINCT kind), max(created_at_ts) FROM bus_fallback_log"
--
-- Apply (from the host, primary checkout on main):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-11_grant_orion_readonly_bus_fallback_meta.sql
--
-- Verify (as postgres; expect t, f, f, t):
--   SELECT has_table_privilege('orion_readonly', 'public.bus_fallback_log_meta', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.bus_fallback_log', 'SELECT'),
--          has_column_privilege('orion_readonly', 'public.bus_fallback_log', 'payload', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.bus_fallback_alert_state', 'SELECT');
-- As orion_readonly: SELECT kind, count(*) FROM bus_fallback_log_meta GROUP BY 1 returns rows,
-- and SELECT payload FROM bus_fallback_log is denied.
--
-- Undo:
--   REVOKE SELECT ON public.bus_fallback_log_meta FROM orion_readonly;
--   DROP VIEW IF EXISTS public.bus_fallback_log_meta;
--   REVOKE SELECT ON public.bus_fallback_alert_state FROM orion_readonly;

BEGIN;

REVOKE SELECT ON public.bus_fallback_log FROM orion_readonly;
REVOKE SELECT (id, kind, correlation_id, payload, created_at, created_at_ts, error)
    ON public.bus_fallback_log FROM orion_readonly;

CREATE OR REPLACE VIEW public.bus_fallback_log_meta
WITH (security_barrier = true, security_invoker = false) AS
SELECT kind,
       regexp_replace(
         coalesce(error, ''),
         '(input_value=|\[SQL:|\[parameters:|LINE [0-9]+:|DETAIL:).*',
         '[redacted]',
         'g'
       ) AS error,
       created_at_ts,
       correlation_id
  FROM public.bus_fallback_log;

GRANT SELECT ON public.bus_fallback_log_meta TO orion_readonly;
GRANT SELECT ON public.bus_fallback_alert_state TO orion_readonly;

COMMIT;
