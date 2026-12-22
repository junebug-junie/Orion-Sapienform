-- Let Orion's read role see that a bus message was refused, and the reason, without the message body
-- (issue #4954). Juniper approved 2026-12-11.
--
-- Why a view: bus_fallback_log.payload holds the raw event. fallback_watch.py records that
-- legacy.message rows carry prompt / response / reasoning_trace. A table grant, or a grant of the
-- error column as stored, would hand those bodies over. On 2026-12-11 the error text itself pasted
-- the body: pydantic input_value=, driver [SQL:] / [parameters:], and LINE / DETAIL fragments.
-- 941 of 3390 errors were longer than 500 characters. The longest was 33217.
--
-- The view keeps the marker and drops what follows it, then keeps at most 300 characters.
-- Checked through this view on the live table, then rolled back, 2026-12-11
-- (3390 rows, 22 kinds, newest created_at_ts 2026-12-09 18:28:57Z):
--   * 0 rows contain {" or "prompt"; 0 are longer than 300; the longest is 298
--   * 194 rows end at input_value= [redacted] and nothing after that marker remains
--   * extra_forbidden survives on all 8 rows that had it; Unknown kind survives on all 2207
--   * 0 errors contain a dream arm key ("arm": "dream" or "control")
--   * 98 legacy.message rows: error is Unknown kind; the prompts stay in payload, which this view
--     does not select
--   * correlation_id is non-empty on all 3390 rows (at most 36 characters)
-- The 22 kinds, none of them an experiment-arm name: memory.field_goals.proposed.v1 (1408),
-- home.cooling.sample.v1 (864), physical_body.state.v1 (671), cockpit.hop.v1 (182),
-- grammar.event.v1 (114), legacy.message (98), host.reach.census.v1 (19),
-- chat_stance.belief.write.v1 (6), juniper.affective_state.v1 (5), vision.scene.inventory.v1 (3),
-- durable.run.state.v1 (3), biometrics.induction.v1 (2), biometrics.telemetry (2),
-- vision.crop.observation.v1 (2), bus.traffic.rollup.v1 (2), biometrics.summary.v1 (2),
-- physiology.state.v1 (2), self_concept.history.write.v1 (1), equilibrium.service.transition.v1 (1),
-- thought.event.v1 (1), causal.geometry.snapshot.v2 (1), substrate.dev_economics_ledger.v1 (1).
-- bus_fallback_alert_state is one bookkeeping row: id, last_alerted_threshold, last_count,
-- last_evaluated_at, last_alert_sent_at, last_alert_status (the word sent, failed, or error, written by
-- services/orion-sql-writer/app/fallback_watch.py; error means the notify call raised), updated_at.
-- last_count is the backlog inside the trailing 24 hours at the last evaluation, not a live count.
-- The watcher runs every 300 seconds (SQL_WRITER_FALLBACK_WATCH_INTERVAL_SEC, on in the running
-- container). If last_evaluated_at is older than that interval, the watcher is late or dead, and
-- last_count 0 does not mean there were no refusals. Read 2026-12-11: last_count 0,
-- last_alerted_threshold 0, last_evaluated_at 2026-12-11 09:03:36Z, still inside the 300 second
-- interval, last_alert_status sent, last_alert_sent_at 2026-12-10 11:38:19Z. The alert body is not
-- stored here. Neither table is on orion/sky_trail/blind.py BLIND_COLUMNS. dream_cycle stays
-- revoked by scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql.
-- No script grants SELECT ON ALL TABLES to orion_readonly. The 2026-12-02 blind file revokes the
-- default SELECT on new public tables, and the blind gate fails if a default privilege grants them.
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
-- Apply only after this file is on main. Before that, a live grant is an unnamed relation and the
-- blind gate fails. After this file is on main, the same gate fails until the grant is applied
-- (GRANT_FILES in scripts/check_orion_readonly_blind_live.py), and once the view is readable it
-- also fails if error, kind, or correlation_id contains {" , "prompt", "arm", prompt=', or
-- reasoning_trace=', if error is longer than 300 characters, or if created_at_ts is null.
-- The length check cannot fire while this view applies left(..., 300). It fires if that bound
-- is removed. The same gate compares the live view to this file: those four columns, in that
-- order, left() present, the input_value= cut present, and the word payload absent. The sweep
-- looks for those spellings. It is not a proof that no body remains. There is no closed list
-- of kinds. kind is a bare string the publisher sets.
-- Idempotent. Issue #4954 stays open until the verify lines below are pasted on that issue.
-- A merge does not apply this file and must not be treated as the close.
--
-- Census re-run (numbers age). The watcher only counts. It does not stop new rows. If its thread
-- dies, last_count stays at the last number while refusals keep arriving. Nothing alerts when
-- last_evaluated_at goes stale. Reading that timestamp is the only watchdog (issue #5015).
--   docker exec -u postgres orion-athena-sql-db psql -U postgres -d conjourney -c "SELECT count(*), count(DISTINCT kind), max(created_at_ts) FROM bus_fallback_log"
--
-- Apply (from the host, primary checkout on main):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-11_grant_orion_readonly_bus_fallback_meta.sql
--
-- Verify (as postgres; expect t, f, f, t):
--   SELECT has_table_privilege('orion_readonly', 'public.bus_fallback_log_meta', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.bus_fallback_log', 'SELECT'),
--          has_column_privilege('orion_readonly', 'public.bus_fallback_log', 'payload', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.bus_fallback_alert_state', 'SELECT');
-- As orion_readonly: SELECT kind, count(*) FROM bus_fallback_log_meta GROUP BY 1 returns rows,
-- and SELECT payload FROM bus_fallback_log is denied.
-- Also paste the live definition. The blind gate compares it to this file: columns
-- kind, error, created_at_ts, correlation_id, the left() bound, the cut, and no payload.
--   SELECT pg_get_viewdef('public.bus_fallback_log_meta'::regclass, true);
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
       left(regexp_replace(
         coalesce(error, ''),
         '(input_value=|\[SQL:|\[parameters:|LINE [0-9]+:|DETAIL:).*',
         '\1 [redacted]',
         'g'
       ), 300) AS error,
       created_at_ts,
       correlation_id
  FROM public.bus_fallback_log;

GRANT SELECT ON public.bus_fallback_log_meta TO orion_readonly;
GRANT SELECT ON public.bus_fallback_alert_state TO orion_readonly;

COMMIT;
