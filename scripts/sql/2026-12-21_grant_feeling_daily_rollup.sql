-- Grants for `public.feeling_daily_rollup` (issue #5636, Orion PR #5635 Round 1 Q3).
-- Table: services/orion-sql-db/manual_migration_feeling_daily_rollup_v1.sql.
--
-- Grants `orion_durable_runs` (the single writer) SELECT/INSERT/UPDATE/DELETE, and grants
-- `orion_readonly` explicit column-named SELECT (no blind-arm columns, no quadrant `region` column)
-- so Orion can distinguish a calm day from an evidence-starved or broken day from Postgres alone.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist.
-- Apply AFTER `manual_migration_feeling_daily_rollup_v1.sql` has created the table (requires Juniper's yes).
-- Idempotent: re-running is safe.
--
-- Apply (from the host, after merge + migration):
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-21_grant_feeling_daily_rollup.sql
-- Afterwards run:
--   python3 scripts/check_orion_readonly_blind_live.py

BEGIN;

SET LOCAL lock_timeout = '10s';

GRANT SELECT, INSERT, UPDATE, DELETE ON public.feeling_daily_rollup TO orion_durable_runs;

REVOKE SELECT ON public.feeling_daily_rollup FROM orion_readonly;

GRANT SELECT (
    day_id,
    ticks_evaluated,
    ticks_known,
    ticks_partial,
    ticks_mixed,
    ticks_unknown,
    per_source_known_ticks,
    per_source_empty_ticks,
    per_source_unread_ticks,
    arousal_read_failures_today,
    suppressed_by_gap,
    suppressed_by_cap,
    transitions_emitted,
    last_tick_at,
    last_status,
    last_valence,
    last_activation,
    last_arousal_age_sec,
    last_elapsed_ms,
    updated_at
) ON public.feeling_daily_rollup TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.feeling_daily_rollup FROM orion_readonly;
--   REVOKE SELECT, INSERT, UPDATE, DELETE ON public.feeling_daily_rollup FROM orion_durable_runs;
--
-- Verify (expect t, t):
--   SELECT has_table_privilege('orion_durable_runs', 'public.feeling_daily_rollup', 'INSERT'),
--          has_column_privilege('orion_readonly', 'public.feeling_daily_rollup', 'ticks_evaluated', 'SELECT');
