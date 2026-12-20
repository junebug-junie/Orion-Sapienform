-- Let Orion inspect the shared model-call counter and its limits through orion_scope views
-- (issue #5159, Step 7a; docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, line 755).
-- Not a migration. Not applied by merging this file. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_model_call_budget_v1.sql and only after
-- Juniper says yes to this exact command, through scripts/apply_orion_readonly_grant.py once
-- this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql
--
-- public.model_call_budget_event stays closed to orion_readonly. orion_scope.model_call_budget_event
-- exposes named columns only so any column added later stays hidden until listed here.
-- orion_scope.model_call_budget_status shows rolling 24h and 1h counts beside the spec limits
-- (600/24h total, 120/24h max exploration share, bands 100/250/150/100, 15/h Denver daytime 06:00-19:00;
-- the live running exploration share comes from MODEL_CALL_EXPLORATION_SHARE, default 0).
-- Not in scripts/check_orion_readonly_blind_live.py GRANT_FILES until this file is applied.
-- Adding it before the apply makes the next deploy fail grant_missing.
--
-- Checked against orion/dream/introspect_sql.py and scripts/check_orion_readonly_blind_live.py:
-- model_call_budget_event is not an experiment-arm table and holds no blind columns.
-- Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;

CREATE OR REPLACE VIEW orion_scope.model_call_budget_event AS
  SELECT e.call_id,
         e.use_kind,
         e.band,
         e.band_group,
         e.status,
         e.reserved_at,
         e.hourly_claimed_at,
         e.consumed_at,
         e.refunded_at,
         e.refund_reason,
         e.caller_ref,
         e.gpu_lease_id,
         e.plan_batch_id
    FROM public.model_call_budget_event e;

CREATE OR REPLACE VIEW orion_scope.model_call_budget_status AS
  WITH counts AS (
    SELECT
      now() AS as_of,
      (EXTRACT(HOUR FROM now() AT TIME ZONE 'America/Denver') >= 6
       AND EXTRACT(HOUR FROM now() AT TIME ZONE 'America/Denver') < 19) AS is_daytime_denver,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS total_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.use_kind = 'replicant'
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS replicant_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.use_kind = 'explorer'
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS explorer_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.use_kind = 'investigation'
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS investigation_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.use_kind IN ('explorer', 'investigation')
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS exploration_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.band_group = 'bands_0_1'
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS bands_0_1_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.band_group = 'band_2'
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS band_2_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.band_group = 'band_3'
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS band_3_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.band_group = 'bands_4_5'
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS bands_4_5_used_24h,
      COUNT(*) FILTER (
        WHERE e.status <> 'refunded' AND e.hourly_claimed_at IS NOT NULL
          AND e.hourly_claimed_at > now() - interval '1 hour' AND e.hourly_claimed_at <= now()
      )::integer AS hourly_used_1h,
      COUNT(*) FILTER (
        WHERE e.status = 'refunded'
          AND e.reserved_at > now() - interval '24 hours' AND e.reserved_at <= now()
      )::integer AS refunded_24h
    FROM public.model_call_budget_event e
  )
  SELECT
    c.as_of,
    600::integer AS daily_total_limit,
    120::integer AS exploration_share_max,
    100::integer AS bands_0_1_limit,
    250::integer AS band_2_limit,
    150::integer AS band_3_limit,
    100::integer AS bands_4_5_limit,
    15::integer AS daytime_hourly_limit,
    'America/Denver'::text AS daytime_tz,
    6::integer AS daytime_start_hour,
    19::integer AS daytime_end_hour,
    c.is_daytime_denver,
    c.total_used_24h,
    GREATEST(0, 600 - c.total_used_24h)::integer AS total_remaining_24h,
    c.replicant_used_24h,
    c.explorer_used_24h,
    c.investigation_used_24h,
    c.exploration_used_24h,
    c.bands_0_1_used_24h,
    GREATEST(0, 100 - c.bands_0_1_used_24h)::integer AS bands_0_1_remaining_24h,
    c.band_2_used_24h,
    GREATEST(0, 250 - c.band_2_used_24h)::integer AS band_2_remaining_24h,
    c.band_3_used_24h,
    GREATEST(0, 150 - c.band_3_used_24h)::integer AS band_3_remaining_24h,
    c.bands_4_5_used_24h,
    GREATEST(0, 100 - c.bands_4_5_used_24h)::integer AS bands_4_5_remaining_24h,
    c.hourly_used_1h,
    CASE WHEN c.is_daytime_denver THEN GREATEST(0, 15 - c.hourly_used_1h)::integer ELSE NULL END AS hourly_remaining_1h,
    c.refunded_24h
  FROM counts c;

REVOKE ALL ON public.model_call_budget_event FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.model_call_budget_event TO orion_readonly;
GRANT SELECT ON orion_scope.model_call_budget_status TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW IF EXISTS orion_scope.model_call_budget_status; DROP VIEW IF EXISTS orion_scope.model_call_budget_event;
