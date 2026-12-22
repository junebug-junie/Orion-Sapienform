-- Let Orion inspect the shared model-call counter, its limits, effective exploration share, and
-- counted-not-carded refusals through orion_scope views
-- (issue #5159 Step 7a, issue #5571 Step 7b; docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, line 755).
-- Not a migration. Not applied by merging this file. WAITS FOR JUNIPER'S YES.
-- Apply AFTER services/orion-sql-db/manual_migration_model_call_budget_v1.sql, _v2.sql and _v3.sql
-- (v3 adds work_key, attempts, last_refused_at and dispatched_at, which these views read), and only after Juniper says yes
-- to this exact command, through scripts/apply_orion_readonly_grant.py once this file is the copy
-- on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql
--
-- public.model_call_budget_event and public.model_call_budget_refusal stay closed to orion_readonly.
-- orion_scope.model_call_budget_event exposes named columns only so any column added later stays
-- hidden until listed here.
-- orion_scope.model_call_budget_status shows rolling 24h and 1h counts beside the spec limits
-- (600/24h total, 120/24h max exploration share, bands 100/250/150/100, 15/h Denver daytime 06:00-19:00),
-- plus exploration_share_effective (latest stamped MODEL_CALL_EXPLORATION_SHARE; NULL until a caller
-- has run), exploration_remaining_effective_24h, refused_work_24h (pieces of work refused),
-- refused_24h (the largest single ask of each piece of work, summed: ten one-call asks from one run are 1), refused_by_reason_24h (JSONB,
-- the same per reason; work refused for two reasons is in both), exploration_share_observed_at,
-- refused_events_24h (attempts: one call refused 20 times is 1 piece of work and 20 attempts), and exploration_share_min_24h /
-- exploration_share_max_24h (24h spread across stamped shares so multi-caller disagreement or a
-- mid-day setting change is visible).
-- exploration_share_effective has no time window. exploration_share_observed_at says when it was stamped,
-- so an old stamp does not read as today's setting. The stamp is the calling process's own setting.
-- refused_work_24h, refused_24h and refused_events_24h count only the budget saying no. A row counts by its
-- last attempt, so refused_events_24h can include attempts up to one hour older than the window. call_not_found
-- and call_not_reserved are caller mistakes: they stay in refused_by_reason_24h, so its sum can be
-- larger than refused_24h. call_swept (the sweeper took the slot back first) is the budget saying no,
-- so refused_24h and refused_events_24h both count it.
-- In model_call_budget_event, consumed with refund_reason 'swept_sent' was counted without a receipt: it was sent
-- and its caller never came back. exploration_share_effective NULL means no caller has ever asked the counter.
-- New columns are appended at the end of both views so CREATE OR REPLACE VIEW stays idempotent.
-- In scripts/check_orion_readonly_blind_live.py GRANT_FILES since issue #5575. Applied live before
-- refused_work_24h and dispatched_at were added (issue #5619, issue #5620): run it again to get those columns. It adds no new grant.
--
-- Checked against orion/dream/introspect_sql.py and scripts/check_orion_readonly_blind_live.py:
-- model_call_budget_event and model_call_budget_refusal are not experiment-arm tables and hold no
-- blind columns or arm keys.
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
         e.plan_batch_id,
         e.exploration_share_at_reserve,
         e.dispatched_at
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
  ),
  effective_share AS (
    SELECT latest.share::integer AS exploration_share_effective,
           latest.observed_at AS exploration_share_observed_at
    FROM (
      (
        SELECT e.exploration_share_at_reserve AS share,
               e.reserved_at AS observed_at,
               0 AS source_priority
        FROM public.model_call_budget_event e
        WHERE e.exploration_share_at_reserve IS NOT NULL
          AND e.reserved_at <= now()
        ORDER BY e.reserved_at DESC
        LIMIT 1
      )
      UNION ALL
      (
        SELECT r.exploration_share_at_refusal AS share,
               COALESCE(r.last_refused_at, r.refused_at) AS observed_at,
               1 AS source_priority
        FROM public.model_call_budget_refusal r
        WHERE COALESCE(r.last_refused_at, r.refused_at) <= now()
        ORDER BY COALESCE(r.last_refused_at, r.refused_at) DESC
        LIMIT 1
      )
    ) latest
    ORDER BY latest.observed_at DESC, latest.source_priority ASC
    LIMIT 1
  ),
  refusals_24h AS (
    SELECT COALESCE(r.work_key, r.refusal_id) AS work,
           r.reason,
           r.requested_count,
           r.attempts,
           r.exploration_share_at_refusal
    FROM public.model_call_budget_refusal r
    WHERE COALESCE(r.last_refused_at, r.refused_at) > now() - interval '24 hours'
      AND COALESCE(r.last_refused_at, r.refused_at) <= now()
  ),
  refusal_counts AS (
    SELECT
      COALESCE(SUM(w.calls), 0)::integer AS refused_24h,
      COALESCE(SUM(w.attempts), 0)::integer AS refused_events_24h,
      COUNT(*)::integer AS refused_work_24h
    FROM (
      SELECT f.work, MAX(f.requested_count) AS calls, SUM(f.attempts) AS attempts
      FROM refusals_24h f
      WHERE f.reason NOT IN ('call_not_found', 'call_not_reserved')
      GROUP BY f.work
    ) w
  ),
  refusal_by_reason AS (
    SELECT COALESCE(jsonb_object_agg(grouped.reason, grouped.cnt), '{}'::jsonb) AS refused_by_reason_24h
    FROM (
      SELECT per_work.reason, SUM(per_work.calls)::integer AS cnt
      FROM (
        SELECT f.reason, f.work, MAX(f.requested_count) AS calls
        FROM refusals_24h f
        GROUP BY f.reason, f.work
      ) per_work
      GROUP BY per_work.reason
    ) grouped
  ),
  share_spread_24h AS (
    SELECT
      MIN(s.share)::integer AS exploration_share_min_24h,
      MAX(s.share)::integer AS exploration_share_max_24h
    FROM (
      SELECT e.exploration_share_at_reserve AS share
      FROM public.model_call_budget_event e
      WHERE e.exploration_share_at_reserve IS NOT NULL
        AND e.reserved_at > now() - interval '24 hours'
        AND e.reserved_at <= now()
      UNION ALL
      SELECT f.exploration_share_at_refusal AS share
      FROM refusals_24h f
    ) s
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
    c.refunded_24h,
    es.exploration_share_effective,
    CASE
      WHEN es.exploration_share_effective IS NOT NULL
      THEN GREATEST(0, es.exploration_share_effective - c.exploration_used_24h)::integer
      ELSE NULL
    END AS exploration_remaining_effective_24h,
    rc.refused_24h,
    rbr.refused_by_reason_24h,
    es.exploration_share_observed_at,
    rc.refused_events_24h,
    ss.exploration_share_min_24h,
    ss.exploration_share_max_24h,
    rc.refused_work_24h
  FROM counts c
  CROSS JOIN refusal_counts rc
  CROSS JOIN refusal_by_reason rbr
  CROSS JOIN share_spread_24h ss
  LEFT JOIN effective_share es ON TRUE;

REVOKE ALL ON public.model_call_budget_event FROM orion_readonly;
REVOKE ALL ON public.model_call_budget_refusal FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.model_call_budget_event TO orion_readonly;
GRANT SELECT ON orion_scope.model_call_budget_status TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW IF EXISTS orion_scope.model_call_budget_status; DROP VIEW IF EXISTS orion_scope.model_call_budget_event;
