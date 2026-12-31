-- Let Orion read act_links through a named-column security_barrier view in orion_scope (Layer A4 / R29).
-- Not a migration. Not applied by merging this file.
-- Apply only after services/orion-sql-db/manual_migration_act_links_v1.sql is applied and Juniper approves
-- this exact command, through scripts/apply_orion_readonly_grant.py once on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql
--
-- public.act_links stays closed to orion_readonly. The view exposes named columns only so any future
-- internal column on public.act_links stays hidden until added here.
--
-- Blind-gate preservation (issue #4858 / PR #3183): fail-closed against orion_scope.grammar_acts.
-- BOTH from_act_id and to_act_id MUST resolve to visible rows in orion_scope.grammar_acts, so:
--   1. Any link touching a curiosity_replica_plan: act stays hidden (dropped by orion_scope.grammar_acts).
--   2. Any link whose endpoint is not a real grammar_acts row (e.g. a non-act temporal_self_event or
--      replica_thought id) can NEVER leak through this view.
--   3. evidence_ref also refuses curiosity_replica_plan: prefixes and replica arm words.
-- The view runs as its owner with security_barrier=true, so orion_readonly needs no grant on
-- public.act_links or public.grammar_acts.
--
-- Not in scripts/check_orion_readonly_blind_live.py GRANT_FILES until this file is applied live.
-- Adding it before the apply makes the next deploy fail grant_missing.
-- Idempotent.

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE SCHEMA IF NOT EXISTS orion_scope;

CREATE OR REPLACE VIEW orion_scope.act_links
  WITH (security_barrier = true) AS
SELECT l.from_act_id,
       l.to_act_id,
       l.kind,
       l.evidence_ref,
       l.written_by,
       l.observed_at,
       l.written_at
  FROM public.act_links l
 WHERE coalesce(l.evidence_ref, '') NOT LIKE 'curiosity_replica_plan:%'
   AND coalesce(l.evidence_ref, '') !~* '\ytreated\y|\ycontrol\y|\yholdback\y|\yreplica_order\y|\yarm[[:space:]]*[=:]'
   AND EXISTS (
         SELECT 1
           FROM orion_scope.grammar_acts g_from
          WHERE g_from.act_id = l.from_act_id
       )
   AND EXISTS (
         SELECT 1
           FROM orion_scope.grammar_acts g_to
          WHERE g_to.act_id = l.to_act_id
       );

REVOKE ALL ON public.act_links FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.act_links TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON orion_scope.act_links FROM orion_readonly;
--   DROP VIEW IF EXISTS orion_scope.act_links;
