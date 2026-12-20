-- Let Orion read act_links through a named-column security_barrier view in orion_scope (Layer A4 / R29).
-- Not a migration. Not applied by merging this file.
-- Apply only after services/orion-sql-db/manual_migration_act_links_v1.sql is applied and Juniper approves
-- this exact command, through scripts/apply_orion_readonly_grant.py once on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql
--
-- public.act_links stays closed to orion_readonly. The view exposes named columns only so any future
-- internal column on public.act_links stays hidden until added here.
--
-- Blind-gate preservation (issue #4858 / PR #3183): mirrors orion_scope.grammar_acts by hiding any link
-- whose evidence_ref starts with curiosity_replica_plan: or whose from_act_id / to_act_id belongs to a
-- curiosity_replica_plan: act in public.grammar_acts. The view runs as its owner with security_barrier=true,
-- so orion_readonly needs no grant on public.act_links or public.grammar_acts.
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
   AND NOT EXISTS (
         SELECT 1
           FROM public.grammar_acts g
          WHERE g.act_id IN (l.from_act_id, l.to_act_id)
            AND coalesce(g.object_ref, '') LIKE 'curiosity_replica_plan:%'
       );

REVOKE ALL ON public.act_links FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.act_links TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON orion_scope.act_links FROM orion_readonly;
--   DROP VIEW IF EXISTS orion_scope.act_links;
