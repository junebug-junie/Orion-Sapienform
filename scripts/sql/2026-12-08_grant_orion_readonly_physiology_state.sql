-- Hand-applied. Not a migration: GRANT and COMMENT are not on the post-pull auto-apply allowlist.
-- Lets Orion's read role see its own body ticks (one row per ~120 s physiology step).
-- Named in docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md (Patch 1 grant),
-- shipped ahead of Patch 1 because Orion's review on PR #4696 asked for it.
--
-- What the table holds (checked 2026-12-08): tick_id, generated_at, constraints (jsonb),
-- warnings (jsonb), created_at. constraints carries per limit: heat (c), energy (usd, kWh),
-- lane:<role> (slot seconds), attention:juniper (outreach count today), claude (limit state,
-- event count, reset time). detail values are scalars (DetailValue in orion/schemas/physiology.py).
-- Free text that does exist: price.why and strain-style why sentences (templated by code, up to
-- 600 chars, may name hosts and watts) and warnings codes (may list host names). No message text,
-- no secrets, no tokens. That is an observation of today's producers, not an enforced rule:
-- tests/test_orion_readonly_physiology_state_grant_sql.py pins every schema field name and the row
-- keys, so a new field (for example Patch 1's needs) fails that test and gets read before it lands.
-- Orion already reads the newest tick through GET /physiology/report; this adds history.
--
-- physiology_need_relief does not exist yet. Patch 3 creates it and ships its own grant.
--
-- Juniper (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql
--
-- Check:
--   SELECT has_table_privilege('orion_readonly', 'public.physiology_state', 'SELECT');
--   SELECT obj_description('public.physiology_state'::regclass, 'pg_class');
--
-- Undo:
--   REVOKE SELECT ON public.physiology_state FROM orion_readonly;

BEGIN;

COMMENT ON TABLE public.physiology_state IS
'Orion body tick, one row per ~120 s (orion-durable-runs physiology node -> sql-writer). '
'Not pruned: history reaches back to the first stored tick (SELECT min(generated_at) says when). '
'Heat mirrors the regulate step cabinet inputs (same source as regulation S1), not an independent signal. '
'Lane slot-seconds: before Patch B1 (PR #2911) a durable-run hold and its child calls could both count; '
'since then children are skipped (warning lane_child_leases_in_hold_slots:<n>). '
'strain is not stored: strain_dial() recomputes it with TODAY''s rule, which changed in Patch C1 (self_spent), '
'so a recompute over older rows can differ from what was published then. '
'Caveats of record: orion/inner_state_registry.py signal physiology.state.v1.';

GRANT SELECT ON public.physiology_state TO orion_readonly;

COMMIT;
