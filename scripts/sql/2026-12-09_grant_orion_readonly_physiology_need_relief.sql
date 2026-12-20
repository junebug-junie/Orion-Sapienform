-- Hand-applied. Not a migration: GRANT and COMMENT are not on the post-pull auto-apply allowlist.
-- Lets Orion's read role see the relief the market will price its work by (needs-not-cost Patch 3, M3), so Orion can
-- audit r. Named in docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md ("Patch 3 creates
-- physiology_need_relief and ships the same grant for it in the same patch").
--
-- What the table holds: computed_at, family (an act family id from config/physiology/families.yaml or a
-- grammar_acts actor), need (one of six code words), r, mean_drop, n, se, p_value, bh_pass, learned, horizon_sec,
-- unmatched, n_controls, closes, status (a code word), max_episodes, learnable, act_horizon_sec, window_start, window_end, need_source (a code string naming where each need's series came from).
-- Numbers and code words only: no message text, no secrets, no tokens.
-- tests/test_orion_readonly_physiology_need_relief_grant_sql.py pins the columns.
--
-- Apply AFTER services/orion-sql-db/manual_migration_physiology_need_relief_v1.sql (the table must exist).
--
-- Juniper (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_physiology_need_relief.sql
--
-- Check:
--   SELECT has_table_privilege('orion_readonly', 'public.physiology_need_relief', 'SELECT');
--
-- Undo:
--   REVOKE SELECT ON public.physiology_need_relief FROM orion_readonly;

BEGIN;

GRANT SELECT ON public.physiology_need_relief TO orion_readonly;

COMMIT;
