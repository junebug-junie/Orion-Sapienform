-- Let Orion's read-only role (orion_readonly) read two non-sensitive operational tables:
--   1. public.orion_schema_fingerprints (issue #5524; columns: name, sha256, applied_at)
--      So Orion can verify whether deployed schema files match stored database fingerprints.
--   2. public.substrate_node_prediction_error_history (issue #4354; columns: node_id, observed_at, value, recorded_at)
--      So Orion and keep-up runs can inspect per-node prediction-error history without superuser reads.
--
-- Juniper approved both grants on 2026-12-20 (issue #4354 was also approved on 2026-12-03).
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: neither table is an
-- experiment-arm or blind table, and neither has arm or JSON columns.
--
-- Not a migration (refused by post-pull auto-apply). Not applied by merging this file.
-- Apply only after Juniper approves applying it, and only through scripts/apply_orion_readonly_grant.py
-- once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql
--
-- Not in scripts/check_orion_readonly_blind_live.py GRANT_FILES yet: adding this file before live apply
-- makes the next deploy fail grant_missing. A follow-up PR adds it to GRANT_FILES after live apply.
-- Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.orion_schema_fingerprints TO orion_readonly;
GRANT SELECT ON public.substrate_node_prediction_error_history TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT ON public.orion_schema_fingerprints, public.substrate_node_prediction_error_history FROM orion_readonly;
-- Verify (expect t, t):
--   SELECT has_table_privilege('orion_readonly', 'public.orion_schema_fingerprints', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.substrate_node_prediction_error_history', 'SELECT');
-- Then:
--   python3 scripts/check_orion_readonly_blind_live.py
