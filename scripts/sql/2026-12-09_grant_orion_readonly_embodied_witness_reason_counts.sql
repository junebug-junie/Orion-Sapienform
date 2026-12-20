-- Let Orion's read-only role read how often the body car's camera witness gave each answer
-- (body car Phase 6, docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md section 6.4).
--
-- Why: a drive whose before frame is gone reads witness_reason 'late_pair' (issue #4791). Phase 6 pins the
-- before frame so that should stop. This view makes the rate visible: one row per day, source and
-- witness_reason, with a count. A readout only. It feeds no model and no posterior.
--
-- What it exposes: day (UTC date of stored_at, Athena's clock), source (orion / rc / attended_operator),
-- witness_reason (a code word; 'none' when no witness answered) and n. Counts and code words only: no why
-- text, no operator name, no frames. orion_readonly already reads embodied_action itself
-- (scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql), so this opens nothing new.
--
-- The view is made here, not in services/orion-sql-db/manual_migration_embodied_body_v2.sql: a view is a
-- SELECT, and neither SELECT nor GRANT is on the post-pull auto-apply allowlist. Apply this AFTER that
-- migration (the table must exist). Idempotent: re-running is safe. Apply (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_embodied_witness_reason_counts.sql

BEGIN;

CREATE OR REPLACE VIEW public.embodied_witness_reason_counts AS
SELECT (stored_at AT TIME ZONE 'UTC')::date AS day,
       COALESCE(source, 'unknown') AS source,
       COALESCE(witness_reason, 'none') AS witness_reason,
       count(*) AS n
  FROM public.embodied_action
 GROUP BY 1, 2, 3;

GRANT SELECT ON public.embodied_witness_reason_counts TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.embodied_witness_reason_counts FROM orion_readonly; DROP VIEW IF EXISTS public.embodied_witness_reason_counts;
-- Verify (expect t, f):
--   SELECT has_table_privilege('orion_readonly', 'public.embodied_witness_reason_counts', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.embodied_witness_reason_counts', 'INSERT');
