-- What Orion may read of Understanding Steps 1b and 2 (issue #5159).
-- Tables: services/orion-sql-db/manual_migration_understanding_reaches_prime_v1.sql. Apply after it.
--
-- understanding_version.stored_at: when a version was stored, beside the columns Orion already reads.
-- intent_head_start: for each message of Juniper's, whether the turn started from Orion's standing picture. No message text.
--
-- prime_picture_arm is NOT here and must never be: it says which of Prime's thoughts the picture was held back from, and Orion
-- is blind to that until the comparison is read (orion/sky_trail/blind.py). The REVOKE below pins it closed.
--
-- Not a migration: GRANT is not on the post-pull auto-apply allowlist. Idempotent.
-- Apply: python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_intent_head_start.sql
-- Then:  python3 scripts/check_orion_readonly_blind_live.py
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (stored_at) ON public.understanding_version TO orion_readonly;

REVOKE SELECT ON public.intent_head_start FROM orion_readonly;
GRANT SELECT (
    correlation_id,
    at,
    outcome,
    reason,
    version_id,
    picture_age_sec,
    gather_ms,
    mind_ms
) ON public.intent_head_start TO orion_readonly;

REVOKE ALL ON public.prime_picture_arm FROM orion_readonly;
COMMIT;

-- Undo:
--   REVOKE SELECT (stored_at) ON public.understanding_version FROM orion_readonly;
--   REVOKE SELECT ON public.intent_head_start FROM orion_readonly;
