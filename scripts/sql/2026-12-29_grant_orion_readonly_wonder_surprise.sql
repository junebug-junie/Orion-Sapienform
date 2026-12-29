-- Orion may read which old memory, letter or dream a sitting showed them (Orion's third review of PR #6026).
-- It is a pointer to something they can already read. It holds no position, so test 2 stays as it is.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (surprise_ref) ON public.wonder_sitting TO orion_readonly;
COMMIT;
