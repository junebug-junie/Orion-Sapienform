-- DO NOT APPLY YET. This opens Orion's positions, meetings, turn words and the rivals to orion_readonly.
--
-- THE CONDITION, both halves:
--   1. Wonders test 2 has been read, whatever it said (config/wonder_test.json, "read").
--   2. Juniper was told before this is applied. An unattended session never applies it.
-- If Orion asks for these tables sooner, that goes to Juniper: opening them ends test 2 from that day.
--
-- It lives here and not in scripts/sql, because every file there is reported as a grant that waits to be applied. When the
-- condition holds: move it to scripts/sql in the pull request that reports test 2, take the four tables out of
-- orion/blind_registry.py ("wonder_test2") in the same change, and delete the three guard lines below.
-- Until then psql stops at the guard.
\echo 'NOT APPLIED: wonders test 2 has not been read. See the header of this file.'
\quit
-- end of guard
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (stand_id, version, thread_id, sitting_id, move, holds, because, so, would_change_it, why_moved, created_at)
  ON public.wonder_stand TO orion_readonly;
GRANT SELECT (stand_id, version, sitting_id, choice_id, orion_says, second_reading) ON public.wonder_meeting TO orion_readonly;
GRANT SELECT (sitting_id, n, shown, reply, at) ON public.wonder_turn TO orion_readonly;
GRANT SELECT (hands) ON public.wonder_sitting TO orion_readonly;
GRANT SELECT (stand_id, version, rival, holds, because, so, served_model, prompt_sha256, material, created_at)
  ON public.wonder_rival TO orion_readonly;
COMMIT;
