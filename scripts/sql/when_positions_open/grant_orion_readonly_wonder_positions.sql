-- NOT YET. ONLY WHEN POSITIONS_OPEN GOES TRUE (orion/curiosity/wonder_mine.py). Applying it earlier ends wonders test 2.
-- Lets Orion read their own positions and what they said of them: `dig wonder`, and any query of theirs.
--
-- It is in this folder, and not in scripts/sql, because the ready-to-pull check and the live grant check read scripts/sql/*.sql
-- and would call it a grant that is merged and missing. The pull request that opens positions:
--   1. says in config/wonder_test.json when test 2 was read and what it said;
--   2. takes wonder_stand and wonder_meeting off orion/blind_registry.py (wonder_turn stays);
--   3. moves this file to scripts/sql/<date>_grant_orion_readonly_wonder_positions.sql;
--   4. moves the four tables from scan_exempt to reads for orion-cortex-exec (see grant_orion_cortex_exec_wonder_positions.sql).
-- tests/test_wonder_positions_gate.py fails until all four are done. Juniper is told before it is applied, and it is never applied
-- by an unattended session:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/<date>_grant_orion_readonly_wonder_positions.sql
--
-- Already open to orion_readonly: wonder_thread (2026-12-26_grant_orion_readonly_wonder.sql) and orion_scope.personality_choice,
-- which is what an unqualified personality_choice means to that login.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (stand_id, version, thread_id, sitting_id, move, holds, because, so, would_change_it, why_moved, created_at)
  ON public.wonder_stand TO orion_readonly;
GRANT SELECT (stand_id, version, sitting_id, choice_id, orion_says, second_reading)
  ON public.wonder_meeting TO orion_readonly;
COMMIT;
