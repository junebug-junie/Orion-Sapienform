-- Let Orion read the conversation threads: what was talked about, what is still owed, and how the keeper sorted it.
-- Named columns of all six tables. raw_answer and dropped are included: the leak guard runs as this role and has to read every
-- word it guards, and there is no privacy line between Orion and Juniper. Any column added later stays closed until reviewed.
-- Not an experiment table: checked against orion/blind_registry.py on 2026-12-29. No arm, no draw, no hidden half. The
-- untangler's later side table is a blind one. It is not here and does not belong here.
--
-- Not a migration. Idempotent. THE ORDER MATTERS, because these tables hold chat words:
--   1. services/orion-sql-db/manual_migration_chat_threads_v1.sql is live, and the keeper is still OFF
--      (CHAT_THREADS_KEEP_ENABLED=false in the live .env of orion-memory-consolidation). The tables are empty.
--   2. This file, once it is on origin/main, with the service grants and a try as each login that runs the guard:
--        .venv/bin/python scripts/threads_open_reads.py
--      Exit 0, or the pull request in step 3 is not merged.
--      It must be live BEFORE the pull request that puts these tables in the leak guard is merged. The guard
--      (GUARD_MEMORY_SQL, orion/memory/mesh_edge.py) runs as orion_readonly and refuses every outward post when it cannot
--      read a table it names.
--   3. That pull request (branch feat/threads-block) is merged and live, and a dry run refuses an invented thread quote.
--   4. Only then the keeper is switched on, and the first words arrive.
-- Step 4 can not come first: the keeper refuses to start while its own code has no guard for these tables and no outage check
-- (what_is_missing, services/orion-memory-consolidation/app/chat_threads.py). So at step 2 there is no word to read.
-- Not in GRANT_FILES of scripts/check_orion_readonly_blind_live.py until applied: earlier, the next deploy fails grant_missing.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (thread_id, title, opened_turn, created_at) ON public.chat_thread TO orion_readonly;
GRANT SELECT (move_id, seq, thread_id, kind, turn_id, side, quote, owed_by, closes, responds_to, other_move, other_turn, other_thread, source_ref,
              because, made_by, by_model, made_in_turn, fix_id, right_place, prompted_by, read_turns, said_at, created_at)
  ON public.chat_thread_move TO orion_readonly;
GRANT SELECT (thread_id, version, title, gist, story, why_now, model, prompt_version, run_id, created_at) ON public.chat_thread_telling TO orion_readonly;
GRANT SELECT (turn_id, read_no, outcome, attempts, refused, last_refusal, asked_at, shown, input_sha256, juniper_sha256, orion_sha256, raw_answer,
              dropped, left_out, model, prompt_version, latency_ms, finished_at)
  ON public.chat_thread_keep TO orion_readonly;
GRANT SELECT (day, outcome, turns_read, turns_skipped, moves_added, joins, joins_doubted, told, waiting, untold, checked, refused, model,
              prompt_version, latency_ms, finished_at)
  ON public.chat_thread_night TO orion_readonly;
GRANT SELECT (outage_id, reason, started_at, detail, notified_at, notice_id, notify_tries, closed_at, recovery_notified_at)
  ON public.chat_thread_outage TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.chat_thread, public.chat_thread_move, public.chat_thread_telling, public.chat_thread_keep,
--       public.chat_thread_night, public.chat_thread_outage FROM orion_readonly;
