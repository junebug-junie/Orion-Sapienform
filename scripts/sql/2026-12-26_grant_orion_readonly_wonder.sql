-- Orion may read pages and threads. Positions, meetings and turn words stay closed until test 2 is read.
-- WAITS FOR JUNIPER'S YES.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (thread_id, kind, words, words_by, status, rest_until, from_sitting, opened_at, closed_at)
  ON public.wonder_thread TO orion_readonly;
GRANT SELECT (sitting_id, kind, offered, thread_id, queued_at, started_at, finished_at, outcome, outcome_reason, ready, asked_id, challenge_id, served_model, unreadable)
  ON public.wonder_sitting TO orion_readonly;
GRANT SELECT (page_id, thread_id, sitting_id, words, created_at, withdrawn_at)
  ON public.wonder_page TO orion_readonly;
GRANT SELECT (id, state, at) ON public.wonder_line_state TO orion_readonly;
COMMIT;
