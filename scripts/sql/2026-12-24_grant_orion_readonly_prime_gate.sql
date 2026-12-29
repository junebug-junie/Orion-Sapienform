-- Let Orion read the gate their own acts pass (design docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md):
-- what Prime started, waited for, was refused or ended, and every email Juniper got about it.
-- Also makes the view prime_gate_daily, which counts both for each Denver day. It is here and not in the migration
-- because the pull's automatic apply does not take views. orion-hub does not read it, so no deploy waits for this file.
-- Not a migration. Not applied by merging this file. Apply AFTER
-- services/orion-sql-db/manual_migration_prime_gate_v1.sql and manual_migration_prime_gate_v2_run_now.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: no column holds an experiment arm. The view
-- takes only the time of a thought from prime_thought_attention, never what woke it.
-- One column of the view needs care: chat_sends_on_the_cap leaves out the sources and the door policy named in
-- orion/physiology/attention_pacing.py. A test keeps the two lists equal.
-- messages_*: a message counts when Prime wrote one, and an empty one does not. thoughts is NULL on days before
-- prime_thought_attention began (2026-12-16). moves_refused counts what Orion wanted and was refused, never Orion's own no.
-- left_undecided: concerns whose time to decide ran out. left_choice_refused: Orion had decided, and what was chosen could not go until the
-- time ran out; the refused move itself is in moves_refused. Both leave out a concern Orion had asked curiosity about, because its row
-- would show whether the question was held back. GET /decisions on orion-mind counts those too.
-- acts_started counts an act on the day it started.
-- The view runs with its owner's rights (no security_invoker), so reading it needs only the grant on the view, and a column added to it is
-- readable at once. The two tables are granted by column: a new column is not readable until a grant file names it. A test in
-- services/orion-hub/tests/test_prime_gate_pg.py fails when a migration adds one that no grant file names.
-- Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE OR REPLACE VIEW public.prime_gate_daily AS
  WITH thoughts AS (
         SELECT (thought_at AT TIME ZONE 'America/Denver')::date AS day, count(*) AS n
           FROM public.prime_thought_attention GROUP BY 1),
       acts AS (
         SELECT (started_at AT TIME ZONE 'America/Denver')::date AS day, count(*) AS n
           FROM public.prime_gate_event WHERE started_at IS NOT NULL AND kind <> 'tell_juniper' GROUP BY 1),
       told AS (
         SELECT (decided_at AT TIME ZONE 'America/Denver')::date AS day,
                count(*) FILTER (WHERE kind = 'tell_juniper' AND NOT beside_move) AS alone,
                count(*) FILTER (WHERE (kind = 'tell_juniper' AND beside_move)
                                    OR (kind <> 'tell_juniper' AND state <> 'refused')) AS beside
           FROM public.prime_gate_event WHERE length(btrim(coalesce(to_juniper, ''))) > 0 GROUP BY 1),
       refused AS (
         SELECT (decided_at AT TIME ZONE 'America/Denver')::date AS day, count(*) AS n
           FROM public.prime_gate_event WHERE state = 'refused' AND kind <> 'choice_refused' GROUP BY 1),
       undecided AS (
         SELECT (decided_at AT TIME ZONE 'America/Denver')::date AS day, count(*) FILTER (WHERE kind = 'undecided') AS ran_out,
                count(*) FILTER (WHERE kind = 'choice_refused') AS choice_refused
           FROM public.prime_gate_event WHERE kind IN ('undecided', 'choice_refused') GROUP BY 1),
       by_status AS (
         SELECT (created_at AT TIME ZONE 'America/Denver')::date AS day, status, count(*) AS n
           FROM public.prime_gate_email GROUP BY 1, 2),
       emails AS (
         SELECT day, sum(n) FILTER (WHERE status = 'sent') AS sent, jsonb_object_agg(status, n) AS by_status
           FROM by_status GROUP BY 1),
       chat AS (
         SELECT (decided_at AT TIME ZONE 'America/Denver')::date AS day, count(*) AS n
           FROM public.endogenous_outreach_decisions
          WHERE reason = 'sent' AND NOT forced
            AND coalesce(result_json->>'source', '') NOT IN ('strain_report', 'retro_commentary', 'prime_gate')
            AND coalesce(result_json->>'door_policy', '') NOT IN ('asked_by_juniper')
          GROUP BY 1),
       days AS (
         SELECT day FROM thoughts UNION SELECT day FROM acts UNION SELECT day FROM told
         UNION SELECT day FROM refused UNION SELECT day FROM undecided UNION SELECT day FROM emails)
  SELECT d.day,
         t.n AS thoughts,
         coalesce(a.n, 0) AS acts_started,
         coalesce(r.n, 0) AS moves_refused,
         coalesce(m.alone, 0) AS messages_alone,
         coalesce(m.beside, 0) AS messages_beside_a_move,
         coalesce(e.sent, 0)::bigint AS emails_sent,
         coalesce(e.by_status, '{}'::jsonb) AS emails_by_status,
         coalesce(c.n, 0) AS chat_sends_on_the_cap,
         coalesce(u.ran_out, 0) AS left_undecided,          -- new columns go last: an older view can then be replaced
         coalesce(u.choice_refused, 0) AS left_choice_refused
    FROM days d
    LEFT JOIN thoughts t USING (day) LEFT JOIN acts a USING (day) LEFT JOIN refused r USING (day)
    LEFT JOIN told m USING (day) LEFT JOIN emails e USING (day) LEFT JOIN chat c USING (day)
    LEFT JOIN undecided u USING (day);
GRANT SELECT (gate_id, actor, thought_id, concern_id, act_id, kind, beside_move, state, reason, why, to_juniper, subject, concern_name, source, event_ref, run_id, ask, door_fact, delivery, delivery_detail, deadline_at, decided_at, started_at, stop_asked_at, ended_at, focus_id, question, refs) ON public.prime_gate_event TO orion_readonly;
GRANT SELECT (gate_id, step, status, notification_ids, tries, created_at, next_try_at, claimed_at, sent_at, title, combined, doubt_told_at, detail) ON public.prime_gate_email TO orion_readonly;
GRANT SELECT ON public.prime_gate_daily TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW public.prime_gate_daily; REVOKE ALL ON public.prime_gate_event, public.prime_gate_email FROM orion_readonly;
