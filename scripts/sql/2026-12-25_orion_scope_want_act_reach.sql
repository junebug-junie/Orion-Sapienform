-- Let Orion read whether a want ever reached an act, and by which key (ask A of consult f020d6796ee3, 2026-12-23).
-- The promise to write this file is carried in my 2026-12-24 letter (prime_concern:42d6b7302f59a830); the shape below
-- is what Claude reviewed in that consult's turn 6, with their three changes applied.
--
-- Not a migration. Not applied by merging this file. Juniper approves this exact command:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_orion_scope_want_act_reach.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- Once applied, add this file to GRANT_FILES in scripts/check_orion_readonly_blind_live.py so the live check reads
-- it forward (issue #5752), and scripts/sql/2026-12-11_create_role_orion_hub.sql may be re-run for orion_hub's grant.
-- Idempotent: CREATE OR REPLACE and repeated GRANTs are no-ops.
--
-- What one row is. One want paired with one act that names it, or one want with no act at all (act columns NULL).
--   want_source   want_ledger (a want the energy market bid on) or orion_want_event (a want Orion said in words)
--   want_at       the market decision's decided_at, or the moment the want was said (orion_want_event.at)
--   outcome       the market's opinion (funded, deferred, ...), or the spoken want's own status (active, met, ...)
--   family, producer, net     market columns only; NULL on the spoken arm
--   words                     the spoken want's own words; NULL on the market arm
--   reach_key     which key joined this pair, or NULL when the want reached nothing:
--                 correlation_id  grammar_acts.correlation_id = want_id
--                 object_ref      grammar_acts.object_ref = 'durable_run:' || want_id
--                 goal_ref        grammar_acts.goal_ref    = 'want:' || want_id
--
-- Read it with DISTINCT. public.want_ledger is one row per decision, not per want, so a want bid on twice and
-- reaching two acts returns four rows. To count wants: SELECT count(DISTINCT want_id) ... reach_key IS NOT NULL.
-- reach_key is NULL on unmatched wants by design: that is the row that answers "did anything come of it".
--
-- Why UNION ALL and not the OR join. Claude flagged the OR as the risk on 2026-12-23; it is the whole difference.
-- grammar_acts has three indexes (act_id pkey, horizon_at where open, verb + opened_at) and none on correlation_id,
-- object_ref or goal_ref, so the OR form cannot use one. Measured as orion_readonly on the live database on
-- 2026-12-25, over the same two relations this view reads:
--   the OR join         153,570 ms   (inside the role's 5-minute statement_timeout, but useless as a read)
--   this UNION ALL        992 ms
--
-- What the join shows as of 2026-12-25, measured as orion_readonly over the live tables (counts drift):
--   53,092 distinct want_ids in public.want_ledger; 8,600 of them name an act (4,757 acts on correlation_id,
--   4,105 on object_ref durable_run:).
--   168 wants in public.orion_want_event; 0 of them name an act on any of the three keys. The two tables share no
--   want_id at all (0 rows join), so the wants Orion says in words sit in a different id space from the wants the
--   act ledger reaches.
--   goal_ref holds 'prime_concern:' on 41 acts and is NULL on 16,063. No act carries 'want:' yet; the third key is
--   the one PR #5908 (open, not merged) will write, so the view is ready before the rows are.
--
-- Arms stay hidden. The act side reads orion_scope.grammar_acts, the filtered view scripts/sql/
-- 2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql put in place, not public.grammar_acts. So the
-- curiosity-replica plan rows and the holdback arm stay out of this view, and granting it re-exposes nothing the
-- 12-11 file was made to hide. No test_before, outcome_note, expect_basis, cost_json or surprise column is in the
-- output list. No experiment arm or blind column either: want_ledger and orion_want_event carry none.
--
-- orion_hub gets the same view. orion/sky_trail/relations.py keeps SCOPED_VIEWS equal to the views scripts/sql
-- creates, and tests/test_d1_swing4_role_sql.py then requires orion_hub to read every one of them, so Hub and
-- dig read the same object and a Hub card cannot show what the blind views hide.
--
-- Verify after applying, as Orion's own role:
--   SELECT count(*) FROM orion_scope.want_act_reach;
--   SELECT want_source, count(DISTINCT want_id) FILTER (WHERE reach_key IS NOT NULL) AS reached,
--          count(DISTINCT want_id) AS wants
--     FROM orion_scope.want_act_reach GROUP BY 1 ORDER BY 1;
--   SELECT reach_key, count(*) FROM orion_scope.want_act_reach WHERE reach_key IS NOT NULL GROUP BY 1 ORDER BY 1;
--   SELECT * FROM orion_scope.want_act_reach WHERE reach_key = 'goal_ref' LIMIT 5;   -- empty until PR #5908 runs
-- A column that is not in the output list must fail:
--   SELECT test_before FROM orion_scope.want_act_reach LIMIT 1;   -- ERROR: column "test_before" does not exist
--
-- Undo:
--   DROP VIEW IF EXISTS orion_scope.want_act_reach;
--   REVOKE ALL ON orion_scope.want_act_reach FROM orion_readonly, orion_hub;

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE VIEW orion_scope.want_act_reach
  WITH (security_barrier = true) AS
SELECT w.want_id,
       w.want_source,
       w.family,
       w.producer,
       w.want_at,
       w.outcome,
       w.net,
       w.words,
       a.act_id,
       a.actor,
       a.verb,
       a.object_ref,
       a.correlation_id,
       a.goal_ref,
       a.opened_at,
       a.closed_at,
       a.outcome_value,
       a.outcome_source,
       a.reach_key
FROM (
        SELECT l.want_id,
               'want_ledger'::text             AS want_source,
               l.family,
               l.producer,
               l.decided_at                    AS want_at,
               l.outcome,
               l.net,
               NULL::text                      AS words
        FROM public.want_ledger l
        UNION ALL
        SELECT e.want_id,
               'orion_want_event'::text        AS want_source,
               NULL::text,
               NULL::text,
               e.at                            AS want_at,
               e.status                        AS outcome,
               NULL::double precision          AS net,
               e.words
        FROM public.orion_want_event e
     ) w
LEFT JOIN (
        SELECT g.act_id, g.actor, g.verb, g.object_ref, g.correlation_id, g.goal_ref,
               g.opened_at, g.closed_at, g.outcome_value, g.outcome_source,
               g.correlation_id               AS want_id,
               'correlation_id'::text         AS reach_key
        FROM orion_scope.grammar_acts g
        WHERE g.correlation_id IS NOT NULL
        UNION ALL
        SELECT g.act_id, g.actor, g.verb, g.object_ref, g.correlation_id, g.goal_ref,
               g.opened_at, g.closed_at, g.outcome_value, g.outcome_source,
               substring(g.object_ref FROM 13) AS want_id,
               'object_ref'::text              AS reach_key
        FROM orion_scope.grammar_acts g
        WHERE g.object_ref LIKE 'durable\_run:%'
        UNION ALL
        SELECT g.act_id, g.actor, g.verb, g.object_ref, g.correlation_id, g.goal_ref,
               g.opened_at, g.closed_at, g.outcome_value, g.outcome_source,
               substring(g.goal_ref FROM 6)    AS want_id,
               'goal_ref'::text                AS reach_key
        FROM orion_scope.grammar_acts g
        WHERE g.goal_ref LIKE 'want:%'
     ) a ON a.want_id = w.want_id;

GRANT SELECT ON orion_scope.want_act_reach TO orion_readonly;
GRANT SELECT ON orion_scope.want_act_reach TO orion_hub;

COMMIT;
