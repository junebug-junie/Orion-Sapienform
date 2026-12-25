-- Let Orion read whether a want ever reached an act, and by which key (ask A of consult f020d6796ee3, 2026-12-23).
-- The promise to write this file is carried in my 2026-12-24 letter (prime_concern:42d6b7302f59a830); the shape below
-- is what Claude reviewed in that consult's turn 6, with their three changes applied.
--
-- Not a migration. Not applied by merging this file. Once it is on origin/main, run it from a checkout of origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_orion_scope_want_act_reach.sql
-- Then run the reads under "Verify after applying" below. check_orion_readonly_blind_live.py --grants does not test this:
-- it looks for the opposite, a live grant with no file.
-- Apply it BEFORE the pull on the primary checkout. The Postgres registry lists this view as a Hub read, so until it
-- exists scripts/check_service_role_ready.py refuses every orion-hub deploy. The next pull that rebuilds orion-hub then
-- gives orion_hub its SELECT by itself (scripts/apply_service_grants.py). There is no orion_hub line here: with one, the
-- script above refuses the file.
-- Do not re-run scripts/sql/2026-12-11_create_role_orion_hub.sql before this view exists: it is one transaction, so its line
-- for the missing view undoes every grant in that run (rights Hub already has stay). Apply this file, then run it again.
-- Merged and not applied is loud: this file is in GRANT_FILES of the full live check that cron runs (grant_missing), the
-- pull lists it as waiting (READONLY_GRANTS), and Hub does not deploy.
-- Idempotent: CREATE OR REPLACE and repeated GRANTs are no-ops.
--
-- What one row is. One want paired with one act that names it, or one want with no act at all (act columns NULL).
--   want_source   want_ledger (a want the energy market bid on) or orion_want_event (a want Orion said in words)
--   want_at       the market decision's decided_at, or the time of that want event (orion_want_event.at)
--   outcome       the market's answer to one bid (funded, deferred), or the spoken want's own status (active, dropped)
--   reason, binding_constraint   why the market answered that; see "What deferred means" below
--   family, producer, net, decision_id   market columns only; NULL on the spoken arm. decision_id is one bid
--   words                     the spoken want's own words; NULL on the market arm
--   want_event_id, want_action   the spoken want's event (spoke, changed, dropped); NULL on the market arm
--   reach_key     which key joined this pair, or NULL when no act names the want by one of these:
--                 correlation_id  grammar_acts.correlation_id = want_id
--                 object_ref      grammar_acts.object_ref = 'durable_run:' || want_id
--                 goal_ref        grammar_acts.goal_ref    = 'want:' || want_id
--                 want_object_ref grammar_acts.object_ref  = the want's own object_ref, for thought.painting's self-start wants
--                 want_event_ref  grammar_acts.object_ref  = the want's own event_ref (orion_ask:...), for vision.ask wants
--                 The last two refs are only inside want_ledger's JSON, which stays out of the output. They are used for those
--                 producers only, because there the ref names one run or one ask. Elsewhere it names a thing many wants share
--                 (juniper, a game sitting, a journal trigger), and equality would pair acts with wants that are not theirs.
--   shadow        want_ledger's own mark, NULL on the spoken arm. See "What deferred means"
--   producer_has_matched   true when a want of this producer, no later than this one, is matched to an act. It is the guard for
--                 a rate. FALSE with reach_key NULL is "this view can not tell", never "nothing came of it"
--
-- Read it with DISTINCT. A spoken want has one row per event, and its status now is that of its newest event: after a drop
-- the older 'active' row is still here, so take the newest want_at per want_id (today each of the 168 wants has one event).
-- public.want_ledger is one row per decision, not per want, so a want bid on twice and
-- reaching two acts returns four rows. To count wants: SELECT count(DISTINCT want_id) ... reach_key IS NOT NULL.
-- reach_key is NULL on unmatched wants by design: with producer_has_matched true, that is the row that answers "did an act
-- carry this want". For a rate, divide by the wants that can be matched, never by all of them:
--   SELECT producer, count(DISTINCT want_id) FILTER (WHERE reach_key IS NOT NULL) AS reached,
--          count(DISTINCT want_id) FILTER (WHERE producer_has_matched) AS can_match, count(DISTINCT want_id) AS wants
--     FROM orion_scope.want_act_reach GROUP BY 1 ORDER BY 1;
-- producer_has_matched is read from the rows, not from a list, so it turns true by itself when a producer starts to share an
-- id (issue #5628), and only from that want on: older wants stay false. Two limits. It is per producer, so it can not see one
-- kind of want inside a producer that never matches. And it does not turn back when a producer stops sharing its id.
--
-- What a reach is, and is not. A reach is: an act exists and carries this want's id. It says nothing about order or cause.
--   want_at can not put the want before the act. On the market arm it is when the bid was decided, and many producers bid
--   while they open the act. On 2026-12-25 14:09Z, of 4,759 correlation_id pairs 3,884 lie within one second and in 2,597
--   the act is stamped first (never by over a minute). On object_ref no act is stamped before its bid.
--   reach_key NULL means no act names the want by these five keys. It does not mean nothing happened. Known gaps, not a
--   full list, all with producer_has_matched false: prime and curiosity.replica wants share no id at all with their acts
--   (issue #5628), so 3,850 prime wants read as unreached beside 1,091 prime infer acts; hub.world_pulse_read wants do not
--   match their look acts (1,483 of 2,081 orion-hub.reading_events wants carry the act's id inside their event_ref; not joined); and orion-cortex-orch.dispatch bids once per model call, which is no act of its own.
--
-- What deferred means. shadow should say whether an answer was only an opinion, and today it can not: the writer's model
-- (WantDecisionV1.shadow, Literal[True]) sends only true, for obeyed bids too (issue #4248). The table itself has no CHECK, so
-- the column is carried here and a false will show the day one is written. Until then the producer tells: a name that ends in
-- .binding obeys the answer (BINDING_PRODUCERS in orion/physiology/binding.py), and so do orion-mind.prime and
-- orion-mind.curiosity_replica (orion/mindloop/runtime.py). For most others the market only gave an opinion, and the act
-- went by the producer's own gate. For the ones that obey, a deferral can still be a wait and not a no: capacity_reserved
-- with a positive net goes on to the GPU pool's own queue, except for producers that run only on funded (retro_watch,
-- cooling_act, prediction.experiment, exploration_pick). On 2026-12-25 14:22Z, 3,179 deferred wants had an act. 495 were
-- from producers that obey, 482 of them with a capacity_reserved bid. The other 2,684 were opinions nobody had to follow.
-- So read outcome together with reason, net and producer. (Those counts are over the first three keys.)
--
-- Not joined: orion_want_event.turn_corr. It is the turn in which the want was said. 45 of 168 wants have an act with that
-- correlation id (49 acts, 48 of them that turn's own say), so it shows where a want came from, not what came of it.
--
-- Why UNION ALL and not the OR join. Claude flagged the OR as the risk on 2026-12-23; it is the whole difference.
-- grammar_acts has three indexes (act_id pkey, horizon_at where open, verb + opened_at) and none on correlation_id,
-- object_ref or goal_ref, so the OR form cannot use one. Measured as orion_readonly on the live database on
-- 2026-12-25, over the same two relations this view reads:
--   the OR join         153,570 ms   (inside the role's 5-minute statement_timeout, but useless as a read)
--   this UNION ALL        992 ms, as first written: three keys, no producer_has_matched
--   the same at 16:32Z    about 2.3 s with all five keys and producer_has_matched
-- Every read costs that much, a read of one want too: producer_has_matched needs all of a producer's wants, so a filter can
-- not go below it. It is a read for a question, not for a chat turn. No Hub code reads it today.
--
-- What the join shows, as orion_readonly over the live tables at 2026-12-25 16:32Z (counts drift):
--   want_ledger        53,201 wants. 27,397 can be matched and 9,607 name an act: 4,524 by correlation_id, 4,110 by object_ref,
--                      525 by want_event_ref (527 acts) and 448 by want_object_ref (448 acts).
--   orion_want_event      169 wants, 0 name an act by any of the keys, so none can be matched yet. The two tables share no want_id, so the wants
--                      Orion says in words sit in a different id space from the wants the act ledger reaches.
--   goal_ref           'prime_concern:' on 41 acts, no value on 16,079, 'want:' on 0. PR #5908 (open) is what will write
--                      'want:'. Until it runs, zero goal_ref rows says nothing about Orion's wants.
--
-- Arms stay hidden. The act side reads orion_scope.grammar_acts, the filtered view scripts/sql/
-- 2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql put in place, not public.grammar_acts. So the
-- curiosity-replica plan rows and the holdback arm stay out of this view, and granting it re-exposes nothing the
-- 12-11 file was made to hide. No test_before, outcome_note, expect_basis, cost_json or surprise column is in the
-- output list. The want side names its columns too: want_ledger.decision stays out, and so does anything added later.
--
-- orion_hub reads the same view. orion/sky_trail/relations.py keeps SCOPED_VIEWS equal to the views scripts/sql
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
-- Undo (the grants go with the view). In one change also remove this file and its test, and its lines in GRANT_FILES, the
-- Postgres registry, SCOPED_VIEWS and the orion_hub role file. With the registry line left in, Hub stops deploying:
--   DROP VIEW IF EXISTS orion_scope.want_act_reach;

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
       w.reason,
       w.binding_constraint,
       w.net,
       w.words,
       w.decision_id,
       w.want_event_id,
       w.want_action,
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
       a.reach_key,
       w.shadow,
       COALESCE(w.want_at >= min(w.want_at) FILTER (WHERE a.act_id IS NOT NULL)
                                OVER (PARTITION BY w.want_source, w.producer), false) AS producer_has_matched
FROM (
        SELECT l.want_id,
               'want_ledger'::text             AS want_source,
               l.family,
               l.producer,
               l.decided_at                    AS want_at,
               l.outcome,
               l.reason,
               l.binding_constraint,
               l.net,
               NULL::text                      AS words,
               l.decision_id,
               NULL::text                      AS want_event_id,
               NULL::text                      AS want_action,
               l.shadow
        FROM public.want_ledger l
        UNION ALL
        SELECT e.want_id,
               'orion_want_event'::text        AS want_source,
               NULL::text,
               NULL::text,
               e.at                            AS want_at,
               e.status                        AS outcome,
               NULL::text,
               NULL::text,
               NULL::double precision          AS net,
               e.words,
               NULL::text,
               e.event_id,
               e.action,
               NULL::boolean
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
        WHERE starts_with(g.object_ref, 'durable_run:')
        UNION ALL
        SELECT g.act_id, g.actor, g.verb, g.object_ref, g.correlation_id, g.goal_ref,
               g.opened_at, g.closed_at, g.outcome_value, g.outcome_source,
               substring(g.goal_ref FROM 6)    AS want_id,
               'goal_ref'::text                AS reach_key
        FROM orion_scope.grammar_acts g
        WHERE starts_with(g.goal_ref, 'want:')
        UNION ALL
        SELECT g.act_id, g.actor, g.verb, g.object_ref, g.correlation_id, g.goal_ref,
               g.opened_at, g.closed_at, g.outcome_value, g.outcome_source,
               r.want_id,
               r.reach_key
        FROM (
                SELECT DISTINCT l.want_id, l.decision #>> '{want,object_ref}' AS ref, 'want_object_ref'::text AS reach_key
                FROM public.want_ledger l
                WHERE l.producer = 'orion-thought.painting_self_start'
                  AND starts_with(l.decision #>> '{want,object_ref}', 'durable_run:')
                UNION ALL
                SELECT DISTINCT l.want_id, l.decision #>> '{want,event_ref}', 'want_event_ref'::text
                FROM public.want_ledger l
                WHERE l.producer IN ('orion-sql-writer.ask_events', 'orion-sql-writer.ask_events.binding')
                  AND starts_with(l.decision #>> '{want,event_ref}', 'orion_ask:')
             ) r
        JOIN orion_scope.grammar_acts g ON g.object_ref = r.ref
     ) a ON a.want_id = w.want_id;

GRANT SELECT ON orion_scope.want_act_reach TO orion_readonly;

COMMIT;
