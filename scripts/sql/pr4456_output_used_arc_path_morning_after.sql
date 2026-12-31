-- Morning-after check: did any output_used act close on path (a) via an |arc: experience_use cite
-- since deploy? (PR #4456 / Orion review r3 Q2; tightened on PR #4516 Orion r1 Q3/Q5/Q7.)
--
-- The naive join (arc in citing_ref + shared correlation_id) false-positives path (b): painting acts that
-- closed as "used: a later record cited this act's output" from thought_decision.day_citations while some
-- unrelated row carries |arc: on the same correlation_id. This query matches orion/grammar/output_used.py
-- path (a): USED_NOTE / USED_ARC_NOTE stem, own-organ experience kind, different citing organ, not seed.
--
-- Usage: do NOT hardcode an old rebuild. After THIS PR (#4516) deploys, take deploy_at from
-- docker inspect of the stamp producer (prefer scripts/pr4516_stamp_census.sh):
--   scripts/pr4516_stamp_census.sh
--   # or by hand:
--   psql "$ORION_LIVE_DSN" -v deploy_at="'<durable-runs StartedAt>'" -f scripts/sql/pr4456_output_used_arc_path_morning_after.sql
--
-- After issues #4317 + #4490 deploy: expect ≥1 row with USED_ARC_NOTE stem
-- ("used: another organ cited this act's experience via arc-spread"). Path (b) arc noise never
-- matches that stem (or the pre-#4490 USED_NOTE stem).
--
-- Interpreting 0 rows (Orion PR #4516 r1 Q3 / r2 Q3): NOT proof the adapter is broken.
-- Chronicle ON CONFLICT never backfills correlation_id on already-stored events. 0 rows means
-- "no post-deploy act closed on path (a) via |arc: yet". Adapter broken only if
-- scripts/pr4516_stamp_census.sh shows with_corr=0 for kinds that already have occurred_at
-- after durable-runs StartedAt (and min_occurred_at is printed so the window is checkable).

WITH org AS (
    SELECT * FROM unnest(
        ARRAY['thought.painting', 'dream.cycle']::text[],
        ARRAY['painting', 'dream']::text[]
    ) AS t(actor, organ)
), kinds AS (
    -- Stamped join kinds only (no visual_deferral: adapter does not stamp it; Orion PR #4516 r1 Q5).
    -- Regenerate after adding actors:
    --   PYTHONPATH=. python3 -c "from orion.integration.organs import load_organs; from orion.grammar.output_used import act_output_kinds; from orion.grammar.output_used_families import load_output_used_actors; reg=load_organs(); k=act_output_kinds(reg.raw, reg.organ_of); listed=load_output_used_actors(); print([(a,kind) for a,kind in zip(k.kind_actors, k.kinds) if a in listed]); print([(a,o) for a,o in zip(k.actors, k.organs) if a in listed])"
    SELECT * FROM unnest(
        ARRAY['thought.painting', 'dream.cycle', 'dream.cycle', 'dream.cycle']::text[],
        ARRAY['visual_run', 'dream_cycle', 'dream_day', 'dream_hypothesis']::text[]
    ) AS t(actor, kind)
)
SELECT a.act_id,
       a.actor,
       a.outcome_note,
       a.closed_at,
       e.source_kind,
       eu.citing_ref,
       eu.citing_organ
  FROM grammar_acts a
  JOIN kinds k ON k.actor = a.actor
  JOIN temporal_self_event e
    ON e.source_kind = k.kind
   AND a.correlation_id IS NOT NULL
   AND e.correlation_id = a.correlation_id
  JOIN experience_use eu ON eu.event_id = e.event_id
  JOIN org o ON o.actor = a.actor
 WHERE a.signal_id = 'output_used'
   AND a.closed_at > :'deploy_at'::timestamptz
   AND a.outcome_value = 1
   AND eu.cited_at >= COALESCE(a.opened_at, a.created_at)
   AND position('|arc:' IN COALESCE(eu.citing_ref, '')) > 0
   AND position('|seed:' IN COALESCE(eu.citing_ref, '')) = 0
   AND eu.citing_organ IS DISTINCT FROM o.organ
   AND split_part(a.outcome_note, ' (', 1) IN (
         'used: another organ cited this act''s experience via arc-spread',
         'used: another organ cited this act''s experience'
       )
 ORDER BY a.closed_at
 LIMIT 20;

-- Companion stamp census (run separately with the same deploy_at; not path-(a) proof):
-- SELECT source_kind, count(*) AS n, count(correlation_id) AS with_corr
--   FROM temporal_self_event
--  WHERE occurred_at > :'deploy_at'::timestamptz
--    AND source_kind IN ('visual_run','dream_cycle','dream_day','dream_hypothesis','retro_look')
--  GROUP BY 1 ORDER BY 1;
