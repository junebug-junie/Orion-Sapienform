-- Morning-after check: did any output_used act close on path (a) via an |arc: experience_use cite
-- since deploy? (PR #4456 / Orion review r3 Q2.)
--
-- The naive join (arc in citing_ref + shared correlation_id) false-positives path (b): painting acts that
-- closed as "used: a later record cited this act's output" from thought_decision.day_citations while some
-- unrelated row carries |arc: on the same correlation_id. This query matches orion/grammar/output_used.py
-- path (a): USED_NOTE stem, own-organ experience kind, different citing organ, not seed.
--
-- Usage (set deploy_at to hub+durable-runs+sql-writer rebuild time, UTC):
--   psql "$ORION_LIVE_DSN" -v deploy_at="'2026-12-07 00:00:00+00'" -f scripts/sql/pr4456_output_used_arc_path_morning_after.sql
--
-- After issues #4317 + #4490 deploy: expect ≥1 row with USED_ARC_NOTE stem
-- ("used: another organ cited this act's experience via arc-spread"). Path (b) arc noise never
-- matches that stem (or the pre-#4490 USED_NOTE stem).

WITH org AS (
    SELECT * FROM unnest(
        ARRAY['thought.painting', 'dream.cycle']::text[],
        ARRAY['painting', 'dream']::text[]
    ) AS t(actor, organ)
), kinds AS (
    -- Pairs from act_output_kinds for actors in config/grammar/output_used_families.yaml at PR #4456.
    -- Regenerate after adding actors:
    --   PYTHONPATH=. python3 -c "from orion.integration.organs import load_organs; from orion.grammar.output_used import act_output_kinds; from orion.grammar.output_used_families import load_output_used_actors; reg=load_organs(); k=act_output_kinds(reg.raw, reg.organ_of); listed=load_output_used_actors(); print([(a,kind) for a,kind in zip(k.kind_actors, k.kinds) if a in listed]); print([(a,o) for a,o in zip(k.actors, k.organs) if a in listed])"
    SELECT * FROM unnest(
        ARRAY['thought.painting', 'thought.painting', 'dream.cycle', 'dream.cycle', 'dream.cycle']::text[],
        ARRAY['visual_run', 'visual_deferral', 'dream_cycle', 'dream_day', 'dream_hypothesis']::text[]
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
