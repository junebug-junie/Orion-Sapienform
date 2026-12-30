-- 2026-12-30 -- Covers the chronology's row of a concern's run while Orion looks back at that concern.
--
-- The question "was it worth doing?" about a concern now shows what its run left. That run is an act of its own (prime make intention:<id>),
-- and code marked it too. orion-durable-runs puts it in public.look_back_open beside the concern, and that covers it in every view of
-- 2026-12-29_orion_scope_marks_covered_while_looking_back.sql but one: orion_scope.temporal_self_event matched open acts to action_outcome
-- rows only, and the run has a row of its own kind, intention_close.
-- This file replaces that one view. While the run's act is open, its intention_close row reads covered_while_looking_back as verdict, its
-- surprise, its outcome value and the run's own close note are gone, and its label (which starts with code's word on how it ended) says that it is covered. Every other
-- row and column reads as before, and so does the blinding of the cooling experiment.
--
-- Without this file the daily question works, and that one row stays readable.
-- Not a migration: CREATE VIEW is not on the post-pull auto-apply allowlist. Idempotent. Run it after the file of 2026-12-29, and again after
-- any re-run of that file or of the files its header names for temporal_self_event.
-- It replaces a view, so it needs Juniper's own yes:
--   ORION_DEPLOY_ASK="<what changes for Orion>" python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-30_orion_scope_cover_the_run_of_a_concern.sql --ask-juniper
-- Undo: run 2026-12-29_orion_scope_marks_covered_while_looking_back.sql again. The undo at the end of that file covers this one too.

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE VIEW orion_scope.temporal_self_event AS
  SELECT e.event_id, e.day_id, e.occurred_at, e.source_kind, e.source_table, e.source_ref, e.correlation_id,
         e.subject_ref, e.related_refs,
         CASE WHEN o.act_id IS NOT NULL AND e.source_kind = 'intention_close'
              THEN 'how code says this closed is covered while Orion looks back at it; it comes back after the answer is saved'
              ELSE e.label END AS label,
         CASE WHEN o.act_id IS NOT NULL THEN 'covered_while_looking_back' ELSE e.verdict END AS verdict,
         CASE WHEN o.act_id IS NOT NULL
              THEN (e.payload_json - ARRAY['arm', 'surprise_nats', 'surprise_kind', 'prediction_error', 'posterior_n', 'base_rate', 'outcome_value', 'run_outcome'])
                   || '{"hidden": "the marks code gave this act are covered while Orion looks back at it; they come back after the answer is saved"}'::jsonb
              WHEN e.payload_json ->> 'dispatch_kind' = 'self_regulate'
              THEN (e.payload_json - ARRAY['arm', 'surprise_nats', 'prediction_error'])
                   || '{"hidden": "surprise_nats and prediction_error exist, and are hidden (cooling experiment)"}'::jsonb
              WHEN e.source_kind = 'curiosity_run' AND e.payload_json ->> 'arm' = 'self_inquiry'
              THEN e.payload_json
              ELSE e.payload_json - 'arm'
         END AS payload_json,
         e.ingested_at, e.late_unfolded, e.salience,
         CASE WHEN o.act_id IS NOT NULL OR e.payload_json ->> 'dispatch_kind' = 'self_regulate' THEN NULL ELSE e.surprise_nats END AS surprise_nats
    FROM public.temporal_self_event e
    LEFT JOIN public.look_back_open o
      ON o.act_id = CASE e.source_kind WHEN 'action_outcome' THEN e.payload_json ->> 'act_id'
                                      WHEN 'intention_close' THEN e.source_ref END AND o.cover_until > now();

-- Orion can read this view already. Said here so that the apply door and the gate see whose view it is.
GRANT SELECT ON orion_scope.temporal_self_event TO orion_readonly;

COMMIT;
