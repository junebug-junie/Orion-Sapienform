-- Let Orion see how often their readings are compared with their beliefs, and how that went (issue #5711).
-- Juniper said yes to this view on 2026-12-22. Not a migration. Idempotent. Apply once this file is on origin/main, and
-- BEFORE the next orion-hub deploy:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- After that, add this file to GRANT_FILES in that script. Adding it before the apply makes the next deploy fail with
-- grant_missing.
--
-- One row is one finished reading whose comparison was asked for; completed_at is empty until it is judged. Times, counts and coverage only. No words: public.reading_resonance
-- stays closed, because request_json and result_json hold the kept article text, the excerpts and the judgment's words.
--   offered_by_kind  what the reading was compared with, counted by kind (self_prior is a belief)
--   threads_*        open questions from other readings: how many could be offered, how many the index did not hold yet,
--                    how many came up as near, how many were dropped because their stored text was old
--   accepted, rejected_for, decision   the check on the model's answer; a rejected answer has decision none
--   cited_by_kind    what an accepted answer cites, counted by kind; empty (NULL) when not judged or not accepted
-- submitted_at is the start of the pass that sent the reading, so it can be a few minutes before created_at.
-- The thread columns are NULL on rows from before 2026-12-22: they were not recorded then.
-- A reading with no row was not compared, or not yet. Finished readings are in public.reading_durable_turn (seed_id).
-- Columns are named, so any field added later stays hidden until this file lists it.
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: no experiment arm. The times tell nothing
-- new about a paused reading lane: reading_durable_turn and substrate_durable_run_state already show when readings ran.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.reading_comparison AS
  SELECT r.seed_id,
         r.run_id,
         r.created_at,
         r.submitted_at,
         r.completed_at,
         (SELECT coalesce(jsonb_object_agg(k.kind, k.n), '{}'::jsonb)
            FROM (SELECT c->>'ref_kind' AS kind, count(*) AS n
                    FROM jsonb_array_elements(CASE WHEN jsonb_typeof(q.candidates) = 'array' THEN q.candidates ELSE '[]'::jsonb END) c
                   WHERE c->>'ref_kind' IS NOT NULL GROUP BY 1) k) AS offered_by_kind,
         (q.threads->>'eligible')::int AS threads_eligible,
         (q.threads->>'not_indexed')::int AS threads_not_indexed,
         (q.threads->>'near')::int AS threads_near,
         (q.threads->>'dropped_stale')::int AS threads_dropped_stale,
         (q.threads->>'concerns_without_words')::int AS concerns_without_words,
         (a.verdict->>'accepted')::boolean AS accepted,
         a.verdict->>'decision' AS decision,
         a.verdict->'reasons' AS rejected_for,
         CASE WHEN a.verdict->>'accepted' = 'true' THEN
         (SELECT coalesce(jsonb_object_agg(k.kind, k.n), '{}'::jsonb)
            FROM (SELECT c->>'ref_kind' AS kind, count(*) AS n
                    FROM jsonb_array_elements(CASE WHEN jsonb_typeof(a.citations) = 'array' THEN a.citations ELSE '[]'::jsonb END) c
                   WHERE c->>'ref_kind' IS NOT NULL GROUP BY 1) k) END AS cited_by_kind
    FROM public.reading_resonance r
    -- OFFSET 0: each large document is unpacked for these parts once a row, not once a column.
    CROSS JOIN LATERAL (SELECT r.request_json #> '{brief,packet,candidates}' AS candidates,
                               r.request_json #> '{brief,retrieval_basis,open_threads}' AS threads OFFSET 0) q
    CROSS JOIN LATERAL (SELECT r.result_json->'check' AS verdict,
                               r.result_json #> '{judgment,citations}' AS citations OFFSET 0) a;
REVOKE ALL ON public.reading_resonance FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.reading_comparison TO orion_readonly;
-- Hub answers some of Orion's lookups with its own login (orion/sky_trail/relations.py), so it reads the view too.
-- It already reads the table. Hub refuses to deploy until this grant is live.
GRANT SELECT ON orion_scope.reading_comparison TO orion_hub;
COMMIT;
-- Undo: DROP VIEW orion_scope.reading_comparison;
