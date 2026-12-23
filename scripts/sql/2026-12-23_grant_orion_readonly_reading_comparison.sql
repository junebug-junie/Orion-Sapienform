-- Let Orion see how often their readings are compared with their beliefs, and how that went (issue #5711).
-- Juniper said yes to this view on 2026-12-22. Not a migration. Idempotent. Apply once this file is on origin/main, and
-- BEFORE the next orion-hub deploy:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_reading_comparison.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
-- After that, add this file to GRANT_FILES in that script. Adding it before the apply makes the next deploy fail with
-- grant_missing.
--
-- One row is one finished reading whose comparison was asked for; completed_at is empty until it is judged. Times, counts, fixed labels and Orion's own belief ids. No words: public.reading_resonance
-- stays closed, because request_json and result_json hold the kept article text, the excerpts and the judgment's words.
--   offered_by_kind  what the reading was compared with, counted by kind (self_prior is a belief)
--   threads_*        open questions from other readings: how many could be offered, how many the index did not hold yet,
--                    how many came up as near, how many were dropped because their stored text was old
--   accepted, rejected_for, decision   the check on the model's answer; a rejected answer has decision none
--   cited_by_kind    what an accepted answer cites, counted by kind; empty (NULL) when not judged or not accepted
--   bears_on_prior   an accepted answer's claim: supports, strains, or empty for neither. supports may rest on another kind
--                    of record, so read it with cited_prior_ids
--   strained_prior_id, cited_prior_ids   ids of Orion's own beliefs, checked to be among those offered. They are prior_id on
--                    :Prior and :PriorRevision in the orion_worldview graph, and the same ids as
--                    orion_scope.orion_day_correction.prior_ids. For 14 days a strained belief can be put on the curiosity
--                    menu, until it is tested again; a later :PriorRevision with that prior_id is the receipt
--   confidence       the model's own number, 0 to 1. GRADED BY NOTHING, and nothing reads it. On 2026-12-23, 97 of 113
--                    accepted answers said 0.85 or more. Do not quote it as a measurement
-- At most four of each kind are offered to one reading, so low counts are normal. Belief counts are right on every row: the
-- faults fixed in PR #5688 stopped whole comparisons and never filed a belief under another kind.
-- submitted_at is the start of the pass that sent the reading, so it can be a few minutes before created_at.
-- The thread columns are NULL on rows from before 2026-12-22: they were not recorded then.
-- The table starts on 2026-11-11 and nothing deletes rows. None were written from 2026-11-18 to 2026-12-21, when the
-- comparison was broken (issue #4893). A reading with no row was never compared, or is still waiting: it is tried for six
-- hours after its follow-up (stage 2) finishes, then left. Stage 2 runs are in public.reading_durable_turn (seed_id, stage).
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
                   WHERE c->>'ref_kind' IS NOT NULL GROUP BY 1) k) END AS cited_by_kind,
         CASE WHEN a.verdict->>'accepted' = 'true' THEN a.bears_on_prior END AS bears_on_prior,
         CASE WHEN a.verdict->>'accepted' = 'true' AND a.bears_on_prior = 'strains' THEN a.strained_prior_id END AS strained_prior_id,
         CASE WHEN a.verdict->>'accepted' = 'true' THEN
           (SELECT coalesce(jsonb_agg(DISTINCT c->>'ref_id'), '[]'::jsonb)
              FROM jsonb_array_elements(CASE WHEN jsonb_typeof(a.citations) = 'array' THEN a.citations ELSE '[]'::jsonb END) c
             WHERE c->>'ref_kind' = 'self_prior') END AS cited_prior_ids,
         CASE WHEN a.verdict->>'accepted' = 'true' THEN a.confidence::float END AS confidence
    FROM public.reading_resonance r
    -- OFFSET 0: each large document is unpacked for these parts once a row, not once a column.
    CROSS JOIN LATERAL (SELECT r.request_json #> '{brief,packet,candidates}' AS candidates,
                               r.request_json #> '{brief,retrieval_basis,open_threads}' AS threads OFFSET 0) q
    CROSS JOIN LATERAL (SELECT r.result_json->'check' AS verdict,
                               r.result_json #> '{judgment,citations}' AS citations,
                               r.result_json #>> '{judgment,bears_on_prior}' AS bears_on_prior,
                               r.result_json #>> '{judgment,strained_prior_id}' AS strained_prior_id,
                               r.result_json #>> '{judgment,confidence}' AS confidence OFFSET 0) a;
REVOKE ALL ON public.reading_resonance FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.reading_comparison TO orion_readonly;
-- Hub answers some of Orion's lookups with its own login (orion/sky_trail/relations.py), so it reads the view too.
-- It already reads the table. Hub refuses to deploy until this grant is live.
GRANT SELECT ON orion_scope.reading_comparison TO orion_hub;
COMMIT;
-- Undo: DROP VIEW orion_scope.reading_comparison;
