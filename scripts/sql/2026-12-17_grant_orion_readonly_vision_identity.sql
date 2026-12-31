-- Let Orion see which camera ids are one person: the ids, their labels and Juniper's same/different verdicts.
-- Juniper said yes on 2026-12-17 (consult 77690f0ec316, issue #5360). Not a migration. Idempotent:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-17_grant_orion_readonly_vision_identity.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- A view, not a column grant: the live gate (scripts/check_orion_readonly_blind_live.py) sees table and view grants
-- only, and a column added to the table later stays hidden until this file names it.
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: neither table holds an experiment arm.
--
-- Left out of vision_individual: centroid, face_centroid and still_box (embeddings and a picture box), and their
-- counts and times (centroid_n, face_n, still_since, still_last, updated_at). The appearance tables are a later ask.
-- vision_individual_pair_verdict.face_cosine is one number per pair, not an embedding. On a "same person?" answer it
-- is Orion's own guess, stored on the card when it opened (orion_ask.evidence_refs "face_cosine:<sim>"), before
-- Juniper answered. When the card stored none, and on every handoff card (whose stored cosine compares two stories'
-- crops), it is recomputed from the two face centroids at answer time, or NULL when either has none. Before 2026-11-03
-- every verdict was recomputed. A split stores its own face match. A same-name link is always NULL.
-- vision_individual.label_copied true: the name was copied from a name Juniper typed for another id in the same
-- group of her "same" verdicts (vision_individuals.py _propagate_label); label_ask_id is the card she typed it on.
-- A copy follows the newest typed name in its group, and is cleared when the last "same" link to it is undone.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.vision_individual AS
  SELECT individual_id, stream_id, kind, first_seen_at, last_seen_at, sighting_count, distinct_days, label, labeled_at, label_ask_id, label_copied, stationary
    FROM public.vision_individual;
CREATE OR REPLACE VIEW orion_scope.vision_individual_pair_verdict AS
  SELECT individual_a, individual_b, verdict, face_cosine, ask_id, decided_at, created_at
    FROM public.vision_individual_pair_verdict;
REVOKE ALL ON public.vision_individual, public.vision_individual_pair_verdict FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.vision_individual, orion_scope.vision_individual_pair_verdict TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.vision_individual, orion_scope.vision_individual_pair_verdict;
