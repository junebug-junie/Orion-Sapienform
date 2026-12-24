-- Let Orion see how many faces each camera gives, how good they are, and how the held-out tests of naming people went.
-- Design: docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md, step 1 (PR #5766).
-- Not a migration. Not applied by merging this file. Idempotent. Applied by hand after the merge, under
-- Juniper's standing yes for merged orion_readonly read grants (2026-12-23), blind lists first.
-- Apply AFTER services/orion-sql-db/manual_migration_vision_adaface_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_face_supply.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- Named columns, so a column added later stays closed. SELECT * is refused: name the columns.
--   face_score        the face model running now (facenet) found a face, and how sure it was. NULL means it stored no face vector:
--                     the two are set together (1,013 of 1,013 person rows on 2026-12-23)
--   adaface_model_id  the silent newer model (AdaFace) looked at this crop. 'failed:...' means it tried and crashed. NULL: it was off. Never compare norms across two ids
--                     A face was found when adaface_norm is set. Faces found / crops looked at is the yield
--   adaface_norm      length of that vector before scaling. AdaFace ties it to picture quality
--   adaface_face_px   short side of the face in frame pixels.  adaface_face_prob: how sure the face finder was
--   label             what the detector called the box. Faces are only looked for on person boxes
-- Nothing live reads the adaface columns. They name nobody.
-- Still closed: every vector, the picture references, the boxes, the zone, and which group a picture joined.
-- vision_person_model_eval is whole: one row per held-out test, with counts, people's labels and group ids.
--
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: neither table holds an experiment arm. No key
-- named arm in the 50 stored metrics on 2026-12-23.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (
    crop_id, stream_id, observed_at, label, face_score,
    adaface_model_id, adaface_norm, adaface_face_px, adaface_face_prob
) ON public.vision_crop_observation TO orion_readonly;
GRANT SELECT ON public.vision_person_model_eval TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.vision_crop_observation, public.vision_person_model_eval FROM orion_readonly;
