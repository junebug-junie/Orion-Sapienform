-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- AdaFace shadow face vector on person crops (2026-12-23, Juniper approved step 1).
-- Design: docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md, step 1.
--
-- 1. adaface_embedding: 512-d unit vector of the most confident face in the crop, from the full-size frame,
--    straightened to 112 px. SHADOW ONLY: no matcher reads it. NULL for older rows, for crops with no face,
--    and whenever orion-vision-host has VISION_ADAFACE_ENABLED=false or could not load AdaFace.
-- 2. adaface_model_id: the weights and the recipe. Set on every crop the model LOOKED AT: with no vector it means
--    "looked, no face". 'failed:<id>' means it tried and crashed. NULL means it was off or not loaded. Never compare vectors or norms across two ids.
-- 3. adaface_norm: the length of (face + mirror image) before scaling to 1. AdaFace ties it to picture quality.
-- 4. adaface_face_px: short side of the found face in frame pixels. 5. adaface_face_prob: the finder's confidence.
--
-- Retention follows the crop rows (person crops are kept). A delete of the row removes the face with it.
-- The writer names these columns in its INSERT, so this file goes in BEFORE the new orion-sql-writer.
-- Safe for the post-pull auto-apply: nullable columns, no default, no constraint.
-- Scored by services/orion-sql-writer/evals/face_model_trial.
--
-- Apply: docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_vision_adaface_v1.sql
-- Rollback (additive): ALTER TABLE vision_crop_observation DROP COLUMN adaface_embedding, DROP COLUMN adaface_model_id, DROP COLUMN adaface_norm, DROP COLUMN adaface_face_px, DROP COLUMN adaface_face_prob;

ALTER TABLE vision_crop_observation ADD COLUMN IF NOT EXISTS adaface_embedding REAL[];
ALTER TABLE vision_crop_observation ADD COLUMN IF NOT EXISTS adaface_model_id TEXT;
ALTER TABLE vision_crop_observation ADD COLUMN IF NOT EXISTS adaface_norm REAL;
ALTER TABLE vision_crop_observation ADD COLUMN IF NOT EXISTS adaface_face_px REAL;
ALTER TABLE vision_crop_observation ADD COLUMN IF NOT EXISTS adaface_face_prob REAL;
