-- Who answered a camera naming card, without the pictures.
-- Juniper said to do this on 2026-12-18 (issue #5374). Not a migration. Not applied by merging this file.
-- Apply only after she says yes to this exact command, and only through
-- scripts/apply_orion_readonly_grant.py once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql
--
-- Vision cards only (source_kind LIKE 'vision_%'). answer is included: the check is which name won.
-- answer_detail is left out because it embeds image_ref. Also left out: question, evidence_refs,
-- image_ref, image_refs, expires_at.
-- Not in scripts/check_orion_readonly_blind_live.py GRANT_FILES until this file is applied.
-- Adding it before the apply makes the next deploy fail grant_missing.
--
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py: orion_ask is not an arm table.
-- Idempotent.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.vision_naming_answer AS
  SELECT ask_id, asked_of, source_kind, source_ref, status, answer,
         answered_at, applied_at, created_at
    FROM public.orion_ask
   WHERE source_kind LIKE 'vision_%';
REVOKE ALL ON public.orion_ask FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.vision_naming_answer TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.vision_naming_answer;
