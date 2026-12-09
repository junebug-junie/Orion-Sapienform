-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- needs-not-cost drive design, Patch 1 (docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md, M1 + M2).
--
-- physiology_state.needs: the need vector (horizon, surprise, connection, learning, energy, heat; each a deficit
-- 0..1 with rest 0, or an explicit no_reading code), its drive D = (sum d^3)^(1/3), and Prime's held concerns
-- counted by origin (PhysiologyNeedsV1 in orion/schemas/physiology.py). Numbers and code words only: no free text.
-- NULL on rows from before Patch 1. Additive: sql-writer must run code with the column before durable-runs emits
-- the field (consumer first).

ALTER TABLE physiology_state ADD COLUMN IF NOT EXISTS needs jsonb;
COMMENT ON COLUMN physiology_state.needs IS 'needs-not-cost Patch 1 (SHADOW): PhysiologyNeedsV1 need vector, drive (P=3) and held Prime concerns by origin. NULL before 2026-12. Numbers and code words only.';
