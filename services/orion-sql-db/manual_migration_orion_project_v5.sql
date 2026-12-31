-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Projects part 1: the step row records whether the plan moved with the work, and the every-5th-step review.
-- Filename sorts after manual_migration_orion_project_v4.sql so the table exists.
-- Additive: nullable columns, no default, no backfill. NULL on an older row means "not recorded", never "no".
--
-- plan_updated    PLAN.md changed in the step's commits. NULL when nothing was credited or the names were unread.
-- review_verdict  on_purpose, drifted or stop. Orion's own judgement.
-- review_quote    words checked to be in orion_project.why. review_commits: full ids checked to be in the folder.
-- review_refused  why a due review was not recorded. The three columns above are then NULL.

ALTER TABLE orion_project_step ADD COLUMN IF NOT EXISTS plan_updated boolean;
ALTER TABLE orion_project_step ADD COLUMN IF NOT EXISTS review_verdict text;
ALTER TABLE orion_project_step ADD COLUMN IF NOT EXISTS review_quote text;
ALTER TABLE orion_project_step ADD COLUMN IF NOT EXISTS review_commits text[];
ALTER TABLE orion_project_step ADD COLUMN IF NOT EXISTS review_refused text;
