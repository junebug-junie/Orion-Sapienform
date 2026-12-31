-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-durable-runs
-- Goal episode verdicts and the failure discount (act consequence bets, Patch 2, issue #3953).
-- Spec: docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md, "Patch 2".
--
-- field_goal_episode (manual_migration_field_goal_episode_v1.sql, #3940) gains its verdict. Writer: orion-sql-writer
-- app/field_goal_verdict.py, once a minute, after every act that served the episode has settled:
--   verdict                 completed | failed | void (NULL: no verdict yet, or no act served the episode)
--   verdict_at              when the verdict was written
--   acts_n                  acts that served the episode (config/goals/act_targets.yaml)
--   acts_used_n             of those, acts that closed with outcome 1
--   failure_discount_after  the target's discount state right after this episode, replayed in episode-end order
--                           (0..0.8; orion/attention/field_attention/goal_verdict.py replay_discount_states)
--   verdict_detail_json     the serving acts, their outcomes and reply base rates, the reason, the goal
--                           producer's now cites for the episode, and whether the discount was in shadow
--   verdict_rule            the grading rule that wrote the verdict (goal_verdict.py GOAL_VERDICT_RULE); the discount
--                           reads only rows of the current rule, so a rule change restarts the stored evidence
-- Readers: orion-attention-runtime (latest-ending non-void row per target, once a minute, on the existing
-- ix_field_goal_episode_target_last_ts; it reads no discount while these columns are missing) and orion-durable-runs'
-- chronicle (the goal_episode experience, read by verdict_at; the partial index below). orion-durable-runs is a
-- REQUIRED-BY consumer: its read selects verdict_at, and a missing column would fail the chronicle's whole window.
-- The verdict is never written to proposal_status (goal_context.py drops non-active states).
--
-- Safe for the post-pull auto-apply: nullable columns with no default or constraint on an existing table, and
-- a CONCURRENTLY index, so the file has no BEGIN/COMMIT (the applier runs it statement by statement).
-- Apply BEFORE deploying orion-sql-writer and orion-durable-runs (the writer's model carries these columns, so goal
-- writes fail without them; the post-pull rebuild auto-applies it first):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_field_goal_episode_verdict_v1.sql
-- If an index build is interrupted, drop the INVALID index it leaves and re-run.
-- Rollback: FIELD_GOAL_VERDICT_INTERVAL_SEC=0 stops the grader; the columns can stay (nothing else writes them).

ALTER TABLE field_goal_episode ADD COLUMN IF NOT EXISTS verdict text;
ALTER TABLE field_goal_episode ADD COLUMN IF NOT EXISTS verdict_at timestamptz;
ALTER TABLE field_goal_episode ADD COLUMN IF NOT EXISTS acts_n integer;
ALTER TABLE field_goal_episode ADD COLUMN IF NOT EXISTS acts_used_n integer;
ALTER TABLE field_goal_episode ADD COLUMN IF NOT EXISTS failure_discount_after double precision;
ALTER TABLE field_goal_episode ADD COLUMN IF NOT EXISTS verdict_detail_json jsonb;
ALTER TABLE field_goal_episode ADD COLUMN IF NOT EXISTS verdict_rule text;

CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_field_goal_episode_verdict_at
    ON field_goal_episode (verdict_at) WHERE verdict_at IS NOT NULL;
