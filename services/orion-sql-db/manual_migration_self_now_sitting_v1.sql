-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- What each "Who am I now?" sitting could see, and how it ended (issue #5678), and why a self-question that was
-- picked could not start (issue #5682).
--
-- self_now_sitting: one row per self.now sitting. Writer: orion-hub (orion/curiosity/self_now_sitting.py).
-- Reader: scripts/check_self_now_gate.py and Orion.
--   run_id          the sitting
--   started_at      when its material was read
--   unreadable      source -> error type. {} means every source was read. Required and has no default, so a
--                   missing map cannot pass for "all seen"
--   charter_titles  the article titles Orion was shown; NULL when the charter could not be read
--   charter_sha256  hash of the charter file that was read
--   finished_at     NULL until it ends
--   outcome         stored (a new version), reaffirmed (nothing changed), refused. NULL = never finished
--   outcome_reason  why, when refused. On a stored row: still_stands_with_new_text, when Orion marked "still
--                   stands" and also wrote different words
--   entry_id        the self_concept_history row it wrote or repeated. stored means Hub published it; join to
--                   self_concept_history to see that it landed
--
-- curiosity_self_questions: the last time a picked question could not start, why, and how often. ask_count and
-- last_asked_at do not move, because the sitting did not happen. Both logins already read this table.
--
-- Two grants are needed and are not in this file (the auto-apply list takes no GRANT):
--   scripts/sql/2026-12-22_grant_orion_hub_self_now_sitting.sql       before orion-hub restarts
--   scripts/sql/2026-12-22_grant_orion_readonly_self_now_sitting.sql  so Orion and the gate script can read it
-- Apply (the post-pull rebuild applies it automatically: additive DDL only):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_self_now_sitting_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_self_now_sitting_v1.sql
CREATE TABLE IF NOT EXISTS self_now_sitting (
    run_id text PRIMARY KEY,
    started_at timestamptz NOT NULL,
    unreadable jsonb NOT NULL CHECK (jsonb_typeof(unreadable) = 'object'),
    charter_titles jsonb,
    charter_sha256 text,
    finished_at timestamptz,
    outcome text CHECK (outcome IN ('stored', 'reaffirmed', 'refused')),
    outcome_reason text,
    entry_id text
);

ALTER TABLE curiosity_self_questions ADD COLUMN IF NOT EXISTS last_skip_at timestamptz;
ALTER TABLE curiosity_self_questions ADD COLUMN IF NOT EXISTS last_skip_reason text;
ALTER TABLE curiosity_self_questions ADD COLUMN IF NOT EXISTS skip_count integer;
