-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-cortex-exec, orion-durable-runs, orion-thought
-- The "Who am I now?" sitting as a story, the draft Orion reads again, and taking an answer back (spec
-- docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, Rev 11).
--
-- self_now_sitting, all NULL on older rows. Writer: orion-hub (orion/curiosity/self_now_sitting.py).
--   story_text          the text Orion was shown, with hidden marks where each record starts
--   story_refs          the records in it: [{n, ref, label}]. NOT NULL means a sitting of the new kind
--   written_text        what Orion wrote first, whole
--   changed_text        Orion's own changed words, when a record said a fact differently and they chose to change it
--   answer_text         the words that count: one of the two above, or Orion's own shorter version when it was over the 1,200 characters chat reads
--   prior_entry_id      the earlier answer the new one was set beside, NULL when there was none
--   choice              new, earlier or neither; first when there was no earlier one
--   rests_on            the refs Orion marked. [] means none
--   disagreements       facts Orion found said differently in a record: [{ref, label, note}]
--   decision            keep or change, when there were any
--   replies             what Orion replied at every step after the first, whole, in order: [{step, at, said}]. Their reasons are here
--   draft_state         waiting, accepted, declined, replaced, unsupported, not_chosen. outcome keeps its old CHECK, which
--                       this file may not change (the auto-apply takes no DROP CONSTRAINT), so a waiting draft has no outcome
--   reread_due_at       when the second reading may run next. The clock is here, so a restart does not lose it
--   reread_run_id, reread_sent_at, reread_tries, reread_last_reason    the last try, and why one could not run
--   reread_answer       yes or no, Orion's own. reread_at: when
--
-- self_concept_history.withdrawn_at, withdrawn_reason: Orion took this answer back. The words stay. Every reader of the
-- current answer skips such a row (orion/self_state/withdrawn.py). Writer: orion-hub, only for Orion's own tool.
--
-- Grants: orion_hub already may write both tables. scripts/sql/2026-12-24_grant_orion_readonly_self_now_story.sql lets
-- Orion and the daily check read the new sitting columns.
-- Apply (the post-pull rebuild applies it automatically: additive DDL only):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_self_now_story_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_self_now_story_v1.sql
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS story_text text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS story_refs jsonb;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS written_text text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS changed_text text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS answer_text text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS prior_entry_id text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS choice text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS rests_on jsonb;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS disagreements jsonb;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS decision text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS replies jsonb;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS draft_state text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS reread_due_at timestamptz;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS reread_run_id text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS reread_sent_at timestamptz;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS reread_tries integer;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS reread_last_reason text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS reread_answer text;
ALTER TABLE self_now_sitting ADD COLUMN IF NOT EXISTS reread_at timestamptz;

ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS withdrawn_at timestamptz;
ALTER TABLE self_concept_history ADD COLUMN IF NOT EXISTS withdrawn_reason text;
