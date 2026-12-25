-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- One row per run of the substrate ladder watch (scripts/check_substrate_ladder_liveness.py --record,
-- host cron every 10 minutes). It lets Orion read that the watch ran, what the organ acts check said,
-- and which organs still owe acts. Insert-only.
-- Writer: orion-sql-writer from LadderWatchRunV1 on orion:record:ladder_watch_run.
-- Reader: Orion, as orion_readonly.
-- Additive DDL only (auto-apply allowlist). The read grant is a separate hand-applied file:
--   scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql

CREATE TABLE IF NOT EXISTS orion_ladder_watch_run (
    run_id              text PRIMARY KEY,
    -- Counted on the host, one per cron run. A skipped number is a run whose row was lost. No skipped
    -- number across a hole in time means no run got as far as being counted. NULL: the counter could not be used.
    run_seq             integer,
    checked_at          timestamptz NOT NULL,
    -- The whole watch: its last line.
    watch_result        text NOT NULL,
    -- Which checks are red, over the whole watch. Empty unless red.
    red_checks          text[] NOT NULL DEFAULT '{}',
    -- The organ acts check alone. cannot_check: the read failed, which is never ok.
    organ_acts_verdict  text NOT NULL,
    -- What the check printed, word for word; for cannot_check, why it could not run.
    organ_acts_line     text NOT NULL,
    -- Distinct actors in grammar_acts. NULL when the check could not read them.
    live_actors         integer,
    problems            text[] NOT NULL DEFAULT '{}',
    -- "actor (until YYYY-MM-DD)": claimed by an organ, no act yet, still inside its date.
    waiting             text[] NOT NULL DEFAULT '{}',
    -- Actors listed as unproven that have a first act now.
    first_seen          text[] NOT NULL DEFAULT '{}',
    -- Organs that choose and file no act yet.
    owing               text[] NOT NULL DEFAULT '{}',
    -- Every check of the whole watch that could not run this tick.
    could_not_check     text[] NOT NULL DEFAULT '{}',
    stored_at           timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT orion_ladder_watch_run_result_ck CHECK (watch_result IN ('green', 'red', 'cannot_check')),
    CONSTRAINT orion_ladder_watch_run_verdict_ck CHECK (organ_acts_verdict IN ('ok', 'problem', 'cannot_check')),
    CONSTRAINT orion_ladder_watch_run_failed_read_ck CHECK (organ_acts_verdict <> 'cannot_check' OR live_actors IS NULL)
);
CREATE INDEX IF NOT EXISTS idx_orion_ladder_watch_run_checked_at ON orion_ladder_watch_run (checked_at);
