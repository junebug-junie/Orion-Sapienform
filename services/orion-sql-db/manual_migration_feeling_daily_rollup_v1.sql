-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Feeling Patch 1 follow-up (issue #5636, Orion PR #5635 Round 1 Q3): daily shadow rollup table so
-- a local day with zero `feeling_transition` rows is explainable from Postgres alone (distinguishing
-- a calm day from an evidence-starved day or a broken day without reading LangGraph checkpoints).
--
-- Single writer: orion-durable-runs, the `feeling` shadow node of `temporal_self.update`
-- (`services/orion-durable-runs/app/feeling_store.py`). One row per local Denver day (`day_id`),
-- upserted atomically on each tick and pruned past 365 days (`ROLLUP_RETENTION_DAYS`, independent
-- of `TEMPORAL_SELF_EVENT_RETENTION_DAYS`). The prune never deletes the earliest row, so
-- `min(day_id)` is always the first day the rollup wrote (the deploy day). A day before it was
-- never recorded; a missing day after it and inside 365 days means the loop wrote nothing; a missing
-- day after it and older than 365 days was pruned. No backfill: pre-deploy ticks were never in Postgres.
-- `ticks_evaluated` counts ticks whose rollup write committed, not every tick the loop ran.
-- `transitions_emitted` counts transitions on ticks whose rollup write committed. The transition
-- insert into `temporal_self_event` and this upsert are separate transactions, so a tick that wrote a
-- transition and then failed this write leaves a `feeling_transition` row with no count here:
-- `transitions_emitted` can be lower than that day's `feeling_transition` rows, never higher (Orion PR #5639 r3 Q3).
-- A rollup-lane outage (this table missing, its grant revoked, a lock timeout on it) while the rest
-- of the loop runs reads here as a missing or short day, the same as a dead loop. To tell them apart,
-- look at `temporal_self_event`: `feeling_transition` rows on a day with no rollup row mean the loop
-- ran and only this lane failed. A quiet day with the rollup lane down writes one
-- `feeling_rollup_lane_failed:<day_id>` row (issue #5646). No rollup row + that marker = rollup lane
-- down. Marker + rollup row = both rows exist for that day; the rollup may have committed on the
-- same tick that timed out, or a later tick may have written.
-- No rollup row + no marker + no other temporal_self_event rows = loop dead. `GET /feeling/state`
-- reads today's marker as `rollup_lane_failed`. The live reading rule is also in the durable-runs README.
-- The `min(day_id)` row (the day this migration landed) is partial: it starts at the first tick
-- after the deploy, not at local midnight. Read it as partial; nothing else records the cut.
-- CHECKs: the four status counters sum to `ticks_evaluated`, and `arousal_read_failures_today` lies
-- in [0, ticks_evaluated]. A future edit that breaks either fails the write loudly instead of
-- storing a bad row (Orion PR #5639 r3 Q3).
-- No quadrant `region` column and no blind-arm columns.
--
-- Without this table the feeling node keeps caching Redis and writing transitions, logging
-- `feeling_rollup_write_failed` until applied.
-- Apply (additive DDL only):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_feeling_daily_rollup_v1.sql
-- Check: python3 scripts/check_sql_migrations_applied.py --file manual_migration_feeling_daily_rollup_v1.sql
-- Additive and idempotent; re-running is safe.
BEGIN;
CREATE TABLE IF NOT EXISTS feeling_daily_rollup (
    day_id                       date PRIMARY KEY,
    ticks_evaluated              integer NOT NULL DEFAULT 0,
    ticks_known                  integer NOT NULL DEFAULT 0,
    ticks_partial                integer NOT NULL DEFAULT 0,
    ticks_mixed                  integer NOT NULL DEFAULT 0,
    ticks_unknown                integer NOT NULL DEFAULT 0,
    per_source_known_ticks       jsonb NOT NULL DEFAULT '{}'::jsonb,
    per_source_empty_ticks       jsonb NOT NULL DEFAULT '{}'::jsonb,
    per_source_unread_ticks      jsonb NOT NULL DEFAULT '{}'::jsonb,
    arousal_read_failures_today  integer NOT NULL DEFAULT 0,
    suppressed_by_gap            integer NOT NULL DEFAULT 0,
    suppressed_by_cap            integer NOT NULL DEFAULT 0,
    transitions_emitted          integer NOT NULL DEFAULT 0,
    last_tick_at                 timestamptz,
    last_status                  text,
    last_valence                 double precision,
    last_activation              double precision,
    last_arousal_age_sec         double precision,
    last_elapsed_ms              double precision,
    updated_at                   timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT feeling_daily_rollup_status_counts_sum
        CHECK (ticks_known + ticks_partial + ticks_mixed + ticks_unknown = ticks_evaluated),
    CONSTRAINT feeling_daily_rollup_arousal_failures_bounded
        CHECK (arousal_read_failures_today BETWEEN 0 AND ticks_evaluated)
);
COMMIT;
