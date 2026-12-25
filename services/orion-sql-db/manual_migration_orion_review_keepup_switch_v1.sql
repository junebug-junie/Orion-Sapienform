-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Hub's on/off switch for automatic Claude keep-up on session code reviews (2026-12-25).
--
-- orion_review_keepup_switch: one row. Hub writes it from the More chat tools menu.
-- scripts/orion_review_keepup.py reads GET /api/review-keepup and starts no new run while enabled is false.
-- No row means on, which is the behaviour before this table existed.
--
-- Writer: orion-hub (services/orion-hub/scripts/review_keepup_routes.py). Direct Postgres write, same
-- reason as orion_session_thread: Hub already owns the session-thread store keep-up reads.
--
-- Additive only. The post-pull rebuild applies it. Grants come from
-- config/integration/postgres_table_writers.yaml and the pull, not from this file.
-- Apply by hand if needed:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_orion_review_keepup_switch_v1.sql
-- Rollback (additive): DROP TABLE orion_review_keepup_switch;

CREATE TABLE IF NOT EXISTS orion_review_keepup_switch (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    enabled BOOLEAN NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
