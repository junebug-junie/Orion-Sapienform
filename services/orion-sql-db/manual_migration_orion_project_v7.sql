-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs, orion-hub
-- Hecate project sessions (spec 2026-12-16 section 5, part 3).
-- Filename sorts after manual_migration_orion_project_v6.sql.
-- Additive. No GRANT. orion_readonly and writer grants live in scripts/sql/.
--
-- orion_project_session  one row per hecate project session.
--   All state and deadlines live here (not in process memory), so a restart of
--   orion-mind or orion-durable-runs never loses the 180-minute end time or closing clock.
--   peak_cabinet_temp_c, closet_temp_start_c and closet_temp_peak_c stay NULL when
--   there was no reading, never zero.

CREATE TABLE IF NOT EXISTS orion_project_session (
    session_id            text PRIMARY KEY,
    project_id            text NOT NULL,
    concern_id            text NOT NULL DEFAULT '',
    correlation_id        text NOT NULL DEFAULT '',
    state                 text NOT NULL,
    asked_at              timestamptz NOT NULL,
    woke_at               timestamptz,
    woke_source           text,
    ready_at              timestamptz,
    end_by                timestamptz,
    closing_at            timestamptz,
    shutdown_at           timestamptz,
    ended_at              timestamptz,
    woken_by              text NOT NULL DEFAULT 'unknown',
    steps_run             integer NOT NULL DEFAULT 0,
    active_run_id         text,
    active_lease_ids      text[] NOT NULL DEFAULT '{}',
    leases_seen           jsonb,
    heat_verdict          jsonb,
    heat_stale_since      timestamptz,
    peak_cabinet_temp_c   double precision,
    closet_temp_start_c   double precision,
    closet_temp_peak_c    double precision,
    end_reason            text,
    notified_juniper_at   timestamptz,
    updated_at            timestamptz NOT NULL,
    CONSTRAINT orion_project_session_state_ck
        CHECK (state IN ('asked', 'waking', 'running', 'closing', 'ended')),
    CONSTRAINT orion_project_session_woken_by_ck
        CHECK (woken_by IN ('session', 'juniper', 'unknown')),
    CONSTRAINT orion_project_session_woke_source_ck
        CHECK (woke_source IS NULL OR woke_source IN ('heartbeat', 'power_command')),
    CONSTRAINT orion_project_session_steps_ck
        CHECK (steps_run >= 0)
);

CREATE INDEX IF NOT EXISTS orion_project_session_state_idx
    ON orion_project_session (state, asked_at DESC);

CREATE INDEX IF NOT EXISTS orion_project_session_project_idx
    ON orion_project_session (project_id, asked_at DESC);

CREATE INDEX IF NOT EXISTS orion_project_session_asked_at_idx
    ON orion_project_session (asked_at DESC);

CREATE UNIQUE INDEX IF NOT EXISTS orion_project_session_one_active_per_project_uq
    ON orion_project_session (project_id) WHERE state <> 'ended';
