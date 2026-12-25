-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-durable-runs, orion-body-roam
-- Body car free roam storage (docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md,
-- "The planner (pull request B)").
--
-- embodied_roam_segment: one row per stretch of roaming, at most about 30 s. What the motors were told and what
--   the camera saw. trace rows are [t_ms, left, right, free_ahead_pct, shift_px_x10, phase_code]; events rows are
--   [t_ms, word, detail]. roam_ended_reason is set on the last segment of a roam only. The row is the record and
--   the training row. shift_px_total is camera shift, not metres. Writer: orion-sql-writer
--   (app/body_roam_persist.py) from orion:physical_body:roam:segment, acked to the Pi on
--   orion:physical_body:stored as pbr-<segment_id>. A replay is a no-op.
-- body_roam_decision: one row per look-and-choose step of the planner: the frame, the options, what Kev chose and
--   the steer that was sent. chosen_by 'reflex_only' means no model answered and no steer was sent; outcome says
--   why. Writer: orion-sql-writer from orion:body_roam:decision.
-- body_place: the place memory. One row per remembered place: a mean image embedding, how often it was seen, and
--   one sample frame. Places are remembered by how they look, not by where they are. Writer: orion-body-roam.
-- body_roam_motion_model: what each motor speed actually did, fitted from the segments
--   (python -m orion.embodiment.roam.learn). One row per fit. Writer: orion-body-roam.
--
-- Readers: orion-durable-runs (Temporal Self source kind embodied_roam reads the segments and decisions),
-- orion-hub (the embodiment panel), orion-body-roam (places at boot, segments for the fit).
-- orion_readonly SELECT: scripts/sql/2026-12-25_grant_orion_readonly_body_roam.sql (kept out of this file so it
-- stays auto-applicable: GRANT is not on the post-pull allowlist).
--
-- Apply (the post-pull rebuild applies it automatically: additive DDL only):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_body_roam_v1.sql
-- Undo (destructive, Juniper approval only): manual_migration_body_roam_v1_rollback.sql

CREATE TABLE IF NOT EXISTS embodied_roam_segment (
    segment_id        text PRIMARY KEY,
    roam_id           text NOT NULL,
    lease_id          text NOT NULL,
    seq_no            integer NOT NULL,
    started_by        text NOT NULL,
    intent            text NOT NULL,
    why               text,
    correlation_id    text,
    started_at        timestamptz NOT NULL,
    ended_at          timestamptz NOT NULL,
    uno_session       text,
    speed_ceiling     integer NOT NULL,
    trace             jsonb NOT NULL DEFAULT '[]'::jsonb,
    events            jsonb NOT NULL DEFAULT '[]'::jsonb,
    driven_share      double precision NOT NULL,
    shift_px_total    double precision NOT NULL,
    stuck_count       integer NOT NULL DEFAULT 0,
    escapes           integer NOT NULL DEFAULT 0,
    decision_ids      jsonb NOT NULL DEFAULT '[]'::jsonb,
    look_before       text,
    look_after        text,
    roam_ended_reason text,
    node              text,
    received_at       timestamptz NOT NULL DEFAULT now(),
    stored_at         timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_embodied_roam_segment_roam ON embodied_roam_segment (roam_id, seq_no);
CREATE INDEX IF NOT EXISTS idx_embodied_roam_segment_stored_at ON embodied_roam_segment (stored_at);

CREATE TABLE IF NOT EXISTS body_roam_decision (
    decision_id     text PRIMARY KEY,
    roam_id         text NOT NULL,
    correlation_id  text,
    decided_at      timestamptz NOT NULL,
    intent          text NOT NULL,
    look_sha256     text,
    look_taken_at   timestamptz,
    caption         text,
    place_id        text,
    place_is_new    boolean,
    options         jsonb NOT NULL DEFAULT '[]'::jsonb,
    chosen_by       text NOT NULL,
    chosen          text,
    probabilities   jsonb NOT NULL DEFAULT '{}'::jsonb,
    kev_latency_ms  double precision,
    bias            double precision,
    pace            text,
    outcome         text NOT NULL,
    timings_ms      jsonb NOT NULL DEFAULT '{}'::jsonb,
    stored_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_body_roam_decision_roam ON body_roam_decision (roam_id, decided_at);
CREATE INDEX IF NOT EXISTS idx_body_roam_decision_decided_at ON body_roam_decision (decided_at);

CREATE TABLE IF NOT EXISTS body_place (
    place_id            text PRIMARY KEY,
    first_seen_at       timestamptz NOT NULL,
    last_seen_at        timestamptz NOT NULL,
    visits              integer NOT NULL DEFAULT 1,
    caption             text,
    sample_look_sha256  text,
    embedding           jsonb NOT NULL,
    embedding_model     text NOT NULL
);

CREATE TABLE IF NOT EXISTS body_roam_motion_model (
    model_id     text PRIMARY KEY,
    fitted_at    timestamptz NOT NULL DEFAULT now(),
    segments     integer NOT NULL,
    samples      integer NOT NULL,
    bins         jsonb NOT NULL,
    fitted_by    text NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_body_roam_motion_model_fitted_at ON body_roam_motion_model (fitted_at);
