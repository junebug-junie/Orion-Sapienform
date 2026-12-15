-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer
-- Town simulation artifacts (living-world design §7). Not granted to orion_readonly.
-- Apply manually on the SQL host before enabling EMBODIMENT_TOWN_SIM_ENABLED.

CREATE TABLE IF NOT EXISTS town_sim_scene_resolved (
  id TEXT PRIMARY KEY,
  world_id TEXT NOT NULL,
  scene_id TEXT NOT NULL,
  participants JSONB NOT NULL,
  purpose TEXT NOT NULL,
  legal_results JSONB NOT NULL,
  chosen_results JSONB NOT NULL,
  effects_applied JSONB NOT NULL,
  seed BIGINT NOT NULL,
  status TEXT NOT NULL,
  transcript JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS town_sim_prediction_score (
  id TEXT PRIMARY KEY,
  world_id TEXT NOT NULL,
  target_id TEXT NOT NULL,
  purpose TEXT NOT NULL,
  probabilities JSONB NOT NULL,
  outcome JSONB NOT NULL,
  brier DOUBLE PRECISION NOT NULL,
  brier_resample DOUBLE PRECISION,
  brier_base_rate DOUBLE PRECISION NOT NULL,
  baseline_count INTEGER NOT NULL,
  resample_count INTEGER NOT NULL,
  status TEXT NOT NULL,
  signal_status TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Memory wall: orion_readonly must not SELECT these tables.
-- (No GRANT. scripts/sql/scope_orion_readonly_off_aitown.sql stays the chat wall.)
