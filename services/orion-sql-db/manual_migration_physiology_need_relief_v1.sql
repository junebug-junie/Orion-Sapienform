-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- needs-not-cost drive design, Patch 3 (docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md, M3).
--
-- physiology_need_relief: the learned relief of each act family on each need, one batch per learner run
-- (orion-durable-runs app.relief_store, pure math orion/physiology/relief.py). r > 0 means acts of the family are
-- followed by a larger drop in the need than matched windows with no such act (same lane bind state, same 4-hour
-- block, same tercile of the need). n counts EPISODES (closes within one horizon of an episode's first close
-- collapse into it); closes is the raw count. r is shrunk toward 0 (kappa 30) and is 0 unless the pair survives
-- Benjamini-Hochberg at 10% across every family x need test of the batch. learned = bh_pass and r > 0 and n >= 10 episodes
-- (a surviving r < 0 means the need ROSE after the act; kept signed, never learned).
-- status says why r reads what it reads: tested | too_few_pairs | no_closes | no_series. learnable = the window
-- holds at least 10 episodes at the family's UNCLIPPED act horizon (act_horizon_sec); false means "untestable in this window", never a measured null.
-- SHADOW: nothing decides from it yet (Patch 4). Numbers and code words only. Additive only.

CREATE TABLE IF NOT EXISTS physiology_need_relief (
    computed_at   timestamptz NOT NULL,
    family        text NOT NULL,
    need          text NOT NULL,
    r             double precision NOT NULL,
    mean_drop     double precision,
    n             integer NOT NULL,
    se            double precision,
    p_value       double precision NOT NULL,
    bh_pass       boolean NOT NULL,
    learned       boolean NOT NULL,
    horizon_sec   double precision NOT NULL,
    unmatched     integer NOT NULL DEFAULT 0,
    n_controls    integer NOT NULL DEFAULT 0,
    closes        integer NOT NULL DEFAULT 0,
    status        text NOT NULL DEFAULT 'tested',
    max_episodes  integer NOT NULL DEFAULT 0,
    learnable     boolean NOT NULL DEFAULT false,
    act_horizon_sec double precision NOT NULL DEFAULT 0,
    window_start  timestamptz NOT NULL,
    window_end    timestamptz NOT NULL,
    need_source   text NOT NULL DEFAULT '',
    PRIMARY KEY (computed_at, family, need)
);
CREATE INDEX IF NOT EXISTS idx_physiology_need_relief_computed ON physiology_need_relief (computed_at);
COMMENT ON TABLE physiology_need_relief IS 'needs-not-cost Patch 3 (SHADOW): learned relief per act family x need, one batch per run. r = shrunk mean drop vs matched no-act windows; 0 unless BH at 10 percent passes. Read by GET /physiology/relief only.';
