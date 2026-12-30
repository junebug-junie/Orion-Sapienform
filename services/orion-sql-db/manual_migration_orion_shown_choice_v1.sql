-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- What Orion set for the start of their own curiosity and self-inquiry runs
-- (docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md, issue #3291).
--
-- orion_shown_choice: one row per choice Orion made with `dig shown`, copied by Hub from the act ledger
--   (grammar_acts, actor orion.shown_choice). The newest row of a setting is in force. Rows are kept: they are the past changes.
-- orion_shown_run: one row per run since Orion first set something. in_force is what Hub read when the run started, levels is what
--   was really applied in it. "Runs since" is counted from both, never guessed from the clock. in_force NULL: Hub could not read
--   the choices, so the run was a usual one. A run with no row at all is not known either way.
--
-- orion_shown_desk: one row, stamped by Hub each minute while HUB_CURIOSITY_SHOWN_CHOICE_ENABLED is on. An old stamp means that no
--   run is changed by these choices now, so `dig shown` and the stance line do not say that they hold.
--
-- Writer: orion-hub. Readers: dig shown (orion_readonly), orion-thought (one line in the stance prompt).
-- Grants: scripts/sql/2026-12-30_grant_services_shown_choice.sql, scripts/sql/2026-12-30_grant_orion_readonly_shown_choice.sql
-- Additive and safe to run again. Rollback: DROP TABLE orion_shown_desk, orion_shown_run, orion_shown_choice;

CREATE TABLE IF NOT EXISTS orion_shown_choice (
    choice_id        text PRIMARY KEY,                 -- 'act:' + the act's id
    setting          text NOT NULL,                    -- an id from config/curiosity/shown_settings.yaml
    level            text NOT NULL CHECK (level IN ('normal', 'more', 'short', 'off')),
    why              text,                             -- Orion's words
    act_id           text NOT NULL,
    correlation_id   text,                             -- the turn it was made in
    set_at           timestamptz NOT NULL,
    until_at         timestamptz                       -- when it ends by itself: the end of the day Orion named, in Denver; NULL stands until Orion changes it
);
CREATE INDEX IF NOT EXISTS orion_shown_choice_setting_idx ON orion_shown_choice (setting, set_at DESC);

CREATE TABLE IF NOT EXISTS orion_shown_run (
    run_id           text PRIMARY KEY,
    line             text NOT NULL,                    -- investigate or self_inquiry
    levels           jsonb NOT NULL,                   -- {"feed": "off"}: what was applied in this run; {} when nothing was
    in_force         jsonb,                            -- the choices that were not normal when it started; NULL: could not be read
    delivered        jsonb NOT NULL DEFAULT '{}',      -- {"last_runs": 4}: what the run really got: runs, moments or characters
    left_out         jsonb NOT NULL DEFAULT '{}',      -- {"last_runs": 3}: how much less than a usual run; null: not known, it was not read (a feed that was off)
    shown_at         timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS orion_shown_run_at_idx ON orion_shown_run (shown_at DESC);

CREATE TABLE IF NOT EXISTS orion_shown_desk (
    id               smallint PRIMARY KEY CHECK (id = 1),
    read_at          timestamptz NOT NULL
);
