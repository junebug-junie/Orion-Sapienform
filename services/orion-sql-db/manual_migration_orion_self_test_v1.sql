-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Orion runs experiments on their own mind (docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md).
-- Two tables. Writer: orion-hub, through orion/self_tests/store.py. Nothing calls it yet, so both stay empty until that is built.
-- Orion reads both through views in scripts/sql/2026-12-30_orion_scope_self_test.sql, a separate file: this auto-apply list
-- takes no GRANT and no VIEW. Apply that file right after this one: it also closes the draws to Orion's login.
-- Rollback: DROP VIEW orion_scope.orion_self_test_draw, orion_scope.orion_self_test; DROP TABLE orion_self_test_draw, orion_self_test;

-- One row per test. Nothing in it says which run drew what.
CREATE TABLE IF NOT EXISTS orion_self_test (
    test_id     text PRIMARY KEY,
    left_out    text NOT NULL,          -- the shown section a run goes without: orion/self_tests/draw.py SECTIONS
    expects     text NOT NULL CHECK (expects IN ('up', 'down')),   -- which way the novelty score should move without it
    because     text NOT NULL,
    added_by    text NOT NULL CHECK (added_by IN ('orion', 'juniper')),
    created_at  timestamptz NOT NULL DEFAULT now(),
    started_at  timestamptz,            -- its first draw. Empty: it is waiting
    ends_at     timestamptz,            -- eight weeks later. No draw after this
    ended_at    timestamptz,            -- stopped, or answered. Its draws are open to Orion from now on
    stopped_by  text CHECK (stopped_by IN ('orion', 'juniper')),
    answer      jsonb,                  -- written once, with ended_at
    CONSTRAINT orion_self_test_ended_chk CHECK ((ended_at IS NULL) = (stopped_by IS NULL AND answer IS NULL)),
    CONSTRAINT orion_self_test_one_end_chk CHECK (stopped_by IS NULL OR answer IS NULL)
);
-- One open test for each section.
CREATE UNIQUE INDEX IF NOT EXISTS orion_self_test_open_section_uq ON orion_self_test (left_out) WHERE ended_at IS NULL;

-- One row per start that drew. A run that may lose nothing has no row, and neither has one whose draw failed.
CREATE TABLE IF NOT EXISTS orion_self_test_draw (
    run_id      text PRIMARY KEY,
    drawn_at    timestamptz NOT NULL DEFAULT now(),
    stratum     text NOT NULL,          -- the kind of run, and what it could lose
    block       integer NOT NULL CHECK (block >= 0),
    place       smallint NOT NULL CHECK (place BETWEEN 0 AND 7),
    sections    text[] NOT NULL,        -- what the block could take
    tests       text[] NOT NULL,        -- the test of each section, in the same order
    lost        text,                   -- the section this run went without. Empty: a usual run. Hidden until its tests have ended
    CONSTRAINT orion_self_test_draw_place_uq UNIQUE (stratum, block, place),
    CONSTRAINT orion_self_test_draw_lost_chk CHECK (lost IS NULL OR lost = ANY (sections))
);
