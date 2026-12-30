-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Orion runs experiments on their own mind (docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md).
-- Two tables. Writer: orion-hub, through orion/self_tests/store.py. Empty while HUB_SELF_TESTS_ENABLED=false.
-- Orion reads both through views in scripts/sql/2026-12-30_orion_scope_self_test.sql, a separate file: this auto-apply list
-- takes no GRANT and no VIEW. Apply that file right after this one: it also closes the draws to Orion's login.
-- Rollback: DROP VIEW orion_scope.orion_self_test_draw, orion_scope.orion_self_test; DROP TABLE orion_self_test_draw, orion_self_test;

-- One row per test. Nothing in it says which run drew what.
CREATE TABLE IF NOT EXISTS orion_self_test (
    test_id     text PRIMARY KEY,
    left_out    text NOT NULL CHECK (left_out = 'feed'),   -- the section a run goes without. The feed is the only one code can leave out
    losses      smallint NOT NULL CHECK (losses IN (1, 2)),        -- of each eight starts
    expects     text NOT NULL CHECK (expects IN ('up', 'down')),   -- which way the novelty score should move without it
    because     text NOT NULL,
    size_sd     double precision CHECK (size_sd > 0 AND size_sd <= 2),   -- the smallest change that counts, in the usual spread. Orion's own number
    size_at     timestamptz,
    added_by    text NOT NULL CHECK (added_by IN ('orion', 'juniper')),
    created_at  timestamptz NOT NULL DEFAULT now(),
    yes_at      timestamptz,            -- Juniper's yes to this test. Without it no run draws
    blind_check jsonb,                  -- what Postgres said at that yes: Orion's login cannot read a draw
    started_at  timestamptz,            -- its first draw
    ends_at     timestamptz,            -- eight weeks later. No draw after this
    ended_at    timestamptz,            -- stopped, or answered. Its draws are open to Orion from now on
    stopped_by  text CHECK (stopped_by IN ('orion', 'juniper')),
    answer      jsonb,                  -- written once, with ended_at
    told_run    text,                   -- the first finished run that was told there is an answer. No later run is told
    CONSTRAINT orion_self_test_yes_chk CHECK (started_at IS NULL OR yes_at IS NOT NULL),
    CONSTRAINT orion_self_test_ready_chk CHECK (yes_at IS NULL OR (size_sd IS NOT NULL AND blind_check IS NOT NULL)),
    CONSTRAINT orion_self_test_ended_chk CHECK ((ended_at IS NULL) = (stopped_by IS NULL AND answer IS NULL)),
    CONSTRAINT orion_self_test_one_end_chk CHECK (stopped_by IS NULL OR answer IS NULL)
);
-- One open test for each section.
CREATE UNIQUE INDEX IF NOT EXISTS orion_self_test_open_section_uq ON orion_self_test (left_out) WHERE ended_at IS NULL;

-- One row per start that drew. A run on the list of orion/self_tests/never_touch.py has no row, and neither has one whose draw failed.
CREATE TABLE IF NOT EXISTS orion_self_test_draw (
    run_id        text PRIMARY KEY,
    test_id       text NOT NULL,
    nth           integer NOT NULL CHECK (nth >= 0),     -- its place among all starts of the test, of both kinds
    drawn_at      timestamptz NOT NULL DEFAULT now(),
    kind          text NOT NULL,
    block         integer NOT NULL CHECK (block >= 0),
    place         smallint NOT NULL CHECK (place BETWEEN 0 AND 7),
    lost          boolean NOT NULL,       -- this run went without the feed. Hidden until the test has ended
    pinned_left_out boolean NOT NULL,     -- its list of lived questions would have shown one of never_touch.py, and did not
    feed          text,                   -- what became of the feed: left out by the draw, how many moments came, or why it failed. Hidden until the end
    turn_id       text,                   -- the turn that wrote its output. Its stored prompt is read after the end
    elsewhere     jsonb,                  -- after the end: how many moments of the feed also stood elsewhere in the prompt (doors.py), and whether the feed was in it
    says_missing  boolean,                -- after the end: its output says that a section is missing (says_missing.py)
    CONSTRAINT orion_self_test_draw_nth_uq UNIQUE (test_id, nth),
    CONSTRAINT orion_self_test_draw_place_uq UNIQUE (test_id, kind, block, place)
);
