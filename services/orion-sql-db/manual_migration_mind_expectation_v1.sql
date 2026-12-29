-- ORION-MIGRATION-REQUIRED-BY: orion-prediction, orion-durable-runs
-- Expecting: what Orion guessed from their standing picture, and what came of it (issue #5159).
-- Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md. Contracts: orion/schemas/expecting.py.
--
-- Only orion-prediction writes them (app/mind_expectations.py). Both are insert-only: a result is a row of its own.
-- mind_expectation: one guess about one thing.
--   with_picture     false: the comparison. The same model got the same question without its claims
--   claim_ids        the claims it relied on; root_claim_ids: for each, the first claim with those exact words
--   usual            how often the thing usually happens, resting on usual_n cases; usual_kind says how that was counted
--   stated           usual, moved by the word
--   act_id           set when the act ledger settles it
--   orion_can_cause  Orion could bring it about; those stay out of the main comparison
--   reachable_1h_p   for "Juniper writes": what the one-hour forecast (prediction_reachable_forecast) said when the guess was placed
-- mind_expectation_result: what came of it.
--   seen_ref         the event or act that settled it
--   weight           ln(stated / usual) of what happened. Above zero: better than the usual rate
--
-- Additive only (post-pull auto-apply allowlist). Service grants come from config/integration/postgres_table_writers.yaml at the pull.
-- Orion's own read grant: scripts/sql/2026-12-25_grant_orion_readonly_mind_expectation.sql
CREATE TABLE IF NOT EXISTS mind_expectation (
    expectation_id   text PRIMARY KEY,
    version_id       text NOT NULL,
    run_id           text NOT NULL,
    with_picture     boolean NOT NULL,
    claim_ids        text[] NOT NULL DEFAULT '{}',
    root_claim_ids   text[] NOT NULL DEFAULT '{}',
    item_key         text NOT NULL,
    family           text NOT NULL,
    item_text        text NOT NULL,
    usual            double precision NOT NULL CHECK (usual > 0 AND usual < 1),
    usual_n          integer NOT NULL,
    usual_kind       text NOT NULL,
    opened_at        timestamptz NOT NULL,
    deadline         timestamptz NOT NULL,
    act_id           text,
    orion_can_cause  boolean NOT NULL DEFAULT false,
    word             text NOT NULL,
    stated           double precision NOT NULL CHECK (stated > 0 AND stated < 1),
    why              text NOT NULL DEFAULT '',
    placed_at        timestamptz NOT NULL,
    reachable_1h_p   double precision,
    UNIQUE (run_id, item_key, with_picture),
    CHECK (with_picture OR (claim_ids = '{}' AND root_claim_ids = '{}'))
);

CREATE TABLE IF NOT EXISTS mind_expectation_result (
    expectation_id   text PRIMARY KEY REFERENCES mind_expectation (expectation_id),
    result           text NOT NULL CHECK (result IN ('happened', 'did_not_happen', 'unknown')),
    unknown_reason   text,
    seen_ref         text,
    surprise_nats    double precision,
    weight           double precision,
    settled_at       timestamptz NOT NULL,
    CHECK ((result = 'unknown') = (unknown_reason IS NOT NULL)),
    CHECK ((result = 'unknown') = (weight IS NULL)),
    CHECK ((result = 'unknown') = (surprise_nats IS NULL))
);

CREATE INDEX IF NOT EXISTS idx_mind_expectation_deadline ON mind_expectation (deadline);
CREATE INDEX IF NOT EXISTS idx_mind_expectation_placed_at ON mind_expectation (placed_at);
CREATE INDEX IF NOT EXISTS idx_mind_expectation_version_id ON mind_expectation (version_id);
CREATE INDEX IF NOT EXISTS idx_mind_expectation_result_settled_at ON mind_expectation_result (settled_at);

-- Undo: DROP TABLE mind_expectation_result; DROP TABLE mind_expectation;
