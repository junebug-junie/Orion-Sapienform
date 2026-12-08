-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Finding bets (swing A of docs/superpowers/specs/2026-12-07-motive-from-the-mesh-design.md, PR #4603).
--
-- One row per finished curiosity turn (both lines), written once by Hub after the turn ends
-- (services/orion-hub/scripts/curiosity_finding_bets.py): the bet the run stated on its own :TurnOutcome,
-- parsed by orion/curiosity/finding_bet.py, or no_bet with the reason:
--   stated: <why>   the run wrote no_bet
--   absent          the run wrote nothing
--   unparsed: ...   a clause was written and did not parse (no bet is placed; nothing is inferred from prose)
--   graph_unread    Hub could not read the run's node
-- Insert-only (ON CONFLICT DO NOTHING): a retried turn never re-bets.
--
-- orion-prediction grades each placed row at its deadline (app/finding_bets.py): it runs observable once,
-- READ ONLY, as orion_readonly, with a statement timeout, and writes ONE prediction_turn_self_bet row
-- (bet_id 'curiosity.finding:<run_id>', faculty curiosity.finding, caller curiosity). That table is the record
-- of the grade; this one is the record of the clause. A row here with no graded row is pending.
--
-- Additive only (post-pull auto-apply allowlist): one new table. No index: about one row per curiosity run, and the
-- grader reads only rows past their deadline with no graded row.

CREATE TABLE IF NOT EXISTS curiosity_finding_bet (
    run_id         text PRIMARY KEY,
    line           text NOT NULL,
    placed_at      timestamptz NOT NULL,
    status         text NOT NULL CHECK (status IN ('placed', 'no_bet')),
    no_bet_reason  text,
    observable     text,
    expected_op    text CHECK (expected_op IN ('>', '<', '==', 'between')),
    expected_a     double precision,
    expected_b     double precision,
    deadline       timestamptz,
    stated_p       double precision CHECK (stated_p > 0 AND stated_p < 1),
    why            text,
    clamped        text[] NOT NULL DEFAULT '{}',
    created_at     timestamptz NOT NULL DEFAULT now(),
    CHECK (status = 'no_bet' OR (observable IS NOT NULL AND expected_op IS NOT NULL AND expected_a IS NOT NULL
                                 AND deadline IS NOT NULL AND stated_p IS NOT NULL))
);

-- Undo: DROP TABLE curiosity_finding_bet;
