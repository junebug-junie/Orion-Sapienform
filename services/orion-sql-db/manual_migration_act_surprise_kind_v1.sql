-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs, orion-sql-writer
-- Shared bet primitives, Patch B0 (2026-12-01, docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md,
-- Primitive 3): which unit an act close's surprise_nats is in.
--
--   'surprisal'  -ln q(outcome), q = the p the act stated at open (Patch B, ACT_SURPRISE in orion/grammar/act_ledger.py)
--   'kl'         the Bayesian KL of the effect posterior (every close before Patch B; the cooling act always)
--   NULL         a row written before this column: readers read it as 'kl'
--
-- Writer: orion/grammar/act_ledger.py close_act (orion-sql-writer), from Patch B on. B0 writes nothing; from Patch B
-- every close UPDATE names the column, so orion-sql-writer must not start before this is applied.
-- Readers: orion-durable-runs Temporal Self sources (action_outcome, reading_turn, prime_thought, intention_close)
-- copy it into the event payload; Prime hunger reads only rows whose payload says 'surprisal'
-- (orion.prime.hunger.is_outcome_surprisal). Additive and nullable: no backfill, no rewrite.
ALTER TABLE grammar_acts ADD COLUMN IF NOT EXISTS surprise_kind text;
ALTER TABLE substrate_action_outcomes ADD COLUMN IF NOT EXISTS surprise_kind text;
