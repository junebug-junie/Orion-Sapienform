-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-prediction
-- A lost bet comes back to the belief it tested
-- (docs/superpowers/specs/2026-12-23-lost-bets-return-to-beliefs-design.md).
--
--   prior_ids          the one or two live beliefs the run said this bet tests (t.bet_prior_ids on its :TurnOutcome).
--                      NULL: it named none, or none it named was live.
--   prior_link_reason  why a named belief was not linked. The bet stands either way.
--   returned_run_id    the first run whose belief list showed this lost bet, and
--   returned_at        when, and
--   returned_prior_ids beside which of the named beliefs. The three are written once by Hub, as the prompt is built: a
--                      run that then failed keeps the mark. The clause columns are still never updated.
--
-- No backfill: which belief an old bet tested would be a guess. Additive only (post-pull auto-apply allowlist).
-- Hub updates the last three columns, so its role needs UPDATE on them: scripts/sql/2026-12-11_create_role_orion_hub.sql,
-- applied by the pull (scripts/apply_service_grants.py).

ALTER TABLE curiosity_finding_bet ADD COLUMN IF NOT EXISTS prior_ids text[];
ALTER TABLE curiosity_finding_bet ADD COLUMN IF NOT EXISTS prior_link_reason text;
ALTER TABLE curiosity_finding_bet ADD COLUMN IF NOT EXISTS returned_run_id text;
ALTER TABLE curiosity_finding_bet ADD COLUMN IF NOT EXISTS returned_at timestamptz;
ALTER TABLE curiosity_finding_bet ADD COLUMN IF NOT EXISTS returned_prior_ids text[];

-- Undo: ALTER TABLE curiosity_finding_bet DROP COLUMN prior_ids, DROP COLUMN prior_link_reason,
--       DROP COLUMN returned_run_id, DROP COLUMN returned_at, DROP COLUMN returned_prior_ids;
