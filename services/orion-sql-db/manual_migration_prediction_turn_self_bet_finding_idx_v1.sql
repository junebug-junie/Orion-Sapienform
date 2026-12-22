-- ORION-MIGRATION-REQUIRED-BY: none performance only: the chronicle's finding_bet read works without it (a scan)
-- Finding bets (swing A, PR #4603): the chronicle reads settled finding bets by settled_at every window
-- (services/orion-durable-runs/app/temporal_self_sources.py, SourceQuery "finding_bet"). prediction_turn_self_bet
-- has no settled_at index, so without this each window scans the whole table. A partial index: only the few
-- curiosity.finding rows, so it is tiny and cheap to keep.
--
-- CONCURRENTLY on an existing table (post-pull auto-apply allowlist): runs outside a transaction.

CREATE INDEX CONCURRENTLY IF NOT EXISTS prediction_turn_self_bet_finding_settled
    ON prediction_turn_self_bet (settled_at) WHERE faculty = 'curiosity.finding';

-- Undo: DROP INDEX CONCURRENTLY IF EXISTS prediction_turn_self_bet_finding_settled;
