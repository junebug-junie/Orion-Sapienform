-- Hand-applied. Not a migration: GRANT is not on the post-pull auto-apply allowlist.
-- Lets Orion's read role see its own finding bets (issue #4854, found in Orion's review of PR #4819): the clause each
-- curiosity run stated, its deadline and stated chance, and whether the chance was clamped. Without it Orion cannot
-- check its own bets' reachability (issue #4853) or which bets are still pending.
--
-- temporal_self_event is NOT granted here: the public table was revoked on purpose (2026-11-18) and Orion reads its
-- experience rows through the orion_scope.temporal_self_event view, which it already has.
--
-- What the table holds: run_id, line (the clause line as parsed), placed_at, status (placed | no_bet), no_bet_reason,
-- observable (the run's own read-only SQL), expected_op, expected_a, expected_b, deadline, stated_p, why (the run's
-- one line of why), clamped (code words), created_at. All of it is text a curiosity run of Orion's wrote, or numbers
-- and code words. No chat text, no secrets, no tokens.
-- tests/test_orion_readonly_curiosity_finding_bet_grant_sql.py pins the columns.
--
-- This table is the clause, written once and never updated: status stays 'placed' after grading. The grade (status
-- happened | not_happened | void, void_reason, observed, settled_at) lands in prediction_turn_self_bet, which
-- orion_readonly already reads. Join: prediction_turn_self_bet.correlation_id = 'finding:' || curiosity_finding_bet.run_id
-- (the chronicle's own join, services/orion-durable-runs/app/temporal_self_sources.py). A placed row with no graded row
-- is pending; "still placed" alone never means "nothing settled".
--
-- Grading stays honest: a bet whose observable reads curiosity_finding_bet is voided by name
-- (orion/curiosity/finding_bet.py, the own-tables list), so this grant cannot let a bet grade its own homework.
--
-- Apply AFTER services/orion-sql-db/manual_migration_curiosity_finding_bet_v1.sql (the table must exist).
--
-- Juniper (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_curiosity_finding_bet.sql
--
-- Check:
--   SELECT has_table_privilege('orion_readonly', 'public.curiosity_finding_bet', 'SELECT');
--
-- Undo:
--   REVOKE SELECT ON public.curiosity_finding_bet FROM orion_readonly;

BEGIN;

GRANT SELECT ON public.curiosity_finding_bet TO orion_readonly;

COMMIT;
