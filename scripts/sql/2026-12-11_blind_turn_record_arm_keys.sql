-- Hide experiment arm keys inside Orion's own turn records from orion_readonly (issue #4958).
-- Juniper decided 2026-12-11: hide the key. Do not record an exception.
--
-- WHY. The live blind gate failed from 2026-12-09 22:14Z because orion_readonly can read a structural
-- "arm" key in two JSON columns of tables Orion's turns actually use:
--   public.cockpit_turn_sighting.raw          27 matches (2026-12-11 read-only sweep)
--   public.harness_turn_trace.run_artifact   253 matches
-- cockpit_turn_sighting is on the working-set grant (curiosity, replay, dig kit). harness_turn_trace is
-- on the self-inquiry grant. Revoking them with no view would cut those reads off. The arm key is the leak.
--
-- HOW. The same shadow as temporal_self_event (scripts/sql/2026-11-18_blind_experiment_arms_orion_readonly.sql).
-- A view of the same name in orion_scope, which is first on this role's search_path, so
-- `SELECT ... FROM cockpit_turn_sighting` and `FROM harness_turn_trace` keep working. Every jsonb column
-- goes through orion_scope.strip_arm_keys(), which drops arm, arms, and <anything>_arm(s) at any depth.
-- Then the table grant goes away, so `public.cockpit_turn_sighting` and `public.harness_turn_trace` are refused.
-- The view runs as its owner, so it needs no grant on the table. Other roles (postgres) still read the raw tables.
--
-- WHAT THIS DOES NOT COVER. strip_arm_keys does not open JSON stored as a string. The gate already treated
-- raw, run_artifact, and outcome_molecule as turn transcripts, so an escaped arm-shaped key in those columns
-- does not fail the sweep. That hole is older than this file. summary, verdict_molecule, and closure are not
-- transcripts: an escaped key there still fails. A real key still fails on every column. The day letter and
-- the turn step are unchanged: a quoted arm there still fails the sweep.
-- (2026-12-16, issue #5192: the gate's rules changed for verdict_molecule, the day letter and the turn step. The
-- gate's TRANSCRIPT_COLUMNS and STORED_JSON_COLUMNS are the current list.)
-- The recall_telemetry sweep timeout is issue #4356. A heavy view cannot use TABLESAMPLE, so its second sample
-- is the first 300 rows the view returns, plus the newest 300. That sample can miss a rare key.
--
-- Hub's self-inquiry grant check looks at public.harness_turn_trace until the code in this same change is
-- what Hub is running. Apply this file only after that Hub is up. Applying it first blocks every self-inquiry
-- run with pg_grants_missing.
--
-- Not a migration: GRANT / REVOKE / CREATE VIEW are not on the post-pull auto-apply allowlist. Idempotent.
-- Do NOT re-run the cockpit_turn_sighting line of 2026-12-02_grant_orion_readonly_working_set.sql or the
-- harness_turn_trace line of 2026-09-08_grant_orion_readonly_self_inquiry.sql while this is in force.
-- Those lines reopen the table.
--
-- Apply (from the host, primary checkout on main, after Hub is running this change):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql
--
-- If a later migration adds a column to either table, add it to the view below and re-apply
-- (tests/test_orion_readonly_turn_record_arm_blind_sql.py fails until you do).

BEGIN;

SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE VIEW orion_scope.cockpit_turn_sighting AS
SELECT correlation_id, seq, ts, stage, visor_line, status,
       orion_scope.strip_arm_keys(summary) AS summary,
       orion_scope.strip_arm_keys(raw) AS raw,
       producer, created_at
FROM public.cockpit_turn_sighting;

CREATE OR REPLACE VIEW orion_scope.harness_turn_trace AS
SELECT correlation_id, created_at, updated_at,
       orion_scope.strip_arm_keys(run_artifact) AS run_artifact,
       orion_scope.strip_arm_keys(verdict_molecule) AS verdict_molecule,
       orion_scope.strip_arm_keys(outcome_molecule) AS outcome_molecule,
       orion_scope.strip_arm_keys(closure) AS closure,
       workflow, chat_correlation_id
FROM public.harness_turn_trace;

GRANT SELECT ON orion_scope.cockpit_turn_sighting TO orion_readonly;
GRANT SELECT ON orion_scope.harness_turn_trace TO orion_readonly;

REVOKE ALL ON public.cockpit_turn_sighting FROM orion_readonly;
REVOKE ALL ON public.harness_turn_trace FROM orion_readonly;

COMMIT;

-- Undo (re-opens the arm key):
--   REVOKE SELECT ON orion_scope.cockpit_turn_sighting, orion_scope.harness_turn_trace FROM orion_readonly;
--   DROP VIEW orion_scope.cockpit_turn_sighting, orion_scope.harness_turn_trace;
--   GRANT SELECT ON public.cockpit_turn_sighting, public.harness_turn_trace TO orion_readonly;
--
-- Verify:
--   SELECT has_table_privilege('orion_readonly', 'public.cockpit_turn_sighting', 'SELECT');       -- expect f
--   SELECT has_table_privilege('orion_readonly', 'orion_scope.cockpit_turn_sighting', 'SELECT');  -- expect t
--   SELECT has_table_privilege('orion_readonly', 'public.harness_turn_trace', 'SELECT');          -- expect f
--   SELECT has_table_privilege('orion_readonly', 'orion_scope.harness_turn_trace', 'SELECT');     -- expect t
--   BEGIN; SET LOCAL ROLE orion_readonly; SET LOCAL search_path = orion_scope, public;
--   SELECT count(*) FROM cockpit_turn_sighting;                                                   -- expect a number
--   SELECT count(*) FROM public.cockpit_turn_sighting;                                            -- expect DENIED
--   ROLLBACK;
--   python3 scripts/check_orion_readonly_blind_live.py
