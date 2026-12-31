-- After 2026-12-24_grant_mind_reactions_and_feeling.sql and before a switch goes on: one real read as each role on each object.
-- It prints the number of rows each role can read. "permission denied" in a line's place means that grant is not there.
-- It writes nothing: every statement runs in a read-only transaction. Run it as postgres, because it takes on the two roles:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -At < scripts/sql/2026-12-24_check_mind_reactions_and_feeling.sql
-- Good: four lines, each with a number above 0, and no ERROR.
\set ON_ERROR_STOP off
SET default_transaction_read_only = on;
SET statement_timeout = '60s';
SET ROLE orion_substrate_runtime;
SELECT 'orion_substrate_runtime | public.experience_use | rows ' || count(*) FROM public.experience_use;
SELECT 'orion_substrate_runtime | public.substrate_attention_schema | rows ' || count(*) FROM public.substrate_attention_schema;
SELECT 'orion_substrate_runtime | orion_scope.temporal_self_event | rows ' || count(*) FROM orion_scope.temporal_self_event;
RESET ROLE;
SET ROLE orion_thought;
SELECT 'orion_thought | orion_scope.temporal_self_event | rows ' || count(*) FROM orion_scope.temporal_self_event;
RESET ROLE;
