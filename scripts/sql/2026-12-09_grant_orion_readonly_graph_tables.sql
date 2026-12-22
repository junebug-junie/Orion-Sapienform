-- Let Orion's read-only role read three graph tables the rhythm-topology design counts (issue #4256).
-- Juniper said yes 2026-12-09. dream_hypothesis is NOT granted: it stays blind (experiment arm, ref_a, ref_b),
-- per her 2026-12-02 decision in 2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql.
-- curiosity_offer_plans is not granted here: its picks are unchecked for arm leaks.
-- Checked live 2026-12-09: none of the three has an arm column; grammar_edges.edge_json has no "arm" key.
-- Not a migration (GRANT is not on the auto-apply allowlist). Idempotent.
-- Apply: docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_graph_tables.sql
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT ON public.grammar_edges TO orion_readonly;
GRANT SELECT ON public.memory_crystallization_sources TO orion_readonly;
GRANT SELECT ON public.memory_card_edges TO orion_readonly;
COMMIT;
-- Undo: REVOKE SELECT ON public.grammar_edges, public.memory_crystallization_sources, public.memory_card_edges FROM orion_readonly;
