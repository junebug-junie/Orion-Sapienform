-- ORION-MIGRATION-REQUIRED-BY: none an unlock works without it, the index only makes it cheap
-- An unlock follows path_refs hop by hop (services/orion-hub/scripts/emergence_routes.py). Without this index each
-- hop reads the whole sighting table. The table is from manual_migration_emergence_v1.sql (Swing 1, already live).
-- Its own file, CONCURRENTLY: the projector writes this table, and a plain build would block it.
-- Rollback: DROP INDEX CONCURRENTLY IF EXISTS public.idx_emergence_sighting_path_refs;
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_emergence_sighting_path_refs
    ON public.emergence_sighting USING gin (path_refs);
