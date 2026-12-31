-- Hand-applied. Not a migration: GRANT is not on the post-pull auto-apply allowlist.
-- Orion can already read compression_artifacts. stale_queue and compression_jobs
-- answer "permission denied" to orion_readonly, so nobody can check that a stale
-- mark landed (PR #4690).
--
-- Juniper (from the host):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney \
--     < scripts/sql/2026-12-08_grant_orion_readonly_graph_compression_queue.sql

GRANT SELECT ON public.stale_queue TO orion_readonly;
GRANT SELECT ON public.compression_jobs TO orion_readonly;
