-- D1 swing 1: orion-gpu-pool logs in as orion_gpu_pool.
-- Spec: docs/superpowers/specs/2026-12-06-orion-per-service-postgres-roles-d1-design.md
--
-- The service's compose file used to copy the root superuser URL into POSTGRES_URI.
-- This role gets the privileges in config/integration/postgres_table_writers.yaml
-- (its tables, shared tables it writes, and SELECT on reads). No CREATE on any schema.
-- tests/test_d1_swing1_role_sql.py keeps this file equal to the registry.
--
-- Hand-applied, after Juniper's yes. CREATE ROLE is not a post-pull migration. Idempotent: GRANT
-- repeats are no-ops. Two ways to run it, both from the primary checkout root.
--
-- 1. Grants only. The role must exist. Its password and login flags are not touched:
--   cat scripts/sql/2026-12-11_create_role_orion_gpu_pool.sql | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- 2. Create the role, or reset its password. The psql variable pw is a SCRAM-SHA-256 verifier
-- from scripts/pg_scram_verifier.py, never the plain password. The password is read from the
-- gitignored services/orion-gpu-pool/.env and piped on stdin, never on a command line:
--   { printf '\\set pw %s\n' "$(sed -nE 's|^GPU_POOL_PG_DSN=postgresql://orion_gpu_pool:([^@]+)@.*|\1|p' services/orion-gpu-pool/.env | python3 scripts/pg_scram_verifier.py)"; cat scripts/sql/2026-12-11_create_role_orion_gpu_pool.sql; } | docker exec -u postgres -i orion-athena-sql-db psql -d conjourney -v ON_ERROR_STOP=1
--
-- Hex password only, at least 24 characters:
--   python3 -c 'import secrets; print(secrets.token_hex(24))'
-- Write it into GPU_POOL_PG_DSN in that .env first. Do not commit it. Do not print it.
--
-- Lost password: no data is lost. Write a new DSN into the .env, re-run command 2
-- (the ALTER ROLE path), then redeploy.
--
-- A failed CREATE/ALTER ROLE re-raises with the SQLSTATE only.

\set ON_ERROR_STOP on
-- No pw at all means grants only. A pw that is set but empty is a wrong .env, and is refused below.
\if :{?pw}
  \set pw_mode given
\else
  \set pw_mode none
  \set pw ''
\endif

BEGIN;

-- "IS NOT NULL" so psql prints t, not the verifier.
SELECT set_config('orion_d1.pw', :'pw', true) IS NOT NULL AS pw_received,
       set_config('orion_d1.pw_mode', :'pw_mode', true) AS pw_mode;

DO $$
DECLARE
  pw text := current_setting('orion_d1.pw');
BEGIN
  IF current_setting('orion_d1.pw_mode') = 'none' THEN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_gpu_pool') THEN
      RAISE EXCEPTION 'refused: role orion_gpu_pool does not exist, so it needs a password (command 2 in the header)';
    END IF;
    RAISE NOTICE 'grants only: the password and login flags of orion_gpu_pool are not touched';
    RETURN;
  END IF;
  IF pw IS NULL OR pw !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
    RAISE EXCEPTION 'refused: pw is not a SCRAM-SHA-256 verifier (pipe the password through scripts/pg_scram_verifier.py)';
  END IF;
  BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_gpu_pool') THEN
      EXECUTE format('ALTER ROLE orion_gpu_pool WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    ELSE
      EXECUTE format('CREATE ROLE orion_gpu_pool WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L', pw);
    END IF;
  EXCEPTION WHEN OTHERS THEN
    RAISE EXCEPTION 'create/alter role orion_gpu_pool failed (SQLSTATE %)', SQLSTATE;
  END;
END
$$;

SELECT set_config('orion_d1.pw', '', true) = '' AS pw_cleared;

GRANT CONNECT ON DATABASE conjourney TO orion_gpu_pool;
GRANT USAGE ON SCHEMA gpu_pool TO orion_gpu_pool;
GRANT USAGE ON SCHEMA public TO orion_gpu_pool;

GRANT SELECT, INSERT, UPDATE, DELETE ON gpu_pool.checkpoint_blobs TO orion_gpu_pool;
GRANT SELECT ON gpu_pool.checkpoint_migrations TO orion_gpu_pool;
GRANT SELECT, INSERT, UPDATE, DELETE ON gpu_pool.checkpoint_writes TO orion_gpu_pool;
GRANT SELECT, INSERT, UPDATE, DELETE ON gpu_pool.checkpoints TO orion_gpu_pool;
GRANT SELECT, DELETE ON public.checkpoint_blobs TO orion_gpu_pool;
GRANT SELECT, DELETE ON public.checkpoint_writes TO orion_gpu_pool;
GRANT SELECT, DELETE ON public.checkpoints TO orion_gpu_pool;
GRANT SELECT, INSERT, UPDATE ON public.gpu_pool_cards TO orion_gpu_pool;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.gpu_pool_leases TO orion_gpu_pool;
GRANT SELECT, INSERT, UPDATE ON public.gpu_pool_orion_shed TO orion_gpu_pool;

COMMIT;

-- Undo (after the service is back on another DSN):
--   REVOKE ALL ON gpu_pool.checkpoint_blobs, gpu_pool.checkpoint_migrations, gpu_pool.checkpoint_writes, gpu_pool.checkpoints, public.checkpoint_blobs, public.checkpoint_writes, public.checkpoints, public.gpu_pool_cards, public.gpu_pool_leases, public.gpu_pool_orion_shed FROM orion_gpu_pool;
--   REVOKE USAGE ON SCHEMA gpu_pool, public FROM orion_gpu_pool;
--   REVOKE CONNECT ON DATABASE conjourney FROM orion_gpu_pool;
--   DROP ROLE orion_gpu_pool;
