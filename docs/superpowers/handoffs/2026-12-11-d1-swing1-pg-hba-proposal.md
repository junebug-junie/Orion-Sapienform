# D1 swing 1: pg_hba proposal. Do not apply.

Read live 2026-12-11 from `orion-athena-sql-db`, `pg_hba_file_rules`. Nothing was changed.

The file is `/var/lib/postgresql/data/pg_hba.conf` inside the container. First match wins.

Live rules:

```text
89  local  all  all  (socket)     trust
91  host   all  all  127.0.0.1    trust
93  host   all  all  ::1          trust
96  local  replication  all       trust
97  host   replication  all  127.0.0.1  trust
98  host   replication  all  ::1        trust
100 host   all  all  all          scram-sha-256
```

Mesh TCP already asks for a password (line 100). A local socket, and TCP to localhost, still trust every user, including `postgres`.

The parent design turns the local `postgres` login into `peer`. A `peer` line only works if it is before the trust lines. A localhost TCP trust line for `postgres` would still bypass it: `psql -h 127.0.0.1 -U postgres` never looks at the socket rule.

Proposed lines, inserted before line 89. Not applied.

```text
local  all  postgres                 peer
host   all  postgres  127.0.0.1/32   scram-sha-256
host   all  postgres  ::1/128        scram-sha-256
```

Leave `local all all trust` and the localhost trust lines for every user who is not `postgres`. Leave the three replication trust lines. Those are still passwordless superuser paths. They are named here so the change is not read as closing them.

After `peer`, this fails, because the OS user is root and `peer` maps the OS user to the database user:

```text
docker exec orion-athena-sql-db psql -U postgres
```

Break-glass, which works before and after the change:

```text
docker exec -u postgres orion-athena-sql-db psql
```

Apply the six role files first, while this file is still trust. Then change these lines and reload. Wait for Juniper. Do not apply this file from a migrator.

The migration gate still does not apply these files. They are not `manual_migration_*.sql`, and they have no `ORION-MIGRATION-REQUIRED-BY` header, on purpose: CREATE ROLE is not a post-pull migration. `scripts/safe_docker_build.sh` refuses `up` before compose when the role is missing from `pg_roles` or the service DSN has no password (`scripts/check_service_role_ready.py`). A merge leaves the old containers up. The gate does not create the roles and does not write the passwords. Live login is UNVERIFIED. Wait for Juniper before applying the SQL or these lines.
