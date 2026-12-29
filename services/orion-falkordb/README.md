# Orion FalkorDB (operator stack)

This directory is the **operator / deployment stack** for Orion’s shared **FalkorDB** property-graph engine. It is **not** a Python Orion service: there is no `app/`, `settings.py`, or `requirements.txt` here—only compose, env templates, Makefile targets, and shell scripts around the upstream `falkordb/falkordb` image.

Same pattern as [`services/orion-rdf-store`](../orion-rdf-store/) (Fuseki) and [`services/orion-sql-db`](../orion-sql-db/) (Postgres): one engine container, many consumers on `app-net`.

## Shared ownership

One FalkorDB instance serves multiple workloads via **separate graph names**:

| Graph name | Consumer | Purpose |
|------------|----------|---------|
| `graphiti_temporal` | [`orion-graphiti-adapter`](../orion-graphiti-adapter/) | Temporal crystallization projection / hybrid search |
| `orion_substrate` | [`orion-substrate-runtime`](../orion-substrate-runtime/) (future) | Substrate property-graph rail (`FalkorSubstrateStore`) |

Do not silently merge labels or properties across graphs. See `docs/superpowers/specs/2026-07-16-falkordb-property-graph-routing-design.md`.

Note: `GraphPersistenceRouter` / `GRAPH_PERSISTENCE_ROUTES_JSON` are library contracts for later workload routing. Substrate dual-run today is driven by `SUBSTRATE_STORE_BACKEND=routed` plus `SUBSTRATE_STORE_PRIMARY` / `SUBSTRATE_STORE_SHADOW`, not the JSON route table.

## Quick start

```bash
cd services/orion-falkordb
cp .env_example .env
make preflight
make up
make health-probe
```

From repo root:

```bash
docker compose \
  --env-file .env \
  --env-file services/orion-falkordb/.env \
  -f services/orion-falkordb/docker-compose.yml up -d
```

- **Container DNS:** `orion-${NODE_NAME}-falkordb` (e.g. `orion-athena-falkordb`)
- **Host port:** `6380` → container `6379`
- **Client URI:** `FALKORDB_URI=redis://orion-athena-falkordb:6379`

Point consumers at the shared URI:

- **graphiti-adapter:** `FALKORDB_URI`, `FALKORDB_GRAPH` (see its `.env_example`)
- **substrate-runtime (when enabled):** `FALKORDB_URI`, `FALKORDB_SUBSTRATE_GRAPH=orion_substrate`

## Cutover from graphiti `--profile falkordb` (2026-07-16)

The co-located `falkordb` service was **removed** from `services/orion-graphiti-adapter/docker-compose.yml`. FalkorDB now lives only here.

**When:** moving from the old ephemeral graphiti profile sidecar to this durable shared stack (or after host data loss).

**Before:** the graphiti profile container had **no volume mount** — graph data was ephemeral. Expect an empty Falkor graph after cutover until you rebuild from Postgres.

### Steps

1. **Stop the legacy sidecar** (if still running from the old profile):

```bash
docker stop orion-athena-falkordb 2>/dev/null || true
docker rm orion-athena-falkordb 2>/dev/null || true
```

2. **Start the shared stack** (bind-mounts `/mnt/graphdb/falkordb`):

```bash
cd services/orion-falkordb
cp .env_example .env   # if needed
make preflight up health-probe
cd ../..
```

3. **Restart graphiti-adapter** (same `FALKORDB_URI`; container name unchanged):

```bash
docker compose \
  --env-file .env \
  --env-file services/orion-graphiti-adapter/.env \
  -f services/orion-graphiti-adapter/docker-compose.yml up -d
```

4. **Verify adapter health:**

```bash
curl -fsS http://localhost:8640/health | jq '.backend, .falkordb_enabled'
```

5. **Rebuild Falkor projection from Postgres** (one-time after empty/ephemeral loss):

```bash
# Hub route — projects up to 200 active crystallizations
curl -fsS -X POST \
  -H "X-Orion-Session-Id: ${ORION_HUB_SESSION_ID}" \
  "http://localhost:8080/api/memory/crystallizations/projection/rebuild?limit=200"
```

The Hub route currently has a hard limit of 200 and no offset. If active
crystallizations exceed 200, stop and use adapter `POST /v1/rebuild` with
explicit item batches; repeating this Hub request only reprojects the same
top-ranked rows.

6. **Smoke search rail:**

```bash
GRAPHITI_ADAPTER_URL=http://localhost:8640 \
ORION_HUB_URL=http://localhost:8080 \
ORION_HUB_SESSION_ID=<session> \
  scripts/smoke_graphiti_search_e2e.sh
```

### Port collision note

Host port **6380** is owned by this stack. [`services/orion-bus/.env_example`](../orion-bus/.env_example) documents that bus-core standby uses **6381** on co-located hosts so it does not collide with FalkorDB.

## Persistence

Data bind-mounts to `FALKORDB_DATA_DIR` (default `/mnt/graphdb/falkordb`) →
FalkorDB's actual Redis persistence directory, `/var/lib/falkordb/data`.
Snapshot that host path for backups while the container is stopped.

On hosts where `/mnt/graphdb/falkordb` is not yet created, provision it once (typical Orion graphdb tier):

```bash
sudo mkdir -p /mnt/graphdb/falkordb
sudo chown "$(whoami):$(id -gn)" /mnt/graphdb/falkordb
```

Until then, a temporary writable path under the Fuseki data tree works for cutover testing (override `FALKORDB_DATA_DIR` in `.env`).

## Version

The version is pinned in `docker-compose.yml`, not in `.env`. To change it, change that line in a pull request.
A pull that touches this service restarts FalkorDB. Every graph is unavailable while it reloads.

Before that restart, `scripts/pre_rebuild.sh` saves the graphs and copies the file to
`~/.orion/falkordb-backups/dump-<version>-<time>.rdb`. If the copy fails, the pull leaves FalkorDB alone.
A copy made while FalkorDB is stopped is named `dump-stopped-rdb<format>-<time>.rdb`: 4.18.11 writes format 13 and
4.24.1 writes format 15. That folder is on a different disk from the live data. The nightly backup copies FalkorDB too.

After the restart, `scripts/post_rebuild.sh` prints nodes and edges for every graph, before and after. A graph that is
gone, or that came back empty, fails the rebuild. So does having no counts for this restart, and so does `WRONG VERSION`:
the running version is not the pinned one, so read `docker inspect` for the image that runs. A missing test graph
(`t_*`, `*_livetest`) is only printed. The restart is recorded in `notify_requests`, source `orion-falkordb`, with the
version and the time of the data. If the pull did not restart FalkorDB but the check failed, the row says
`falkordb.checked`. A restart that Docker does by itself after a crash writes no row: read it with
`docker inspect -f '{{.RestartCount}} {{.State.StartedAt}}' orion-athena-falkordb`.

If a graph was lost, `~/.orion/falkordb-backups/graphs-lost` names the copy to go back to, and every later pull leaves
FalkorDB alone while that file is there. Remove it after putting the copy back, or after deciding to accept the loss. To count by hand: `scripts/graph_counts.sh`.
`make up` and `make rebuild` run it too. `scripts/safe_docker_build.sh`, a raw `docker compose up` and the
`up_all_services*.sh` scripts do not: run `services/orion-falkordb/scripts/pre_rebuild.sh` by hand before those.

**An upgrade is one-way without that copy.** An older FalkorDB may refuse a newer file. 4.18.11 refuses the file
4.24.1 writes. To go back, with Juniper's yes, and losing every graph write since the copy:

1. Merge a change that sets the image line to the old version, for example `falkordb/falkordb:v4.18.11`. The copy's
   file name holds it (`41811`). Do not revert the whole pull request: that brings back `latest`. Do not pull yet.
2. Stop the container.
3. Put the copy in place. The data file belongs to root, so a container does it:

```bash
docker run --rm --entrypoint cp -v /mnt/graphdb/falkordb:/data -v ~/.orion/falkordb-backups:/backups:ro falkordb/falkordb:v4.24.1 -p /backups/<copy>.rdb /data/dump.rdb
```

   If that folder has no usable copy, the nightly backup has one per night:
   `/mnt/storage-warm/backups/athena/db/falkordb/snapshots/<time>/dump.rdb` (root can read it). It has no counts,
   so `post_rebuild.sh` ends in `NOT CHECKED`. No nightly copy has been restored yet: issue #4227.

4. Pull. The older version starts from the copy. The counts are checked against the ones taken with that copy.
5. Tell Orion. Their graphs went back to the time in the copy's name. The recorded restart shows it as the data's time.

Going back does not touch the logins: they are in `users.acl`, not in the copy.

Before any version change, check that the new image still has `/var/lib/falkordb/bin/run.sh`, which the compose file
starts: `docker run --rm --entrypoint ls falkordb/falkordb:<version> /var/lib/falkordb/bin/run.sh`. Without it FalkorDB
does not start.

## Logins

FalkorDB reads its logins at start from `users.acl` in the data folder: password hashes only, root can read it. So
`orion_explorer` and `orion_curiosity` survive a restart, a crash and a new container (issue #5267). `pre_rebuild.sh`
writes the running logins into it before a deploy restarts FalkorDB, and `post_rebuild.sh` fails with `LOGIN LOST` when
one is gone afterwards. After changing a login by hand, save it, or a crash brings the old one back:
`docker exec orion-athena-falkordb sh -c 'redis-cli ACL SAVE && chmod 600 /var/lib/falkordb/data/users.acl'`.
Hub still sets `orion_curiosity` again before each curiosity run, so a changed password takes effect there by itself.

Nothing sets `orion_explorer` again. Its password in FalkorDB must match `EXPLORER_FALKORDB_PASSWORD` in
`services/orion-explorer/.env`. If it does not, every graph look fails until someone sets it, and a saved wrong password
survives every restart. No card is raised for that yet: the checks look at names, not passwords (issue #6029). To change it,
follow all four steps in `config/falkordb/orion_explorer.acl.md`.

If FalkorDB does not start and its log says "Aborting Redis startup because of ACL errors", `users.acl` is damaged. The
graphs are not. Move that file away and start FalkorDB: it makes a new one with only `default`. Hub sets
`orion_curiosity` again by itself. Set `orion_explorer` with `config/falkordb/orion_explorer.acl.md`. Or put
back the copy of `users.acl` that the nightly backup keeps beside `dump.rdb`, as root with mode 600.

The mesh guardian looks every minute, and raises a `falkordb_login_lost` card when either login is gone, also after a
crash or a reboot.

The `default` login still has no password and every right: issue #5268.

Move one major version at a time. FalkorDB's 6.4 notes say 4.x data must go through 4.24.0 first.

## What this is not

- **Not the RDF store.** SPARQL / Fuseki lives under [`orion-rdf-store`](../orion-rdf-store/).
- **Not graphiti-adapter.** That service owns ingestion API and projection logic; this stack only runs the graph database engine.
