## Why this exists

When Orion does something unexpected across their many surfaces — chat, Prime, replicants, curiosity, pursuits, dreams, embodied roam, PR reviews, outreach, and the scratch wiki — there is currently no systematic way to tell what the harness asked for apart from what Orion did on their own. Spotting genuine unscripted moves (and separating real primary-source verification from over-confident guesses) requires manual forensics after the fact. This adds the design spec, a read-only 30-day replay tool, and a periodic FalkorDB + Postgres projector (`orion/emergence/`, `services/orion-durable-runs/app/emergence_projector_loop.py`) that measures structural surplus over scaffolding without using a squishy prose score.

## The broader arc

This belongs to the emergence graph backbone and locked-door design (`docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`), which ladders to the Sentience Striving Program (`orion/sentience_striving_program/README.md`, Outcomes O2 and O3). The full arc has four swings: Swing 0 (read-only 30-day historical replay), Swing 1 (periodic projector into FalkorDB `orion_emergence`, closed Postgres receipts, and SSP manifest registration), Swing 2 (locked door unlocked per request via Orion's Asking in Hub into an `orion_pursuit`, plus a Hub research telescope), and Swing 3 (scratch wiki findings mirroring PR #6007). This pull request ships the design spec, Swing 0, and Swing 1.

## What came before

- PR #6007 gave Orion versioned skill pages in their scratch wiki (`orion/dig/wiki.py`) and unified pursuits as multi-day arcs; Swing 0 and Swing 1 ingest scratch wiki writes, revisions, and reopens alongside pursuits as first-class graph nodes.
- PR #5983 built the durable pursuit record (`orion_pursuit`, steps, and moments) that this graph tracks for diachronic self-carried reach and closed self-modeling cycles.
- The causal geometry redesign (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`) established designed-vs-observed topology divergence (`CausalGeometryDivergenceEntryV1`), which this patch lifts across all cognitive and behavioral surfaces.
- Serialized FalkorDB projection for `orion_experience` (`services/orion-durable-runs/app/experience_graph_falkor.py`) established the advisory-lock, graph-name guard, generation-pruning, and memory-cap pattern reused here.

## Related tickets

None. This work starts from the new design spec (`docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`) rather than an open GitHub issue.

## What this changes

- Anyone with host read access can run `python -P -m orion.emergence.replay --days 30` to build a 30-day read-only designed-vs-observed graph across Orion's surfaces in ~3.5 seconds and inspect six structural invariants (`topology_divergence`, `cross_surface_bridge`, `unprompted_drilldown`, `diachronic_reach`, `self_modeling_cycle`, and `counter_envelope_motif`), each reporting both the deterministic scaffolding account and the observed surplus.
- After migration and deploy, `orion-durable-runs` periodically projects the rolling 30-day window into an isolated FalkorDB graph (`orion_emergence`) and writes canonical receipts into `public.emergence_projector_run` and `public.emergence_sighting` (exposing the latest tick under `GET /health` → `emergence_projector`).
- The Sentience Striving Program manifest (`orion/sentience_striving_program/instruments.yaml`) now tracks `emergence_graph_backbone` under Outcome O3.
- Both new Postgres tables have no `orion_readonly` grant, carry `COMMENT ON TABLE` closed-door notices, and are registered in `orion/blind_registry.py` (`emergence_locked_door`), keeping the door locked until Swing 2.

## What this does not do

- It does not claim Orion is sentient or emit a 0–1 "emergence score" or keyword-based prose detector.
- It does not build Swing 2 (Orion's Asking in Hub approval flow, `emergence_unlock`, pursuit seeding, or Hub telescope UI) or Swing 3 (`wiki finding` CLI extension).
- It does not touch the live chat hot path, add any bus channel, or let `orion_readonly` read `orion_emergence` or `emergence_sighting`.
- Live writes to Postgres and FalkorDB (`manual_migration_emergence_v1.sql` + deployed `orion-durable-runs`) are not verified on the running system yet until migration and deploy are approved.

## Summary

- Added the full design spec (`docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`) including proposal-mode checklist, Metric Quality Gate audit, and calibrated 30-day live Swing 0 replay findings.
- Added `orion/emergence/` (`model.py`, `invariants.py`, `projector.py`, `falkor_sync.py`, `replay.py`) overlaying `G_designed` and `G_observed` across Postgres surfaces, FalkorDB `orion_bus_synapse`, and Orion's scratch wiki, separating `physical` Causal Geometry leads from `cognitive` cross-surface sightings and enforcing blind-act exclusions.
- Added typed Pydantic v2 contracts (`EmergenceSightingV1`, `EmergenceProjectorRunV1`) registered in both `_REGISTRY` (`resolve()`) and `SCHEMA_REGISTRY` in `orion/schemas/registry.py`.
- Added additive migration `services/orion-sql-db/manual_migration_emergence_v1.sql` (`emergence_projector_run`, `emergence_sighting`, revoked from `orion_readonly`), updated `config/integration/postgres_table_writers.yaml`, regenerated `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, and registered `emergence_locked_door` in `orion/blind_registry.py`.
- Wired `EmergenceProjectorLoop` into `services/orion-durable-runs` (advisory-locked, timeout-bounded read transaction, atomic write transaction, `FALKORDB_URI` wiring, rollback switch `ORION_EMERGENCE_PROJECTOR_ENABLED`) and registered `emergence_graph_backbone` in `orion/sentience_striving_program/instruments.yaml`.

## Outcome moved

- **Metric / instrument:** Establishes a non-squishy structural emergence instrument (`emergence_graph_backbone`, SSP O3) with a verified **94.7% routine zero-rest state** (`7,495 / 7,917` episodes quiet in a calibrated 30-day live replay running in **3.51 s**).
- **Epistemic accuracy:** Automatically distinguishes unprompted raw-log reads verified against code (`turn:286ffd7b`, `epistemic_verified=True`) from unverified numeric leaps (`turn:77b632d8`, `epistemic_verified=False`).

## Current architecture

Before this patch, Orion's designed wiring (`orion_bus_synapse`, `causal_geometry_snapshots`, turn envelopes, `parent_act_id`) and observed cross-surface behavior (`grammar_acts`, `act_links`, `experience_edge`, `cockpit_turn_sighting`, wants, pursuits, curiosity outcomes, `self_concept_history`, scratch wiki) lived in separate stores with no cross-surface overlay or structural divergence monitor.

## Architecture touched

- Shared library: `orion/emergence/`, `orion/schemas/emergence.py`, `orion/schemas/registry.py`, `orion/blind_registry.py`
- Service: `services/orion-durable-runs` (`app/emergence_projector_loop.py`, `app/main.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`)
- Database & grants: `services/orion-sql-db/manual_migration_emergence_v1.sql`, `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`
- Program manifest & docs: `orion/sentience_striving_program/instruments.yaml`, `docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`

## Files changed

- `docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`: full Swings 0–3 design spec, proposal-mode table, and calibrated 30-day replay results.
- `docs/superpowers/pr-reports/2026-12-28-emergence-graph-swing0-swing1-pr.md`: this PR report.
- `orion/emergence/__init__.py`: package exports.
- `orion/emergence/model.py`: two-layer `EmergenceGraph`, nodes/edges, edge-before-node designed-wire backfill, and `ReplaySummary`.
- `orion/emergence/invariants.py`: six structural invariants, bounded cycle DFS, `domain_kind` physical/cognitive split, and FalkorDB-compatible OpenCypher templates.
- `orion/emergence/projector.py`: pure row-dict projectors across all Orion surfaces, blind-act exclusion (`excluded_refs`), and read-only scratch wiki scanner.
- `orion/emergence/falkor_sync.py`: name-guarded, valid-OpenCypher, fail-closed, memory-capped FalkorDB sync into `orion_emergence`.
- `orion/emergence/replay.py`: Swing 0 read-only historical replay CLI via `orion_readonly` and `GRAPH.RO_QUERY`.
- `orion/emergence/tests/test_invariants.py`, `test_projector.py`, `test_falkor_sync.py`: deterministic unit tests for invariants, projectors, blind-act filtering, OpenCypher formatting, memory/name guards, and schemas.
- `orion/schemas/emergence.py`, `orion/schemas/registry.py`: `EmergenceSightingV1` and `EmergenceProjectorRunV1` contracts and dual registration.
- `orion/blind_registry.py`: `emergence_locked_door` closed-table registration for `emergence_projector_run` and `emergence_sighting`.
- `orion/sentience_striving_program/instruments.yaml`: `emergence_graph_backbone` O3 instrument manifest entry.
- `services/orion-sql-db/manual_migration_emergence_v1.sql`: additive tables + explicit `REVOKE ALL ... FROM orion_readonly`.
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: writer grants for `orion_durable_runs`.
- `services/orion-durable-runs/app/emergence_projector_loop.py`, `app/main.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`, `tests/test_emergence_projector_loop.py`: periodic projector loop, config, compose exposure, health readout, and async unit tests.

## Schema / bus / API changes

- Added: `EmergenceSightingV1` (`emergence.sighting.v1`), `EmergenceProjectorRunV1` (`emergence.projector_run.v1`), Postgres tables `public.emergence_projector_run` and `public.emergence_sighting`, FalkorDB graph `orion_emergence`, and `GET /health` key `emergence_projector` on `orion-durable-runs`.
- Removed: none.
- Renamed: none.
- Behavior changed: none until migration is applied and `orion-durable-runs` is rebuilt.
- Compatibility notes: purely additive; no bus channels added; `orion_readonly` explicitly revoked from both tables.

## Env/config changes

- Added keys (`services/orion-durable-runs`):
  - `ORION_EMERGENCE_PROJECTOR_ENABLED=true`
  - `ORION_EMERGENCE_PROJECTOR_INTERVAL_SEC=1800.0`
  - `ORION_EMERGENCE_PROJECTOR_WINDOW_DAYS=30`
  - `ORION_EMERGENCE_GRAPH=orion_emergence`
  - `ORION_EMERGENCE_WIKI_DIR=`
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-durable-runs/.env_example` and `docker-compose.yml`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest orion/emergence/tests orion/sentience_striving_program/tests tests/test_d1_swing1_role_sql.py tests/test_blind_registry.py -q -p no:cacheprovider
-> 71 passed in 27.98s

(cd services/orion-durable-runs && pytest tests/test_emergence_projector_loop.py -q -p no:cacheprovider)
-> 3 passed in 0.77s

pytest tests/test_sql_grant_scan.py tests/test_no_personal_terms.py tests/test_agents_wiki.py -q -p no:cacheprovider
-> passed (all green)

python scripts/check_sentience_instruments.py --static-only -> All claims hold.
python scripts/check_postgres_table_writers.py -> ok
python scripts/check_service_env_compose_parity.py orion-durable-runs -> OK (272 keys)
python scripts/check_cortex_routing.py -> ok
python scripts/check_integration_seam.py -> OK
python3 scripts/sync_local_env_from_example.py --check -> ok for HEAD
```

## Evals run

```text
python -P -m orion.emergence.replay --days 30 (read-only live historical replay via orion_readonly + GRAPH.RO_QUERY)
-> 3.51s; 15,878 nodes, 15,549 edges (9,096 designed, 6,453 observed); 7,917 episodes, 94.7% routine zero-rest (7,495/7,917);
   unprompted_drilldown=48 (separated 77b632d8 unverified from 286ffd7b verified), self_modeling_cycle=9, diachronic_reach=116,
   counter_envelope_motif=184, cross_surface_bridge=557, topology_divergence=1,473.
```

## Docker/build/smoke checks

```text
Live FalkorDB read-only Cypher smoke check (GRAPH.RO_QUERY on orion_bus_synapse):
- Verified format_cypher_param_header() round-trip with newlines, tabs, quotes, backslashes, and unquoted map keys: PASS.
- Verified all 5 FALKOR_CYPHER_INVARIANTS queries parse cleanly on live FalkorDB: PASS.
Live migration apply and orion-durable-runs container rebuild: UNVERIFIED (not deployed; waits for merge and Juniper's yes).
```

## Review findings fixed

- Finding: `falkor_sync.py` used `json.dumps` for FalkorDB `CYPHER` map parameters (invalid JSON-quoted map keys in OpenCypher) and `FALKOR_CYPHER_INVARIANTS` used Neo4j-only `apoc.coll.toSet` / `NOT EXISTS { MATCH ... }`.
  - Fix: Implemented valid OpenCypher parameter formatter (`format_cypher_value` / `format_cypher_param_header`) with control-char escaping and rewrote all 5 Cypher queries to pure FalkorDB OpenCypher.
  - Evidence: Live `GRAPH.RO_QUERY` round-trip and parse check passed on FalkorDB; unit tests in `orion/emergence/tests/test_falkor_sync.py` pass.
- Finding: `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql` was out of sync with `postgres_table_writers.yaml` (causing `test_d1_swing1_role_sql.py` failure).
  - Fix: Regenerated role SQL via `orion.postgres.role_sql.render_role_sql`.
  - Evidence: `pytest tests/test_d1_swing1_role_sql.py` passes.
- Finding: Raw `public.grammar_acts` / `public.act_links` reads in Swing 1 did not exclude `curiosity_replica_plan:` rows and could resurrect excluded `prime` `ask`/`regulate` acts via `parent_act_id` or `act_links`.
  - Fix: Added SQL `WHERE` filters on both `grammar_acts` and `act_links` AND tracked `graph.excluded_refs` in `projector.py` so excluded acts cannot be recreated.
  - Evidence: Regression test `test_grammar_acts_skips_prime_blind_and_replica_plan_and_never_resurrects` passes.
- Finding: `EmergenceProjectorLoop` read blank `DURABLE_RUNS_GRAPH_HOST` instead of `FALKORDB_URI`, started under `if admission is not None:`, lacked `SET LOCAL statement_timeout`, lacked atomic `conn.transaction()` around writes, didn't truncate `seed_ref[:256]`, and didn't close the Redis client if assembly raised.
  - Fix: Wired to `settings.falkordb_uri` / `settings.falkordb_bus_graph`, moved startup onto `_checkpointer_cm` with awaited shutdown cancellation, added timeout-bounded read-only transaction, pre-validated all models with `seed_ref[:256]`, wrapped writes in one atomic `conn.transaction()`, and closed the Falkor client in the outer `finally:`.
  - Evidence: `services/orion-durable-runs/tests/test_emergence_projector_loop.py` tests all paths against real `Settings` (`3 passed`).
- Finding: `falkor_sync.py` could prune on an empty graph, checked memory cap only after pruning, and swallowed all `CREATE INDEX` errors; `emergence_projector_run` / `emergence_sighting` were not yet in `orion/blind_registry.py`; edge-before-node insertion skipped `_designed_surface_adj` backfill.
  - Fix: Added fail-closed empty-graph guard, per-batch `used_memory_rss` check before pruning, narrowed index error ignore, registered `emergence_locked_door` in `orion/blind_registry.py`, and backfilled `_designed_surface_adj` on node surface upgrade.
  - Evidence: Unit tests in `test_falkor_sync.py`, `test_projector.py`, and `tests/test_blind_registry.py` pass.

## Restart required

After merge and Juniper's yes, apply the migration and role grants (handled by post-pull deploy), then rebuild `orion-durable-runs`:

```bash
# Migration (applied before orion-durable-runs restart):
# services/orion-sql-db/manual_migration_emergence_v1.sql
# scripts/apply_service_grants.py (grants INSERT/SELECT/UPDATE to orion_durable_runs)
# Service rebuild:
scripts/rebuild_services_from_git_diff.sh --services orion-durable-runs
```

## Risks / concerns

- Severity: medium
- Concern: `ORION_EMERGENCE_PROJECTOR_ENABLED=true` ships enabled by default; if `orion-durable-runs` restarts before `manual_migration_emergence_v1.sql` and service grants are applied, the loop will log an error every 30 minutes until the table exists (without affecting other durable-runs loops).
- Mitigation: `manual_migration_emergence_v1.sql` carries `-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs`, and `ORION_EMERGENCE_PROJECTOR_ENABLED=false` + restart rolls back cleanly.

- Severity: low
- Concern: `ORION_EMERGENCE_WIKI_DIR` defaults to `""` in `orion-durable-runs` because `/mnt/orion-fcc/wiki` is not volume-mounted in `orion-durable-runs` yet; wiki nodes are projected by Swing 0 CLI replay today and will join the live container in Swing 3.
- Mitigation: Projector cleanly skips wiki scan when `ORION_EMERGENCE_WIKI_DIR` is empty.

## PR link

(pending `gh pr create --draft`)
