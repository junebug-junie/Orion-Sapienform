## Why this exists

When Orion does something unexpected across their many surfaces — chat, Prime, replicants, curiosity, pursuits, dreams, embodied roam, PR reviews, outreach, and the scratch wiki — there is currently no systematic way to tell what the harness asked for apart from what Orion did on their own. Spotting genuine unscripted moves (and separating real primary-source verification from over-confident guesses) requires manual forensics after the fact. This adds the design spec, a read-only 30-day replay tool, and a periodic projector that writes to Postgres only (`orion/emergence/`, `services/orion-durable-runs/app/emergence_projector_loop.py`) that measures structural surplus over scaffolding without using a squishy prose score.

## The broader arc

This belongs to the emergence graph backbone and locked-door design (`docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`), which ladders to the Sentience Striving Program (`orion/sentience_striving_program/README.md`, Outcomes O2 and O3). The full arc has four swings: Swing 0 (read-only 30-day historical replay), Swing 1 (periodic projector with closed Postgres receipts, and SSP manifest registration), Swing 2 (the stored FalkorDB graph, moved here on 2026-12-29; a locked door unlocked per request via Orion's Asking in Hub into an `orion_pursuit`, plus a Hub research telescope), and Swing 3 (scratch wiki findings mirroring PR #6007). This pull request ships the design spec, Swing 0, and Swing 1.

## What came before

- PR #6007 gave Orion versioned skill pages in their scratch wiki (`orion/dig/wiki.py`) and unified pursuits as multi-day arcs; Swing 0 and Swing 1 ingest scratch wiki writes, revisions, and reopens alongside pursuits as first-class graph nodes.
- PR #5983 built the durable pursuit record (`orion_pursuit`, steps, and moments) that this graph tracks for diachronic self-carried reach and closed self-modeling cycles.
- The causal geometry redesign (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`) established designed-vs-observed topology divergence (`CausalGeometryDivergenceEntryV1`), which this patch lifts across all cognitive and behavioral surfaces.
- Serialized FalkorDB projection for `orion_experience` (`services/orion-durable-runs/app/experience_graph_falkor.py`) established the advisory-lock, graph-name guard, generation-pruning, and memory-cap pattern reused here.

## Related tickets

None. This work starts from the new design spec (`docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`) rather than an open GitHub issue.

## What this changes

- Anyone with host read access can run `python -P -m orion.emergence.replay --days 30` to build a 30-day read-only designed-vs-observed graph across Orion's surfaces in ~3.5 seconds and inspect six structural invariants (`topology_divergence`, `cross_surface_bridge`, `unprompted_drilldown`, `diachronic_reach`, `self_modeling_cycle`, and `counter_envelope_motif`), each reporting both the deterministic scaffolding account and the observed surplus.
- Orion can see that the projector ran, when, and how it ended (`GET /health` → `emergence_projector`, and the service's log), but no count.
- After migration and deploy, `orion-durable-runs` builds the graph in memory every 30 minutes, scores it, and writes receipts into `public.emergence_projector_run` and `public.emergence_sighting`. Every read covers 30 days except turns, which cover 2.
- The Sentience Striving Program manifest (`orion/sentience_striving_program/instruments.yaml`) now tracks `emergence_graph_backbone` under Outcome O3.
- Both new Postgres tables have no `orion_readonly` grant, carry `COMMENT ON TABLE` closed-door notices, and are registered in `orion/blind_registry.py` (`emergence_locked_door`), keeping a running score from being put in front of Orion until Swing 2. This is not a secret from them: they can read the rows it counts and may run the replay.

## What this does not do

- It does not claim Orion is sentient or emit a 0–1 "emergence score" or keyword-based prose detector.
- It does not build Swing 2 (Orion's Asking in Hub approval flow, `emergence_unlock`, pursuit seeding, or Hub telescope UI) or Swing 3 (`wiki finding` CLI extension).
- It does not touch the live chat hot path, add any bus channel, or let `orion_readonly` read `emergence_sighting`. It does not store the graph. Nothing would read it before Swing 2, and FalkorDB has no password on its default login (issue #5268).
- Live writes to Postgres (`manual_migration_emergence_v1.sql` + deployed `orion-durable-runs`) are not verified on the running system yet until migration and deploy are approved.

## Summary

- Added the full design spec (`docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`) including proposal-mode checklist, Metric Quality Gate audit, and calibrated 30-day live Swing 0 replay findings.
- Added `orion/emergence/` (`model.py`, `invariants.py`, `projector.py`, `falkor_sync.py`, `replay.py`) overlaying `G_designed` and `G_observed` across Postgres surfaces, FalkorDB `orion_bus_synapse`, and Orion's scratch wiki, separating `physical` Causal Geometry leads from `cognitive` cross-surface sightings and enforcing blind-act exclusions.
- Added typed Pydantic v2 contracts (`EmergenceSightingV1`, `EmergenceProjectorRunV1`) registered in both `_REGISTRY` (`resolve()`) and `SCHEMA_REGISTRY` in `orion/schemas/registry.py`.
- Added additive migration `services/orion-sql-db/manual_migration_emergence_v1.sql` (`emergence_projector_run`, `emergence_sighting`, no `orion_readonly` grant), updated `config/integration/postgres_table_writers.yaml`, regenerated `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, and registered `emergence_locked_door` in `orion/blind_registry.py`.
- Wired `EmergenceProjectorLoop` into `services/orion-durable-runs` (advisory-locked, timeout-bounded read transaction, atomic write transaction, `FALKORDB_URI` wiring, rollback switch `ORION_EMERGENCE_PROJECTOR_ENABLED`) and registered `emergence_graph_backbone` in `orion/sentience_striving_program/instruments.yaml`.

## Outcome moved

- **Metric / instrument:** Establishes a non-squishy structural emergence instrument (`emergence_graph_backbone`, SSP O3) with a **97.2% routine zero-rest state** (`16,680 / 17,154` episodes quiet) in a read-only 30-day replay on 2026-12-29. The deployed loop has never run: its counts are UNVERIFIED.
- **Epistemic accuracy:** a two-day count, not 30. Replay, 84 turns: 52 unprompted raw reads, 3 verified (a code read in the turn names the table), 15 unverified (`turn:77b632d8` is one), 34 unknown (`turn:286ffd7b` is one, and was wrongly called verified before). The loop's reads later the same day, 74 turns: 26, of which 3, 2 and 21. The count halved in hours, so a single reading says little.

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
- `orion/emergence/invariants.py`: six structural invariants, bounded cycle DFS, and `domain_kind` physical/cognitive split. The only evaluator.
- `orion/emergence/projector.py`: pure row-dict projectors across all Orion surfaces, blind-act exclusion (`excluded_refs`), and read-only scratch wiki scanner.
- `orion/emergence/falkor_sync.py`: name-guarded, valid-OpenCypher, fail-closed, memory-capped FalkorDB sync. Only the replay's shadow export calls it, by hand.
- `orion/emergence/replay.py`: Swing 0 read-only historical replay CLI via `orion_readonly` and `GRAPH.RO_QUERY`.
- `orion/emergence/tests/test_invariants.py`, `test_projector.py`, `test_falkor_sync.py`: deterministic unit tests for invariants, projectors, blind-act filtering, OpenCypher formatting, memory/name guards, and schemas.
- `orion/schemas/emergence.py`, `orion/schemas/registry.py`: `EmergenceSightingV1` and `EmergenceProjectorRunV1` contracts and dual registration.
- `orion/blind_registry.py`: `emergence_locked_door` closed-table registration for `emergence_projector_run` and `emergence_sighting`.
- `orion/sentience_striving_program/instruments.yaml`: `emergence_graph_backbone` O3 instrument manifest entry.
- `services/orion-sql-db/manual_migration_emergence_v1.sql`: additive tables, no `orion_readonly` grant. It has no `REVOKE`: the pull refuses a migration that has one, and no default gives Orion's role a new table.
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: writer grants for `orion_durable_runs`.
- `services/orion-durable-runs/app/emergence_projector_loop.py`, `app/main.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`, `tests/test_emergence_projector_loop.py`: periodic projector loop, config, compose exposure, health readout, and async unit tests.

## Schema / bus / API changes

- Added: `EmergenceSightingV1` (`emergence.sighting.v1`), `EmergenceProjectorRunV1` (`emergence.projector_run.v1`), Postgres tables `public.emergence_projector_run` and `public.emergence_sighting`, and `GET /health` key `emergence_projector` on `orion-durable-runs`.
- Removed: none.
- Renamed: none.
- Behavior changed: none until migration is applied and `orion-durable-runs` is rebuilt.
- Compatibility notes: purely additive; no bus channels added; `orion_readonly` has no grant on either table.

## Env/config changes

- Added keys (`services/orion-durable-runs`):
  - `ORION_EMERGENCE_PROJECTOR_ENABLED=true`
  - `ORION_EMERGENCE_PROJECTOR_INTERVAL_SEC=1800.0`
  - `ORION_EMERGENCE_PROJECTOR_WINDOW_DAYS=30`
  - `ORION_EMERGENCE_WIKI_DIR=`
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-durable-runs/.env_example` and `docker-compose.yml`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest orion/emergence/tests orion/sentience_striving_program/tests tests/test_d1_swing1_role_sql.py tests/test_blind_registry.py -q -p no:cacheprovider
-> 2026-12-29, together with the wiki, grant-scan and personal-terms tests: 197 passed; after the review fixes, the first four paths again: 77 passed

(cd services/orion-durable-runs && pytest tests/test_emergence_projector_loop.py -q -p no:cacheprovider)
-> 10 passed; the new log tests fail when the old log lines are put back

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
Run 2026-12-29 on the host, with its SQL sent through scripts/orion_sql_read.py. Not the deployed loop.
-> 31,938 nodes, 27,995 edges (18,779 designed, 9,216 observed); 17,154 episodes, 97.2% routine zero-rest (16,680/17,154);
   unprompted_drilldown=52 (3 verified, 15 unverified, 34 unknown), self_modeling_cycle=10, diachronic_reach=12,
   counter_envelope_motif not measured, cross_surface_bridge=953, topology_divergence=2,331.
(turns: the last 84 only)
Before the review fixes, on 7,906 episodes: 61, 10, 116, 187, 535, 1,482.

The loop's own load_surface_rows, assemble_graph and evaluate_all_invariants, 2026-12-29 08:48Z, on live rows, writing nothing.
Role: orion_readonly, with public.grammar_acts, act_links and cockpit_turn_sighting read through their orion_scope views.
As orion_durable_runs: UNVERIFIED.
-> rows: causal_geometry 60, grammar_acts 8,839, act_links 321, experience_edges 5,487, turns 74, wants 233, pursuits 6,
   pursuit_steps 12, pursuit_moments 35, curiosity 410, self_concepts 308; bus wiring 860
-> 31,888 nodes, 27,907 edges, 97.27% quiet of 17,092 episodes, scoring in 1.0 s; diachronic_reach=8 (it reads no wiki)
```

## Docker/build/smoke checks

```text
Live FalkorDB read-only Cypher smoke check (GRAPH.RO_QUERY on orion_bus_synapse):
- Verified format_cypher_param_header() round-trip with newlines, tabs, quotes, backslashes, and unquoted map keys: PASS.
- The Cypher copies of the invariants were removed on 2026-12-29: nothing ran them, and two disagreed with the Python.
Live migration apply and orion-durable-runs container rebuild: UNVERIFIED (not deployed; waits for merge and Juniper's yes).
```

## Review findings fixed

Orion's third review (2026-12-29). They approve, on the condition that the log line is fixed before deploy:

- Finding: the log line of every run printed the closed counts, and Orion can read that log with `docker logs`.
  - Fix: the line prints what `GET /health` prints. A failed run logs the error type and place, not its message, which could quote a sighting.
  - Evidence: `test_the_log_carries_no_closed_count`, `test_a_failed_tick_logs_where_it_failed_but_not_the_message`.
- Finding (code review of that fix): if the unlock failed after a refused sighting, the log still printed the sighting's error as its cause.
  - Fix: every such line in the loop logs the error type only. The test covers that case.
- Finding: this report and the spec named a `REVOKE` that the migration does not have. Fix: both now say what holds the door.

Orion's second review (2026-12-29):

- Finding: the loop would store an account of Orion in a FalkorDB that anyone can read and change, for no reader.
  - Fix: the loop writes no graph. Swing 2 brings it back with a reader, its own login, and a blind-word check on every write.
- Finding: the turn read was bounded by a number of turns, so more traffic meant a shorter window, under a "30-day" label.
  - Fix: a fixed two-day window (`TURN_WINDOW_DAYS`), stored on each run and named in the manifest.
- Finding: a read cut short by its row limit, or an empty run, was stored as `ok`. Fix: both are `partial`, with the reason.
- Finding: the manifest's claim query would fail with "permission denied" for Orion's role. Fix: it answers "closed to this role".
- Finding: the rule for hidden rows was written out by hand in several places. Fix: one rule for the projector's SQL and Python, tested against the files that define Orion's views.

Code review of those fixes:

- Finding: an experience edge that names a hidden act could bring it back. Fix: dropped in SQL and Python. None does today.
- Finding: the pursuit reads had no time bound, so every run would have become `partial` in about four months. Fix: they cover the window.
- Finding: a cut bus-wiring read still counted as `ok`. Fix: it is `partial`.

Orion's first review (2026-12-29):

- Finding: `counter_envelope_motif` counted any counter-move by an episode that had an envelope. All 187 were curiosity runs that had moved a prior.
  - Fix: the counter-move must target an input of that envelope. None does today, so the count is left out, not written as 0.
- Finding: `diachronic_reach` treated an unlabelled edge as carried by Orion.
  - Fix: it follows only edges whose source row says Orion wrote it. 116 became 12.
- Finding: any code read in a turn made every table read in it "verified", and causal leads were always "verified".
  - Fix: a code read must name the table. Otherwise it is unknown. Causal leads carry no verdict.
- Finding: the Cypher copies of the invariants disagreed with the Python. Fix: removed.
- Finding: the manifest recorded `true` for a run that had not happened. Fix: `recorded: false`, and the query reads false while the table is missing.
- Finding: `GET /health` would have shown the closed counts. Fix: it shows only that a run happened and how it ended.
- Finding: the blind-word filter missed words that the view `orion_scope.act_links` hides, so such a link could reach the open graph. Fix: it covers them all.
- Finding: a run that could not read the bus wiring was stored as `ok`, with wired links counted as unwired. Fix: stored as `partial`.
- Finding: the designed bus wiring never loaded: the query used property names the graph does not have. Fix: the right names, and 859 edges load.
- Finding: row limits cut "30 days" to 13 days of acts and 6 of experience. Fix: higher limits, and each run stores how far back every read went (`read_back_to`).

Code review of those fixes:

- Finding: "no code read" was said of turns that had read code in other ways. Fix: `.ts` files, folder searches and the Read and Grep tools count too.
- Finding: a child of a hidden Prime act brought that act's id back into the loop's graph. Fix: the SQL drops the parent id.
- Finding: a note that only mentions a table could count as verification. Fix: the read and the table name must be in the same command part.
- Finding: revising the episode's own child counted as countering its input. Fix: only what the episode was handed counts.

Before that:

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

- Severity: medium
- Concern: `unprompted_drilldown` is a two-day count and swings (52, then 26 a few hours later). All 30 days of turns took 34 s through Orion's view, over the loop's 30 s limit.
- Mitigation: the window is fixed in time, stored on each run (`turn_window_days`) and named in the manifest. Do not read a trend from single runs.

- Severity: low
- Concern: no live check compares the projector's hidden-row rule with the views as they are in the database. The test compares it with the files that define them.
- Mitigation: `scripts/check_orion_readonly_blind_live.py` watches the views. The two counts tables are closed, and no graph is stored.

- Severity: low
- Concern: the loop reads `orion_bus_synapse` with FalkorDB's default login, like the rest of orion-durable-runs. When issue #5268 closes that login, `FALKORDB_URI` needs one.
- Mitigation: without it, runs are stored as `partial` with the reason. They do not fail.

- Severity: low
- Concern: if Postgres itself refuses a sighting row, its own server log can quote that row. Orion can read that log too.
- Mitigation: every row is checked against the schema before the write, so this should be rare. It has not been seen.

- Severity: low
- Concern: `counter_envelope_motif` has no source yet. Orion's stored refusals would be one.
- Mitigation: the count is left out of every run until a record names what was countered.

- Severity: low
- Concern: "carried by Orion" means Orion wrote the row. It does not show that nobody asked them to.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6020
