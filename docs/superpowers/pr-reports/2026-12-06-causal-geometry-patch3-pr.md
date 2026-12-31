# Causal geometry Patch 3: Layer 1 V2 table (surprises, top 50 by P(real), no BH)

Tracking: issue #3291. Spec: `docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md` Layer 1.

## Summary

- Added `CausalGeometryEdgeV2` / `CausalGeometrySnapshotV2`. `significance` is now P(real) = 1 − time-shift p. Every published row is labelled `claim_kind=observed_lead`.
- Live producer reads the wide Patch 2 channel set (body, bus rollup counts, cognition, world), turns levels into 14-day time-of-day surprise residuals, and publishes the top 50 pairs by P(real) with no BH alpha gate.
- sql-writer accepts V2 on the same `causal_geometry_snapshots` table (`edges` jsonb). V1 kind stays routed for rollback.
- Hub causal-geometry page shows P(real) and `claim_kind`. The weight-patch proposer reads V2 snapshots (V1 still type-accepted).
- Forecast-miss residuals are UNVERIFIED. Layer 1 uses time-of-day surprise only; there is no thin `prediction_forecast` series_id hook onto these channel names.

## Outcome moved

The live table no longer asks “which two raw hardware levels move together after BH?”. It ranks surprise leads across body, bus, cognition and world, keeps the top 50, and labels them as leads, not causes.

## Current architecture

Live producer still published `CausalGeometrySnapshotV1`: 19 body+attention channels, raw levels, BH gate, six cabinet-hardware edges. Hub and `field_topology_plasticity.py` read that V1 snapshot. Patch 1 already stores `bus_traffic_rollup_5m`. Patch 2 already has `tod_residuals` and a replay `load()` that saw 46/50 top links non-cabinet.

## Architecture touched

- Schema + registry + `orion:causal_geometry:snapshot` kind `causal.geometry.snapshot.v2`
- `orion/substrate/causal_geometry_channels.py` (extracted wide load)
- Engine V2 publish path; producer; bus publish
- sql-writer MODEL_MAP / DEFAULT_ROUTE_MAP / `.env_example`
- Hub causal-geometry JS + API comments
- Weight-patch proposer types

## Files changed

- `orion/schemas/causal_geometry.py`: V2 edge/snapshot; P(real); `claim_kind`
- `orion/schemas/registry.py`: register V2
- `orion/bus/channels.yaml`: live channel schema_id/kind → V2
- `orion/substrate/causal_geometry_channels.py`: wide load + TOD surprise fetch
- `orion/substrate/causal_geometry_engine.py`: `build_edges_v2` / `build_snapshot_v2`; optional skip of BH
- `orion/substrate/causal_geometry_producer.py`: surprise fetch + V2 snapshot
- `orion/substrate/causal_geometry_bus_publish.py`: kind from schema_version (V2 live)
- `orion/substrate/field_topology_plasticity.py`: read V2 (V1 still accepted)
- `scripts/whole_body_structure_replay.py`: import shared `load()`
- `services/orion-sql-writer/app/{worker,settings,models}` + `.env_example`: V2 route, V1 kept
- `services/orion-hub/static/js/causal-geometry.js`: P(real) + claim_kind columns
- tests under schemas, substrate, sql-writer, hub

## Schema / bus / API changes

- Added: `CausalGeometryEdgeV2`, `CausalGeometrySnapshotV2`, kind `causal.geometry.snapshot.v2`, sql-writer route `CausalGeometrySnapshotV2SQL` → same SQL table
- Removed: none
- Renamed: none
- Behavior changed: published `significance` is P(real), not a p-value; no BH gate; top 50; `claim_kind`
- Compatibility notes: V1 schema, kind, and sql-writer route remain. Hub reads jsonb, so old V1 rows still render; their `significance` column is a leftover p-value and `claim_kind` is empty. CLI `scripts/causal_geometry_report.py` still builds V1.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: `orion-sql-writer` `SQL_WRITER_ROUTE_MAP_JSON` gained `causal.geometry.snapshot.v2`
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --force-keys SQL_WRITER_ROUTE_MAP_JSON orion-sql-writer`; `--check` exit 0
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q \
  orion/schemas/tests/test_causal_geometry.py \
  orion/substrate/tests/test_causal_geometry_v2_publish.py \
  orion/substrate/tests/test_causal_geometry_channels.py \
  orion/substrate/tests/test_causal_geometry_producer.py \
  orion/substrate/tests/test_causal_geometry_bus_publish.py \
  orion/substrate/tests/test_causal_geometry_fdr_correction.py \
  orion/substrate/tests/test_field_topology_plasticity.py \
  tests/test_causal_geometry_report.py
# 51 passed (pre-review)
# After Orion review round 1: 71 passed (substrate/schema/grant + whole-body + producer notes)
# After Orion review round 2: 67 passed on the schema/substrate/report/grant set above
# (whole-body not re-run; merge/join tests added under channels + v2_publish)

# from services/orion-sql-writer
pytest -q tests/test_causal_geometry_snapshot_sql_shape.py tests/test_route_map_completeness.py
# 16 passed (was 15; prune keep-last-N)

# from services/orion-hub
pytest -q tests/test_causal_geometry_page.py tests/test_causal_geometry_api.py
# 35 passed

# from services/orion-field-digester (repo root)
pytest -q services/orion-field-digester/tests/test_worker_causal_geometry_producer.py \
  services/orion-field-digester/tests/test_heartbeat_chassis.py
# 8 passed (was 4 worker-only)

# tests/test_orion_readonly_causal_geometry_grant_sql.py included in the 67 above

python3 scripts/sync_local_env_from_example.py --check
# exit 0
```

## Evals run

```text
No new eval harness. Patch 2 replay (`scripts/whole_body_structure_replay.py`) is unchanged
except it now imports `load()` from the shared module. Live V2 table is UNVERIFIED until
orion-field-digester publishes one snapshot after deploy.
```

## Docker/build/smoke checks

```text
Not run. Contract + unit tests only. Deploy is from primary main after merge.
```

## Review findings fixed

- Finding: duplicate unused `FORECAST_MISS_UNVERIFIED_NOTE` on the channels module
  - Fix: keep the note only on the engine V2 snapshot path
  - Evidence: channels module docstring still states TOD-only / forecast UNVERIFIED

- Finding (Orion Q1): live `fetch_surprise_channels` skipped `merge_copies` that the replay uses, so the first live top-50 can be bus request/reply plumbing
  - Fix: live fetch now runs `merge_named_copies` (same survivor name as the replay). Replay `_merge` is a one-line wrapper around that shared function.
  - Evidence: `orion/substrate/tests/test_causal_geometry_channels.py::test_fetch_surprise_channels_merges_near_exact_copies`

- Finding (Orion Q2): top-50 with no matrix-wide correction has a noise tail and no way to see where signal ends
  - Fix: snapshot notes carry uncorrected expected false-lead count (`n_scored * alpha`) plus how many published rows have BH q <= 0.05 and the strongest/weakest published BH q. Each V2 edge stores `bh_q`; Hub shows a BH q column on V2 rows.
  - Evidence: `test_published_snapshot_notes_carry_false_lead_count`, `test_build_edges_v2_top50_sorted_by_p_real_no_bh`

- Finding (Orion Q3): `orion_readonly` denied SELECT on `causal_geometry_snapshots`, `bus_traffic_rollup_5m`, and `chat_message`
  - Fix: added `scripts/sql/2026-12-06_grant_orion_readonly_causal_geometry.sql` (full SELECT on the first two; column grant `timestamp, role` on `chat_message` so the loader count query works without exposing chat body to the FCC sandbox). Not auto-applied — needs Juniper ops. Ticket comment on issue #3291.
  - Evidence: `tests/test_orion_readonly_causal_geometry_grant_sql.py`. Apply is UNVERIFIED until the operator runs the SQL.

- Finding (Orion Q4): no CI test of the loader SQL that actually runs
  - Fix: loader queries are named constants; tests pin `GROUP BY correlation_id`, `coalesce(stale, false)`, bus rollup, and chat_message. Alarm when measurement fails: log `causal_geometry_production_cycle_measurement_failed` / `causal_geometry_production_cycle_failed`, and Hub shows a stale `generated_at` banner after 36h because nothing new is published.
  - Evidence: `test_loader_sql_pins_the_queries_that_run_live`; Hub JS `Stale snapshot`

- Finding (Orion Q5): Hub sorts leftover V1 p-values as if they were P(real); no prune for `causal_geometry_snapshots`
  - Fix: history and snapshot views label pre-V2 rows `legacy p-value` and sort V1 by p ascending. No prune/delete exists for that table (confirmed by search); old rows do not age out.
  - Evidence: `test_causal_geometry_js_renders_real_tables_not_raw_json_dumps` asserts `legacy p-value` and `score_kind`

- Finding (Orion Q6): live cost / timeout / whether the producer is on
  - Fix: 30-minute measurement deadline inside pairwise scoring plus worker `wait_for` at 31 minutes. Live container env (docker inspect, no secrets): `FIELD_PLASTICITY_PRODUCER_ENABLED=true`, interval 24h, window 168h. Measured runtime on the wide merged set is UNVERIFIED (no V2 cycle has run yet). V1 was 171 pairs; after copy-merge the pair count is N(N-1)/2 on the merged channel set. Cycle period is runtime + 24h wait.
  - Evidence: `test_pairwise_deadline_in_the_past_returns_no_pairs`, `test_producer_loop_has_timeout_guard`

- Finding (Orion Q7): plasticity now feeds from a noisier top-50
  - Fix: `MAX_PROPOSALS_PER_CYCLE = 5`, largest |delta| kept; pending-duplicate skip unchanged. HITL still required: `field_topology_weight_patch.auto_promote_default=False`; producer never imports `mutation_apply` and never calls `store.adopt()`. Expected live proposals-per-cycle is 0 or 1 (the designed lattice has one `capability_capability` edge).
  - Evidence: `test_per_cycle_cap_keeps_largest_deltas`, `test_field_topology_weight_patch_contract_registered`, `test_module_never_imports_patch_applier`

- Finding (Orion round 2 Q1): weight-patch join is dead on live names. `build_divergence` matches observed suffix against lattice capability names (`pressure`, `reliability_pressure`, …). V1/V2 publish `body:cpu`, `bus:orion:…`, `mind:turns` — never those names — so every designed edge is `designed_only` and proposals stay 0. The mapping exists only in test fixtures. No body/attention→capability alias map lives in the repo.
  - Fix: snapshot notes now carry `plasticity_join_matches=N` and say the live queue stays empty until an alias map is designed. Join key still exact-match (no invented alias). PR-report risk that claimed more `both` divergence is corrected below.
  - Evidence: `test_live_layer1_names_do_not_match_lattice_capability_channels`

- Finding (Orion round 2 Q2): copy-merge names survivors `name(+N copies)`, which would break the same join the moment it started working.
  - Fix: `observed_channel_join_key` strips `(+N copies)` before matching. Test merges then builds divergence.
  - Evidence: `test_copy_merge_name_still_joins_capability_channel`, `test_fetch_merge_then_divergence_joins_stripped_copy_suffix`

- Finding (Orion round 2 Q3): deadline is alphabetical; BH q on a truncated matrix uses the scored family as `m`.
  - Fix: notes list/count untested channels when the deadline stops early, and add `bh_q_partial=true`. `CausalGeometryEdgeV2.bh_q` field description says the q is partial on a truncated run.
  - Evidence: `test_truncated_matrix_notes_name_untested_channels_and_mark_bh_q_partial`

- Finding (Orion round 2 Q4): timeout only in the pairwise loop; loader has no statement_timeout; `wait_for` abandons the thread; notes only flagged zero-row sources.
  - Fix: loader sets `statement_timeout = 120000` ms per query. `asyncio.to_thread` still cannot cancel; timeout now calls `invalidate_in_flight_measurement()` so a late cycle skips publish, and the log line says the orphan cannot be cancelled. Notes report channels dropped for missingness/constancy per source prefix.
  - Evidence: `test_loader_sets_statement_timeout`, `test_invalidated_generation_skips_publish`, `test_drop_notes_from_counts_names_sources`, `test_fetch_surprise_channels_uses_tod_and_drops_constant`

- Finding (Orion round 2 Q5): no prune; ~320 rows stacking.
  - Fix: sql-writer keeps the last 60 snapshots (`SNAPSHOT_RETENTION_KEEP`) after each insert. Home is sql-writer because it owns the table.
  - Evidence: `test_prune_old_snapshots_keeps_newest_n`. Live prune is UNVERIFIED until sql-writer is redeployed.

- Finding (Orion round 2 Q6): grant SQL not applied; alarm is log+Hub banner; no post-deploy fetch census.
  - Fix: grant still needs Juniper to apply (cannot claim done). Heartbeat `details.causal_geometry` now carries last-cycle ok/stage/error; status stays `ok` so this is inspectable, not a Juniper page. Post-deploy: `make causal-geometry-channel-census`.
  - Evidence: grant file + `test_orion_readonly_causal_geometry_grant_sql.py`; `test_heartbeat_details_report_last_cycle`; `scripts/causal_geometry_channel_census.py`

## Restart required

After merge and deploy from primary `main`:

```bash
# operator, from the clean primary main checkout:
# rebuild/restart orion-sql-writer, orion-field-digester, orion-hub
# (print-only here; do not sudo from a worktree)
```

sql-writer must pick up the V2 route and the 60-row prune. field-digester must pick up the V2 producer, statement_timeout, and heartbeat details. Hub is static JS.

Grant SQL is still operator-only. Juniper has to apply it; this PR cannot claim that step done:

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < scripts/sql/2026-12-06_grant_orion_readonly_causal_geometry.sql
```

Expect four `t`s from the verify SELECT in that file. Post-deploy census (live Postgres): `make causal-geometry-channel-census`.

## Risks / concerns

- Severity: medium
- Concern: live V2 table is UNVERIFIED. Wider channel set × 2000 surrogates will take longer than the old 19-channel run.
- Mitigation: producer already degrades on failure; first live snapshot is the proof.

- Severity: medium
- Concern: forecast-miss residuals are UNVERIFIED. Only two scored series existed in the spec probe.
- Mitigation: snapshot notes state TOD-only; Patch 4+ can add the hook if a series_id map appears.

- Severity: low
- Concern: Patch 3 does not create more `both` divergence. Live Layer 1 names never alias lattice capability channels, so `plasticity_join_matches=0` and the weight-patch queue stays empty until an alias map is designed. Without BH the published lead list is larger; that list does not join to the lattice.
- Mitigation: snapshot notes carry `plasticity_join_matches`; HITL still required if a map is added later.

- Severity: low
- Concern: leftover V1 rows store a p-value in the same `significance` field V2 uses for P(real).
- Mitigation: Hub now labels those rows `legacy p-value` and sorts them by p ascending. sql-writer now keeps the last 60 snapshots; live prune is UNVERIFIED until deploy.

- Severity: low
- Concern: `orion_readonly` still cannot SELECT the V2 artifact until the new grant SQL is applied by hand.
- Mitigation: grant file is in this PR; apply is operator-only. Until then Orion's audit of live V2 rows is UNVERIFIED.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4518
