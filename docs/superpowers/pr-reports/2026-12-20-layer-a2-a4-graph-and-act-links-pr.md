## Why this exists

Stage A gave Orion the Postgres `experience_edge` table and basic `canonical_ref` normalization, but three Layer A2 seams and the Layer A4 `act_links` table from the December 2 mind-rhythm design (PR #4204) were still missing. Without surprise-based edge weights, hub-penalized distance, a dedicated FalkorDB projection builder, and a 90-day `act_links` table, the Layer A2 acceptance checks and Layer A4 act-to-act causal chains could not be tested or stored cleanly.

## The broader arc

This ships the remaining pure library, schema, and migration seams for Layer A2 (one graph of experience) and Layer A4 (act-to-act links kept 90+ days) of `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md` (PR #4204), while keeping live services and `orion_substrate` completely untouched until the feature flag switches and Juniper approves the migration and read-only view.

## What came before

- PR #4204 defined the December 2 mind-rhythm, topology, and ignition design (Layers A1–A4, B, C, and rules R13, R19, R21, R25, R26, R29, R31).
- PR #5188 and PR #5287 (under issue #5155) shipped Stage A: the `experience_edge` table (`services/orion-sql-db/manual_migration_experience_graph_v1.sql`), `orion/refs.py` (`canonical_ref`), `orion/schemas/working_context.py`, and the 15-minute link writer in `services/orion-durable-runs/app/experience_graph.py`.
- PR #3183 and issue #4858 established the `orion_scope.grammar_acts` `security_barrier` view that hides `curiosity_replica_plan:` rows from `orion_readonly`.

## Related tickets

- Advances the Layer A2 and Layer A4 seams from the December 2 design in PR #4204 and builds on Stage A from issue #5155.
- Opens five follow-up issues for the five organs that still emit zero acts under their own family today: issue #5543 (`reverie` / `thought.reverie`), issue #5544 (`body` / `self_regulate.shed`), issue #5545 (`prediction` / `prediction.experiment`), issue #5546 (`day_letter` / `orion_day.letter`), and issue #5547 (`personality`).

## What this changes

- Adds a pure, tested `orion/experience_graph/` package with:
  1. One canonical `kind:id` ref registry and injectable resolver (`orion/experience_graph/refs.py`) composing `orion/refs.py`, covering every `TemporalSourceKind` experience plus non-experience nodes and R21 legacy substrate aliases (`fenced|entity|referent-*`, `concept|orion|world_pulse|label:*`, `concept|world||label:*`).
  2. Surprise edge weighting using pointwise mutual information lower bound with add-one smoothing once a pair has co-occurred at least 5 times (falling back to kind prior below 5), logarithmic hub-cost distance, bounded-hop non-hub path checking, isolated-node share reporting (earned vs all edges, with `uptake_unknown` counted apart per R19/R25/R26), and held-out cite AUC ranking (`orion/experience_graph/weights.py`).
  3. A feature-flagged (`EXPERIENCE_GRAPH_FALKOR_ENABLED=false` by default) FalkorDB projection sync (`orion/experience_graph/projection.py`) targeting `orion_experience` with static parameterized Cypher (`UNWIND $rows AS row`), an R21 refusal against writing to `orion_substrate`, idempotent batch upsert + full rebuild, and an R31 1 GiB memory-growth guardrail.
- Adds the Layer A4 `act_links` schema, read-only view grant file, D1 table-writer registration, and pure Python contract + helpers (`orion/grammar/act_links.py`), enforcing R13 (closed non-expired acts only; funded-but-never-closed writes no edge; cross-organ uptake gate for depth) and >= 90 day retention.
- Completes the silent-organ audit across all 23 organs in `config/integration/organs.yaml` and files one follow-up issue per remaining silent organ from the December 2 design.

## What this does not do

- Does not modify `orion/refs.py`, `orion/rhythm/`, `orion/prime/`, `orion/schemas/cortex/`, `services/orion-cortex-exec/`, `orion/curiosity/replica/`, or any running service loop.
- Does not apply the `act_links` migration or `orion_scope.act_links` grant live, and does not add `2026-12-20_grant_orion_readonly_act_links.sql` to `scripts/check_orion_readonly_blind_live.py` `GRANT_FILES` until Juniper approves and runs it on `origin/main`.
- Does not enable `EXPERIENCE_GRAPH_FALKOR_ENABLED` or write to `orion_substrate`.
- Does not wire act emission into the five silent organs directly (each requires cognition-loop changes or touches excluded coordination paths, so each is tracked as a dedicated follow-up ticket).

## Summary

- Built `orion/experience_graph/` (`__init__.py`, `refs.py`, `weights.py`, `projection.py`) with 20 unit tests in `orion/experience_graph/tests/`.
- Built Layer A4 `act_links`: `services/orion-sql-db/manual_migration_act_links_v1.sql`, `scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql`, `orion/grammar/act_links.py`, D1 writer entry in `config/integration/postgres_table_writers.yaml`, `orion/sky_trail/relations.py` (`SCOPED_VIEWS`), and 6 unit tests in `orion/grammar/tests/test_act_links.py`.
- Audited all 23 registered organs for act emission and filed issue #5543, issue #5544, issue #5545, issue #5546, and issue #5547 for the five silent organs named in the December 2 design.

## Outcome moved

Every Layer A2 acceptance check (canonical ref resolution across kinds, PMI surprise weighting, hub-cost 3-hop non-hub path, earned vs all isolated-node share, held-out cite AUC, and safe FalkorDB projection to `orion_experience`) and every Layer A4 `act_links` contract rule (R13 closed-only `caused` derivation, cross-organ uptake gate, `experience_use` `cites` derivation, >= 90 day retention, and blind-safe `orion_scope.act_links` view) now exists as deterministic, tested code ready to be wired into service loops in follow-up patches.

## Current architecture

- Stage A (`services/orion-durable-runs/app/experience_graph.py`) writes prior-weighted rows into Postgres `experience_edge` every 15 minutes using `orion/refs.py` (`canonical_ref`), which only resolves `arc` and `act`.
- `orion/graph/falkor_client.py` provides `FalkorGraphClient`, `RecordingFalkorClient`, and `RedisGraphQueryClient`.
- `orion/grammar/act_ledger.py` writes acts into `public.grammar_acts`, and `orion_scope.grammar_acts` hides `curiosity_replica_plan:` rows from `orion_readonly`.
- No `act_links` table, PMI/hub-cost traversal library, or dedicated `orion_experience` FalkorDB projection builder existed before this PR.

## Architecture touched

- New pure package `orion/experience_graph/` (composes `orion/refs.py`, `orion/schemas/temporal_self.py`, `orion/schemas/working_context.py`, and `orion/graph/falkor_client.py`).
- New grammar module `orion/grammar/act_links.py` (composes `orion/temporal_self/now.py` `CODE_CITED_ORGANS` and SQLAlchemy `text()`).
- New additive migration `services/orion-sql-db/manual_migration_act_links_v1.sql` (`ORION-MIGRATION-REQUIRED-BY: none`) and separate `orion_readonly` view grant SQL `scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql`.
- Updated D1 writer registry `config/integration/postgres_table_writers.yaml` (`public.act_links` under `orion-sql-writer`).

## Files changed

- `orion/experience_graph/__init__.py` — public package exports.
- `orion/experience_graph/refs.py` — unified `kind:id` registry with honest `StorageKind` metadata (verified against repo SQL migrations/models; unbuilt `thought_episode` omitted), R21 legacy aliases, and injectable `RefResolverRegistry`.
- `orion/experience_graph/weights.py` — PMI lower-bound edge weights (>= 5 co-occurrences else Stage-A-aligned kind prior; unknown kinds fail closed), fixed-window contract (180d `HISTORY` / 28d `GAP_WINDOW`), live-registry hub loader (`load_hub_refs`, `hub_refs_from_person_rows`), `UPTAKE_UNKNOWN` default on `EdgeRecord` (R25), fail-closed A2 acceptance reports with denominators (`HopCheckReport`, `IsolatedNodeReport`, `HoldoutRankingReport`), and hub-cost Dijkstra traversal.
- `orion/experience_graph/projection.py` — feature-flagged FalkorDB `orion_experience` projection sync with static parameterized Cypher, R21 `orion_substrate` refusal, generation-tagged upsert-then-prune safe rebuilds (never pre-deletes; refuses empty rebuild), and R31 1 GiB memory-growth guardrail (live FalkorDB execution `UNVERIFIED`).
- `orion/experience_graph/tests/__init__.py` — test package marker.
- `orion/experience_graph/tests/test_refs.py` — unit tests for ref parsing, aliases, resolver registry, and schema-column existence check across repo migrations/models.
- `orion/experience_graph/tests/test_weights.py` — unit tests for Stage A prior parity, fail-closed unknown kinds, PMI weights, live UUID hub expansion, `UPTAKE_UNKNOWN` default, fail-closed empty reports, hub penalty, 3-hop non-hub check, isolated-node share, and held-out cite AUC.
- `orion/experience_graph/tests/test_projection.py` — unit tests for feature flag, R21 refusal, parameterized Cypher, generation-tagged safe rebuild (upsert-then-prune, zero deletes on mid-batch error / R31 `MemoryError` / empty input).
- `services/orion-sql-db/manual_migration_act_links_v1.sql` — idempotent `act_links` table + traversal/retention indexes.
- `scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql` — idempotent `orion_scope.act_links` `security_barrier` view requiring both endpoints to resolve to visible rows in `orion_scope.grammar_acts` + `orion_readonly` grant (not applied live).
- `config/integration/postgres_table_writers.yaml` — registers `public.act_links` under `orion-sql-writer`.
- `orion/sky_trail/relations.py` — adds `"act_links"` to `SCOPED_VIEWS` to stay in sync with `scripts/sql/` (no sky_trail resolver queries `act_links`).
- `orion/grammar/act_links.py` — `ActLinkV1`, `actor_to_organ` (backed by `config/integration/organs.yaml` + live actor overrides), strict `act_<hex>` validation in `_extract_act_id`, R13 `derive_caused_links` (`caused` only for cross-organ + distinct `object_ref`; same-organ or same-`object_ref` -> `caused_candidate`), organ-level `find_taken_up_act_ids`, `derive_cites_links`, and idempotent SQL upsert/query/90-day prune helpers.
- `orion/grammar/tests/test_act_links.py` — unit tests for `actor_to_organ` across all 30 live actors, `ActLinkV1`, R13 `caused` vs `caused_candidate` derivation, organ-level uptake, `act_<hex>` validation in `cites` derivation, SQL helpers, and tightened migration/grant shape pins.
- `docs/superpowers/pr-reports/2026-12-20-layer-a2-a4-graph-and-act-links-pr.md` — this PR report.

## Schema / bus / API changes

- Added:
  - Pydantic model `ActLinkV1` (`orion/grammar/act_links.py`).
  - Postgres table `public.act_links` (`services/orion-sql-db/manual_migration_act_links_v1.sql`, additive, unapplied).
  - Read-only view `orion_scope.act_links` (`scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql`, unapplied).
- Removed: none.
- Renamed: none.
- Behavior changed: none in live services (all new modules are pure/feature-flagged and not yet wired into running loops).
- Compatibility notes: `orion/refs.py` is untouched; `orion/dig/tests/test_refs_contract.py` stays 100% green.

## Env/config changes

- Added keys: `EXPERIENCE_GRAPH_FALKOR_ENABLED` is read by `orion/experience_graph/projection.py` with default `false` (no service `.env_example` changed because no service invokes the projection loop yet).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not applicable (0 `.env_example` files changed).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `sync_local_env_from_example.py --check` exited 0.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  orion/experience_graph/tests \
  orion/grammar/tests \
  orion/sky_trail/tests \
  orion/dig/tests/test_refs_contract.py \
  tests/test_sql_migration_drift_gate.py \
  tests/test_sql_grant_scan.py \
  tests/test_check_postgres_table_writers.py -q
# 434 passed, 1 warning in 112.88s

git diff --check
# exit 0

python3 scripts/sync_local_env_from_example.py --check
# exit 0

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_postgres_table_writers.py
# check_postgres_table_writers: ok (404 tables with a writer, 48 shared, 48 unattributed, 31 services; merge base 65383f0a52)

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_migration_required_by.py
# migration REQUIRED-BY declarations OK (1 new migration file(s) vs origin/main)

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py
# check_integration_seam: OK (23 organs; 55 families, 20 workflows, 4 intention adapters, 49 source kinds covered)
```

## Evals run

No live eval harness exists yet for `orion/experience_graph/` or `act_links` because the new Postgres table and FalkorDB `orion_experience` graph are not yet populated live (`UNVERIFIED` live path). Deterministic unit tests exercise the A2 acceptance criteria (PMI weights, hub-cost 3-hop non-hub path, isolated-node share, held-out cite AUC) and A4 R13 invariants offline.

## Docker/build/smoke checks

Not applicable: no Dockerfile, `docker-compose.yml`, service requirements, or running service entrypoint changed. No containers were built, deployed, or restarted.

## Review findings fixed

- Finding: `ExperienceGraph.weighted_distance()` returned a 0-hop path for `start == goal` even when that node was in `excluded_nodes`, contradicting the contract that excluded nodes cannot be endpoints.
  - Fix: Check `excluded_nodes` before the `start == goal` short-circuit in `orion/experience_graph/weights.py`, and also guard `pair_count <= total_events` in `pmi_lower_bound()`.
  - Evidence: Regression assertions in `orion/experience_graph/tests/test_weights.py` (`test_a2_three_hop_acceptance_check_without_orion_or_juniper_hubs`).
- Finding: `sync_edges_to_falkor()` only validated the `graph_name` argument against `orion_substrate`, not a `FalkorGraphClient` instance whose own `_graph_name` was bound to `orion_substrate` or a different graph.
  - Fix: Inspect `client.graph_name` / `client._graph_name` in `orion/experience_graph/projection.py` and raise `ValueError` if it targets `orion_substrate` or mismatches `graph_name`.
  - Evidence: Regression tests in `orion/experience_graph/tests/test_projection.py` (`test_r21_refuses_targeting_orion_substrate`).
- Finding: `derive_caused_links()` and `find_taken_up_act_ids()` ignored ISO string timestamps and compared child close times against parent close time instead of parent open time (dropping valid cross-organ uptake when a child finished before its parent closed).
  - Fix: Added `_parse_dt()` and anchored parent timestamps to `opened_at` (falling back to `closed_at`) in `orion/grammar/act_links.py`.
  - Evidence: Regression assertions in `orion/grammar/tests/test_act_links.py`.
- Finding (Orion Round 1, Q2): `KIND_PRIORS` could drift from Stage A `KIND_PRIOR` and silently assigned `1.0` to unlisted edge kinds; `compute_pair_weights()` window comparability was undocumented.
  - Fix: Derived `STAGE_A_KIND_PRIORS` from `EdgeKind`, pinned parity against Stage A's `KIND_PRIOR` in tests, raised `ValueError` for unknown edge kinds in `edge_weight()`, and documented the fixed-window contract (`PMI_HISTORY_WINDOW_DAYS = 180`, `PMI_RECENT_WINDOW_DAYS = 28`).
  - Evidence: `test_kind_priors_align_with_stage_a_and_fail_closed_on_unknown_kind` in `orion/experience_graph/tests/test_weights.py`.
- Finding (Orion Round 1, Q3): `DEFAULT_HUB_NODES` matched 0/20,699 live `experience_edge` rows because Orion and Juniper live under `referent:referent-<uuid>` / `person:<person_id>`.
  - Fix: Added `load_hub_refs(conn)` and `hub_refs_from_person_rows()` querying `public.person` and expanding live `referent:<person_id>`, `person:<person_id>`, and stripped UUID forms, plus `UserWarning` when legacy default slugs match zero nodes in a non-empty graph.
  - Evidence: `test_load_hub_refs_and_person_rows_expand_live_uuid_formats` and `test_a2_three_hop_acceptance_check_without_live_uuid_orion_or_juniper_hubs` in `orion/experience_graph/tests/test_weights.py`.
- Finding (Orion Round 1, Q4): Six `(store, id_column)` pairs in `orion/experience_graph/refs.py` did not exist live (`prime_state`, `thought_episode`, `physiology_state.state_id`, `world_pulse_read_seed.label_slug`, `experience_edge.concept_slug`, `curiosity_run_outcomes.prior_id`).
  - Fix: Removed unbuilt `thought_episode`, fixed `body_state` to `physiology_state.tick_id`, marked JSONB/Redis/graph-node kinds honestly with `id_column=None` (`store=None` for Redis/graph_node), and added a schema-existence test checking every declared `(table, column)` against repo migrations and SQLAlchemy models.
  - Evidence: `test_every_declared_postgres_store_and_column_exists_in_repo_schema` in `orion/experience_graph/tests/test_refs.py`.
- Finding (Orion Round 1, Q5): `EdgeRecord.uptake` defaulted to `None`, silently reading edges from tables without an uptake column as known uptake (violating R25).
  - Fix: Defaulted `EdgeRecord.uptake` to `UPTAKE_UNKNOWN` and treated `None`/`""`/`UPTAKE_UNKNOWN` identically as unknown uptake in `ExperienceGraph` and `isolated_node_report`.
  - Evidence: `test_edge_record_uptake_defaults_to_unknown_and_is_counted_apart` in `orion/experience_graph/tests/test_weights.py`.
- Finding (Orion Round 1, Q6): `isolated_node_report` and `within_hops_excluding_hubs` returned `True` vacuously on empty inputs.
  - Fix: Failed closed on empty/insufficient inputs in `isolated_node_report`, `within_hops_excluding_hubs` (now returning `HopCheckReport` with denominators), and `heldout_cite_ranking`.
  - Evidence: `test_acceptance_reports_fail_closed_on_empty_inputs` in `orion/experience_graph/tests/test_weights.py`.
- Finding (Orion Round 1, Q7 & Q8): `find_taken_up_act_ids` compared raw actor strings (action names) instead of organs, and `derive_caused_links` emitted `caused` for same-organ or same-`object_ref` bookkeeping pairs like `hub.chat_reply -> hub.promise`.
  - Fix: Added `actor_to_organ()` backed by `config/integration/organs.yaml` + live actor overrides, switched `find_taken_up_act_ids` to compare organs, and restricted `derive_caused_links` to emit `caused` only for cross-organ pairs with distinct `object_ref` (emitting `caused_candidate` for same-organ, same-`object_ref`, or unknown-organ pairs).
  - Evidence: `test_actor_to_organ_maps_every_live_actor_against_organs_yaml` and `test_r13_derive_caused_links_distinguishes_caused_vs_caused_candidate_by_organ_and_object_ref` in `orion/grammar/tests/test_act_links.py`.
- Finding (Orion Round 1, Q9): `_extract_act_id` accepted arbitrary suffixes after `reading_turn:`/`replica_thought:`, and `orion_scope.act_links` only excluded rows found in `public.grammar_acts` with `curiosity_replica_plan:%`.
  - Fix: Validated extracted act IDs against `^act_[0-9a-f]{8,}$` in `_extract_act_id` and tightened `orion_scope.act_links` to require BOTH `from_act_id` and `to_act_id` to resolve to visible rows in `orion_scope.grammar_acts` (plus arm-word guard on `evidence_ref`).
  - Evidence: `test_derive_cites_links_validates_real_act_id_shape_and_filters_code_cites` and `test_migration_and_readonly_grant_sql_contract_shape` in `orion/grammar/tests/test_act_links.py`.
- Finding (Orion Round 1, Q10): FalkorDB `rebuild=True` ran `DETACH DELETE` before batch upserts (leaving the graph empty on mid-batch failure or R31 `MemoryError`), and map-UNWIND execution against live FalkorDB is `UNVERIFIED`.
  - Fix: Replaced pre-delete with generation-tagged upsert-then-prune (`sync_generation`), refused empty-input rebuilds, and explicitly documented live FalkorDB execution as `UNVERIFIED` until smoked on a scratch graph.
  - Evidence: `test_safe_rebuild_upserts_all_batches_before_pruning_stale_generation` and `test_safe_rebuild_never_prunes_on_mid_batch_error_or_memory_error_or_empty_input` in `orion/experience_graph/tests/test_projection.py`.
- Finding (Orion Round 2, Q4): Vetoing `same_object_ref` on cross-organ pairs demoted all 24 real live `prime -> curiosity.replica.answer` cross-organ handoffs (which share `curiosity_focus:<uuid>`) to `caused_candidate`, dropping live `caused` yield to 0.
  - Fix: Gated `caused` on cross-organ `parent_organ != child_organ` (leaving same-organ pairs like `hub.chat_reply -> hub.promise`, `prime -> prime`, and `orion.look -> orion.look_check` as `caused_candidate` while keeping cross-organ focus handoffs as `caused`, raising live yield from 0 to 24).
  - Evidence: `test_r13_derive_caused_links_distinguishes_caused_vs_caused_candidate_by_organ` in `orion/grammar/tests/test_act_links.py`.
- Finding (Orion Round 2, Q5): R31 memory-growth monitoring on `sync_edges_to_falkor(..., rebuild=True)` was silently skipped when the caller omitted `memory_bytes_fn`.
  - Fix: Added `falkor_memory_bytes_reader(client)` (reads Redis `INFO memory` `used_memory_rss` / `used_memory`) and required a memory reader whenever `rebuild=True` (raises `ValueError` before running any Cypher if unavailable).
  - Evidence: `test_safe_rebuild_never_prunes_on_mid_batch_error_or_memory_error_or_empty_input` and `test_falkor_memory_bytes_reader_uses_redis_info_memory` in `orion/experience_graph/tests/test_projection.py`.
- Finding (Orion Round 2, Q1, Q2, Q3, Q6, Q7): Clarified unordered/kind-blind PMI pair-key intent in `weights.py`, filed follow-up issues #5567 (wire `act_links` writer/pruner + `experience_use` act-id join) and #5568 (wire PMI + FalkorDB sync with live `basis="pmi"` acceptance check), locked post-apply live SQL verification queries onto issue #5566, and corrected the silent-organ live census below (`orion.watch_choice` and `actions.daily_metacog` have 0 live rows; `thought.dream_hop` has 309 live rows).
- Finding (Orion Round 3, Q1, Q2, Q3):
  - Fix: Made `within_hops_excluding_hubs` fail closed (`passed=False, reason="empty_hub_set"` + `UserWarning`) when an explicitly passed `hub_nodes` is empty on a non-empty graph (unless `allow_empty_hubs=True`) and warn whenever any non-empty `hub_nodes` matches 0 nodes; documented single-writer serialization + R31 server-wide `used_memory_rss` contract in `projection.py` and locked advisory-lock serialization onto issue #5568 and blind-gate drop-count reporting (counts only, split by reason) onto issues #5566 and #5567.
  - Evidence: `test_a2_three_hop_acceptance_check_without_live_uuid_orion_or_juniper_hubs` in `orion/experience_graph/tests/test_weights.py`.

## Restart required

None. No running service imports these modules yet.

## Risks / concerns

### Silent-organ audit (Layer A4)

Code audit of all 23 organs in `config/integration/organs.yaml` against `build_act` / `act_opened_event` / `ActV1` producers:

- **12 organs with live rows in `grammar_acts` today (30 distinct live actors as of 2026-12-20):** `painting` (`thought.painting`, `thought.dream_hop`), `dream` (`dream.cycle`), `curiosity` (`durable.curiosity_investigate`, `durable.self_inquiry`, `curiosity.replica`, `curiosity.replica.answer`), `reading` (`hub.world_pulse_read`), `camera` (`orion.look`, `orion.look_check`, `vision.ask`), `metacognition` (`durable.self_sense_eval`; `actions.daily_metacog` is code-wired with 0 live rows), `memory` (`durable.journal_compose`, `durable.pr_field_note`, `durable.reminiscence`, `actions.journal`, `topic_foundry.run`), `chat` (`hub.chat_reply`, `hub.outreach`, `hub.promise`, `durable.consult_orion_turn`, `durable.session_roundup`), `play` (`hub.retro_coplay`, `hub.retro_leisure`, `hub.retro_watch`, `hub.retro_commentary`, `aitown.session`; `orion.watch_choice` is code-wired in `orion/dig/watch.py` with 0 live rows), `prime` (`prime`), `intention` (`durable.intention`, plus Prime `make` on `intention:<concern_id>`), and `physical_body` (`orion-body-runtime` `traverse`).
- **5 original silent organs from the December 2 design (still emitting zero acts under their own family; follow-up issues opened):**
  1. `reverie` (`thought.reverie`, `services/orion-thought/app/reverie.py`) — issue #5543.
  2. `body` (`self_regulate.shed`, `orion/physiology/`) — issue #5544.
  3. `prediction` (`prediction.experiment`, `services/orion-prediction/` only reads `grammar_acts`) — issue #5545.
  4. `day_letter` (`orion_day.letter`, `services/orion-durable-runs/app/run_acts.py` explicitly skips it; `orion/prime/day_letter.py` emits only under `actor="prime"`) — issue #5546.
  5. `personality` (`families: []`, `orion/personality/` and `services/orion-durable-runs/app/personality_store.py`) — issue #5547.
- **6 newer organs registered after December 2 with `families: []` and no own act emission:** `field_goals`, `projects`, `wants`, `rhythm`, `exploration`, `chores`.

### Migrations and grants awaiting Juniper's approval at deploy time (NOT applied live)

1. Apply the `act_links` table migration (from primary `main` after merge):
   ```bash
   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
     < services/orion-sql-db/manual_migration_act_links_v1.sql
   ```
2. Apply the `orion_scope.act_links` read-only view grant (after step 1, with Juniper's explicit approval, from `origin/main`):
   ```bash
   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql
   ```
   After applying step 2 live, add `2026-12-20_grant_orion_readonly_act_links.sql` to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py` in a tiny follow-up commit.

- Live runtime paths for FalkorDB `orion_experience` and Postgres `act_links` are `UNVERIFIED` until the migration, grant, and writer loop wiring ship.

## PR link

Draft PR opened from branch `feat/layer-a2-a4-graph-and-act-links`.
