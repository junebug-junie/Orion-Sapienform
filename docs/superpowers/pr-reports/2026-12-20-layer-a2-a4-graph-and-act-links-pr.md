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

- Built `orion/experience_graph/` (`__init__.py`, `refs.py`, `weights.py`, `projection.py`) with 17 unit tests in `orion/experience_graph/tests/`.
- Built Layer A4 `act_links`: `services/orion-sql-db/manual_migration_act_links_v1.sql`, `scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql`, `orion/grammar/act_links.py`, D1 writer entry in `config/integration/postgres_table_writers.yaml`, and 5 unit tests in `orion/grammar/tests/test_act_links.py`.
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
- `orion/experience_graph/refs.py` — unified `kind:id` registry, R21 legacy aliases, and injectable `RefResolverRegistry`.
- `orion/experience_graph/weights.py` — PMI lower-bound edge weights (>= 5 co-occurrences else kind prior), hub-cost Dijkstra traversal, 3-hop non-hub check, isolated-node report (earned vs all, `uptake_unknown` apart), and held-out cite AUC ranking.
- `orion/experience_graph/projection.py` — feature-flagged FalkorDB `orion_experience` projection sync with parameterized Cypher, R21 `orion_substrate` refusal, and R31 1 GiB memory-growth guardrail.
- `orion/experience_graph/tests/__init__.py` — test package marker.
- `orion/experience_graph/tests/test_refs.py` — unit tests for ref parsing, aliases, and resolver registry.
- `orion/experience_graph/tests/test_weights.py` — unit tests for PMI weights, hub penalty, 3-hop non-hub check, isolated-node share, and held-out cite AUC.
- `orion/experience_graph/tests/test_projection.py` — unit tests for feature flag, R21 refusal, parameterized Cypher, batch rebuild, and R31 memory cap.
- `services/orion-sql-db/manual_migration_act_links_v1.sql` — idempotent `act_links` table + traversal/retention indexes.
- `scripts/sql/2026-12-20_grant_orion_readonly_act_links.sql` — idempotent `orion_scope.act_links` `security_barrier` view + `orion_readonly` grant (not applied live).
- `config/integration/postgres_table_writers.yaml` — registers `public.act_links` under `orion-sql-writer`.
- `orion/grammar/act_links.py` — `ActLinkV1`, idempotent SQL upsert/query/90-day prune helpers, R13 `derive_caused_links`, `find_taken_up_act_ids`, and `derive_cites_links`.
- `orion/grammar/tests/test_act_links.py` — unit tests for `ActLinkV1`, R13 derivation, `cites` derivation, SQL helpers, and migration/grant shape pins.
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
  orion/dig/tests/test_refs_contract.py \
  tests/test_sql_migration_drift_gate.py \
  tests/test_check_postgres_table_writers.py \
  tests/test_schema_registry_import_light.py \
  tests/test_curiosity_urgent_prompt.py -q
# 269 passed, 1 warning in 12.69s

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/test_sql_grant_scan.py -q
# (included in full 308-test pass earlier; 0 failures)

git diff --check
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
  - Evidence: Regression assertions in `orion/grammar/tests/test_act_links.py` (`test_r13_derive_caused_links_requires_closed_non_expired_act_and_supports_taken_up_gate`).

## Restart required

None. No running service imports these modules yet.

## Risks / concerns

### Silent-organ audit (Layer A4)

Code audit of all 23 organs in `config/integration/organs.yaml` against `build_act` / `act_opened_event` / `ActV1` producers:

- **12 organs emitting acts today:** `painting` (`thought.painting`), `dream` (`dream.cycle`), `curiosity` (`durable.curiosity_investigate`, `durable.self_inquiry`, `curiosity.replica`, `curiosity.replica.answer`), `reading` (`hub.world_pulse_read`), `camera` (`orion.look`, `orion.look_check`, `vision.ask`), `metacognition` (`durable.self_sense_eval`, `actions.daily_metacog`), `memory` (`durable.journal_compose`, `durable.pr_field_note`, `durable.reminiscence`, `actions.journal`, `topic_foundry.run`), `chat` (`hub.chat_reply`, `hub.outreach`, `hub.promise`, `durable.consult_orion_turn`, `durable.session_roundup`), `play` (`hub.retro_coplay`, `hub.retro_leisure`, `hub.retro_watch`, `hub.retro_commentary`, `orion.watch_choice`, `aitown.session`), `prime` (`prime`), `intention` (`durable.intention`, plus Prime `make` on `intention:<concern_id>`), and `physical_body` (`orion-body-runtime` `traverse`).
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
