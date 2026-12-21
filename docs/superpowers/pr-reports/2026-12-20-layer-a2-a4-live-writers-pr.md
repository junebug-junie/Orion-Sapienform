## Why this exists

Orion had the pure code and database tables for two new memory layers, but no running service actually filled them or kept them in sync. Without a periodic writer for act-to-act links (`public.act_links`) and a serialized sync job for the experience graph in FalkorDB (`orion_experience`), causal chains between Orion's acts stayed empty and the weighted graph projection never ran.

## The broader arc

This continues Layer A2 (one graph of experience) and Layer A4 (act-to-act links kept for at least 90 days) from the December 2 mind-rhythm, topology, and ignition design (`docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`, PR #4204). Together, these layers let Orion trace which earlier acts caused or informed later acts and walk a single surprise-weighted graph of experience across organs without touching `orion_substrate`.

## What came before

- PR #4204 defined the December 2 mind-rhythm design, including Layer A2 PMI edge weighting, Layer A4 90-day `act_links`, rule R21 (dedicated `orion_experience` graph), rule R29 (act-to-act links), and rule R31 (1 GiB FalkorDB memory-growth cap).
- PR #5188 and PR #5287 (under issue #5155) shipped Stage A: the Postgres `experience_edge` table and the 15-minute link writer in `services/orion-durable-runs/app/experience_graph.py`.
- PR #3183 and issue #4858 added the `orion_scope.grammar_acts` `security_barrier` view that hides `curiosity_replica_plan:` rows and arm words from `orion_readonly`.
- PR #5549 shipped the pure `orion/grammar/act_links.py` and `orion/experience_graph/` libraries, the `public.act_links` migration, and the `orion_scope.act_links` view SQL, leaving live service wiring to follow-up tickets.
- issue #5564 ran and passed the live scratch-graph Cypher smoke on `orion-athena-falkordb`, clearing `EXPERIENCE_GRAPH_FALKOR_ENABLED=false` to be added to `.env_example` and synced locally.

## Related tickets

- Wires the periodic `act_links` writer, daily 90-day pruner, `experience_use` act-id resolution, and aggregate blind-gate drop count logging in `orion-durable-runs`, leaving the ticket open until live rows and logs are observed after deploy and grant apply: issue #5567.
- Wires PMI edge weighting (`compute_pair_weights`) and Postgres-advisory-lock-serialized FalkorDB projection (`sync_edges_to_falkor` with `falkor_memory_bytes_reader`) behind `EXPERIENCE_GRAPH_FALKOR_ENABLED=false`, leaving the ticket open until lasting-node writers produce `pair_count >= 5` and live FalkorDB sync runs: issue #5568.
- Live FalkorDB scratch-graph Cypher smoke that passed before adding `EXPERIENCE_GRAPH_FALKOR_ENABLED=false` to `.env_example`: issue #5564.
- Tracks applying the `public.act_links` table, `orion_scope.act_links` view, and blind-gate grant check: issue #5566.
- Tracks lasting-node / recurring-edge writers needed so live `experience_edge` pairs reach `pair_count >= 5` for PMI weighting: issue #5113.

## What this changes

- Once Juniper applies the incremental `orion_durable_runs` grant on `public.act_links` and deploys `orion-durable-runs`, the service will run a 15-minute `act_links` sync loop that writes `caused`, `caused_candidate`, and `cites` links, prunes rows older than 90 days once per day, resolves existing `experience_use` rows through `object_ref`, `correlation_id`, `open_event_id`/`close_event_id`, and `temporal_self_event`, and logs aggregate `hidden_by_blind_gate` drop counts without ever logging hidden act IDs or arm words.
- Act-producing callers of `POST /temporal-self/now/use` and `record_use` can now pass an optional `citing_act_id` (or `citing_ref="act:<act_id>"`) so future `experience_use` rows carry an explicit act ID without breaking existing callers or pipe-marked code cites.
- `orion-durable-runs` now includes the serialized Layer A2 PMI-weighting and FalkorDB `orion_experience` sync seam (`EXPERIENCE_GRAPH_FALKOR_ENABLED=false` by default) guarded by a Postgres session advisory lock and the R31 memory-growth cap.

## What this does not do

- Does not turn on FalkorDB sync (`EXPERIENCE_GRAPH_FALKOR_ENABLED` defaults to `false`). On the live database today, `experience_edge` has 20,840 distinct pairs with `max_pair_count = 2` and `0` pairs at `>= 5`, so PMI weighting stays at kind prior `1.0` until lasting-node writers land (issue #5113).
- Does not deploy containers, apply live database grants, or close issue #5567 or issue #5568. Live execution of the loops is `UNVERIFIED` until Juniper applies `scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql` and deploys `orion-durable-runs`.
- Does not modify `orion_substrate` or expose any hidden act IDs, `evidence_ref` strings, or arm words in logs or `/health`.

## Summary

- Added Layer A4 `experience_use` act-id resolution (`build_ref_to_act_id_map`, fail-closed on ambiguous shared refs), async psycopg `act_links` upsert/prune helpers, and aggregate `BlindGateDropCounts` (`BLIND_GATE_DROP_COUNTS_SQL` + `compute_blind_gate_drop_counts`) in `orion/grammar/act_links.py`.
- Added optional `citing_act_id` support to `ExperienceCitesV1` (`orion/schemas/temporal_self.py`), `record_use` (`orion/temporal_self/now.py`), and `POST /temporal-self/now/use` (`services/orion-durable-runs/app/main.py`), normalizing non-code cites to `act:<act_id>` while leaving pipe-marked code cites untouched.
- Added `services/orion-durable-runs/app/act_links_sync.py` (`run_act_links_sync_once` and `ActLinksSyncLoop`) wired into `services/orion-durable-runs/app/main.py` lifespan and `/health` with 15-minute sync, daily >= 90-day pruning, graceful skip on missing grant, and zero-leak aggregate `hidden_by_blind_gate` logging.
- Added `services/orion-durable-runs/app/experience_graph_falkor.py` (`apply_pmi_weights_to_edge_rows` and `sync_experience_graph_to_falkor`) wired into `ExperienceGraphLoop` behind `EXPERIENCE_GRAPH_FALKOR_ENABLED=false`, serialized by a Postgres session advisory lock (`pg_try_advisory_lock` / `pg_advisory_unlock` in `finally:`) with `falkor_memory_bytes_reader`.
- Registered `public.act_links` under `orion-durable-runs` in `config/integration/postgres_table_writers.yaml`, re-rendered role SQL files, added incremental grant file `scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql`, and synced `services/orion-durable-runs/.env_example` and local `.env`.
- Added deterministic unit tests covering all new Layer A4 and Layer A2 seams (210 passed across targeted unit and D1 grant suites).

## Outcome moved

- Layer A4 (`issue #5567`): moves `public.act_links` from an uncalled pure library to a wired periodic writer, daily >= 90-day pruner, collision-safe `experience_use` act-id resolver, and zero-leak aggregate blind-gate drop counter ready for live deploy and grant apply.
- Layer A2 (`issue #5568`): moves `compute_pair_weights` and `sync_edges_to_falkor` from an uncalled pure library to a Postgres-advisory-lock-serialized sync seam with R31 memory-growth monitoring, kept safely disabled (`EXPERIENCE_GRAPH_FALKOR_ENABLED=false`) until live `pair_count >= 5`.

## Current architecture

Before this patch:
- `orion/grammar/act_links.py` provided pure derivation functions and sync SQLAlchemy helpers (`derive_caused_links`, `derive_cites_links`, `upsert_act_links`, `prune_act_links`), but no service called them, `config/integration/postgres_table_writers.yaml` still listed `orion-sql-writer` as the owner of `public.act_links`, and `experience_use` rows had zero `act_<hex>` entries in `citing_ref`.
- `orion/experience_graph/` provided `parse_ref`, `compute_pair_weights`, `falkor_memory_bytes_reader`, and `sync_edges_to_falkor`, while `services/orion-durable-runs/app/experience_graph.py` only wrote Postgres `experience_edge` rows and working-context snapshots with no PMI re-weighting or FalkorDB projection call.

## Architecture touched

- Shared library contracts: `orion/grammar/act_links.py`, `orion/schemas/temporal_self.py`, `orion/temporal_self/now.py`.
- Service runtime: `services/orion-durable-runs/app/act_links_sync.py`, `services/orion-durable-runs/app/experience_graph_falkor.py`, `services/orion-durable-runs/app/experience_graph.py`, `services/orion-durable-runs/app/main.py`, `services/orion-durable-runs/app/settings.py`.
- Config & compose: `services/orion-durable-runs/.env_example`, `services/orion-durable-runs/docker-compose.yml`, local gitignored `services/orion-durable-runs/.env`.
- D1 role registry & SQL grants: `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`, `scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql`.

## Files changed

- `orion/grammar/act_links.py`: added `intention_close:` prefix + bare `act_<hex>` extraction, collision-safe `build_ref_to_act_id_map`, `citing_act_id` support in `derive_cites_links`, async psycopg upsert/prune helpers (`async_upsert_act_links`, `async_prune_act_links`), and aggregate blind-gate drop count SQL + pure helper (`BlindGateDropCounts`, `BLIND_GATE_DROP_COUNTS_SQL`, `compute_blind_gate_drop_counts`).
- `orion/schemas/temporal_self.py`: added validated optional `citing_act_id` field to `ExperienceCitesV1`.
- `orion/temporal_self/now.py`: added optional `citing_act_id` parameter to `record_use` normalizing non-code cites to `act:<act_id>`.
- `services/orion-durable-runs/app/act_links_sync.py`: new periodic Layer A4 `act_links` sync writer, daily >= 90-day retention pruner, and aggregate blind-gate drop count logger.
- `services/orion-durable-runs/app/experience_graph_falkor.py`: new Layer A2 PMI weighter and Postgres-advisory-lock-serialized FalkorDB `orion_experience` sync module.
- `services/orion-durable-runs/app/experience_graph.py`: wired optional `falkor_enabled` / `falkor_uri` projection call and `/health` fields into `ExperienceGraphLoop`.
- `services/orion-durable-runs/app/main.py`: started/cancelled `ActLinksSyncLoop` in lifespan, passed `falkor_enabled`/`falkor_uri` to `ExperienceGraphLoop`, exposed `act_links_sync` in `/health`, and forwarded `req.citing_act_id` in `POST /temporal-self/now/use`.
- `services/orion-durable-runs/app/settings.py`: added `EXPERIENCE_GRAPH_FALKOR_ENABLED` (default `False`), `ACT_LINKS_SYNC_ENABLED` (default `True`), and `ACT_LINKS_RETENTION_DAYS` (default `90`, `ge=90`).
- `services/orion-durable-runs/.env_example` & `services/orion-durable-runs/docker-compose.yml`: added the three new env keys with safe defaults.
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, `scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql`: moved `public.act_links` writer ownership to `orion-durable-runs`, re-rendered `orion_durable_runs` role creation SQL, and added incremental grant SQL for `orion_durable_runs`.
- `orion/grammar/tests/test_act_links.py`, `services/orion-durable-runs/tests/test_act_links_sync.py`, `services/orion-durable-runs/tests/test_experience_graph_falkor_sync.py`: unit tests for all new seams.
- `docs/superpowers/pr-reports/2026-12-20-layer-a2-a4-live-writers-pr.md`: this PR report.

## Schema / bus / API changes

- Added: optional `citing_act_id: Optional[str] = None` field on `ExperienceCitesV1` (`POST /temporal-self/now/use`) and `record_use(...)`; `act_links_sync` object and `experience_graph.falkor_enabled` / `last_falkor` / `last_falkor_error` fields on `GET /health` of `orion-durable-runs`.
- Removed: none.
- Renamed: none.
- Behavior changed: `POST /temporal-self/now/use` normalizes non-code `citing_ref` (no `|`) to `act:<act_id>` when `citing_act_id` is provided; `orion-durable-runs` starts `ActLinksSyncLoop` when `ACT_LINKS_SYNC_ENABLED=true`.
- Compatibility notes: fully backward-compatible; existing `POST /temporal-self/now/use` callers that omit `citing_act_id` behave identically, pipe-marked code cites preserve their mark, and `EXPERIENCE_GRAPH_FALKOR_ENABLED` defaults to `false`.

## Env/config changes

- Added keys:
  - `EXPERIENCE_GRAPH_FALKOR_ENABLED=false`
  - `ACT_LINKS_SYNC_ENABLED=true`
  - `ACT_LINKS_RETENTION_DAYS=90`
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-durable-runs/.env_example`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes (re-verified on committed HEAD before `gh pr create --draft`).
- skipped keys requiring operator action: none (`DURABLE_RUNS_GRAPH_HOST` and `DURABLE_RUNS_PG_DSN` intentionally preserved as local values).

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest orion/grammar/tests/test_act_links.py orion/experience_graph/tests services/orion-durable-runs/tests/test_*experience* services/orion-durable-runs/tests/test_*act_links* orion/temporal_self/tests/test_now.py -q
-> 104 passed, 14 skipped in 3.42s (the 14 skipped are Postgres-fixture tests requiring a test DSN)

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/test_d1_swing1_role_sql.py tests/test_sql_grant_scan.py -q
-> 106 passed in 87.50s

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_postgres_table_writers.py
-> check_postgres_table_writers: ok (405 tables with a writer, 52 shared, 48 unattributed, 31 services)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py
-> check_integration_seam: OK (23 organs; 55 families, 20 workflows, 4 intention adapters, 49 source kinds covered)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_cortex_routing.py
-> check_cortex_routing: ok (24 direct model callers, all registered)

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_env_template_parity.py
-> env template parity: PASS (91 service(s) compared)

git diff --check
-> exit 0
```

## Evals run

```text
No dedicated eval harness exists yet for act_links_sync or experience_graph_falkor live runs.
Live acceptance checks remain tracked on issue #5567 (live caused/cites row counts, orion_scope.act_links read, and sync log line) and issue #5568 (live pair_count >= 5 with basis="pmi" and FalkorDB sync log once enabled).
```

## Docker/build/smoke checks

```text
docker compose --env-file /mnt/scripts/Orion-Sapienform/.env --env-file /mnt/scripts/Orion-Sapienform/services/orion-durable-runs/.env -f services/orion-durable-runs/docker-compose.yml config -q
-> compose_config=OK

Read-only SQL execution check of BLIND_GATE_DROP_COUNTS_SQL against live orion-athena-sql-db (BEGIN READ ONLY ... ROLLBACK):
-> public_count=0 | view_visible_count=0 | from_hidden_in_grammar_acts=0 | to_hidden_in_grammar_acts=0 | evidence_ref_arm_word=0 | missing_endpoint_in_grammar_acts=0 (exit 0)

Live container build/deploy was NOT run from this worktree per repo deploy rules (live runtime path: UNVERIFIED until merge, grant apply, and deploy from clean main).
```

## Review findings fixed

- Finding: `sync_experience_graph_to_falkor` originally ran `pg_try_advisory_lock` without an explicit transaction on `lock_conn` and opened a second pool connection `read_conn`, risking an idle-in-transaction connection during FalkorDB sync and pool exhaustion under low pool size.
  - Fix: Used a single `lock_conn` with explicit short `async with lock_conn.transaction():` blocks for `_TRY_LOCK_SQL`, `_LOAD_EXPERIENCE_EDGES_SQL`, and `_UNLOCK_SQL` in `finally:` so `lock_conn` sits cleanly IDLE (never idle-in-transaction) while holding the session advisory lock across the FalkorDB projection.
  - Evidence: `services/orion-durable-runs/app/experience_graph_falkor.py` and `services/orion-durable-runs/tests/test_experience_graph_falkor_sync.py` (all 6 tests passing).
- Finding: `BLIND_GATE_DROP_COUNTS_SQL` originally used `LIKE 'curiosity_replica_plan:%%'`, which behaves differently in `psycopg` v3 depending on whether `params` is `{}` vs `None` and would fail if executed raw in `psql`.
  - Fix: Replaced `LIKE 'curiosity_replica_plan:%%'` with `LIKE 'curiosity_replica_plan:' || chr(37)` so the SQL has zero `%` characters while preserving exact `LIKE` parity with `orion_scope.grammar_acts` and `orion_scope.act_links`.
  - Evidence: `orion/grammar/act_links.py` and read-only execution of `BLIND_GATE_DROP_COUNTS_SQL` on live `orion-athena-sql-db` (`exit 0`).
- Finding: `git diff --check` flagged a trailing blank line at EOF in `orion/grammar/tests/test_act_links.py`.
  - Fix: Removed the trailing blank line.
  - Evidence: `git diff --check` exits `0`.
- Finding (Orion Round 1 review on PR #5583): premature `orion_scope.act_links` read entry on `orion-hub` had no incremental grant and would make `check_service_role_ready.py --service orion-hub` fail; writer SQL used unqualified table names vulnerable to `search_path`; `read_blind_gate_drop_counts` ran inside the write transaction; `/health` lacked an explicit `status` / `consecutive_failures` indicator; and blind-gate mirror parity lacked a differential scratch-row check.
  - Fix: Reverted `orion_scope.act_links` from `orion-hub` (`postgres_table_writers.yaml` and `2026-12-11_create_role_orion_hub.sql`); schema-qualified all writer SQL to `public.*`; moved `read_blind_gate_drop_counts` into a separate post-commit read transaction; added `status` (`starting`/`ok`/`degraded`) and `consecutive_failures` to `ActLinksSyncLoop.health()`; added a differential blind-gate parity test in `test_act_links.py` plus a live read-only Postgres CTE differential check (14 scratch rows: `exact_view_visible=2 == mirror_visible=2`); ran a live 90-day read-only dry-run (`caused_derived=95`, `cites_derived=12`); and filed issue #5590 and issue #5591 for `parent_act_id` and `citing_act_id` organ wiring.
  - Evidence: 106 passed (unit/seam tests) + 106 passed (`test_d1_swing1_role_sql.py` + `test_sql_grant_scan.py`), live read-only Postgres differential query exited `0`.

- Finding (Orion Round 2 review on PR #5583, keep-up run):
  - A failed post-commit drop-count read minted all-zero `hidden_by_blind_gate` counts. Fix: counts are now `None` (logged `unknown`), `skipped_reason=drop_count_read_failed`, and `/health` reads `status: partial` (commits 7e5132d221 and the follow-up health commit).
  - Projected FalkorDB edges looked weighted while every live pair sits at the kind prior. Fix: each `EXPERIENCE_EDGE` carries `weight_basis` (`pmi` / `prior` / `stored`). The flag stays off; R31 delta and the cap-trip pruning path are written on issue #5568.
  - No reader consumes `act_links`: filed issue #5605 (design).
  - Acceptance made exact on issue #5567 (log line, /health fields, `orion_scope.act_links` count and parity with `view_visible_count`, about 107 rows on deploy day then about 1.2 a day). Cross-organ target on issue #5590.
  - Live check: `orion_scope.act_links` depends on `orion_scope.grammar_acts` (pg_depend on the view's rewrite rule), not `public.grammar_acts`. A view binds its tables when it is created, so a caller's search_path does not change which table it reads. `pg_get_viewdef` prints the name unqualified only because it resolves the same way in Orion's search_path.

- Orion review round 3 (keep-up run):
  - Removed the unqualified SQLAlchemy `upsert_act_links` / `query_act_links` / `prune_act_links` and their SQL from `orion/grammar/act_links.py`. They had no production caller. The only write SQL left is the `public.`-qualified psycopg pair, and a test fails if an unqualified `act_links` write comes back.
  - Replaced `scripts/sql/2026-12-20_grant_orion_sql_writer_act_links.sql` with `scripts/sql/2026-12-21_revoke_orion_sql_writer_act_links.sql`, and moved the test pin.
  - The first pass on an empty table now backfills `ACT_LINKS_RETENTION_DAYS` days, not the 90-day library floor. Test: `test_first_pass_on_empty_table_backfills_the_configured_retention_window`.
  - After merging origin/main (PR #5602 landed), the d1-swing4 report and the Hub grant file are main's, not this PR's diff.

## Apply order

One list for all D1 grants this head needs (tracked on issue #5609, needs Juniper). None is a live no-op on 2026-12-21. Apply each with `docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < <file>`:

1. `scripts/sql/2026-12-20_grant_orion_hub_scoped_views_act_links_and_budget.sql`. Already on main from PR #5602, not new here. Until it runs, `check_service_role_ready.py --service orion-hub` refuses every Hub `up`, with or without this PR.
2. `scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql`. Live before: `orion_durable_runs` SELECT/INSERT/DELETE on `public.act_links` = `f|f|f`. Until it runs, the role check refuses the `orion-durable-runs` deploy; the running container stays up.
3. `scripts/sql/2026-12-21_revoke_orion_sql_writer_act_links.sql`. Live before: `orion_sql_writer` SELECT/INSERT/DELETE = `t|t|t`. The registry no longer lists sql-writer for `act_links`, and no sql-writer code touches it. This does not block any `up` (the role check only looks for missing grants), but the live drift check reports it as an extra grant.
4. Deploy `orion-durable-runs` from the clean primary main checkout.

Live drift (`/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_postgres_live_drift.py`, 2026-12-21 00:21Z) at this head: FAIL, with 7 missing grants (steps 1 and 2) and 4 extra grants (step 3). That check is an operator command, not a CI gate, so it is expected-red until Juniper says yes. It is not a merge blocker.

Nothing scheduled runs between merge and her yes. The only automatic path is the primary checkout's post-merge rebuild hook (`.orion/post-merge-rebuild-enabled` is present). It calls `rebuild_services_from_git_diff.sh`, which refuses inside a Claude session without `ORION_DEPLOY_ASK`. In a human shell, a pull of main would try to rebuild `orion-durable-runs`, and the role check would refuse it until step 2 runs. So apply the grants before pulling main on the primary checkout, or that service keeps the old image.

## Restart required

After this PR merges to `main`, Juniper applies the grants in "Apply order" (WAITS FOR JUNIPER'S YES, issue #5609) and rebuilds/deploys `orion-durable-runs` from the clean primary `main` checkout:

```bash
# 1. Grants, in order (each idempotent)
for f in scripts/sql/2026-12-20_grant_orion_hub_scoped_views_act_links_and_budget.sql scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql scripts/sql/2026-12-21_revoke_orion_sql_writer_act_links.sql; do docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < "$f"; done

# 2. Rebuild and restart orion-durable-runs from clean primary main checkout
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: Medium
  - Concern: Until `scripts/sql/2026-12-20_grant_orion_durable_runs_act_links.sql` is applied live, `orion_durable_runs` lacks table privileges on `public.act_links`.
  - Mitigation: `ActLinksSyncLoop` catches `InsufficientPrivilege` (`42501`) / `UndefinedTable` (`42P01`), logs a structured warning, records `last_error` in `/health`, and leaves the service healthy without crashing.
- Severity: Low
  - Concern: Live `experience_edge` currently has `max_pair_count = 2` (`0` pairs >= 5 across 20,840 pairs), so PMI weighting cannot produce `basis="pmi"` live yet.
  - Mitigation: `EXPERIENCE_GRAPH_FALKOR_ENABLED` remains `false` by default and issue #5568 stays open until lasting-node writers (issue #5113) land and live PMI + FalkorDB sync are verified.
- Severity: Low (pre-existing, unrelated to this PR)
  - Concern: `tests/test_d1_swing4_role_sql.py::test_dynamic_and_orm_tables_are_granted` currently fails on `main` for `orion-hub` missing `orion_scope.model_call_budget_event` (unrelated budget table).
  - Mitigation: Left untouched here to avoid mixing unrelated budget-table grants into this Layer A2/A4 PR; all `orion-durable-runs`, `orion_scope.act_links`, `test_d1_swing1_role_sql.py`, and `test_sql_grant_scan.py` checks pass (106 passed).
- Issues opened: issue #5590 (widen `parent_act_id` population across organs), issue #5591 (pass `citing_act_id` from act-producing organs into `POST /temporal-self/now/use`).
- Issues referenced (kept open for post-deploy live verification): issue #5567, issue #5568. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5583
