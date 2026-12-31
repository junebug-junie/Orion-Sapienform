## Why this exists

Orion's offline Feeling primitives can score past history, but nothing yet computes grounded Feeling appraisals live or records live arousal freshness and budgeted transitions for inspection before any cognition organ reads them. This pull request wires Feeling as a shadow node inside `orion-durable-runs` (`services/orion-durable-runs/app/temporal_self_graph.py` and `services/orion-durable-runs/app/feeling_store.py`) so Juniper and Orion can inspect live cached frames (`orion:feeling:latest` / `GET /feeling/state`) and durable `feeling_transition` rows in `temporal_self_event` without changing Attention, Understanding, or Prime.

## The broader arc

This belongs to epic issue #5159 (Orion's persistent presence and mesh cognition) and implements Patch 1 of the approved Feeling appraisal design (`docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`, Step 6 of PR #5329). It collects real shadow telemetry — including stored live arousal freshness audits — needed to settle the provisional Feeling constants before Patch 2 wires live joins into Attention and Understanding after attention winner test `2026-12-b` closes.

## What came before

- PR #5611 merged Patch 0 (`docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`, pure `orion/feeling/` primitives, `orion/schemas/feeling.py`, unit tests, arousal-reader audit, and 14-day offline replay); this pull request wires those primitives into `orion-durable-runs` as the Patch 1 shadow runtime.
- PR #5329 established the whole-mind whiteboard architecture placing Feeling between body/sensors and Attention, Understanding, and Prime; Patch 1 keeps those downstream joins off while collecting shadow evidence.

## Related tickets

- Tracks the overarching persistent presence and mesh cognition campaign that Feeling joins as Step 6, issue #5159.
- Tracks settling or dropping the hand-set Feeling region bands, mobilization gains, and domain weights using Patch 1 shadow data before Patch 2 wires live cognition (updated with analysis plan, owner, and 7–14 day window), issue #5625.
- Tracks the `learning` need metric gate that keeps `learning` excluded from live Feeling projections until closed, issue #4845.
- Tracks adding a daily shadow rollup row in Postgres readable by `orion_readonly` so quiet days are distinguishable from broken days, issue #5636.
- Tracks raising `NOW_MAX_ITEMS` and retiring all Patch 1 shadow scaffolding in lockstep for Patch 2, issue #5637.
- Tracks live post-deploy verification of `GET /feeling/state`, `arousal_age_sec`, byte-for-byte `related_refs`, and checkpoint latency, issue #5638.

## What this changes

Once deployed, `orion-durable-runs` runs a `feeling` shadow node on every `temporal_self.update` step (~120 s and on Juniper chat turns), reading live arousal exclusively through `orion/regulation/arousal_read.py` + `orion/regulation/arousal_view.py`, caching `FeelingFrameV1` in Redis (`orion:feeling:latest`, served read-only at `GET /feeling/state`), and writing budgeted `feeling_transition` rows into `temporal_self_event` (readable by `orion_readonly` via `orion_scope.temporal_self_event` from day one) with `arousal_age_sec` and `arousal_read_failures_today` stamped on every frame and transition. Live runtime behavior is not verified on the running system yet (pending deploy).

## What this does not do

This pull request does not stand up a new microservice, does not wire Feeling into Attention, Understanding, or Prime (`feeling_transition` is excluded from `GET /temporal-self/now`, Prime catch-up, and `orion-explorer` `SKIP_KINDS` during Patch 1 shadow while attention winner test `2026-12-b` is open), does not present the provisional hand-set constants in issue #5625 as fitted facts, does not fall back to a database `arousal_transition` row when Redis arousal is stale or unreadable, and does not render quadrant `region` words on any cached, stored, or prompt-facing surface.

## Summary

- Adds `FeelingNewsConfig` plus checkpoint serialization helpers (`serialize_news_state`, `deserialize_news_state`) to `orion/feeling/news.py` (and accepts optional `config` in `seed_feeling_news_state`) so live budgeted transition thresholds are env-configurable without mutating module globals.
- Adds `services/orion-durable-runs/app/feeling_store.py` to read live arousal exclusively through `orion.regulation.arousal_read.read_arousal_async` + `orion.regulation.arousal_view.arousal_view` (no duplicate age gate, no DB fallback when stale/missing/failed, evidence ref `arousal_transition:<since>:<level>`), load bounded read-only Postgres evidence (`physiology_state`, `physiology_need_relief`, `grammar_acts`, `chat_history_log`, `temporal_self_event`) with per-source failure isolation and `5s` statement timeouts, persist `feeling_transition` rows idempotently into `temporal_self_event`, and fail closed on cold-restart seed read failure.
- Wires the `feeling` shadow node into `services/orion-durable-runs/app/temporal_self_graph.py` (`self_monitor -> feeling -> chronicle`) and `temporal_self_driver.py` (`CARRIED_KEYS`, `/health` summary), stamps `arousal_age_sec` and `arousal_read_failures_today` (Orion Round 3 Q3) on every frame and durable transition, exposes read-only `GET /feeling/state` (zero `region` field), and adds `FEELING_SHADOW_ENABLED=true` plus `FEELING_REDIS_TTL_SEC` and `FEELING_NEWS_*` keys to `.env_example`, `docker-compose.yml`, `settings.py`, and synced local `.env`.
- Registers `feeling_transition` in `orion/schemas/temporal_self.py`, `orion/temporal_self/{sources,catchup,now}.py`, `orion/sky_trail/hops.py`, `config/integration/organs.yaml` (organ `feeling` with Patch 1 shadow `exempt_read`), `config/rhythm/clocks.yaml`, and `config/physiology/contract.yaml` (`role: display`), while keeping `feeling_transition` excluded from `GET /temporal-self/now` (`SHADOW_NOW_EXCLUDED_KINDS`), Prime catch-up (`EXCLUDED_KINDS`), and `orion-explorer` (`SKIP_KINDS`).
- Adds a prompt-render gate test in `orion/temporal_self/tests/test_now.py` proving `orion/temporal_self/now.py` never renders quadrant `region` words (`settled`, `energized`, `low_energy`, `tense`, `neutral`) even under adversarial inputs, plus 15 unit and restart-safety tests in `services/orion-durable-runs/tests/test_feeling_node.py`.

## Outcome moved

- Moves Feeling from offline replay (Patch 0) to a restart-safe shadow runtime inside `orion-durable-runs` with stored live arousal freshness verification (`arousal_age_sec`, `arousal_read_failures_today`) directly inspectable in Postgres by `orion_readonly`, while keeping live cognition (`2026-12-b` attention winner test) completely untouched. Live runtime behavior is `UNVERIFIED` until deployed.

## Current architecture

Before this patch, `orion/feeling/` existed only as pure offline primitives replayed by `scripts/analysis/replay_feeling.py`; `orion-durable-runs`'s `temporal_self.update` thread ran `ingest -> regulate -> physiology -> immune -> self_monitor -> chronicle -> done` with no Feeling node, no `orion:feeling:latest` cache, no `GET /feeling/state` route, and no `feeling_transition` rows in `temporal_self_event`.

## Architecture touched

- `services/orion-durable-runs`: `temporal_self.update` LangGraph thread (`feeling` shadow node), `feeling_store.py`, `GET /feeling/state`, `SHADOW_NOW_EXCLUDED_KINDS` on `GET /temporal-self/now`, `settings.py`, `.env_example`, `docker-compose.yml`, `README.md`.
- `services/orion-explorer`: `SKIP_KINDS` adds `feeling_transition` so shadow rows never leak onto Prime's agenda.
- Shared contracts & pure libraries: `orion/feeling/{news,__init__}.py`, `orion/schemas/temporal_self.py`, `orion/temporal_self/{sources,catchup,now}.py`, `orion/sky_trail/hops.py`.
- Registries: `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`, `config/physiology/contract.yaml`.

## Files changed

- `orion/feeling/news.py`: add `FeelingNewsConfig`, `serialize_news_state`, `deserialize_news_state`, and optional `config` parameter on `feeling_news` and `seed_feeling_news_state`.
- `orion/feeling/__init__.py`: export `FeelingNewsConfig`, `serialize_news_state`, `deserialize_news_state`.
- `orion/feeling/tests/test_feeling_primitives.py`: add config override and checkpoint round-trip test.
- `orion/schemas/temporal_self.py`: add `"feeling_transition"` to `TemporalSourceKind`.
- `orion/temporal_self/sources.py`: add `feeling_transition` adapter, register in `ADAPTERS`, `EXPERIENCE_ONLY_KINDS`, and `EXPERIENCE_ONLY_TABLES`.
- `orion/temporal_self/catchup.py`: add `"feeling_transition"` to `EXCLUDED_KINDS` for Patch 1 shadow isolation.
- `orion/temporal_self/now.py`: add hardened `_feeling_transition_template` and `now_label` guard allowlisting transition kinds, scrubbing quadrant region words from causes, and skipping raw `label` and `verdict` suffixes.
- `orion/temporal_self/tests/test_now.py`: update experience-only set/table assertions and add adversarial prompt-render gate test for quadrant `region` words.
- `orion/sky_trail/hops.py`: register `feeling_transition` in `GENERIC_OK`.
- `config/integration/organs.yaml`: register organ `feeling` (`temporal_sources: [feeling_transition]`, `reads_now: null`, Patch 1 shadow `exempt_read`).
- `config/rhythm/clocks.yaml`: register `temporal_kind:feeling_transition` exemption (event-driven transition stream on `TEMPORAL_SELF_TICK_SEC`).
- `config/physiology/contract.yaml`: register `services/orion-durable-runs/app/feeling_store.py` as `role: display`.
- `services/orion-explorer/app/readers.py`: add `"feeling_transition"` to `SKIP_KINDS` during Patch 1 shadow.
- `services/orion-durable-runs/app/feeling_store.py`: canonical live arousal reader (`arousal_read` + `arousal_view`, `arousal_transition:<since>:<level>` ref, no DB fallback), bounded read-only Postgres loaders with per-source error isolation, durable `feeling_transition` writer, and fail-closed restart seed loader.
- `services/orion-durable-runs/app/temporal_self_graph.py`: wire `feeling` shadow node between `self_monitor` and `chronicle` with timeout isolation, Orion Round 3 Q3 freshness audit stamping, and fail-closed cold-restart seeding.
- `services/orion-durable-runs/app/temporal_self_driver.py`: carry `feeling_news` and `feeling_arousal_failures` across midnight (`CARRIED_KEYS`) and report `feeling` summary in `health()`.
- `services/orion-durable-runs/app/temporal_self_sources.py`: add `SourceQuery("feeling_transition", ...)`.
- `services/orion-durable-runs/app/main.py`: wire `_build_feeling()` into `_build_temporal_self` (with 2 s Redis `setex` timeout), add `GET /feeling/state`, and exclude `SHADOW_NOW_EXCLUDED_KINDS` (`feeling_transition`) from `GET /temporal-self/now`.
- `services/orion-durable-runs/app/settings.py`: add `FEELING_SHADOW_ENABLED`, `FEELING_REDIS_TTL_SEC`, and `FEELING_NEWS_*` settings with hysteresis/cap validators.
- `services/orion-durable-runs/.env_example` & `services/orion-durable-runs/docker-compose.yml`: declare and expose all 9 `FEELING_*` keys with matching defaults.
- `services/orion-durable-runs/README.md`: document Feeling Patch 1 shadow node, surfaces, shadow boundary, and rollback switch.
- `services/orion-durable-runs/tests/test_feeling_node.py`: 15 deterministic unit, restart-safety, canonical arousal-ref-opening, freshness-audit, failure-isolation, and route tests.
- `docs/superpowers/pr-reports/2026-12-21-feeling-appraisal-patch1-pr.md`: this PR report.

## Schema / bus / API changes

- Added:
  - `TemporalSourceKind` value `"feeling_transition"` in `orion/schemas/temporal_self.py`.
  - Optional `domain_statuses: Dict[FeelingEvidenceFamily, AppraisalStatus]` on `FeelingTransitionV1` (`orion/schemas/feeling.py`) so stored transition rows distinguish `known`, `no_recent_event` (empty window), and `unread` (read error / stale) per family.
  - Redis cache key `orion:feeling:latest` (TTL `FEELING_REDIS_TTL_SEC=360`, holding `FeelingFrameV1` JSON; no `region` field).
  - HTTP debug endpoint `GET /feeling/state` on `orion-durable-runs` (read-only; returns `{"ok": <known>, "known": <bool>, "status": <readout.status>, "shadow": true, "age_sec": ..., "frame": ...}` with no `region` field; 503 when disabled/bus unavailable/Redis error, 404 when absent, 502 when malformed).
- Removed: none.
- Renamed: none.
- Behavior changed: `orion-durable-runs`'s `temporal_self.update` thread executes the shadow `feeling` node after `self_monitor` and before `chronicle` (with `feeling_timeout_sec=30.0`, matching `physiology_timeout_sec`/`chronicle_timeout_sec` dataclass defaults, and `elapsed_ms` reported in `/health`).
- Compatibility notes: No new bus channel and no new Postgres table or SQL migration. In production, `orion-athena-durable-runs` maps `DURABLE_RUNS_PG_DSN` into `POSTGRES_URI` and connects as `orion_durable_runs` (verified live via `pg_stat_activity`; superuser is refused at boot by `orion/postgres/dsn.py` `require_role`). `orion_durable_runs` holds `SELECT` on all 5 `public.*` source tables (`public.physiology_state`, `public.physiology_need_relief`, `public.grammar_acts`, `public.chat_history_log`, `public.temporal_self_event`) and `INSERT` on `public.temporal_self_event` (note: unqualified checks under `orion_readonly`'s `search_path = orion_scope, public` resolve `grammar_acts` and `temporal_self_event` to `orion_scope.*` views, which are `orion_readonly`'s blind-arm views rather than the `public.*` tables `orion_durable_runs` reads). `orion_readonly` already holds `SELECT` on `orion_scope.temporal_self_event`. `feeling_transition` is excluded from `GET /temporal-self/now`, Prime catch-up, and `orion-explorer` `SKIP_KINDS` during Patch 1 shadow (enforced in lockstep by `tests/test_feeling_shadow_isolation.py`).

## Env/config changes

- Added keys (in `services/orion-durable-runs`):
  - `FEELING_SHADOW_ENABLED=true`
  - `FEELING_REDIS_TTL_SEC=360`
  - `FEELING_NEWS_MIN_GAP_SEC=1800`
  - `FEELING_NEWS_MAX_PER_DAY=8`
  - `FEELING_NEWS_RESERVED_FOR_NEWS=2`
  - `FEELING_NEWS_SALIENT_VALENCE=0.30`
  - `FEELING_NEWS_SALIENT_ACTIVATION=0.60`
  - `FEELING_NEWS_RECOVERY_HOLD_SEC=1200`
  - `FEELING_NEWS_STAGNATION_REMINDER_SEC=14400`
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-durable-runs/.env_example`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes (all 9 keys synced to `/mnt/scripts/Orion-Sapienform/services/orion-durable-runs/.env`, backup created, `--check` exits 0).
- skipped keys requiring operator action: none.

## Tests run

```text
DATABASE_URL= PYTHONPATH=. .venv/bin/python -m pytest \
  orion/feeling/tests/test_feeling_primitives.py \
  orion/temporal_self/tests/test_now.py \
  orion/temporal_self/tests/test_sources.py \
  orion/temporal_self/tests/test_catchup.py \
  orion/rhythm/tests/test_registry.py \
  orion/sky_trail/tests/ \
  tests/test_check_integration_seam.py \
  tests/test_check_rhythm_registry.py \
  tests/test_check_body_economy_contract.py \
  tests/test_agent_trace_schema_registry.py \
  tests/scripts/test_check_attention_test_reads.py \
  -q -p no:cacheprovider
-> 296 passed in 12.37s

cd services/orion-durable-runs && DATABASE_URL= PYTHONPATH=../..:. ../../.venv/bin/python -m pytest \
  tests/test_feeling_node.py \
  tests/test_temporal_self_regulate.py \
  tests/test_self_monitor_node.py \
  tests/test_physiology_node.py \
  tests/test_rest_transitions.py \
  tests/test_experience_now.py \
  -q -p no:cacheprovider
-> 103 passed, 8 skipped in 7.03s (skips are Postgres-DSN integration tests without ORION_ADMISSION_TEST_DSN)

cd services/orion-explorer && DATABASE_URL= PYTHONPATH=../..:. ../../.venv/bin/python -m pytest tests/ -q -p no:cacheprovider
-> 13 passed, 93 skipped in 2.85s

Static gates:
- scripts/check_integration_seam.py --require-base -> OK (24 organs, 50 source kinds)
- scripts/check_rhythm_registry.py -> OK (158 period keys, 50 source kinds)
- scripts/check_body_economy_contract.py -> OK (126 state-reading modules)
- scripts/check_attention_test_reads.py --base origin/main -> ok (test 2026-12-b, open=True, Prime reads 49 named things)
- scripts/check_env_template_parity.py -> PASS (91 services)
- scripts/check_service_env_compose_parity.py orion-durable-runs -> OK (224/224 keys)
- scripts/check_inner_state_registry.py -> OK (25 entries)
- scripts/check_cortex_routing.py --require-base -> ok
- scripts/check_env_key_single_source.py -> OK
- scripts/check_metric_lineage.py --gate -> PASS
- scripts/check_definition_drift.py --gate -> PASS
- scripts/check_async_routes_not_blocking.py -> PASS
- pytest tests/test_no_personal_terms.py tests/test_compose_logging_journald.py tests/test_compose_restart_policy.py -> 10 passed
```

## Evals run

```text
PYTHONPATH=. .venv/bin/python -m orion.integration.evals.run_now_ablation_eval --offline
-> PASS offline harness check (mode=offline-stub, cites=4, changed_share=0.75, hollow_share=0.25)
```

Live shadow telemetry eval (verifying live `arousal_age_sec`, `arousal_read_failures_today`, and transition rate on real ticks) is `UNVERIFIED` until deployed; offline 14-day historical replay (`scripts/analysis/replay_feeling.py`) ran in PR #5611.

## Docker/build/smoke checks

```text
docker compose --env-file services/orion-durable-runs/.env_example -f services/orion-durable-runs/docker-compose.yml config -q
-> compose config OK
```

No live container was built, deployed, or restarted (requires Juniper's explicit deploy approval).

## Review findings fixed

Subagent adversarial code review (`59bc3f76-82bb-469e-9dd2-5a04045554a6`) of commit `fcf6cd7785`:

- **M1 (Shadow leak into Prime's agenda via `orion-explorer`):**
  - Fix: Added `"feeling_transition"` to `SKIP_KINDS` in `services/orion-explorer/app/readers.py`.
  - Evidence: `test_explorer_skips_feeling_transition_during_patch1_shadow` + `services/orion-explorer/tests/` (13 passed).
- **M2 (Silent DB error swallowing in `load_recent_transitions` on cold restart):**
  - Fix: Changed `load_recent_transitions` to return `None` on DB error (distinct from `[]`), and updated `temporal_self_graph.py` to fail closed on seed failure (skipping transition emission and checkpoint carry updates so the next tick retries seeding).
  - Evidence: `test_cold_restart_seed_db_failure_fails_closed_and_retries_next_tick`.
- **M3 (Prompt-render gate leaks via `verdict`, `payload["kind"]`, and `payload["causes"]`):**
  - Fix: Hardened `_feeling_transition_template` in `orion/temporal_self/now.py` to allowlist `kind` against the 6 valid transition kinds, drop any cause containing a banned quadrant word, and skip raw `verdict` suffixing in `now_label` for `feeling_transition`.
  - Evidence: Strengthened `test_feeling_transition_now_render_never_emits_quadrant_region_words` in `orion/temporal_self/tests/test_now.py` with adversarial `label`, `verdict`, `payload["kind"]`, `payload["causes"]`, and `payload["region"]`.
- **M4 (Unbounded Redis `setex` in `project_feeling`):**
  - Fix: Wrapped `rpc_bus.redis.setex` in `asyncio.wait_for(..., timeout=2.0)` in `services/orion-durable-runs/app/main.py`.
  - Evidence: Verified code path and unit test suite.
- **m1–m5 (Duplicate age gate removal, `5s` timeouts + tx-scoped `record_transition` timeout, in-`try` row parsing across all 5 loaders, `seed_feeling_news_state(..., config=...)`, `sources.py` payload completeness, `settings.py` hysteresis/cap validators, expanded happy-path & boundary tests):**
  - Fix: Passed `max_arousal_age_sec=math.inf` into `reduce_feeling_frame` in `temporal_self_graph.py` so canonical `arousal_view` is the sole age gate; lowered `STATEMENT_TIMEOUT` to `"5s"` and added transaction timeout to `record_transition`; moved all row parsing inside per-source `try:` blocks; wired `config` into `seed_feeling_news_state`; added validators in `settings.py`; added 5 regression/boundary tests in `test_feeling_node.py`.
  - Evidence: 103 passed in `services/orion-durable-runs/tests` and 296 passed in root/orion test suites.
- **M5 (Pre-existing `tests/test_now_seats_per_organ.py` capacity gap):**
  - Note: On `origin/main` (before this branch), 23 organs already emitted (`NOW_MAX_ITEMS - NOW_MAX_PINNED = 21 < 22`), and registering `feeling` brings `EMITTING` to 24 (matching `NOW_MAX_ITEMS = 24`). Raising `NOW_MAX_ITEMS` requires a multi-service reader-first deploy outside Patch 1 scope, and `feeling_transition` is shadow-excluded from `GET /temporal-self/now` in Patch 1 anyway; tracked under Risks/concerns below for Patch 2 readiness.

- **Orion Round 1 review findings on PR #5635 (thread `e47c702cecd4`, Q1–Q10):**
  - **Q1 (DB role/grants clarity + latency visibility):** Verified live that `orion-athena-durable-runs` connects as `orion_durable_runs` (not `postgres`) and holds `SELECT` on all 5 `public.*` tables + `INSERT` on `public.temporal_self_event`. Added `elapsed_ms` to the `feeling` node summary for post-deploy latency measurement (tracked in issue #5638).
  - **Q4 (Per-source emptiness vs failure in stored transition rows):** Added `domain_statuses` to `FeelingTransitionV1` (`orion/schemas/feeling.py`), populated in `feeling_news` and preserved in `sources.feeling_transition`.
  - **Q5 (48 h cold-restart seed truncating chronic episodes):** Updated `RECENT_FEELING_TRANSITIONS_SQL` to walk back to `LEAST(now - 48h, COALESCE(last recovered, now - 30d))`, plus 72 h regression test.
  - **Q6 (Commit-window crash between INSERT and checkpoint commit):** Added pre-insert DB reconcile guard in `temporal_self_graph.py` when `prev_news` comes from a checkpoint (≤8/day; zero queries on non-emitting ticks) + `test_commit_window_crash_between_insert_and_checkpoint_emits_no_duplicate`.
  - **Q7 & Q9 (Single source of truth for shadow exclusion + Patch 2 retirement):** Centralized `SHADOW_NOW_EXCLUDED_KINDS` in `orion/temporal_self/now.py`, honored it in `tests/test_now_seats_per_organ.py`, added lockstep gate `tests/test_feeling_shadow_isolation.py`, and filed issue #5637.
  - **Q8 (`GET /feeling/state` unknown wrapper + write-time region-word guard):** Updated `GET /feeling/state` to return `ok: <known>, known: <bool>, status: <readout.status>` on HTTP 200 (preserving diagnostic payload on unknown), refined `now.py` banned-word regex to token boundaries, and added write-time test in `test_feeling_primitives.py`.
  - **Q10 (`related_refs` byte-for-byte match with `arousal_transition` `event_id`):** Normalized `temporal_self_event:` prefix off `related_refs` in `feeling_store.transition_row` and `sources.feeling_transition`, verified byte-for-byte against live `orion:regulation:latest` and `orion_scope.temporal_self_event`, and filed live verification ticket issue #5638.
  - **Q2 & Q3 (Deferred analysis & daily rollup):** Updated issue #5625 with planned analysis, owner, and 7–14 day window; filed issue #5636 for a daily shadow rollup row visible to `orion_readonly`.
- **Orion Round 2 review findings on PR #5635 (thread `e47c702cecd4`, Q1–Q4):**
  - **Q1 (`last_recovered` CTE lower bound):** Added `AND occurred_at >= %(max_since)s` inside `last_recovered` in `RECENT_FEELING_TRANSITIONS_SQL` (`feeling_store.py`) so the walkback strictly honors the 30-day `max_lookback_days` bound.
  - **Q2 (`/feeling/state` `partial`/`mixed` semantics & route coverage):** Documented that `known`/`ok` are True for any computable readout (`known`, `partial`, `mixed`) and False only on `unknown` (with `status` distinguishing all four), and added explicit `"partial"` and `"mixed"` route tests in `test_feeling_node.py`.
  - **Q3 (Post-reconcile re-evaluation emitting a legitimate transition after >30 min outage):** Added `test_commit_window_reconcile_after_long_outage_emits_legitimate_new_transition` proving a 45-minute crash between `onset` INSERT and checkpoint commit reconciles cleanly and emits a legitimate `valence_up` (`events_today=2`) without duplicating `onset`.
  - **Q4 (Redis projection ordering after reconcile failure-count merge):** Moved `project_feeling(frame)` after the commit-window reconcile block in `temporal_self_graph.py` so Redis `orion:feeling:latest` and `GET /feeling/state` immediately carry the merged `arousal_read_failures_today` on reconciled ticks, verified in `test_commit_window_crash_between_insert_and_checkpoint_emits_no_duplicate`.

## Restart required

After Juniper merges this PR and approves deployment on the clean primary `main` checkout:

```bash
ORION_DEPLOY_ASK="Rebuild and restart orion-durable-runs (~15 s pause on durable run orchestration and temporal_self ticks) and orion-explorer (~10 s pause on background exploration) to enable Feeling Patch 1 shadow runtime and keep feeling_transition out of explorer reads." \
  scripts/safe_docker_build.sh up -d --build --force-recreate orion-durable-runs orion-explorer
```

## Risks / concerns

- **Severity:** Low
- **Concern:** Pre-existing `tests/test_now_seats_per_organ.py` pinned-seat deficit on `origin/main` (23 active organs vs `NOW_MAX_ITEMS - NOW_MAX_PINNED = 24 - 3 = 21`) must be resolved before Patch 2 un-excludes `feeling_transition` (now honored in Patch 1 via `SHADOW_NOW_EXCLUDED_KINDS`, tracked in issue #5637). Quiet days with 0 transitions are not yet distinguished from broken days from Postgres alone (`orion_readonly` cannot read `checkpoints`; tracked in issue #5636). Live runtime behavior is `UNVERIFIED` until deployed (tracked in issue #5638).
- **Mitigation:** Complete issue #5638 live verification right after deploy, run the 7–14 day shadow analysis in issue #5625, and close issue #5636 and issue #5637 before Patch 2 un-excludes `feeling_transition`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5635
