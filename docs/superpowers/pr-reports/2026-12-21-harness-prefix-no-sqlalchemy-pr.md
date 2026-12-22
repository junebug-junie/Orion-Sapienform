## Why this exists

Every harness turn in the live governor (`orion-athena-harness-governor`) has failed since 2026-12-21 04:29 UTC (19 of 19 turns) with `No module named 'sqlalchemy'`. When prompt assembly renders Orion's "how I show up" note and one-line body pointer (`orion/harness/prefix.py`), it imported those pure string formatters from `orion/self_state/reader.py`, which imported SQLAlchemy at module import time even though `services/orion-harness-governor/requirements.txt` intentionally ships only `psycopg2-binary`.

## The broader arc

This follows the evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, Part 5, Patch 3), which replaces scattered self-definition reads with one shared current-self reader and splits chat showing notes and body pointers cleanly from the core definition.

## What came before

- PR #5577 added the shared current-self reader (`orion/self_state/reader.py`) and wired `format_showing_lines` and `format_body_pointer_line` into `orion/harness/prefix.py`; this pull request decouples those pure formatters from SQLAlchemy so lightweight services can call them.
- PR #5585 added `reaffirmed_at`, `reaffirmed_count`, and `reaffirmed_run_id` to `SelfConceptHistorySQL` after PR #5577 was written; this pull request updates the matching throwaway-Postgres test DDL in `orion/self_state/tests/test_self_state_reader_pg.py` so the `self-state-reader-tests` CI job passes.

## Related tickets

- No open GitHub issue was filed for this live outage yet; the live failure is `orion-athena-harness-governor` raising `ModuleNotFoundError: No module named 'sqlalchemy'` on 19 of 19 turns since 2026-12-21 04:29 UTC at `orion/harness/prefix.py:163` -> `orion/self_state/reader.py:37`.
- `issue #5527` added in-place reaffirmation columns (`reaffirmed_at`, `reaffirmed_count`, `reaffirmed_run_id`) to `self_concept_history`, whose columns are synced into the throwaway-Postgres test DDL here so CI passes.

## What this changes

Once merged and `orion-harness-governor` is rebuilt, prompt compilation in `orion-harness-governor` renders `self:showing:chat` and `self:body` without requiring SQLAlchemy, unblocking live harness turns. Importing `orion.self_state.formatting` no longer loads `orion.self_state.reader`, and importing `orion.self_state.reader` no longer requires SQLAlchemy until a database engine or query actually executes. Live behavior is not yet verified on the running container (`UNVERIFIED` until merged and deployed).

## What this does not do

- Does not install SQLAlchemy in `services/orion-harness-governor/requirements.txt`.
- Does not rebuild or restart `orion-harness-governor` or any other live container (waits for Juniper's merge and deploy approval).
- Does not change prompt wording, self-state query SQL, or caching behavior.

## Summary

- Move the pure formatting helpers (`format_definition_line`, `format_showing_lines`, `format_body_pointer_line`) and their formatting constants/helpers into a zero-dependency module `orion/self_state/formatting.py`.
- Update `orion/self_state/__init__.py` to export formatting helpers eagerly and load `reader`-only exports lazily via `__getattr__`, so importing `orion.self_state.formatting` does not even execute `orion.self_state.reader`.
- Re-export the formatting helpers from `orion/self_state/reader.py` for full backward compatibility and lazy-import `sqlalchemy.create_engine` / `sqlalchemy.text` inside `_shared_engine` and `_query_one`.
- Point `orion/harness/prefix.py` at `orion.self_state.formatting`.
- Add isolated subprocess regression tests in `orion/harness/tests/test_harness_prefix.py` and `orion/self_state/tests/test_self_state_reader.py` that block `sqlalchemy` in `sys.modules` and `sys.meta_path` and verify prompt compilation and all three formatters succeed without loading `orion.self_state.reader` or `sqlalchemy`.
- Sync `DDL` in `orion/self_state/tests/test_self_state_reader_pg.py` with the three `reaffirmed_*` columns added to `SelfConceptHistorySQL` in PR #5585 so `test_self_state_pg_ddl_matches_writer_model.py` passes in CI.

## Outcome moved

Fixes a 100% live outage (19/19 failed turns) in `orion-athena-harness-governor` caused by a missing `sqlalchemy` import during prompt assembly.

## Current architecture

- Service: `orion-harness-governor` (uses `orion/harness/prefix.py`) and shared package `orion/self_state/`
- Entry points: `orion/harness/prefix.py::compile_harness_prefix` -> `_who_you_are_lines`
- Config path: `services/orion-harness-governor/requirements.txt` (intentionally `psycopg2-binary`, no `sqlalchemy`)
- Bus channels: unchanged
- Schema registry entries: unchanged
- Docker compose path: `services/orion-harness-governor/docker-compose.yml`
- Tests: `orion/harness/tests/test_harness_prefix.py`, `orion/self_state/tests/`, `services/orion-harness-governor/tests/`
- Evals: `orion/harness/evals/test_unified_turn_grounding_eval.py`, `orion/harness/evals/test_stance_scope_live_eval.py`
- Current gap: `orion/harness/prefix.py:163` imported from `orion/self_state/reader.py`, whose top-level `from sqlalchemy import create_engine, text` crashed inside `orion-harness-governor`.

## Architecture touched

- `orion/self_state/` package boundary: pure formatters separated into `orion/self_state/formatting.py`; lazy package `__getattr__` for DB-backed reader symbols; lazy `sqlalchemy` import in `reader.py`.
- `orion/harness/prefix.py`: imports pure formatters from `orion.self_state.formatting`.

## Files changed

- `orion/self_state/formatting.py`: new dependency-free module holding `format_definition_line`, `format_showing_lines`, `format_body_pointer_line`, and their constants/helpers.
- `orion/self_state/__init__.py`: eager re-export of formatting symbols; lazy `__getattr__` re-export of reader symbols.
- `orion/self_state/reader.py`: re-export formatters from `orion.self_state.formatting`; lazy-import `create_engine` and `text` from `sqlalchemy` inside `_shared_engine` and `_query_one`.
- `orion/harness/prefix.py`: import `format_body_pointer_line, format_showing_lines` from `orion.self_state.formatting`.
- `orion/harness/tests/test_harness_prefix.py`: add subprocess regression test blocking `sqlalchemy` and verifying `compile_harness_prefix`, `format_showing_lines`, and `format_body_pointer_line`.
- `orion/self_state/tests/test_self_state_reader.py`: add subprocess regression test blocking `sqlalchemy` and verifying `orion.self_state`, `orion.self_state.formatting`, and `orion.self_state.reader` (including `format_definition_line`, `format_showing_lines`, and `format_body_pointer_line`).
- `orion/self_state/tests/test_self_state_reader_pg.py`: sync throwaway-Postgres `DDL` with `reaffirmed_at`, `reaffirmed_count`, `reaffirmed_run_id` from `SelfConceptHistorySQL`.
- `docs/superpowers/pr-reports/2026-12-21-harness-prefix-no-sqlalchemy-pr.md`: this PR report.

## Schema / bus / API changes

- Added: `orion.self_state.formatting` submodule
- Removed: none
- Renamed: none
- Behavior changed: importing `orion.self_state.formatting`, `orion.self_state`, `orion.self_state.reader`, or calling `orion.harness.prefix.compile_harness_prefix` no longer requires `sqlalchemy`.
- Compatibility notes: all previous public and internal re-exports on `orion.self_state` and `orion.self_state.reader` are preserved.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not applicable (no env keys changed)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` ran clean (exits 0)
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/harness/tests/test_harness_prefix.py orion/self_state/tests \
  orion/substrate/tests/test_felt_state_self_definition_lane.py \
  orion/harness/tests/test_harness_runner.py \
  orion/harness/evals/test_unified_turn_grounding_eval.py \
  orion/harness/evals/test_stance_scope_live_eval.py \
  orion/curiosity/tests/test_self_showing.py \
  tests/test_no_personal_terms.py
-> 158 passed, 2 skipped (throwaway Postgres tests skipped locally without ORION_SELF_STATE_TEST_DATABASE_URL)

cd services/orion-harness-governor && pytest tests/ (with HARNESS_FCC_ENV_PATH=/nonexistent for warm-pool wiring)
-> 164 passed

cd services/orion-cortex-exec && pytest tests/test_grounding_capsule_self_definition_provenance.py tests/test_chat_stance_self_definition.py
-> 16 passed

AST + runtime import scan across all runtime modules in orion/harness/ and services/orion-harness-governor/app/ with sqlalchemy blocked
-> 0 remaining sqlalchemy imports

Red-test verification against origin/main with sqlalchemy blocked
-> Failed as expected with ModuleNotFoundError: import of sqlalchemy halted; None in sys.modules
```

## Evals run

```text
pytest orion/harness/evals/test_unified_turn_grounding_eval.py orion/harness/evals/test_stance_scope_live_eval.py
-> passed (included in the 158 passed above)
Note: services/orion-harness-governor has no separate services/orion-harness-governor/evals/ directory; harness evals live under orion/harness/evals/.
```

## Docker/build/smoke checks

```text
# Live governor image against unpatched /app (reproduces live outage):
docker run --rm --entrypoint python3 ... orion-harness-governor-harness-governor -c "... compile_harness_prefix ..."
-> ModuleNotFoundError: No module named 'sqlalchemy'

# Live governor image against this worktree mounted read-only at /work:
docker run --rm --entrypoint python3 --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
  -v /mnt/scripts/Orion-Sapienform-harness-prefix-no-sqlalchemy:/work:ro \
  -w /work -e PYTHONPATH=/work orion-harness-governor-harness-governor -c "... compile_harness_prefix ..."
-> CONTAINER_SMOKE_OK file=/work/orion/harness/prefix.py reader_loaded=False

python3 scripts/rebuild_affected_services.py --paths orion/self_state/formatting.py orion/self_state/reader.py orion/harness/prefix.py --list-only
-> orion-cortex-exec, orion-harness-governor, orion-hub
```

## Review findings fixed

- Finding: Subprocess regression tests did not pass `cwd` or `-P`, so invoking pytest from the primary checkout CWD caused Python to import the primary checkout instead of the worktree under test (Medium).
  - Fix: Added `"-P"` and `cwd=str(repo)` / `cwd=str(REPO)` to `subprocess.run(...)` in both tests.
  - Evidence: Re-ran the full test suite from `/mnt/scripts/Orion-Sapienform` CWD against the worktree; all 158 passed.
- Finding: Importing `orion.self_state.formatting` still executed `orion.self_state.reader` eagerly through `orion/self_state/__init__.py` (Low).
  - Fix: Exported formatting symbols eagerly in `orion/self_state/__init__.py` and loaded reader-only symbols lazily via PEP 562 `__getattr__`, and asserted `"orion.self_state.reader" not in sys.modules` in both subprocess tests and the container smoke.
  - Evidence: `CONTAINER_SMOKE_OK file=/work/orion/harness/prefix.py reader_loaded=False` and 158 passed.
- Finding: `test_self_state_package_and_formatters_import_without_sqlalchemy` did not assert `format_definition_line` (Nit).
  - Fix: Added a `format_definition_line` assertion inside the subprocess check.
  - Evidence: Re-ran `orion/self_state/tests` cleanly.

## Restart required

After Juniper merges and explicitly approves the deploy (from the clean primary `main` checkout):

```bash
ORION_DEPLOY_ASK="Rebuild orion-harness-governor (cuts in-flight turns for ~30s) to fix missing sqlalchemy outage" scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

(A normal approved `git pull` on primary `main` will also rebuild `orion-harness-governor`, `orion-cortex-exec`, and `orion-hub`.)

## Risks / concerns

- Severity: Low
- Concern: `orion-harness-governor` live turn recovery remains `UNVERIFIED` until merged and deployed.
- Mitigation: Verified `compile_harness_prefix` directly inside the live `orion-harness-governor-harness-governor` container image against this worktree before opening the PR; verify real turns immediately after deploy.

## PR link

<pending>
