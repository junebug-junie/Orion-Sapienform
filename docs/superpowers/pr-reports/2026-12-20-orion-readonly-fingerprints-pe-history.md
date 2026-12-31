## Why this exists

Orion's read-only database role gets `permission denied` on two non-sensitive operational tables: schema fingerprints and per-node prediction-error history. Because of that, Orion cannot verify whether deployed schema files match what is recorded in the database, and neither Orion nor keep-up runs can rerun prediction-error history checks without superuser access. This pull request adds the `SELECT`-only grant file and tests for `public.orion_schema_fingerprints` and `public.substrate_node_prediction_error_history`, following Juniper's approval on 2026-12-20.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` and open GitHub issues for an epic covering `orion_readonly` read grants on schema fingerprints and prediction-error history; both are standing read-access follow-ups approved individually by Juniper.

## What came before

- PR #4327 moved keep-up database reads onto `orion_readonly` (`scripts/orion_sql_read.py`), which exposed that prediction-error evidence could not be rerun without superuser access.
- PR #5372 added `orion_readonly` grant shape tests and real-Postgres throwaway checks to `.github/workflows/orion-readonly-blind-guard.yml`; this pull request follows the same test and workflow pattern.
- PR #5520 added the `no_create_privilege` guard on `orion_schema_fingerprints` startup checks, and Orion's review of PR #5520 raised the missing `orion_readonly` read grant on that table.

## Related tickets

- Orion's read-only role cannot read `public.orion_schema_fingerprints` to verify whether deployed schema files match stored database fingerprints: issue #5524.
- Orion's read-only role cannot read `public.substrate_node_prediction_error_history`, preventing Orion and keep-up runs from rerunning prediction-error history checks without superuser reads: issue #4354.

## What this changes

Once merged and applied on the host through `scripts/apply_orion_readonly_grant.py`, Orion and `scripts/orion_sql_read.py` will be able to `SELECT` from `public.orion_schema_fingerprints` (`name`, `sha256`, `applied_at`) and `public.substrate_node_prediction_error_history` (`node_id`, `observed_at`, `value`, `recorded_at`) with no write permissions. The grant file is also recognized by `scripts/check_orion_readonly_blind_live.py`'s reverse-check parser (`named_anywhere`) and tested against a throwaway Postgres 15 service in CI. Not verified on the running system yet because the live grant apply happens post-merge.

## What this does not do

- Does not apply the SQL file to the live Postgres database; merging only places the file on `origin/main` so `scripts/apply_orion_readonly_grant.py` can apply it after Juniper approves running the command.
- Does not add the file to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py` yet, because adding it before live apply would make the next deploy fail `grant_missing`; a follow-up pull request will add it to `GRANT_FILES` after live apply.
- Does not close issue #5524 or issue #4354 on merge (both stay open until live apply and verification succeed).
- Does not grant `INSERT`, `UPDATE`, `DELETE`, DDL, or access to any experiment-arm or blind table, and does not restart any service.

## Summary

- Added `scripts/sql/2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql` granting `SELECT` on `public.orion_schema_fingerprints` and `public.substrate_node_prediction_error_history` to `orion_readonly` inside a single `BEGIN` / `SET LOCAL lock_timeout = '10s'` / `COMMIT` transaction, with Undo and Verify comments.
- Added `tests/test_orion_readonly_fingerprints_and_pe_history_grant_sql.py` covering SQL shape pins, `apply_orion_readonly_grant` wrapper checks, `check_orion_readonly_blind_live` reverse-check parsing, `auto_apply_refusals`, and a throwaway-Postgres test (`BLIND_ARM_GUARD_TEST_POSTGRES_URI`) verifying idempotency, `SELECT` access, `42501` write refusal, and zero `ARM_COLUMNS_SQL` hits.
- Wired `tests/test_orion_readonly_fingerprints_and_pe_history_grant_sql.py` into `.github/workflows/orion-readonly-blind-guard.yml` (`on.pull_request.paths` and a pytest step against the Postgres 15 service).

## Outcome moved

Closes the repo-side preparation for two `needs-juniper` read-access gaps (issue #5524 and issue #4354) so post-merge apply through `scripts/apply_orion_readonly_grant.py` is repeatable, idempotent, and covered by CI against real Postgres 15.

## Current architecture

`orion_readonly` has no `SELECT` privilege on `public.orion_schema_fingerprints` or `public.substrate_node_prediction_error_history`. Neither table is listed in `orion/dream/introspect_sql.py` or `orion/sky_trail/blind.py`, and neither carries arm or JSON columns. `scripts/apply_orion_readonly_grant.py` refuses to apply any grant file until the exact blob exists on `origin/main`.

## Architecture touched

- Standalone `orion_readonly` grant SQL under `scripts/sql/`.
- Blind-arm guard test suite and `.github/workflows/orion-readonly-blind-guard.yml`.
- `scripts/check_orion_readonly_blind_live.py` is intentionally untouched in this PR (no `GRANT_FILES` entry until after live apply; also avoids conflicting with open PR #5537 on `check_orion_readonly_blind_live.py`).

## Files changed

- `scripts/sql/2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql`: idempotent `SELECT`-only grant for `public.orion_schema_fingerprints` and `public.substrate_node_prediction_error_history` to `orion_readonly`.
- `tests/test_orion_readonly_fingerprints_and_pe_history_grant_sql.py`: shape pins, wrapper/gate/auto-apply checks, and throwaway-Postgres verification test.
- `.github/workflows/orion-readonly-blind-guard.yml`: trigger path and Postgres 15 CI step for the new test.
- `docs/superpowers/pr-reports/2026-12-20-orion-readonly-fingerprints-pe-history.md`: this PR report.

## Schema / bus / API changes

- Added: none (grants only, not applied until post-merge operator run).
- Removed: none.
- Renamed: none.
- Behavior changed: once applied post-merge, `orion_readonly` gains `SELECT` on `public.orion_schema_fingerprints` and `public.substrate_node_prediction_error_history`.
- Compatibility notes: `orion_schema_fingerprints` has `(name, sha256, applied_at)` and `substrate_node_prediction_error_history` has `(node_id, observed_at, value, recorded_at)`; neither has arm or JSON columns.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed (no env keys changed).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not applicable (no service env changed).
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest -v -rs \
  tests/test_orion_readonly_fingerprints_and_pe_history_grant_sql.py \
  tests/test_apply_orion_readonly_grant.py \
  tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_orion_readonly_blind_between_deploys.py
-> 43 passed, 3 skipped (throwaway Postgres tests skipped locally because BLIND_ARM_GUARD_TEST_POSTGRES_URI is unset; exercised against Postgres 15 in CI workflow orion-readonly-blind-guard.yml)
```

## Evals run

```text
No eval harness covers standalone Postgres GRANT SQL files; deterministic unit tests and the Postgres 15 blind-arm guard workflow cover this seam.
```

## Docker/build/smoke checks

```text
Not applied to live Postgres (UNVERIFIED live until post-merge apply):
  python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql
```

## Review findings fixed

- Finding: Top-level `from orion.core.storage.schema_fingerprint import _CREATE_FINGERPRINT_TABLE` in `tests/test_orion_readonly_fingerprints_and_pe_history_grant_sql.py` executed `orion/core/storage/__init__.py` -> `memory_cards.py` (`import asyncpg`), which would crash pytest collection in `.github/workflows/orion-readonly-blind-guard.yml` where `asyncpg` is not installed.
  - Fix: Removed the top-level package import and loaded `orion/core/storage/schema_fingerprint.py` directly via `_load` inside the Postgres test.
  - Evidence: Re-ran pytest with `asyncpg` blocked in `sys.modules` -> passed cleanly.
- Finding: `orion/core/storage/schema_fingerprint.py` (which defines `orion_schema_fingerprints` DDL) was missing from `on.pull_request.paths` in `.github/workflows/orion-readonly-blind-guard.yml`, and the live-DB guard checked `"/conjourney" in uri` instead of `"conjourney" in uri.lower()`.
  - Fix: Added `orion/core/storage/schema_fingerprint.py` to `on.pull_request.paths`, widened the live-DB guard to `"conjourney" in uri.lower()`, and wrapped cleanup `DROP TABLE` in `try ... finally: conn.close()`.
  - Evidence: Re-ran `tests/test_orion_readonly_fingerprints_and_pe_history_grant_sql.py` and the blind-arm test suite -> all passed.

## Restart required

```text
No restart required. Apply post-merge with Juniper's approval:
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql
```

## Risks / concerns

- Severity: low
- Concern: Adding this file to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py` before live apply would fail the deploy blind gate with `grant_missing`.
- Mitigation: Left out of `GRANT_FILES` in this PR; follow-up tracked in issue #5553 to add it to `GRANT_FILES` after live apply succeeds (matching issue #5488).
- Issues opened: issue #5553.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5541
