## Why this exists

PR checks feel slow because almost every job re-downloads Python packages on a fresh GitHub runner. None of the workflows turned on pip caching.

## The broader arc

Design: `docs/superpowers/specs/2026-12-09-ci-pip-cache-composite-design.md`. This is the non-self-hosted CI speed pass (shared composite + pip cache). Self-hosted runners and workflow merging stay out of scope.

## What came before

This is the first change in that arc. Earlier CI hardening (for example GHCR-only service images in `tests/test_ci_service_image_sources.py`) kept jobs from failing on rate limits; it did not speed installs.

## Related tickets

No open ticket filed for this pass. Searched for CI pip cache / slow Actions; none matched.

## What this changes

Coding agents and people get warmer CI installs on the second and later runs of the same dependency set. New workflows are blocked from calling `actions/setup-python` cold.

## What this does not do

It does not add self-hosted runners, merge tiny workflows, or prebake a CI Docker image. The first run after merge can still be cold while the cache fills. Live Orion services are untouched (UNVERIFIED on runtime).

## Summary

- Add `.github/actions/setup-orion-python` with `cache: pip`.
- Migrate 122 `setup-python` uses across 98 workflows to the composite.
- Gate: `tests/test_ci_pip_cache_composite.py`, wired into `orion-static-gates`.
- Keep `scripts/migrate_ci_pip_cache_composite.py` plus migrator unit tests for the rewrite rules.

## Outcome moved

CI Python setup can restore a pip download cache instead of always cold-fetching wheels.

## Current architecture

Every workflow called `actions/setup-python@v5` with no cache, then `pip install` on `ubuntu-latest`.

## Architecture touched

- `.github/actions/setup-orion-python/`
- `.github/workflows/*.yml` (Python setup steps only)
- `tests/test_ci_pip_cache_composite.py`
- `scripts/migrate_ci_pip_cache_composite.py`

## Files changed

- `.github/actions/setup-orion-python/action.yml`: shared setup with pip cache
- `.github/workflows/*.yml`: use the composite + `cache-dependency-path`
- `tests/test_ci_pip_cache_composite.py`: refuse direct setup-python
- `tests/scripts/test_migrate_ci_pip_cache_composite.py`: migrator rules
- `scripts/migrate_ci_pip_cache_composite.py`: bulk rewrite helper
- `docs/superpowers/specs/2026-12-09-ci-pip-cache-composite-design.md`: design
- `docs/superpowers/plans/2026-12-09-ci-pip-cache-composite.md`: plan

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none at runtime
- Compatibility notes: CI-only

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Tests run

```text
pytest tests/test_ci_pip_cache_composite.py tests/scripts/test_migrate_ci_pip_cache_composite.py -q
# 7 passed
python3 scripts/migrate_ci_pip_cache_composite.py --check
# ok: no direct setup-python
```

## Evals run

```text
No eval harness for CI workflow YAML. Gate tests cover the contract.
```

## Review findings fixed

- Finding: multi `-r` on one pip line only keyed the first file
  - Fix: migrator extracts every `-r` after `pip install`; hub full suite keys hub + requirements-dev
  - Evidence: `tests/scripts/test_migrate_ci_pip_cache_composite.py`

## Risks

- Issues opened: none
- Issues closed: none
- First post-merge CI run may still look slow (cache fill)
- Cache keys that fall back to `requirements-dev.txt` for inline `pip install pytest …` jobs are coarser than ideal

## Follow-ups

- Optional later: merge tiny workflows; prebaked CI image; self-hosted runners
- Watch a second CI run for "Cache restored from" on setup-orion-python

## Orion review (PR #4902, thread b8b40cc06d43)

Answered in the session-thread reply. The code change after that review:

- Pull requests restore only. Main saves. A pull_request cache is stuck on `refs/pull/N/merge`.
- Fat wheels (torch, spacy, faster-whisper, transformers, opencv) are `cache: "off"`.
- Cache paths are the files the job installs, with `working-directory` applied. Inline jobs key the workflow file, not `requirements-dev.txt`.
- No prefix restore-key.
- The regex migrator is deleted. `scripts/check_ci_pip_cache.py` parses YAML.
- `prime` failed on `wh_q` in the mind tests. That is issue #4900, not this diff.

## Status

DONE
