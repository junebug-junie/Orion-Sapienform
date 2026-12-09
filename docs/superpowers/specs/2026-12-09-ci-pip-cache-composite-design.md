# CI pip cache composite (no self-hosted runners)

**Date:** 2026-12-09  
**Status:** approved for implementation  
**Scope:** GitHub Actions workflows only

## Problem

Orion CI runs ~100 workflows on GitHub-hosted `ubuntu-latest`. None of them set `cache: pip` on `actions/setup-python`. Almost every job cold-installs packages on every run. Queue wait plus install time is what makes PR checks feel slow. Self-hosted runners are out of scope for this pass.

## Decision

Add a local composite action that wraps `actions/setup-python@v5` with pip caching, migrate every workflow that calls `setup-python` to use it, and add a gate test so new workflows cannot silently go cold again.

## Composite contract

Path: `.github/actions/setup-orion-python/action.yml`

| Input | Default | Meaning |
|---|---|---|
| `python-version` | `3.12` | Passed through to setup-python |
| `cache-dependency-path` | `requirements-dev.txt` | Files whose hash keys the pip download cache |

Steps inside the composite:

1. `actions/setup-python@v5` with `cache: pip` and the inputs above.

Checkout stays in each workflow. Some jobs need `fetch-depth: 0` or special permissions; the composite must not own checkout.

Existing `pip install …` steps stay unchanged. The cache stores pip’s download cache (`~/.cache/pip`), not site-packages. Install still runs; downloads are mostly restored.

## Workflow migration

Every `uses: actions/setup-python@vN` in `.github/workflows/*.yml` becomes:

```yaml
- uses: ./.github/actions/setup-orion-python
  with:
    python-version: "<same as before>"
    cache-dependency-path: |
      <requirement files this job installs from>
```

`cache-dependency-path` is inferred from that job’s `pip install -r …` lines. Jobs with no requirements file fall back to `requirements-dev.txt` so they still share a warm cache. Generated paths like `/tmp/hub-requirements.txt` map back to the real source file (e.g. `services/orion-hub/requirements.txt`).

Python versions already in use (`3.10`, `3.11`, `3.12`, `3.14`) are preserved.

## Guardrail

`tests/test_ci_pip_cache_composite.py` fails if any workflow still calls `actions/setup-python` directly, or uses the composite without `cache-dependency-path`. Wired into `orion-static-gates` next to `tests/test_ci_service_image_sources.py`.

## Non-goals

- Self-hosted runners
- Merging tiny workflows into fewer jobs
- Prebaked CI Docker images
- Changing which packages get installed
- Caching Node or other non-Python setup

## Acceptance

1. Composite action exists and sets `cache: pip`.
2. Zero workflows call `actions/setup-python` directly.
3. Gate test is green and listed in `orion-static-gates`.
4. After merge, a second run of the same checks shows cache restore on the setup step (first post-merge run may still be cold).

## Rollback

Revert the PR. Workflows go back to cold installs; no runtime services are touched.
