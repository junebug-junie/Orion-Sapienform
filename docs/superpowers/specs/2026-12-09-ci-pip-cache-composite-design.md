# CI pip cache composite (no self-hosted runners)

**Date:** 2026-12-09
**Status:** revised the same day after Orion's review on PR #4902
**Scope:** GitHub Actions workflows only

## Problem

Orion CI runs about 100 workflows on GitHub-hosted `ubuntu-latest`. None of them cached pip downloads, so almost every job fetched wheels from scratch. Self-hosted runners are out of scope.

## What the first cut got wrong

The first commit turned on `actions/setup-python` `cache: pip` for every job. Orion read the live cache usage on that pull request:

- 50 cache entries, 10.65 GB, all under `refs/pull/4902/merge`
- GitHub's default repository cache cap is 10 GB. Past that, the least recently used entries are deleted.
- A cache written by `pull_request` is stored on the merge ref. Main cannot restore it. Other pull requests cannot restore it. Only a re-run of that same pull request can.
- After merge, main would write a second copy. The two copies do not fit.
- Two workflows keyed a `requirements.txt` that is not at the workspace root. `cache-dependency-path` is resolved from the workspace, not from a step `working-directory`. One of those jobs then hashed `**/pyproject.toml` instead of the service requirements file.
- About 28 jobs keyed `requirements-dev.txt` even though they never install it.
- The gate matched text (`- uses: actions/setup-python@` on one line), so a step with `name:` first was invisible.

Install time on main (Orion's sample, caching off) is median 17 seconds. Queue time is a separate problem this patch does not touch.

## Decision

Two composites:

- `.github/actions/setup-orion-python` sets up Python and **restores** `~/.cache/pip` when `cache: "on"`.
- `.github/actions/save-orion-pip-cache` **saves** that directory after the last `pip install`, and the workflow step sets `if: github.event_name != 'pull_request'`.

Pull requests restore a cache that main has already saved. They do not upload one. The first run of a new key on main is cold; the save happens at the end of that green install. A later pull request with the same key restores it.

The key is an exact hash of `cache-dependency-path` plus the Python version, OS, and architecture. There is no prefix `restore-keys` entry. A prefix hit would copy a large wheel cache into a new key and grow the store again. An `ubuntu-latest` image rollover does not change this key. A Python version change does.

`cache: "off"` when the job installs a fat wheel, inline or from a requirements file:

`torch`, `torchvision`, `faster-whisper`, `spacy`, `sentence-transformers`, `transformers`, `opencv-python`

Those are the packages that made one pull request write 10.65 GB. They stay cold on purpose. The repo cache cap is 10 GB, and one copy of each fat environment does not fit beside the rest.

Jobs that only `pip install` pinned names, with no `-r` file, key the workflow file itself. They do not key `requirements-dev.txt`. A `working-directory:` on the install step is applied, so `pip install -r requirements.txt` inside `services/orion-biometrics` keys `services/orion-biometrics/requirements.txt`. `/tmp/hub-requirements.txt` maps back to `services/orion-hub/requirements.txt`.

Checkout stays in each workflow.

## Guardrail

`scripts/check_ci_pip_cache.py` parses the workflow YAML. `tests/test_ci_pip_cache_composite.py` runs it. It fails when:

- a workflow calls `actions/setup-python` directly (any key order)
- a cache path does not exist, or is not a file that job installs
- a fat-wheel job has the cache on
- a cache-on job does not save after its last `pip install`, or that save can run on `pull_request`

Wired into `orion-static-gates`. The old regex migrator is gone. `--write` on the checker is the rewriter, and it uses this same YAML decision.

## Cache scope (GitHub's rules)

A workflow run can restore caches created on its own branch or on the default branch (`main`). A `pull_request` run can also restore caches from its base branch.

A cache created by `pull_request` is created for `refs/pull/N/merge`. Main cannot restore it. Other pull requests cannot restore it.

So the entries this pull request already wrote cannot warm main. They count against the 10 GB cap until they are deleted or unused for 7 days. The fix stops new pull-request writes. Fat keys are not saved, so they are not refreshed.

When usage is over the cap, GitHub deletes the least recently used entries. This patch does not raise the paid cap and does not add a scheduled delete. The plan if the non-fat set still will not fit is to extend the fat list, not to keep writing.

## Speed

The target is the download slice of `pip install` on jobs that are not in the fat list, after main has saved that key. It is not queue time. A second run of this pull request cannot show a warm fat install, because those jobs are cache off, and this pull request no longer saves.

## Non-goals

- Self-hosted runners
- Merging tiny workflows
- Prebaked CI images
- Changing which packages get installed
- Caching Node setup
- Paying for more than 10 GB of Actions cache

## Acceptance

1. Setup restores `~/.cache/pip` and does not pass `cache: pip` to `actions/setup-python`.
2. Save does not run on `pull_request`.
3. Zero workflows call `actions/setup-python` directly.
4. Every cache path exists and is a file that job installs. Fat-wheel jobs are `cache: "off"`.
5. The gate test is green and listed in `orion-static-gates`.

## Rollback

Revert the PR. Workflows go back to cold installs. No runtime service is touched.
