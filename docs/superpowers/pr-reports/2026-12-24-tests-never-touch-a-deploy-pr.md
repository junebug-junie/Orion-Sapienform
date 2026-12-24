## Why this exists

Tests could still get in the way of a deploy in two ways. A unit test could leave a file in the repo folder, and on 2026-12-24 such a file stopped a 38-service deploy. And a pull that changed only a service's tests still restarted that service, although no running code had changed.

## The broader arc

Something merged should really go live, or say plainly that it did not. There is no epic for it. This closes the two gaps that PR #5865 listed or caused.

## What came before

- PR #5865 (2026-12-24) let a deploy go past a leftover report file, fixed the one test that made it, and checked one CI job for leftovers. This puts that check on every CI job that runs tests.
- The same pull request changed one test file of orion-cortex-exec, so the pull that deployed it was due to restart that service for nothing. This stops that.

## Related tickets

- On 2026-12-16 one empty stray file made a pull restart none of 22 services, and nothing said so plainly. It is closed: issue #5256. This makes CI catch a test that would leave such a file.

## What this changes

A CI job now fails, and names the file, when its tests leave a new or changed file in the repo folder. A pull that changes only a service's tests no longer restarts that service. This affects coding and deploy tools only.

## What this does not do

- It does not check tests that someone runs by hand on athena. Only CI is covered.
- It does not catch leftovers in a job that already failed for another reason, or files that `.gitignore` names.
- It saves few restarts: over the last 60 merges to main, the planner lists 503 service rebuilds instead of 505.
- Eval folders still rebuild a service, except files named like tests (`test_*.py`, `conftest.py`).

## Summary

- New action `.github/actions/clean-checkout-check`: it notes `git status` when a job sets up Python and compares after the job's last step.
- `setup-orion-python` runs it, so every CI job that runs tests has it from one place. The single-job step from PR #5865 is gone.
- The rebuild planner skips `services/**/tests/`, `test_*.py` and `conftest.py`, unless a Dockerfile or a mount names the tests, or `service_tests_read_live` lists the file.
- orion-world-pulse is listed: its running code reads `tests/fixtures/rss_items.json`.
- Gates on every pull request: each job that runs tests goes through the check, and no running service reads its own tests without being listed.

## Outcome moved

CI jobs that run tests and check for leftovers: 1 before, all of them after. Service rebuilds planned over the last 60 merges: 505 before, 503 after.

## Current architecture

The planner skipped tests under `orion/` and the top-level `tests/`, but counted any file under `services/<name>/` as a change to that service.

## Architecture touched

The CI setup action and the rebuild planner. The action is JavaScript because a composite action cannot run a step after the job's last one. It installs nothing.

## Files changed

- `.github/actions/clean-checkout-check/`: the check
- `.github/actions/setup-orion-python/action.yml`: runs it
- `.github/workflows/core-memory-pages-tests.yml`: the old single step removed
- `.github/workflows/orion-static-gates.yml`: two gates
- `scripts/rebuild_affected_services.py`, `scripts/service_rebuild_paths.yaml`: the planner rule and its exception
- `tests/test_clean_checkout_check.py`, `tests/scripts/test_rebuild_affected_services.py`: tests
- `.agents/wiki/deployments.md`, `.agents/wiki/testing.md`: the rules in words

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
planner, clean-checkout and pip-cache tests: 131 passed
```

## Evals run

None apply. No model or cognition behavior changes.

## Docker/build/smoke checks

CI_TRIAL_PLACEHOLDER

## Review findings fixed

REVIEW_PLACEHOLDER

## Restart required

None.

## Risks / concerns

- Severity: low
- Concern: a service could start to read its own tests in a way the scan does not see, such as a path built from pieces, or from JavaScript or shell. Its image would then keep an old copy until the next real change.
- Mitigation: the scan covers Python in every service on every pull request.
- Severity: low
- Concern: a test that leaves a file only on some runs turns its job red.
- Mitigation: the error names the file.
