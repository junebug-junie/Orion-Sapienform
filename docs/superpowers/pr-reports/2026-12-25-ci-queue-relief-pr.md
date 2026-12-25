## Why this exists

Pull requests wait up to an hour for their checks, because our own CI runs fill every slot the GitHub account has. On 2026-12-25 at 04:41 UTC, 281 runs were waiting, and GitHub itself was healthy.

## The broader arc

The CI speed pass that began with `docs/superpowers/specs/2026-12-09-ci-pip-cache-composite-design.md`. It aims at fast checks on GitHub's own runners. Juniper chose this over a paid plan. Self-hosted runners stay out of scope: the repo is public, and GitHub advises against them there.

## What came before

PR #4902 made Python installs in CI faster with a shared package cache. This follows it by running fewer outdated jobs and making the slowest job shorter.

## Related tickets

No ticket covers this. I searched the issues for "CI queue" and for slow or cancelled CI runs.

## What this changes

This only affects coding tools and CI. A new push to a pull request now stops that pull request's older runs. The browser tests run on a pull request only when it touches Hub or the event graph's story page. The slow static checks run side by side.

## What this does not do

- It does not raise the number of jobs the account can run at once. A very busy day can still queue.
- It removes no check. A run on main is never cancelled, and main still runs the browser tests on every push.
- A pull request that breaks a browser page without touching the listed folders is caught on main, after the merge.
- Open pull requests get the cancel rule only after they take in main.

## Summary

- 104 workflows get the cancel rule that 8 already had. `claude.yml` is left out: cancelling it would drop a reply.
- `schedule-browser-smoke` gets a path filter on pull requests. Of the last 40 merged pull requests, 21 would have skipped it.
- Seven slow static checks run in the background of the same job (GitHub's `background: true`), so they use the runner's other cores and no extra job slot. Each keeps its own name. `Slow gates finish` fails the job if one failed.
- Four scanners do less repeated work and give the same results.
- `tests/test_ci_concurrency.py` fails when a pull request workflow lacks the rule, or could cancel a run on main.

## Outcome moved

Over about five hours, up to 30% of CI time went to commits that had already been replaced (an estimate from 160 sampled runs). The browser tests and the static checks were about 46% of CI time.

## Current architecture

113 workflows, one job slot each or more, all on `ubuntu-latest`. Static gates ran about 65 steps one after another, in about 10 minutes.

## Architecture touched

CI workflows, and four read-only code scanners. No service, bus channel or schema.

## Files changed

- `.github/workflows/*.yml`: the cancel rule; the path filter; the background steps
- `orion/metrics/consumers.py`: skips metric names a config file does not hold
- `orion/sentience_striving_program/instruments.py`: one repo scan for all instruments, not one for each
- `orion/postgres/code_reach.py`: remembers path and module lookups
- `scripts/check_priority_one_scale.py`: maps a file's parents only when it has a suspect
- `tests/test_ci_concurrency.py`: the guard

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
266 passed: the new guard, pip cache, service images, priority scale, grant scan, metric lineage (3 files), sentience instruments

Old code against new code, same checkout, CPU seconds on athena while it was busy:
metric scan       same 31,151 hits         69.8 -> 51.5
sentience         same 54 consumers       167.2 -> 45.6
priority scan     same 50 findings         46.1 -> 30.2   (test files included, so there is something to find)
grant code walk   same 88,521 definitions  84.3 -> 51.0
```

## Evals run

None apply: this changes no behaviour of Orion's.

## Docker/build/smoke checks

None. No image changes.

## Review findings fixed

- Finding: the browser tests' path filter missed files the story page reads (the event prompt, the LLM profiles and the worker settings), so a pull request could break that page and go red only on main.
  - Fix: six paths added to `schedule-browser-smoke.yml`.
  - Evidence: the reviewer ran the page's server and logged every repo file it opened.
- Finding: a run on main that was still waiting could be dropped if manual runs for the same commit joined its group.
  - Fix: every run outside a pull request now has its own group (`github.run_id`), in all 111 workflows that use this rule.
  - Evidence: `tests/test_ci_concurrency.py` requires that exact group.
- Finding: a failed slow gate would have skipped the new guard, so its result came one push late.
  - Fix: the guard runs before `Slow gates finish`.
  - Evidence: the step order in `orion-static-gates.yml`.

The review also ran the old and new scanners again: same results. No two workflows share a name, so none can cancel another. The browser test is not a required check (only `pull-request-brief` is), so skipping it blocks nothing.

## Restart required

None.

## Risks / concerns

- Severity: low. Concern: about 14 open pull requests also edit workflow files and may get a small conflict. Mitigation: the added block is the same everywhere.
- Severity: low. Concern: `background` steps are new to this repo. Mitigation: the CI run on this pull request is the proof.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5930
