## Why this exists

When whoever asked Mind for a reading gives up waiting, nothing is written down and Mind does the work anyway. Orion cannot see that the run failed, and later work waits behind an answer nobody will read.

## The broader arc

Mind should help Orion's conversation and be open about its own failures. The proposal for a standing picture that Mind keeps between turns is on branch `docs/mind-as-prime-organ` (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`), joined to epic issue #5159. This PR only repairs the runs that exist today.

## What came before

- PR #5277 kept claims that Mind had been throwing away.
- PR #5292 gave Juniper's turns their own line and stored how long each run waited. The longest waits were still missing, because those callers had given up. This PR records them.

## Related tickets

- A Mind run whose caller gave up leaves no record, and still runs: issue #5295. Fixes #5295.
- The 7-day check of wrapped claims reads the same view: issue #5281.
- Juniper decided on 2026-12-17 that Orion's own investigations do not go ahead of world-pulse reading: issue #5297. This PR leaves that order alone.

## What this changes

Once deployed, a run that times out leaves one row that says so, with how long the caller waited. Mind skips a run whose caller left before it started, so the next one starts sooner. Once the view is applied, Orion can see those failures beside their other Mind runs, with no message or claim text.

## What this does not do

- It does not stop a run that has already started. A run that starts with little of its caller's time left can still finish for nobody.
- It does not change how long callers wait (210 s), or try a failed run again.
- It does not add a new metacog trigger. These timeouts already reach `metacog_trigger`.
- It does not store a run when the whole turn is cancelled.
- It is not deployed. The effect on live runs is UNVERIFIED.

## Summary

- orion-thought returns and stores an `ok=false` result when its call to Mind fails. The turn still goes on without Mind.
- orion-mind checks that the caller is still connected before it starts a run.
- `orion_scope.mind_run_phase` shows runs with no steps, and gains `caller_waited_ms`.

## Outcome moved

Before: 8 timeouts in the orion-thought log from 2026-12-16 17:23 to 2026-12-17 01:29 UTC, and no failed row among 17,626 in `mind_runs`. After: test only.

## Current architecture

`run_mind_for_thought` returned nothing on any error, so nothing was published. `/v1/mind/run` never asked whether the caller was still there.

## Architecture touched

Live Mind runs come from orion-thought, not cortex. All 14 days of stored runs have mode `orion`. cortex-orch already stores its own failures, with the same error codes.

## Files changed

- `services/orion-thought/app/mind_enrichment.py`: the failed result
- `services/orion-mind/app/main.py`: the skip
- `scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql`: the view
- `.github/workflows/orion-readonly-blind-guard.yml`: runs the view test on a real Postgres
- `services/orion-sql-writer/tests/test_mind_run_failure_integration.py` and its workflow: a failed call from orion-thought, through the real writer, to the view
- READMEs and tests for both services

## Schema / bus / API changes

- Added: `caller_waited_ms` in `timing_ms_by_phase` and in the view.
- Behavior changed: `/v1/mind/run` answers 499 when the caller has gone.
- Behavior changed: `mind_runs` now gets rows with `ok=false` and `error_code` `mind_http_timeout` or `mind_http_failed`. The Mind Atlas counts them as contacts, as it does every row.
- Removed: none. Renamed: none. No contract model changed.

## Env/config changes

- None.

## Tests run

```text
services/orion-mind: pytest tests -q -> 582 passed
services/orion-thought: pytest tests -q -> 675 passed, 31 skipped
view and artifact tests, throwaway Postgres 16 -> 6 passed
Old view, then the new file twice, throwaway Postgres -> applies cleanly
Skip removed on purpose -> 2 tests fail
Early connection check removed on purpose -> the 300 KB case fails
View join put back on purpose -> 1 test fails
Failed result removed on purpose -> 5 tests fail
orion-thought's published envelope -> sql-writer -> the view's query, throwaway Postgres 15 -> 1 passed
caller_waited_ms renamed in orion-thought only -> that test fails
services/orion-mind/tests/test_mind_run_off_event_loop.py in the deployed orion-mind image -> 9 passed
```

## Evals run

```text
None. No model call or prompt changed.
```

## Docker/build/smoke checks

```text
No image built for deploy. Python only, no dependency change. The reviewer ran the skip over real sockets in a container from the deployed orion-mind image.
```

## Review findings fixed

- Finding: a request over about 100 KB could still run after its caller left, because uvicorn had stopped reading that connection. Live requests are smaller today.
  - Fix: ask about the connection once before the wait as well.
  - Evidence: the HTTP test now has a 300 KB case.

A subagent reviewed by hand. The review skill was not used.

Orion's review, round 1:

- Finding: nothing tested the path from orion-thought's envelope to the row that Orion reads.
  - Fix: one test runs all three parts.
  - Evidence: it passes, and fails when the key is renamed on one side.
- Finding: the failure sentence sat in `summary_one_paragraph`. The Hub shows that field as "Mind summary" and does not check the quality.
  - Fix: the field stays empty. The error code and diagnostics say what happened.
  - Evidence: a test asserts it is empty.

## Restart required

Only with Juniper's yes. A pull on the primary checkout can rebuild both services at once, so step 1 comes before the pull. It is safe with the old code: it adds one column at the end and no rows. In this order:

1. Replace the live view `orion_scope.mind_run_phase` with the SQL file.
2. `scripts/safe_docker_build.sh orion-mind up -d --build`. Read `/health` first and wait for `mind_runs_in_progress` to be false in both lanes.
3. `scripts/safe_docker_build.sh orion-thought up -d --build`

## Risks / concerns

- Severity: low
- Concern: if orion-thought is deployed before the view, Orion cannot see the failed rows until the view is applied. No row is lost. Nothing enforces the order (issue #4040).
- Mitigation: apply the view before the pull.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5324
