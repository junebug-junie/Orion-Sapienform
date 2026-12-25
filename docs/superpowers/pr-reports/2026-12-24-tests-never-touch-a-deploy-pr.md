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
- Gates on every pull request: each job that runs tests goes through the check, and no running service reads its own tests, in Python, settings, compose or shell, without being listed.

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
- `.github/workflows/retro-preflight.yml`, `.github/workflows/dev-universe-tests.yml`, `.gitignore`: jobs that wrote into the repo folder on purpose
- `scripts/rebuild_services_from_git_diff.sh`, `tests/scripts/test_rebuild_services_from_git_diff.py`: the `TESTS_ONLY` log line
- `.agents/wiki/deployments.md`, `.agents/wiki/testing.md`: the rules in words

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
planner, clean-checkout and pip-cache tests: 131 passed
planner and clean-checkout tests again, after the last fixes: 130 passed
deploy script, catch-up and rebuild-log tests: 168 passed
all of these and main's new test_ci_concurrency.py, after merging main on 2026-12-25: 303 passed
```

## Evals run

None apply. No model or cognition behavior changes.

## Docker/build/smoke checks

One trial commit (`cf7c659802`) touched 111 of the 113 workflow files, so that every CI job that runs tests ran once with the new check. The two left out, `claude.yml` and `pull-request-brief.yml`, run no tests. The next commit took it back.

```text
jobs run: 146, passed: 146
jobs whose log says "the checkout is as clean as before the job's steps": 144
the other two run no tests: firmware-compile, pull-request-brief
```

## Review findings fixed

- Finding: three CI jobs write into the repo folder on purpose, so the new check would have turned them red: both build jobs in `retro-preflight.yml`, and `dev-universe-tests.yml`. This pull request's own CI would not have shown it, because those workflows only run when their own files change.
  - Fix: the test counts go to `/tmp`, the emulator checkout is named in `.gitignore`, and the Node packages are put back after use.
  - Evidence: the trial run under "Docker/build/smoke checks".
- Finding: some evals import helpers from a service's `tests/`. Run inside an image that was not rebuilt, they would use the older helpers.
  - Fix: none. Evals are run by hand, and it is listed under Risks.
  - Evidence: found in durable-runs, gpu-pool and prediction.

- Finding (Orion): the gate knew only `pytest`, `node --test` and `npm test` as ways to run tests, and two workflows use `unittest`.
  - Fix: `unittest` and the common other test runners count too.
  - Evidence: `test_the_ways_to_run_tests_are_known`.
- Finding (Orion): a tests path in a settings file would not be seen by the reader scan.
  - Fix: the scan also reads each service's YAML, TOML, shell and `.env_example` files. None names a tests folder today.
  - Evidence: `test_the_tests_reader_check_sees_a_reader`.
- Finding (Orion, rounds 1 to 3): this pull request carried a copy of an overdue science note whose counts could not be repeated, because its time windows moved.
  - Fix: the note is on main through PR #5898, so this pull request no longer changes it. Below are counts with fixed bounds, read with `scripts/orion_sql_read.py` as Orion's own read role. The table keeps about 72 hours, so they can be repeated until about 2026-12-27 22:00Z.
  - Evidence:

```text
created_at 2026-12-24 22:00Z to 2026-12-25 04:00Z:
  138,040 pairs; 138,040 with novelty_score equal to the pressure change; 4,683 above zero
  with f as (
    select frame_json j, lag(frame_json) over (order by generated_at) p
    from substrate_attention_frames where created_at between '2026-12-24 22:00Z' and '2026-12-25 04:00Z'
  ), c as (
    select t->>'target_id' id, (t->>'pressure_score')::float pr, (t->>'novelty_score')::float nv, p
    from f, jsonb_array_elements(j->'suppressed_targets') t
    where p is not null and (t->'reasons')::text like '%Candidate B%'
  ), d as (
    select c.*, (select (x->>'pressure_score')::float
                 from jsonb_array_elements((p->'dominant_targets') || (p->'suppressed_targets')) x
                 where x->>'target_id' = c.id limit 1) pp
    from c
  )
  select count(*) filter (where pp is not null) pairs,
         count(*) filter (where abs(nv - abs(pr - pp)) < 1e-6) equal,
         count(*) filter (where nv > 0) above_zero
  from d;
Same bounds, frames:
  9,861 frames; 3,770 with a winner; 0 winners with novelty_score above zero
  select count(*), count(*) filter (where jsonb_array_length(frame_json->'dominant_targets') > 0),
         count(*) filter (where exists (select 1 from jsonb_array_elements(frame_json->'dominant_targets') t
                                        where (t->>'novelty_score')::float > 0))
  from substrate_attention_frames where created_at between '2026-12-24 22:00Z' and '2026-12-25 04:00Z';
```

- Finding (Orion, round 2): the reader gate compared service names, so a second test file read by a listed service would pass unseen, and the list named a folder.
  - Fix: it compares file paths, and the list names the one file, `rss_items.json`.
  - Evidence: `test_every_service_that_reads_its_tests_live_is_listed`.
- Finding (Orion, round 2): a step before the Python setup could write a file that then counts as already there.
  - Fix: a gate refuses any step between the checkout and the setup. One job is allowed by name, and it only runs `git fetch`.
  - Evidence: `test_the_check_runs_before_and_after_every_job_that_runs_tests`.
- Finding (Orion, round 2): nothing recorded that a deploy skipped a service.
  - Fix: one line in the deploy log, `TESTS_ONLY not_rebuilt=<services>`.
  - Evidence: `test_the_log_names_services_whose_tests_alone_changed`, `test_the_plan_names_services_whose_tests_alone_changed`.

- Finding (second code review, of the changes after Orion's round 2): a full `/tmp` made the note for the log line fail, and that stopped the whole deploy.
  - Fix: a failed note is a warning, and the plan goes on.
  - Evidence: `test_the_tests_only_note_leaves_out_other_hosts_and_never_stops_the_plan`.
- Finding (second code review): the `TESTS_ONLY` line could name a service that the same run rebuilds, or one this host never deploys.
  - Fix: the line is written once the list of rebuilds is final, and only for this host's services.
  - Evidence: `test_the_tests_only_line_leaves_out_a_service_the_run_adds_itself`, and the test above.
- Finding (second code review): the config scan missed a tests folder written without a slash after it.
  - Fix: it sees `./tests:/app/x` and `DIR=tests`. The `tests:` keys in the dbt files do not count.
  - Evidence: `test_the_tests_reader_check_sees_a_reader`.

- Finding (Orion, round 3): Orion cannot read the deploy log, so they could not check a skip.
  - Fix: the same line also goes to `logs/orion-deploy-tests-only.log` in the primary checkout, a folder Orion can read.
  - Evidence: `test_the_log_names_services_whose_tests_alone_changed`.
- Finding (Orion, round 3): for a test path named in a settings file, the gate asked for a list entry that the planner could never match.
  - Fix: the scan returns the real path, and listing that path makes the planner rebuild.
  - Evidence: `test_listing_what_the_config_scan_finds_makes_the_planner_rebuild`.
- Finding (Orion, round 3): the check had never turned a real CI job red.
  - Fix: a throwaway branch with one job that leaves a stub on purpose.
  - Evidence: https://github.com/junebug-junie/Orion-Sapienform/actions/runs/51733036580. It ended red on 2026-12-25 06:56Z. Only the check's own step failed, and the log names `docs/superpowers/evidence/left-on-purpose.json`.

## Restart required

None.

## Risks / concerns

- Severity: low
- Concern: a service could start to read its own tests in a way the scan does not see, such as a path built from pieces, or from JavaScript. Its image would then keep an old copy until the next real change.
- Mitigation: the scan covers Python, settings, compose and shell files in every service on every pull request.
- Severity: low
- Concern: the gate looks for test commands in a job's own steps. Tests run through a composite action or a reusable workflow would not be seen. None is today.
- Mitigation: none.
- Severity: low
- Concern: an eval run by hand inside an image that was not rebuilt can use older test helpers.
- Mitigation: rebuild the service first when an eval needs new helpers. The deploy log's `TESTS_ONLY` line names the services this applies to.
- Severity: low
- Concern: a test that leaves a file only on some runs turns its job red.
- Mitigation: the error names the file.
