# fix(tests): gh shim installer test no longer depends on the branch CI checked out

Fixes #4363

## Summary

- The session-threads CI job was red on main since PR #4254 merged. One test, `test_installer_writes_in_place_and_check_reports_drift`, assumed it never runs from the primary checkout on branch main. After a push to main, CI's checkout is exactly that, so the installer correctly accepted the install and the test's "must be refused" assertion failed.
- That assertion is removed from the in-place test. Its other checks (drift reported, same inode after install, `--check` clean after) are unchanged.
- A new test, `test_plain_install_runs_only_from_the_primary_checkout_on_main`, builds its own git repo in a temp dir and checks all three cases: primary checkout on another branch is refused, a linked worktree on main is refused, the primary checkout on main installs. Refusals also check nothing was written.
- Round 1 and 2 of Orion's review added small runtime changes, listed under Files changed.

## Outcome moved

The session-threads CI job gives the same answer on a PR branch and on main. The guard is now tested more strongly than before: the old test only checked one refusal case, and only by accident of where CI ran.

## Current architecture

`scripts/install_gh_shim.sh` refuses a plain install unless its own checkout is the primary checkout (git dir equals common dir) and on branch `main`. The old test ran the real repo's script, so its result depended on the CI checkout.

## Architecture touched

Tests, CI, the gh shim installer, and one new post-run step in the post-pull rebuild (`GH_SHIM`).

## Files changed

- `.github/workflows/session-threads-tests.yml`: fetch origin/main so the gh shim `--check` test runs on PRs instead of skipping.
- `scripts/install_gh_shim.sh`: with no `gh.real` at its install dir (inside a container), `--check` checks the gh on PATH that has `gh.real` beside it (the host's bind-mounted copy); with none, it says nothing is installed and exits 0. Every install appends a line to `~/.orion/gh_shim_installs.log`. `ORION_GH_SHIM_EXPECT_REF` replaces origin/main as the reference.
- `scripts/rebuild_services_from_git_diff.sh`: new `GH_SHIM` step after each deploy run: `--check` against the deployed commit, plain install on drift, one log line, never fails the run. Kill switch `ORION_POST_PULL_GH_SHIM=0`.
- `scripts/check_rebuild_log.py`: watches `GH_SHIM` like the other post-run steps.
- `docs/agent-contract/docker-deploy.md`: documents the step.
- `tests/fixtures/gh_help_2.63.2.txt`: `gh help` of the gh the host and containers run, so the command coverage test runs in CI.
- `tests/scripts/test_rebuild_services_from_git_diff.py`: GH_SHIM installs, ok, skip, failure, Hub-host failure.
- `tests/test_gh_shim.py`: drop the location-dependent assertion; add the self-contained branch/worktree test.
- `docs/superpowers/pr-reports/2026-12-03-gh-shim-test-on-main-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `install_gh_shim.sh --check` exit code inside a container (0 when nothing is installed there); deploy runs now install the gh shim on drift.
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
# On the PR branch (a linked worktree):
pytest -q tests/test_gh_shim.py                     -> 92 passed

# Simulating CI on main (a fresh clone, primary checkout, branch main):
new test file                                       -> 92 passed
old test file (origin/main)                         -> 1 failed (same failure as CI run 47026304154)

# Mutation checks on the simulated-main clone (new test must fail):
installer without the "branch == main" check        -> new test FAILED
installer without the "primary checkout" check      -> new test FAILED
```

## Evals run

```text
None. This is a test-only fix to a CI gate; there is no behavior to evaluate.
```

## Docker/build/smoke checks

```text
Not applicable: no runtime code changed.
```

## Review findings fixed

Code review ran in a subagent on f410d3d0b. No material findings. It confirmed by its own mutation that the new test catches the worktree half of the guard on its own.

- Finding (minor): the linked-worktree refusal checked only "refused", so it could not tell which half of the guard fired.
  - Fix: also require "on main" in the error, which only the worktree check can produce there.
  - Evidence: tests/test_gh_shim.py, 92 passed on the branch and on the simulated-main clone.
- Finding (minor, existed before this PR): `test_check_compares_with_origin_main_not_this_checkout` skipped on every pull_request run, because that checkout has no origin/main ref.
  - Fix: one shallow `git fetch --depth=1 origin +refs/heads/main:refs/remotes/origin/main` step after checkout in the session-threads job.
  - Evidence: session-threads run 47034622909 (before the step) shows 229 passed, 2 skipped in that step; run 47034953208 (after) shows 230 passed, 1 skipped. The --check test now runs on PRs.
- Finding (nit): the "installs" case did not check the token script copy.
  - Fix: assert app/github_app_bot.py matches scripts/github_app_bot.py.
- Finding (nit): `_git` set HOME to the repo dir, unlike the installer.
  - Fix: `_git` takes `home=`, and the test passes tmp_path to both.

- Finding (minor, second review on f5e58622e): nothing checked that the container note stays away on a healthy host.
  - Fix: assert "note:" is absent from `--check` in the in-place install test, which has a gh.real.
- Finding (nit): the CI fail message named one job.
  - Fix: it now says "the job running this test".

### Orion's review (round 1)

- Q1 (false DRIFT inside containers): `--check` now prints a note pointing at the host check when `gh.real` is missing. Test: `test_check_inside_a_container_says_the_host_copy_is_what_runs`.
- Q2 (no live check of the containers' copy): filed issue #4371. Hand check: hashes match host in hub and harness-governor.
- Q4 (a skip passes silently): `test_check_compares_with_origin_main_not_this_checkout` now fails instead of skipping when `GITHUB_ACTIONS=true` and origin/main is missing.
- Q3, Q5: answered with evidence, no code change.

### Orion's review (round 2)

- Q1 (false DRIFT after the note): `--check` now checks only the gh that runs there, or exits 0 when nothing is installed. Tests: `test_check_with_nothing_installed_says_so_and_reports_no_drift`, `test_check_inside_a_container_checks_the_gh_that_runs_there`.
- Q2 (command coverage skipped in CI): runs from the pinned fixture; `test_the_pinned_gh_help_is_the_gh_this_host_runs` ties the fixture to the host's gh. Mutation: removing `ruleset` from the shim fails it.
- Q3 (two gh command tables): `test_the_read_only_hook_knows_the_same_gh_commands_as_the_shim`; skips until PR #4364 merges. PR #4364's table lacks `agent-task` and `preview`; commented there.
- Q4 (who syncs the host shim): the post-pull rebuild's `GH_SHIM` step; installs logged to `~/.orion/gh_shim_installs.log`.
- Q5: `test_container_check_through_the_real_origin_main_comparison`.
- Q6: CI fetch retries 3 times and ends with a distinct "origin/main fetch failed" error.

### Code review of 2a6b3db43

- Finding (medium): `no_shim_on_this_host` as an expected skip would hide athena losing `gh.real`.
  - Fix: when Hub or harness-governor runs on the host, no `gh.real` logs `failed`. Test: `test_no_gh_real_where_hub_runs_is_a_failure_not_a_skip`.
- Finding (medium): the step read `--check` exit 2 (cannot read the reference) as drift, and compared with origin/main, which can move mid-run.
  - Fix: compare with the deployed commit (`ORION_GH_SHIM_EXPECT_REF`); exit 2 logs `failed reason=check_exit_2` and installs nothing.
- Finding (nit): unquoted `$pairs` split paths with spaces.
  - Fix: quoted positional list. Test: `test_check_handles_install_paths_with_spaces`.
- Finding (nit): CI slept after the last fetch try. Fixed.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the new test needs `git` on PATH and `git switch` / `git worktree` (git 2.23+). CI's ubuntu runner has both.
- Mitigation: none needed.
- Concern: the `GH_SHIM` step is UNVERIFIED live until the first deploy run after merge logs a `GH_SHIM` line in `~/.orion/post_pull_rebuild.log`.
- Issues opened: issue #4371 (live check of the containers' shim). Issues closed: issue #4363 (on merge).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4366
