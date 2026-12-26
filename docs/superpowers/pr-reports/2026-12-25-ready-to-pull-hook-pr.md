## Why this exists

Deploys kept failing because something was missing that only a person or a coding session can add: a database view, a login, a password, a setting. Juniper deploys with git pull, and the pull refuses a service that lacks one of those. This was found out after the merge, during the pull. Now a pull request cannot be marked ready while it still needs such a thing.

## The broader arc

No broader arc found. I searched docs/superpowers/specs and the issue list for the post-pull deploy, view grants and service logins. It continues the work of making a merge and a git pull the whole deploy.

## What came before

- PR #2703 made the pull apply safe additive migrations by itself. The new check counts those as the pull's own work.
- PR #5291 made a deploy refuse a service whose database login lacks a right. The new check asks the same gate, before the merge.
- PR #5778 made the pull grant a service's login its ordinary rights. The new check counts those as the pull's own work too.
- PR #5864 gave coding sessions a standing yes for merged read grants. This leaves that yes as it was, and adds a way through Juniper's prompt for a file that is not merged yet.

## Related tickets

- Nothing checks that Orion's read views and grants are really live (issue #4040, stays open). This covers the views that a service reads, not all of them.
- Someone who deploys Hub alone by hand can still get ahead of the database writer (issue #5492, stays open). This does not touch hand deploys.

## What this changes

This only changes coding tools. Orion's own turns are not touched.

- A session that runs gh pr ready is refused while the pull request needs something that git pull will not do and that is not live. It gets each missing thing and the command that fixes it.
- A later push that adds such a need wakes the session.
- If merged work would still be refused, one session is woken to clear it before Juniper pulls.
- Juniper can say yes to a read view while its pull request is still open. Her question says that the file is not merged, and names the pull request and the version of the file.

## What this does not do

- It adds no check inside git pull. Juniper said no to that.
- It applies nothing, writes nothing to the live database, and changes no live .env.
- It does not see a Python package that is missing from an image.
- It does not see that a view changed when somebody applied it by hand with psql. That leaves no version row.
- It is not proven inside a real Claude Code session yet. The hook runs in tests with the same input that Claude Code sends.

## Summary

- New read-only checker: scripts/check_ready_to_pull.py. It builds a temporary checkout of the pull request merged into the newest main, and asks that tree's own planner and deploy gates against the live database and the live .env files.
- New hook: scripts/hooks/ready_to_pull.py. It refuses gh pr ready, follows a push and a merge, and speaks once at Stop and once at session start.
- scripts/apply_orion_readonly_grant.py takes a file from an open pull request, only with --ask-juniper --pr N.
- The installer of the permission hook registers the new hook in the user settings. A deploy run calls it.
- The wiki says what ready means now.

## Outcome moved

A missing view, login, password, setting or refused migration is found before the merge, not during the pull.

## Current architecture

git pull on the primary checkout plans the services, applies additive migrations and plain grants, then builds each service behind gates. A gate that refuses a service leaves it on the old version. Nothing asked those gates before the merge.

## Architecture touched

Coding tools only: hooks, the deploy scripts' installer step, and the read-grant script. No service, bus channel or schema.

## Files changed

- scripts/check_ready_to_pull.py: the checker. Exit 0 ready, 1 blocked, 2 could not tell.
- scripts/hooks/ready_to_pull.py: the hook.
- scripts/install_deploy_permission_gate.py: registers both hooks. --check stays about the permission hook alone; --check-all covers both.
- scripts/rebuild_services_from_git_diff.sh: one line, --check became --check-all.
- scripts/apply_orion_readonly_grant.py: --pr N, and the file is read once.
- scripts/hooks/deploy_permission_gate.py: the words of her question for an unmerged file.
- scripts/orion_session_thread_lib.py: three more fields from gh pr view.
- .agents/wiki/pull-requests.md, deployments.md, access.md: the rule, in short sentences.
- .github/workflows/post-pull-migrations.yml: runs the new tests against real Postgres.
- tests: see below.

## Schema / bus / API changes

- None.

## Env/config changes

- No service env key. Hook switches, read from the shell only: ORION_READY_TO_PULL_HOOK=0 turns it off. ORION_ALLOW_PR_BLOCKS_PULL=1 waives one command (Juniper's call, logged). ORION_READY_POLL_S and ORION_READY_WATCH_S are for tests.
- .env_example updated: not needed.
- skipped keys requiring operator action: none.

## What the pull needs from anyone

Nothing. The next git pull runs the new deploy script, and that run installs the hook in the user settings of this host. The hook then runs from the primary checkout, so a session in an old worktree gets it too. The pull request before that pull is not checked by it.

Two things to know:

- UNVERIFIED: whether a session that is already open picks up the new user settings without a restart.
- --ask-juniper --pr N works once this is pulled. Until then the installed permission hook has the old words, and the script refuses.

## Tests run

```text
tests/scripts/test_ready_to_pull.py                               46 passed
tests/test_apply_orion_readonly_grant.py                          20 passed
tests/test_post_pull_apply_migrations_postgres.py                 35 passed
tests/scripts/test_deploy_permission_gate.py                     195 passed
tests/scripts/test_rebuild_services_from_git_diff.py             104 passed
session threads, gh shim, wiki, personal terms, blind registry,
read-only blind, session-start grants, CI shape, clean checkout  302 passed
```

Each important behaviour was removed on purpose, one at a time (23 changes in copies of the tree). A test failed for every one. The same copy passes unchanged.

The replay of 2026-12-25 before 21:29Z uses the real list of rights and the real SQL files, with stand-in tables: it names orion-hub (two views) and orion-body-roam (login and password).

## Evals run

No eval harness exists for hooks. Read-only runs against the live database and .env files are the check:

```text
main 79e76231834b = deployed        READY, 0 services, 2.0 s
PR #5949                            READY, 0 services, 8.5 s
PR #5950 at 3147bed59385            READY, 21 services; 2 migrations and 12 grants left to the pull, 30.6 s
PR #5908 before its merge           BLOCKED: the pull refuses manual_migration_orion_want_life_v1.sql, 33.3 s
main 8a6d3a67536c after its merge   BLOCKED by the same file, 18 services planned, 37.7 s
```

## Docker/build/smoke checks

No image changes.

## Review findings fixed

The code review ran in a subagent, by hand because it had no review skill. It found 14 things. All are fixed, and all but three (L4, L5, and the time limits inside git calls) have a test of their own.

- Finding: a version of a grant file that Juniper refused could run on her yes to another version.
  - Fix: only her newest question counts, and it must name this pull request and this version.
  - Evidence: test_her_question_names_the_pull_request_and_the_version.
- Finding: the file was read again after she answered.
  - Fix: it is read once. Those bytes are what she is asked about, what is compared with GitHub's copy, and what runs.
  - Evidence: test_a_file_that_is_not_merged_goes_only_through_her_prompt.
- Finding: usual ways to write the command were missed (timeout, a loop, bash -c, cd to a variable).
  - Fix: the hook looks through them. A folder it cannot work out counts as the session's own.
  - Evidence: test_the_usual_ways_to_write_the_command_are_all_seen.
- Finding: a pull request's own problem was put down to main when main had a like one.
  - Fix: the whole description must match, and a service that main does not have is never main's.
  - Evidence: test_what_a_pull_request_adds_is_its_own_even_when_main_has_a_like_problem.
- Finding: the hook could outlast its own time limit, and then the command would run.
  - Fix: one limit for the whole refusal. The checker gets what is left.
  - Evidence: test_the_checker_ends_before_the_hook_and_the_hook_before_claude_code_lets_the_command_run.
- Finding: background waiters could drop a pull request that changed sessions, take the job for a session that had ended, wake one session twice, or follow a closed pull request for 12 hours.
  - Fix: each has its own rule now.
  - Evidence: a test for the first three.
- Finding: an unrelated command with "gh" and "ready" in it was slowed, and refused when a helper was broken.
  - Fix: the first look is for "pr ready".
  - Evidence: test_other_commands_are_left_alone.
- Finding: one service on main that could not be checked refused every pull request.
  - Fix: it is a note when main has it too. No database is still a refusal.
  - Evidence: test_a_check_that_main_cannot_pass_either_does_not_stop_every_pull_request.
- Finding: Stop called a pull request ready after it went back to draft.
  - Fix: gh pr ready --undo ends that.
  - Evidence: test_a_draft_again_is_forgotten.
- Finding: a whole new setting that the live .env lacks passed.
  - Fix: it is a blocker.
  - Evidence: test_a_new_key_the_live_env_lacks_is_refused.
- Finding: the installer could remove a person's own hook that calls the checker.
  - Fix: it matches the hook's path.

Also found while building: the check runs the branch's own code, so it refuses a pull request from a fork. Juniper can waive that for one command.

## Dropped from the first plan

- Waking a session after the merge to say that everything is ready.
- A fresh check at every Stop. Stop reads the saved answer only.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: the read-grant script now takes a file that is not merged.
- Mitigation: only through Juniper's own prompt, only the pushed copy on an open pull request in this repo, and every earlier refusal still holds. The standing yes still needs the file on main.

- Severity: low
- Concern: gh pr ready takes longer. One run took 2 to 38 seconds here. A blocked pull request needs a second, smaller run on main. The refusal also holds for unattended runs.
- Mitigation: a refusal is not an act, and it says what to do.

- Severity: low
- Concern: scripts/hooks/pr_draft_gate.py, the older gate that waits for Orion's review, still misses some of the ways to write the command that the new hook sees.
- Mitigation: none here. It is another gate.

- Severity: low
- Concern: UNVERIFIED that Claude Code keeps a background hook for its full 12 hours.
- Mitigation: Stop and the session-start line do not depend on it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5969
