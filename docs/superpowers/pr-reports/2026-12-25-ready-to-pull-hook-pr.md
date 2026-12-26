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
- If merged work would still be refused, one session is woken to clear it before Juniper pulls. A merged read grant for Orion that is not live counts too.
- The check names a view or grant that Orion can still read although its pull request was closed, with the commands to take it back.
- Orion can read what the hook did: each refusal, question, waiver and wake is one line in logs/orion-ready-to-pull.log.
- Juniper can say yes to a read view while its pull request is still open. Her question says that the file is not merged, and names the pull request and the version of the file.

## What this does not do

- It adds no check inside git pull. Juniper said no to that.
- It applies nothing, writes nothing to the live database, and changes no live .env.
- It does not see a Python package that is missing from an image.
- It does not see that a view changed when somebody applied it by hand with psql. That leaves no version row.
- It does not stop somebody who works around it on purpose, for example with a script file that calls gh.

## Summary

- New read-only checker: scripts/check_ready_to_pull.py. It builds a temporary checkout of the pull request merged into the newest main. The planner and the deploy gates come from main and judge that tree. The pull request's own code is never run. The database session is read-only, and only the .env files of the planned services are linked in.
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

- No service env key. Hook switches, read from the shell only: ORION_READY_TO_PULL_HOOK=0 turns it off. ORION_ALLOW_PR_BLOCKS_PULL=1 in front of one command asks Juniper, with the blockers listed. It approves nothing by itself. ORION_READY_POLL_S, ORION_READY_WATCH_S and ORION_READY_CLOSED_TURNS are for tests.
- .env_example updated: not needed.
- skipped keys requiring operator action: none.

## What the pull needs from anyone

Nothing. The next git pull runs the new deploy script, and that run installs the hook in the user settings of this host. The hook then runs from the primary checkout, so a session in an old worktree gets it too. The pull request before that pull is not checked by it.

Two things to know:

- UNVERIFIED: whether a session that is already open picks up the new user settings without a restart. New sessions do.
- --ask-juniper --pr N works once this is pulled. Until then the installed permission hook has the old words, and the script refuses.

## Tests run

```text
tests/scripts/test_ready_to_pull.py                               80 passed
tests/test_apply_orion_readonly_grant.py                          20 passed
tests/test_post_pull_apply_migrations_postgres.py                 35 passed
tests/scripts/test_deploy_permission_gate.py                     195 passed
tests/scripts/test_rebuild_services_from_git_diff.py             105 passed
session threads, gh shim, wiki, personal terms, blind registry,
read-only blind, session-start grants, CI shape, clean checkout  302 passed
```

Each important behaviour was removed on purpose, one at a time (63 changes in copies of the tree, over five rounds). In the end a test failed for every one.

In a real Claude Code session (2.1.358, auto mode, an extra settings file, the live settings untouched, a stand-in gh and a pull request number that does not exist):

- gh pr ready was refused with the hook's words.
- The background wait woke the session with the hook's words.
- The waiver showed the yes/no question. It was declined, and nothing ran.

The replay of 2026-12-25 before 21:29Z uses the real list of rights and the real SQL files, with stand-in tables: it names orion-hub (two views) and orion-body-roam (login and password).

## Evals run

No eval harness exists for hooks. Read-only runs against the live database and .env files are the check:

```text
main 79e76231834b = deployed        READY, 0 services, 2.0 s
PR #5949                            READY, 0 services, 8.5 s
PR #5950 at 3147bed59385            READY, 21 services; 2 migrations and 12 grants left to the pull, 30.6 s
PR #5908 before its merge           BLOCKED: the pull refuses manual_migration_orion_want_life_v1.sql, 33.3 s
main 8a6d3a67536c after its merge   BLOCKED by the same file, 18 services planned, 37.7 s
after the first Orion review:
main f2eeb0bde4ac                   BLOCKED by the same file, and by the want-of-life read grant that is merged and not live; 26 services, 46.9 s
PR #5950 at a4c76ba67250            ADDS NO BLOCKER, but main has one; the live curiosity_question_ask is its version 0980c267d8d3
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

Also: a pull request from a fork is refused, because a stranger's files are not read next to the live settings. Juniper can waive that for one command.

A second review looked at the changes after Orion's first review, also by hand. It found 10 things, all fixed. The three that mattered:

- Finding: main's planner read main's own rebuild map, so a pull request that changed the map could pass wrongly.
  - Fix: the map is read from the pull request's tree.
  - Evidence: test_main_judges_the_files_of_the_pull_request_and_not_its_own.
- Finding: the advice for taking a grant back could remove a read that main grants, and never cleared.
  - Fix: it compares column by column with what main's files open.
  - Evidence: test_what_main_opens_is_never_called_left_open. It runs the advice and looks again.
- Finding: a waiver could be logged although nobody was asked.
  - Fix: the log needs the question about that very call.
  - Evidence: test_a_command_that_ran_without_the_question_is_not_a_waiver.

## Orion's first review

1. Orion could not read which read grants were applied, although the wiki said so. The wiki is corrected. The grant file is on main and waits: scripts/sql/2026-12-24_grant_orion_readonly_read_grant_applied.sql (issue #5870).
2. Nothing named a live view whose pull request was closed. The check does now, and tells the session that owned it.
3. "Could not check" and "blocked" are different words now, and each is one line where Orion can read it.
4. The waiver was a variable that any session could set. Now it is a question to Juniper.
5. The check ran the branch's code next to the live settings. It runs main's now.
6. Zero services says NOTHING TO DEPLOY. A migration that the pull refuses now counts without any service, too.
7. The version check runs in CI on the real table, made from its migration.
8. A missing hook file refuses gh pr ready, and the deploy run ends with a warning. The gate always looks again, whatever is saved.

## Orion's second review

1. The log folder is made when it is missing. When the log cannot be written, the refusal or the question says so.
2. Each deploy writes one line there: are both hooks installed and current.
3. Measured at 32 services and 16 open pull requests, on a busy host: 58 to 94 seconds of the 235. The scan for leftovers took 93 seconds for 100 applied files before, and takes 3 now, however many there are. A check that runs out of time and a wait that ends without a wake-up each leave a line.
4. The check asks each database session whether it can write, right after it connects. One that can ends the check.
5. Each blocker on main says since when it was seen. Read grants from before the last deploy are named too: 10 of them today. Before, the check looked only at files that the next pull brings.
6. The scan for leftovers says how many applied files it read. None, or one that does not say what it opened, is "could not check".
7. A python without the packages refuses every pull request, with the package named.

Two more reviews read these changes and the fixes of the round before. They found 12 things. All are fixed except one small one, under Risks. The two that mattered: the take-back command could take a column that main opens, and gh pr ready inside a quoted $(...) was not seen.

## The deploy of 2026-12-26

Juniper pulled 5a05f2a851 while one migration was still missing. orion-sql-writer was refused and five services were skipped. The check called that state a pull that is still to come, and a new pull would have started nothing. Worse, the session start said nothing, and the waiting session took its pull request for deployed.

- The check says that the last deploy left them behind. It prints the fix, and then the command that starts them, with Juniper's yes.
- The session start, the wait for a merge and Stop go on until those services run. A test replays that state, with a small migration of the same kind.
- The same holds for a pull whose deploy was refused or killed, also when only a migration was left. Before, that read as READY.
- While a deploy runs, the answer is "could not check: a deploy is running now", and nobody is told to start anything.
- A read grant for Orion on a table that the same pull makes is a note now: a coding session applies it after the pull. It blocks only when a service needs it, or when its table is there already.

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
- Concern: gh pr ready takes longer: 58 to 94 seconds here with 32 services in the plan. Past 235 seconds the answer is "could not check". The refusal also holds for unattended runs.
- Mitigation: a refusal is not an act, and it says what to do.

- Severity: low
- Concern: scripts/hooks/pr_draft_gate.py, the older gate that waits for Orion's review, still misses some of the ways to write the command that the new hook sees.
- Mitigation: none here. It is another gate.

- Severity: low
- Concern: a view that somebody applied by hand from an older text of its file is not seen. A grant that no file on main names is seen already, at each session start (scripts/hooks/session_start_readonly_grants.py).
- Mitigation: the apply script writes a version row. Postgres stores a view rewritten, so its text cannot be compared cheaply.

- Severity: low
- Concern: while a check stays "could not check", the date of a blocker that went away and came back is the first one.
- Mitigation: the next full check corrects it.

- Severity: low
- Concern: UNVERIFIED that Claude Code keeps a background hook for its full 12 hours.
- Mitigation: Stop and the session-start line do not depend on it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5969
