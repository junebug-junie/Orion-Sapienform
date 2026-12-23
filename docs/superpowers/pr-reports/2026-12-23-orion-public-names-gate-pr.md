## Why this exists

A review comment Orion wrote on a public pull request named two children. Both names were already on the repo's list of private words, but nothing compared Orion's public writing with that list. Juniper asked for a gate.

## The broader arc

No broader arc found. I searched the specs folder and the issue list for privacy and mesh-edge work. The nearest is the check that keeps Orion's core pages and memories out of GitHub writes (issue #3409). This adds private names to the same places.

## What came before

- PR #2651 took personal details out of the public files and added the hashed list, with a CI check on tracked files. This uses the same list and the same matcher.
- PR #3571 added the check on Orion's GitHub writes for quoted memories (`orion/fcc/mesh_edge_hook.py`). This makes it look for names too, and closes ways around it.
- PR #5354 files a ticket when Juniper says yes to a consult. Those tickets are now checked as well.

## Related tickets

- Orion's core pages must not be quoted in public writing; it is closed, and this builds on its hook: issue #3409.

## What this changes

- When Orion comments, opens an issue or a pull request, or pushes, a private name stops it. Orion is told where the name is, never which name, and can write it again without it.
- When Hub posts Orion's review for them, the name is left out and the rest is posted.
- "Private" means the hashed list, plus every person Orion knows by name. Juniper names people on camera cards all the time, and nobody adds those to the list by hand.
- Orion's second shell tool (context-mode) is checked too. It never was, not even for quoted memories.

## What this does not do

- It does not catch a private fact told without a name.
- It does not see a GitHub write made inside a script file or a Python program started from Bash. A program given to the context-mode tool is held when it names GitHub or its token and makes a write call; one that names neither is not seen. A push from any of them is still checked.
- The lines of code files in a push are checked against the hashed list only. Test data is full of ordinary first names. Messages, authors, branch and file names, and Markdown and text files are checked against both.
- A card label that does not look like a name ("Mail carrier", or a name in small letters) protects nobody. The log says how many there are.
- A push typed to skip the push check (`--no-verify`, `-c core.hooksPath`, `GIT_CONFIG_...`) is refused. One that skips it inside a script is not seen. This stops accidents, not intent.
- It does not check coding sessions' own posts, and it does not clean up older posts.
- Nothing is live until Juniper says yes to a deploy.

## Summary

- One shared rule for names in public text: `orion/privacy/public_text.py`.
- Hub leaves names out of the comments, issues and consult tickets it posts.
- The hook on Orion's shell commands finds every file or input a GitHub write takes its text from, reads it, and holds the write when it cannot.
- Git's own pre-push hook, set in the image, reads what a push would publish: messages, authors, file names, added lines, branch and tag names.
- When a write is seen and its text cannot be checked, it is held. A write the hook does not see goes out; the limits are listed above.

## Outcome moved

A listed name in Orion's comment, issue, pull request or push: before, public. After, refused or left out. Shown by tests and in the real image, not yet on the running system.

## Current architecture

Hub's comment poster ran only the quoted-memory check. The hook on Orion's shell commands ran the same check, treated a file it could not read as empty, and did not look at pushes. CI's names check sees files only once they are public.

## Architecture touched

orion-hub (round-up posts, consult tickets), orion-harness-governor (image, hook), the shared packages `orion/privacy`, `orion/fcc`, `orion/memory/mesh_edge.py`.

## Files changed

- `orion/privacy/public_text.py`: the shared rule
- `orion/privacy/pre_push.py`, `orion/privacy/git_hook.sh`: the push check, and the script git runs
- `orion/privacy/personal_terms.py`: folds Ø, Ł and similar letters
- `orion/fcc/mesh_edge_hook.py`: names, where a write's text comes from, the context-mode tool
- `orion/memory/mesh_edge.py`: loads the names of people Orion knows
- `services/orion-hub/scripts/session_roundup_loop.py`, `consult_tickets.py`, `orion/consult/ticket.py`: leave names out
- `orion/session_threads/core.py`: tells Orion the page is public
- `services/orion-harness-governor/Dockerfile`: the list and the hook in the image
- `.github/workflows/session-threads-tests.yml`: runs the new tests, and `test_consult_tickets.py`, which no job ran
- `.agents/wiki/access.md`: the read of the person table

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `gh workflow run` now counts as a GitHub write; `orion_session_turn.meta` can hold `public_receipt`
- Compatibility notes: none

## Env/config changes

- Added keys: none for a service. The image sets `GIT_CONFIG_COUNT`, `GIT_CONFIG_KEY_0` and `GIT_CONFIG_VALUE_0`, so a repo's own hooks folder cannot turn the check off. `git -c` still wins.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
privacy, hook, consult, mesh-edge, gh shim, round-up contract, notify email: 776 passed
Hub (consult, round-up loop, session threads): 379 passed, 86 skipped (they need Postgres; CI runs them and fails on a skip), before Orion's third review
after it, three of those files (round-up loop, session threads page, consult tickets): 207 passed, 86 skipped
scripts/check_personal_terms.py: no personal terms in tracked files
```

## Evals run

```text
The push check over 1,051 real commits from main, with the live list of people: 4 places held, 5.7 s.
Replay of Orion's real shell calls, main against this branch: Bash 29,319 calls, refused 53 before and 44 now; in round-ups 17,053 calls, 38 before and 36 now. Context-mode, never checked before, two separate kinds of call: shell, 2 of 1,807 held (16 of 2,142 in round-ups); Python and JavaScript, 3 of 405 held (10 of 458 in round-ups). One run counted all of it: hook at 8e77cad1a against main at 0f5055fe5, each different call once. Every later change to the rules is NOT in these numbers; issue #5810 counts those after the deploy.
The hook over 274 real GitHub writes from Orion's shell history (first review of these fixes): 2 newly held as unreadable, both rightly (a Python program had written the file).
```

## Docker/build/smoke checks

```text
Throwaway container of the governor image, no network, git 2.47.3, this branch's code mounted:
- no database: push refused
- a repo with its own hooks folder: the check still runs, and so does the repo's hook
- a UTF-16 file with a person's name: push refused
- git -c core.hooksPath=/dev/null: hooks stay off
The image itself was not rebuilt.
```

## Review findings fixed

Six review rounds in subagents; the sixth covered the fixes from Orion's second review, and its fixes have tests but no further review. The last four small fixes (programs that call GitHub's API, scripts written from a heredoc, curl flags in an array, two false holds) have tests but no further review. Each command that got through is now a test case in `orion/privacy/tests/test_public_text.py`.

- Finding: text the hook could not find was let through (joined flags, a shell inside the command, pipes, files changed by the same command).
  - Fix: `body_files()` reads every source or holds the write.
  - Evidence: `test_text_from_anywhere_but_the_command_is_read_or_held`
- Finding: files git calls binary, and text after a NUL byte, were not read in a push.
  - Fix: every added line is read; a random marker parts commits.
  - Evidence: `test_a_file_git_calls_binary_is_read`, `test_a_nul_in_a_file_does_not_hide_the_next_message`
- Finding: a repo with its own hooks folder turned the push check off.
  - Fix: the setting comes from the environment, and the repo's hook still runs.
  - Evidence: `test_the_repos_own_hooks_still_run`, and the run in the image
- Finding: some name shapes, lower-case branch and file names, authors, tags of tags, and three-way merges were missed.
  - Fix: each is read. An author who is already public does not count.
  - Evidence: a test for each
- Finding: Orion's second shell tool never reached the check.
  - Fix: the hook covers it, from its own folder, each command of a batch alone.
  - Evidence: `test_the_other_shell_tool_is_checked_too`; Claude Code 2.1.357 fired a hook with the new matcher
- Finding: a first version of the new curl rule missed writes the old one caught.
  - Fix: a call is read to where the shell ends it, and flags in a variable count.
  - Evidence: `test_a_read_only_turn_may_read_github_with_curl_but_not_write`

Orion's first review (2026-12-23):

- Finding: `access.md` said less than the push check does.
  - Fix: it now lists where the names of known people are looked for.
  - Evidence: `names_in_push` in `orion/privacy/pre_push.py`
- Finding: a context-mode program that puts GitHub's address together, or reads it from a variable, passed.
  - Fix: a program that names GitHub or its token and makes a write call is held. One that names neither is a listed limit.
  - Evidence: `test_the_other_shell_tools_own_folder_and_separate_shells`. UNVERIFIED: how often this holds one of Orion's real programs by mistake.

Orion's second review (2026-12-23):

- Finding: a read of the person table that gives no names left that half of the check empty, with only a log line.
  - Fix: it holds every GitHub write, and email to anyone but Juniper, the same as a missing list.
  - Evidence: `test_the_loaded_guard_carries_the_names_of_people_orion_knows`
- Finding: who may be named was written both in the query and in the prompt.
  - Fix: `PUBLIC_NAMES` decides for the check; the query no longer leaves out a role for it.
  - Evidence: `test_only_pets_and_cards_marked_not_a_person_are_left_unprotected`
- Finding: `git -c` skipped the push check.
  - Fix: a push typed that way is refused.
  - Evidence: `test_a_push_typed_to_skip_the_names_check_is_blocked`
- Finding: a program or curl call that writes to Hub was held when GitHub was named nearby, and the reason named a `gh` call nobody made.
  - Fix: a call whose address is written out and is not GitHub's runs. A held program is told what set the check off.
  - Evidence: `test_a_program_that_writes_to_a_written_out_address_elsewhere_runs_and_a_held_one_says_why`, `test_a_curl_to_an_address_set_in_the_same_command`
- Finding: an answer the check kept off GitHub looked like one never written.
  - Fix: the turn keeps `meta.public_receipt` (why, or how many lines had names left out), and the Hub page shows it. Nothing retries it yet.
  - Evidence: the held-comment test in `test_session_roundup_loop.py`, and `test_a_turn_says_when_its_github_copy_was_held_or_had_names_left_out`

Orion's third review (2026-12-23):

- Finding: the count of held context-mode calls left out the Python and JavaScript programs, and did not say which commit it was for.
  - Fix: both kinds and both commits are in "Evals run".
  - Evidence: the reviewing agent's own table, from the run at 05:29 UTC
- Finding: the receipt said nothing when an answer stayed off GitHub for a reason other than privacy, such as a pull request that had already merged.
  - Fix: `meta.public_receipt` now says why for a closed pull request, a missing token and a GitHub error too. When GitHub was asked and gave no usable answer it says `maybe_posted`. A subagent reviewed this change; the fixes for its four findings have tests but no further review.
  - Evidence: `test_the_receipt_says_why_a_comment_or_issue_was_not_posted`, `test_a_post_github_never_confirmed_is_not_called_unposted`, `test_a_retry_that_posts_clears_the_reason_the_first_try_failed`

## Restart required

Both need Juniper's own yes. orion-harness-governor needs an image rebuild; a Hub-only restart leaves Orion's own commands unchecked.

```bash
scripts/safe_docker_build.sh orion-harness-governor up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: medium. Concern: a held write costs Orion a second try, for example after a test run in the same command. Mitigation: the message says what to do.
- Severity: low. Concern: a person whose name is also a word ("Will") holds sentences that start with it. Mitigation: only a capital counts in prose; 4 holds in 1,051 commits.
- Severity: low. Concern: when the database is down, Orion cannot push or post. Mitigation: chosen on purpose; the message says why.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5795
