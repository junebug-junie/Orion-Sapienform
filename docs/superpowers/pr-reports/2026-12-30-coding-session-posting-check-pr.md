# Coding sessions' GitHub posts are checked for private words before they go out

## Why this exists

Private details kept reaching this public repo through pull requests, comments and commit messages written by coding sessions. Orion's own posts pass a check first. Coding sessions had none.

## The broader arc

This is part of keeping private life out of a public repo (issue #6053). PR #6047 and PR #6065 cleaned the files. This stops the same thing from happening again in posts and pushes.

## What came before

- PR #5871 built the check for what Orion writes. This uses the same word lists and the same command reader.
- PR #6047 replaced private text in test examples and old documents.
- PR #6065 did the same for the last two example files.

## Related tickets

- Whether public pull request and issue text holds private words, and what to do about it: issue #6053. The count is done and Juniper said on 2026-12-30 to clean it up. This is the check she agreed to. The ticket stays open until the old versions of edited posts are deleted.
- Which example files still need cleaning, including Juniper's last name: issue #6033. This takes the last name out of 16 files. The AI Town files and two package files keep it.

## What this changes

- A coding session's GitHub post is refused when it holds a private name, or words from Juniper's chat, her card answers or Orion's memories. The session is told what matched and how to rewrite it.
- A coding session's push is refused when a commit message, author, branch, file name or text document holds a private name, a commit message holds such words, or a text document holds words from her chat.
- Words that already stand in a file on main are let through. Most matches in old posts were one database command.
- Orion sees no difference. Their own check, prompts, settings and memory do not change.
- Orion approves it, with questions. All three rounds are answered on this pull request.

## What this does not do

- It does not see what Juniper types to a coding session, reworded text, short quotes, chat words inside pushed code, or a post made by a script or a GitHub MCP tool.
- It does not know the words Juniper took back with "Forget this". Only Hub can answer that, and each question would use up Orion's daily allowance.
- It does not clean anything that is already public. That was done by hand, and old versions still have to be deleted on GitHub.
- It does not check Juniper's own terminal.
- CI does not read pictures, archives, model files or files over 4 MB for the last name. A hand check on 2026-12-30, with the archives unpacked, found nothing in them.
- Orion's own posts are not held to the last name. Orion asked for that; Juniper said on 2026-12-30 that it is not needed. The second list binds coding sessions and tracked files only.
- It does not rewrite git history.

## Summary

- New `scripts/hooks/public_text_gate.py`, used by a Claude Code hook for `gh` posts and by git's pre-push hook for pushes.
- Both refuse when the database does not answer, and when the text cannot be read before the command runs.
- Session start says so when the pre-push part is not installed.
- Juniper's last name is out of 16 tests and documents. One count in a replica example row lost a surname, so its stored digest changed.

## Outcome moved

Replayed over 3,931 real posts by coding sessions and Juniper since 2026-12-10: 8 would have been held. At least 4 of those quote private text. The slowest took 4 seconds.

## Current architecture

`orion/fcc/mesh_edge_hook.py` and `orion/privacy/pre_push.py` guard Orion's containers only. Coding sessions on the host had the draft and brief checks, and an env check on push.

## Architecture touched

Claude Code project hooks, the host's git pre-push hook, one CI job. No service.

## Files changed

- `scripts/hooks/public_text_gate.py`: the check.
- `.claude/settings.json`: runs it before each Bash call, with a limit of 150 seconds.
- `scripts/git_hooks/pre-push`: runs it for a coding session's push, from the primary checkout's copy.
- `config/privacy/personal_terms_files.sha256`, `scripts/check_personal_terms.py`: the last name is refused in files outside AI Town.
- `scripts/hooks/session_start_worktree_summary.py`: says when the pre-push part is missing.
- `tests/scripts/test_public_text_gate.py`, `.github/workflows/session-threads-tests.yml`: tests, and CI runs them.
- `.agents/wiki/access.md`: the rule, its limits and the override.
- 16 tests, documents and one script comment, plus one digest: the last name.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: a coding session's post or push can be refused. Override, Juniper's call only: `ORION_ALLOW_PUBLIC_TEXT=1`.
- Compatibility notes: text built when the command runs, such as `--body "$(cat ...)"`, and `gh pr create --fill` are refused. About 6% of recent `gh` writes were built that way. Use `--body-file`.

## Env/config changes

- Added keys: none in any service. `ORION_ALLOW_PUBLIC_TEXT` is read from the command only.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
tests/scripts/test_public_text_gate.py                                       100 passed
that file, orion/privacy/tests, test_mesh_edge_hook.py, test_no_personal_terms.py, test_install_git_safety_hooks.py 719 passed (before the fixes from Orion's review; without test_mesh_edge_hook.py, 383 passed after them)
the same without test_mesh_edge_hook.py, after Orion's second review            387 passed
the same plus test_orion_session_thread_hooks.py, after Orion's third review     527 passed
orion/person_model/tests                                                    131 passed (with rapidfuzz and jellyfish added)
orion/curiosity/replica                                                     passed
Hub concept atlas 45, topic foundry 5, substrate adapter                    passed
```

## Evals run

```text
Replay over 3,931 real posts: 8 held, slowest 4.1 s. Its script is not in the repo, because it reads private data.
Old and new command reading, side by side over 12,547 real commands: 92 more posts can now be read instead of refused. No post with text is let through that was held before.
Live, against the real database, after Orion's second review: a clean post passes in 1.1 s, a post with a chat quote is refused in 2.8 s, and a post is refused when the database is away.
Chat words already in documents: 285 of 3,497 on this branch. 230 of them only hold the database command.
Chat words in documents: 3,313 changed documents in 2,036 commits since 2026-12-20. One would have been held.
Live, against the real database (before the second review's fixes): a clean post passes in 6 s, a post with a chat quote is refused in 5 s, this branch's push check passes in 5 s.
```

## Docker/build/smoke checks

```text
Not needed. No service or image changes.
```

## Review findings fixed

A review in a subagent found eight problems. A second review, of those fixes, found nine more. All are fixed and have tests.

- Finding: a commit and a push in one command, a push of another branch, and some spellings of `git push` were not checked.
  - Fix: pushes are now checked by git's own pre-push hook, which knows what is sent.
  - Evidence: `test_a_push_is_judged_by_what_it_sends`, `test_gits_own_hook_runs_the_check_for_a_session_only`.
- Finding: the override worked from inside a post's text.
  - Fix: it counts only in front of the post itself.
  - Evidence: `test_the_override_counts_only_in_front_of_the_post`.
- Finding: harmless commands that name `gh` were refused.
  - Fix: a command that carries no text is left alone.
  - Evidence: `test_commands_that_post_no_text_are_left_alone`.
- Finding: `gh pr create --fill` published unread text.
  - Fix: it is refused.
  - Evidence: `test_text_from_commits_and_a_push_that_skips_the_check_are_held`.
- Finding: the documents claimed more than the code did.
  - Fix: the limits are listed in the script and the wiki.
- Found while testing: one long post took 160 seconds, longer than the hook may run, and then it would have gone out.
  - Fix: the repo is searched once per kind of text, and not at all for a very long copy.
  - Evidence: `test_the_repo_is_searched_once_for_each_kind_of_text`; the same post now takes 12 seconds.

From the second review:

- Finding: a post in the same command as a GraphQL read went out unchecked.
  - Fix: each call in a command is judged by itself.
  - Evidence: `test_each_way_to_post_is_read`.
- Finding: `--fill` in other spellings, and labels, milestones and new repo names, were not read.
  - Fix: they are.
  - Evidence: `test_text_from_commits_and_a_push_that_skips_the_check_are_held`, `test_each_way_to_post_is_read`.
- Finding: the override covered later posts in the same command.
  - Fix: it counts only when the command holds one post.
  - Evidence: `test_the_override_counts_only_in_front_of_the_post`.
- Finding: Juniper's own terminal could be checked, inside a tmux that a session started.
  - Fix: a push typed at a terminal is left alone.
  - Evidence: `test_a_push_typed_at_a_terminal_is_not_checked`.
- Finding: posts with a pull request number in a variable, or a dollar sign in single quotes, were refused.
  - Fix: only a variable in the text itself holds a post.
  - Evidence: `test_a_variable_that_is_no_text_does_not_hold_a_post`, `test_text_from_a_variable_is_held`.
- Finding: some typed ways to skip the push check were missed, such as `rtk git push --no-verify`.
  - Fix: they are refused.
  - Evidence: `test_a_push_that_skips_the_check_is_held`.
- Finding: a commit that the remote branch already holds was judged again.
  - Fix: it is left out.
  - Evidence: `test_a_commit_the_remote_branch_has_is_not_judged_again`.
- Finding: the test of git's own hook passed even when the hook handed over nothing.
  - Fix: it now compares what the check received.

From Orion's first review:

- Finding: after the install, Orion's own pushes would have been judged by this check as well.
  - Fix: they are left to Orion's own check.
  - Evidence: `test_orions_own_push_is_not_judged_by_this_check`.
- Finding: nothing stopped Juniper's last name from coming back in a code file.
  - Fix: a second list, for files and coding sessions only. The AI Town files and the package files are allowed.
  - Evidence: `test_a_word_listed_for_files_is_found_outside_its_allowed_places`.
- Found while answering: a command that only names `gh` before another word was refused.
  - Fix: only real `gh` commands count.
  - Evidence: `test_commands_that_post_no_text_are_left_alone`.

From Orion's second review:

- Finding: a check that ran out of time would have let the post through.
  - Fix: after 100 seconds it refuses. The hook's own limit is 150.
  - Evidence: `test_a_check_that_takes_too_long_refuses`.
- Finding: the push check was skipped in silence when its file or Python was missing.
  - Fix: the push goes ahead with a warning.
  - Evidence: `test_a_push_says_so_when_the_check_is_missing`.
- Finding: chat words in a pushed document were not looked for, though Orion's own check does.
  - Fix: they are now.
  - Evidence: `test_chat_words_in_a_pushed_document_are_held`.

From Orion's third review:

- Finding: a waived push, or one whose check was missing, left no trace.
  - Fix: each is a line in `~/.orion/public_text_gate.log`, and session start shows the last day. The line never holds the text.
  - Evidence: `test_what_goes_out_unchecked_is_written_down_and_shown`.
- Finding: an installed hook that is out of date looked fine.
  - Fix: session start compares it with the primary checkout's version.
  - Evidence: `test_session_start_warns_when_the_pre_push_block_is_missing`.
- Finding: the check read the database with the superuser login, written in the file.
  - Fix: it uses the read-only login of Orion's own check, from the live `.env`. With no login it refuses.
  - Evidence: `test_the_check_reads_with_the_read_only_login`, and the live run.

## Restart required

No service restart. After the merge and the next pull on the primary checkout, install the pre-push part once:

```bash
scripts/install_git_safety_hooks.sh .
```

Worktrees made before the merge get the post check only after they merge main.

## Risks / concerns

- Severity: medium
- Concern: while the database is down, coding sessions cannot post or push.
- Mitigation: the refusal says why, and Juniper can waive it for one command.

- Severity: low
- Concern: chat words that reach a file on main count as public, so later posts may repeat them. CI cannot look for them, because it has no database.
- Mitigation: pushed documents are read before they go out. `scripts/chat_words_census.py` counts what is on main, by hand.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
