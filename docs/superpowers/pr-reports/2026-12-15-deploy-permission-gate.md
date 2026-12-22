# Claude sessions need Juniper's yes before any deploy

## Why this exists

Claude sessions restarted live services without asking Juniper, and ran `git pull` on main, which rebuilds services. Written rules and memory notes did not stop it. On 2026-12-15 Juniper asked for a mechanism that does.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` and the issue list for deploy, permission, restart and rebuild. It applies the rule in `CLAUDE.md` that a repeated instruction becomes a failing gate.

## What came before

- PR #1984 made `git pull` on main rebuild the services it touched. That is why a pull is a deploy.
- PR #1987 narrowed that rebuild to the services the pull touched. The new prompt uses the same planner to name them.

## Related tickets

The request came directly from Juniper, so no issue came first. These three follow it:

- Orion cannot read the decision log, or how many merged commits are not running yet: issue #5143.
- Claude sessions on circe are not covered yet: issue #5144.
- Nobody has answered a real prompt yet, so yes and no are unproven: issue #5145.

## What this changes

When a Claude session tries to deploy, restart or stop a live service, Juniper gets a yes/no prompt that says what Claude claims, which services a pull would rebuild, and the command. Without a stated reason the command is refused before Juniper is asked. A session with nobody at the keyboard cannot deploy.

## What this does not do

- It does not stop a session that sets out to get around it. It reads command text.
- It does not cover Claude sessions running on circe, hermes or hecate until main is pulled there once. That pull installs the hook. Commands sent to those hosts over ssh from this host are covered.
- It does not change Juniper's terminal, Hub, cortex or cron.

## Summary

- New hook `scripts/hooks/deploy_permission_gate.py` finds deploy, restart, stop and live-checkout pull commands, including over ssh, in scripts, wrappers and heredocs.
- A command needs `ORION_DEPLOY_ASK="<which services, what stops, how long>"` in front. That text is shown to Juniper. It approves nothing.
- `safe_docker_build.sh` and `rebuild_services_from_git_diff.sh` refuse inside a Claude session that did not ask.
- The deploy scripts also refuse when the hook is not installed for the account, and each deploy run on main installs or refreshes the hook.
- In `bypassPermissions` mode the hook refuses, because a prompt is not certain there.
- Every decision leaves one line in `~/.orion/deploy_permission.jsonl`: refused, asked, or ran. "Ran" after "asked" is Juniper's yes.
- The prompt for one service names the running containers it can stop, read from docker.
- The hook also reads commands run through the context-mode MCP tools, which do not use Bash.
- At session start, `scripts/check_rebuild_log.py` reports a Claude session that deployed with no recorded yes.
- `scripts/install_deploy_permission_gate.py` installs the hook in the user settings, so sessions in old worktrees are covered. A session-start check reports a missing or stale copy.

## Outcome moved

Unapproved deploys by Claude sessions: from possible at any time to refused.

## Current architecture

The post-merge hook on the primary checkout runs `rebuild_services_from_git_diff.sh`, which calls `safe_docker_build.sh` per service. Nothing in that path asked who started it.

## Architecture touched

Claude Code user settings, two deploy scripts, the repo's session-start hooks.

## Files changed

- `scripts/hooks/deploy_permission_gate.py`: the hook
- `scripts/install_deploy_permission_gate.py`: install, check, remove
- `scripts/check_rebuild_log.py`: reports the new PERMISSION_HOOK step when it fails twice, and a deploy with no recorded yes
- `scripts/replay_deploy_permission_gate.py`: replays past sessions and counts missed deploys
- `scripts/safe_docker_build.sh`, `scripts/rebuild_services_from_git_diff.sh`: refuse an unasked Claude session
- `.claude/settings.json`: session-start check that the installed hook is current
- `.github/workflows/orion-static-gates.yml`, `tests/conftest.py`, `tests/scripts/test_deploy_permission_gate.py`, and three other test files in `tests/scripts/`: tests
- `CLAUDE.md`, `docs/agent-contract/docker-deploy.md`: the rule and how it works

## Schema / bus / API changes

None.

## Env/config changes

No service env keys. `ORION_DEPLOY_ASK` is a per-command variable, not a setting, so no `.env_example` changed.

## Tests run

```text
hook, deploy script, migration gate and contract docs suites: 367 passed (2026-12-15 12:50Z, after round 3)
```

## Evals run

```text
python3 scripts/replay_deploy_permission_gate.py --days 5 --show   (2026-12-15 11:01Z)
18,935 commands (11,276 different) in 60 sessions. 38 flagged (27 different).
Deploys the wrapper announced on the agent board: caught 2, missed 0, no session id to check 142.
The wrapper has stamped the session id since 2026-07-17, so those 142 were not started by a command of a Claude session on this host.
The 2 are the durable-runs restarts of 2026-12-15 09:30Z and 09:32Z that Juniper had not approved.
Two is a small sample. Raw docker and commands to other hosts are not in this count.
Many flagged rows are the hook's own author and reviewer testing sample commands.
Time: reading one command 0.11 s at most. A pull prompt adds about 1 s of git fetch and 1 to 3 s of planner.
```

## Docker/build/smoke checks

```text
Installed live on athena 2026-12-15 10:14Z. In a running session, "docker compose ... up" on a
file that does not exist was refused by the hook; an ordinary command ran.
```

## Review findings fixed

- Finding: deploy scripts run over ssh, such as hecate.sh, were not seen.
  - Fix: the same path in the local checkout is read; an unreadable remote script with a compose verb counts as a deploy.
  - Evidence: DEPLOYS cases in the test file.
- Finding: an apostrophe in a heredoc commit message hid a later restart.
  - Fix: heredoc bodies are skipped, and unreadable text that names a deploy is refused.
  - Evidence: same.
- Finding: the prompt could name too few services after a refused rebuild.
  - Fix: it starts from the last deployed commit, as the rebuild script does.
  - Evidence: test_the_pull_prompt_names_the_services_from_the_real_diff.
- Finding: Juniper could say yes and the script still refuse.
  - Fix: main being behind is checked before asking; a person at a terminal is never refused.
  - Evidence: same test, and test_a_person_at_a_terminal_is_not_refused.
- Finding: a hung docker could time the hook out, which lets the command through.
  - Fix: one docker call for all names, and a time limit that ends in a prompt.
  - Evidence: test_a_hung_docker_still_gets_an_answer_before_the_hook_times_out.
- Finding: the installer loosened the settings file's permissions.
  - Fix: the mode is kept.
  - Evidence: installer test.

- Finding (Orion, round 2): a git that hangs read as "not a checkout", so a pull ran unasked.
  - Fix: the checkout is found by reading files, without git.
  - Evidence: test_a_git_that_hangs_does_not_hide_a_pull; the old hook gives no answer on the same input.
- Finding (Orion, round 2): a repeated sentence could pair a yes with an earlier no.
  - Fix: the call id decides; the sentence is used only when an id is missing.
  - Evidence: test_a_yes_is_never_credited_to_an_earlier_no.
- Finding (Orion, round 2): a missing hook was silent.
  - Fix: the deploy scripts refuse without it, and each deploy run installs it.
  - Evidence: test_deploy_scripts_refuse_an_unasked_claude_session_only, test_deploy_run_installs_the_permission_hook_where_claude_is_used.
- Finding (keep-up review): an empty .git folder inside the live checkout hid a pull. Git walks past such a folder; the hook stopped at it.
  - Fix: a .git folder counts only when it holds a HEAD file.
  - Evidence: test_an_empty_git_folder_does_not_hide_a_pull fails on the previous hook.
- Finding (keep-up review): three tests failed when the caller set CLAUDE_CONFIG_DIR.
  - Fix: the test setup removes it.
  - Evidence: the suite passes with the variable set.
- Finding (keep-up run): one test wrote two rows to the real decision log on athena (11:01Z and 11:02Z, no session id).
  - Fix: the test uses its own home folder. The two rows are still in the log.
  - Evidence: the log did not grow during the full run.

- Finding (Orion, round 3): commands run through the context-mode MCP tools never reached the hook.
  - Fix: the matcher and the reader cover ctx_batch_execute (ctx_batch in newer versions), ctx_execute and ctx_execute_file.
  - Evidence: test_commands_run_through_the_context_mode_tools_are_read_too. No such call exists in 21 days of transcripts on athena.
- Finding (Orion, round 3): an installed hook that a session did not load was silent.
  - Fix: the session-start check compares the agent board with the decision log. The wrapper writes its board line last, so a preflight or a refused deploy leaves none.
  - Evidence: test_a_deploy_with_no_recorded_yes_is_reported, test_a_preflight_writes_no_board_line.
- Finding (subagent review, round 3): shell code in ctx_execute_file was read as Python, and the newer tool name ctx_batch was not covered.
  - Fix: the language decides how the code is read; ctx_batch is in the matcher.
  - Evidence: the same test, with a case for each.
- Finding (subagent review, round 3): a yes after a long wait was reported as "not asked", and a later unrelated yes hid a deploy.
  - Fix: a yes counts only for the question it names (asked_at).
  - Evidence: three cases in test_a_deploy_with_no_recorded_yes_is_reported.
- Finding (subagent review, round 3): a malformed log row crashed the session-start check.
  - Fix: such a row is skipped.
  - Evidence: same test.

## Restart required

```text
No restart required. The deploy-script refusals take effect when main is pulled on each host.
```

## Risks / concerns

- Severity: medium
- Concern: no prompt has been answered yet. The prompt was seen on athena in auto mode at 10:15Z. It closed at 12:15Z with no answer, and the command never ran. What a yes and a no do is UNVERIFIED (issue #5145).
- Mitigation: an unanswered prompt does not run the command.
- Severity: medium
- Concern: the copy installed on athena is from commit 353214c969, before the round 3 fixes, so it does not read the context-mode tools. circe has no hook (issue #5144).
- Mitigation: the first deploy run after the merge refreshes it on each host. UNVERIFIED live until a PERMISSION_HOOK line appears in `~/.orion/post_pull_rebuild.log`.
- Severity: low
- Concern: Claude's sentence only has to have four words. Nothing checks that it is true.
- Mitigation: the prompt adds lines the hook computes itself.
- Severity: low
- Concern: `! git pull` typed inside a Claude session may update the files and then refuse the rebuild.
- Mitigation: the refusal prints the command to finish. A normal terminal is not affected.
- Issues opened: issue #5143, issue #5144, issue #5145. Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
