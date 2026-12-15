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
- It does not cover Claude sessions running on circe, hermes or hecate until the installer runs there. Commands sent to those hosts over ssh from this host are covered.
- It does not change Juniper's terminal, Hub, cortex or cron.

## Summary

- New hook `scripts/hooks/deploy_permission_gate.py` finds deploy, restart, stop and live-checkout pull commands, including over ssh, in scripts, wrappers and heredocs.
- A command needs `ORION_DEPLOY_ASK="<which services, what stops, how long>"` in front. That text is shown to Juniper. It approves nothing.
- `safe_docker_build.sh` and `rebuild_services_from_git_diff.sh` refuse inside a Claude session that did not ask.
- Every decision leaves one line in `~/.orion/deploy_permission.jsonl`: refused, asked, or ran. "Ran" after "asked" is Juniper's yes.
- The prompt for one service names the running containers it can stop, read from docker.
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
- `scripts/replay_deploy_permission_gate.py`: replays past sessions and counts missed deploys
- `scripts/safe_docker_build.sh`, `scripts/rebuild_services_from_git_diff.sh`: refuse an unasked Claude session
- `.claude/settings.json`: session-start check that the installed hook is current
- `.github/workflows/orion-static-gates.yml`, `tests/conftest.py`, `tests/scripts/test_deploy_permission_gate.py`: tests
- `CLAUDE.md`, `docs/agent-contract/docker-deploy.md`: the rule and how it works

## Schema / bus / API changes

None.

## Env/config changes

No service env keys. `ORION_DEPLOY_ASK` is a per-command variable, not a setting, so no `.env_example` changed.

## Tests run

```text
hook, deploy script, migration gate and contract docs suites: 447 passed
```

## Evals run

```text
python3 scripts/replay_deploy_permission_gate.py --days 5 --show   (2026-12-15 11:01Z)
18,935 commands (11,276 different) in 60 sessions. 38 flagged (27 different).
Deploys the wrapper announced on the agent board: caught 2, missed 0, no session id to check 142.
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

## Restart required

```text
No restart required. The deploy-script refusals take effect when main is pulled on each host.
```

## Risks / concerns

- Severity: medium
- Concern: no prompt has been answered yet. The prompt was seen on athena in auto mode at 10:15Z and was still waiting at 10:57Z; the command had not run. What a yes and a no do is UNVERIFIED (issue #5145).
- Mitigation: an unanswered prompt does not run the command.
- Severity: medium
- Concern: the copy installed on athena is the first version, without the decision log and the container list. It must be refreshed after the merge. circe has no hook (issue #5144).
- Mitigation: the session-start check on main reports a stale copy.
- Severity: low
- Concern: Claude's sentence only has to have four words. Nothing checks that it is true.
- Mitigation: the prompt adds lines the hook computes itself.
- Severity: low
- Concern: `! git pull` typed inside a Claude session may update the files and then refuse the rebuild.
- Mitigation: the refusal prints the command to finish. A normal terminal is not affected.
- Issues opened: issue #5143, issue #5144, issue #5145. Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
