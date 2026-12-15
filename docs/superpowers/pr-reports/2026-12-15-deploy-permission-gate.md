# Claude sessions need Juniper's yes before any deploy

## Why this exists

Claude sessions restarted live services without asking Juniper, and ran `git pull` on main, which rebuilds services. Written rules and memory notes did not stop it. On 2026-12-15 Juniper asked for a mechanism that does.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` and the issue list for deploy, permission, restart and rebuild. It applies the rule in `CLAUDE.md` that a repeated instruction becomes a failing gate.

## What came before

- PR #1984 made `git pull` on main rebuild the services it touched. That is why a pull is a deploy.
- PR #1987 narrowed that rebuild to the services the pull touched. The new prompt uses the same planner to name them.

## Related tickets

None. No issue was filed for this; the request came directly from Juniper.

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
tests/scripts/test_deploy_permission_gate.py + test_check_rebuild_log.py: 145 passed
deploy script, migration gate, contract docs and lane-door suites: 319 passed
```

## Evals run

```text
Replay of 11,821 real Bash commands from the last 5 days of sessions: 17 flagged, all 17 real
deploys, restarts or pulls. Slowest single check 0.11 s. The replay script is not committed,
because it reads private transcripts.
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
- Concern: the yes/no prompt itself is UNVERIFIED in a live auto-mode session at the time of writing. Claude Code's documentation says a hook's "ask" goes to the permission prompt in auto mode.
- Mitigation: a harmless live test follows; the result goes in a comment.
- Severity: low
- Concern: `! git pull` typed inside a Claude session may update the files and then refuse the rebuild.
- Mitigation: the refusal prints the command to finish. A normal terminal is not affected.
- Issues opened: none. Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
