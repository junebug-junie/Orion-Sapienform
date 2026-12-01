## Summary

- Builds the env-sync hardening spec from #4025. A stale `.env_example` can no longer overwrite a live `.env`.
- `--force` is gone. To replace a live value you now name the key: `--force-keys KEY <service>`. The script backs up first, takes a lock, writes atomically, and refuses when your branch is older than `origin/main`.
- `--check` is a read-only gate. On a pass it writes `<utc> <branch> <head-sha> ok` to `~/.orion/env-backups/check.log`.
- The draft-PR hook now refuses `gh pr create` and `gh pr ready` for a PR that touches an `.env_example`, unless that log has an `ok` line for the PR's HEAD. "Could not run" also refuses. It refuses `gh pr merge` too.
- The same hook now covers the GitHub MCP PR tools (create, update to ready, merge).
- A pre-push hook adds an extra check. The installer keeps the existing Git LFS pre-push hook working.

## Outcome moved

Failure mode closed: a session on an old branch ran `--force` and flattened live values. This happened at least twice: on 2026-09-03 five hub/governor keys, including a credential, and on 2026-09-08 two memory-consolidation URLs. Now an overwrite needs a named key, a current branch, and a backup. A PR that changes a template cannot open or leave draft until someone confirms the live `.env` matches.

## Current architecture

`scripts/sync_local_env_from_example.py` added missing keys by default. With `--force` it overwrote every diverged key in scope, using the template from whatever branch you were on. It took no backup and no lock, and it did a plain whole-file write. It printed "No changes needed" even when it skipped about 3,000 keys. No gate checked that a branch's template change had reached the live `.env`.

## Architecture touched

- Sync script: the CLI only. No bus, schema or env-key changes.
- Claude Code hooks: `pr_draft_gate.py` (Bash plus a new MCP registration in `.claude/settings.json`), and the session-start summary.
- Git hooks: a new `scripts/git_hooks/pre-push` and the installer block for it.
- `CLAUDE.md`: Implementation-mode steps 6-7 and the section 7 command block.

## Files changed

- `scripts/sync_local_env_from_example.py`: adds `--force-keys`, the `--force` stub, backups, the lock, the atomic write, the stale-branch guard, `--check` with its `check.log` lines, the honest summary, `--env-root`/`--backup-dir`.
- `scripts/hooks/pr_draft_gate.py`: adds the env gate keyed on `check.log`, the merge refusal, and the MCP path.
- `scripts/orion_session_thread_lib.py`: `pr_info` also asks gh for `headRefOid`.
- `.claude/settings.json`: PreToolUse matcher `mcp__.*[Gg]it[Hh]ub.*__(create_pull_request|update_pull_request|merge_pull_request)`.
- `scripts/git_hooks/pre-push`, `scripts/install_git_safety_hooks.sh`: the pre-push layer. It saves the pushed refs and replays them to an existing hook (Git LFS). A non-sh hook is kept whole and called.
- `scripts/hooks/session_start_worktree_summary.py`: warns when the pre-push block is missing.
- `Makefile`: `make env-check`.
- `CLAUDE.md`: the two-line rule (deferred until #4022 merged; it has).
- Tests in `tests/scripts/`: sync, session-thread hooks, installer.

## Schema / bus / API changes

- Added: CLI flags `--force-keys`, `--check`, `--env-root`, `--backup-dir`, `--lock-file`. Files `~/.orion/env-backups/{<service>.env.<stamp>,check.log,overrides.log}`, `~/.orion/env-sync.lock`.
- Removed: `--force` (now exits 2 and prints the `--force-keys` command).
- Renamed: none.
- Behavior changed: PR create/ready/merge gates above. `check.log` outcomes are `ok`, `cannot-run`, and `dirty` (passed, but uncommitted template edits, so HEAD was not what was compared).
- Compatibility notes: an old pasted `--force` command fails and prints the new one.

## Env/config changes

- Added/removed/renamed keys: none.
- `.env_example` updated: no.
- Local `.env` synced: not needed. `--check` against the real files exited 0: "Keys this branch added or changed: 0. Diverged on keys this branch did not touch: 11. Checked 1401 keys in 39 services. Not checked: 3089 keys in 91 services. 2 services have a template but no live .env: orion-lane-door, orion-office-env."
- Skipped keys requiring operator action: none.

## Tests run

```text
.venv/bin/python -m pytest -q -p no:cacheprovider tests/scripts/test_install_git_safety_hooks.py \
  tests/scripts/test_sync_local_env_from_example.py tests/scripts/test_orion_session_thread_hooks.py \
  tests/test_agent_contract_docs.py
153 passed
.venv/bin/python -m pytest -q -p no:cacheprovider tests/scripts/test_session_start_worktree_summary.py \
  tests/scripts/test_session_agent_board_hooks.py tests/scripts/test_cursor_bridge.py tests/test_gh_shim.py
42 passed
```

All the spec's named acceptance tests are present. Both tests the spec said must be real are real: two contended processes for the lock, and a real bare origin with a real fetch and `merge-base`.

## Evals run

```text
No eval harness: this is operator tooling, not a service. The live proof below stands in.
```

## Docker/build/smoke checks

```text
No Docker impact.

Live proof (scratchpad copy, never the real .env): services/orion-hub/.env built from the template, one key dropped, HUB_PORT hand-edited.
  --all-keys orion-hub            -> exit 0, added HUB_EXO_EXPLORATION_TIMEOUT_SEC, HUB_PORT listed as diverged, backup printed
  --force --all-keys orion-hub    -> exit 2, "--force is gone", prints the --force-keys command
  --force-keys HUB_PORT orion-hub -> exit 0, HUB_PORT 8081 -> 8080, second backup
  backup dir 700, backup files 600
  --check orion-hub               -> exit 0, check.log: "... feat/env-sync-hardening 6b7d1b98a... ok"
  cp -p <first backup> .env       -> sha256 equals the pre-write file
Directory deleted after.

Spec build step 0 (backups cannot be resurrected): ~/.orion is on /dev/mapper/ubuntu--vg-ubuntu--lv (root), not
/mnt/storage-*. No systemd unit or cron line syncs ~/.orion (grep /etc/systemd/system, /etc/cron*, crontab -l).
scripts/backup/* back up databases and /mnt/scripts, not ~/.orion. Test: a pruned backup stays gone after the next run.

Census (read-only, key names only):
  ls services/*/.env_example | wc -l   -> 91 templates
```

### One-shot audit sweep (shape only, no values)

The keys named in the 2026-09-03 and 2026-09-08 incidents, live file next to template:

```text
orion-hub:GRAPHITI_ADAPTER_URL                 live=url host=127.0.0.1               template=same
orion-hub:HUB_AITOWN_WORLD_ID                  live=empty                            template=empty
orion-hub:HUB_AITOWN_ADMIN_KEY                 live=empty                            template=empty
orion-harness-governor:HARNESS_AITOWN_ENABLED  live=true                             template=true
orion-harness-governor:HARNESS_AITOWN_CONVEX_URL live=url host=100.112.254.99        template=same
orion-memory-consolidation:CRYSTALLIZER_EMBED_HOST_URL live=url host=orion-athena-vector-host template=same
orion-memory-consolidation:CHROMA_HOST          live=host=orion-athena-vector-db      template=same
```

The template fills none of the empty keys, so the spec's "fix by hand" rule did not apply. But the 09-03 report says `HUB_AITOWN_WORLD_ID` and `HUB_AITOWN_ADMIN_KEY` were restored to real values, and they are empty again. The running hub container has them empty too. Nobody can recover the old key: nothing backed it up. Filed #4073 (needs Juniper).

## Review findings fixed

Code review ran in a subagent. No blocking bug. Fixed:

- Finding: an `ok` line could vouch for HEAD even though `--check` had compared uncommitted template edits.
  - Fix: a pass with uncommitted `.env_example` edits records `dirty`, not `ok`.
  - Evidence: `test_check_with_uncommitted_template_edits_records_dirty_not_ok`.
- Finding: `gh pr view --json files` lists at most 100 files, so a template change past the cut would read as untouched.
  - Fix: at 100 files, the gate also reads the touched files from local git.
  - Evidence: `test_ready_reads_local_git_when_gh_lists_100_files`.
- Finding: the installer would run a bash or Python pre-push hook under `sh`.
  - Fix: it keeps the hook whole as `pre-push.orion-chained` and calls it with the same refs.
  - Evidence: `test_pre_push_chains_a_non_sh_hook_instead_of_running_it_under_sh`.
- Finding: `--head` for a branch pushed from elsewhere was refused as cannot-run.
  - Fix: the gate fetches that branch once, inside its time budget, before it refuses.
  - Evidence: code read.
- Finding: when gh could not find the PR, `ORION_ALLOW_PR_READY=1` skipped the env check.
  - Fix: the gate checks this checkout's HEAD instead.
  - Evidence: code read.
- Finding: the MCP matcher was case-sensitive (would miss `GitHub`).
  - Fix: `[Gg]it[Hh]ub`.
  - Evidence: `test_settings_register_the_gate_for_the_mcp_pr_tools`.
- Found by my own tests: `--check` stopped with exit 1 ("unknown service") when a default service had no folder. Exit 1 means "mismatch", so hooks would misread it.
  - Fix: `--check` skips absent default services, and an unknown named service exits 2.
  - Evidence: `test_pre_push_refuses_a_push_whose_env_example_key_is_not_in_the_live_env`.

- Orion round 3, q1: the two waivers that overwrite live values (`--allow-untouched`, the stale-branch overwrite) reached only overrides.log and the session-start note.
  - Fix: env sync posts them to Orion's thread for the branch's PR (service and key names, never values). With no PR thread yet, overrides.log now records the branch, and the draft gate posts that branch's earlier waivers when the PR is marked ready. An unreadable overrides.log now says "not readable" at session start instead of nothing.
  - Evidence: `test_live_value_waiver_is_posted_to_orions_thread_with_names_not_values`, `test_ready_posts_branch_waivers_that_predate_the_pr_thread`, `test_session_start_shows_recent_env_waivers`.
- Orion round 3, q3: every old ok line stops counting at merge, and the refusal's nearest escape was the blanket waiver.
  - Fix: the session-start summary says when every ok line predates env_root and points to `make env-check`. The refusal text says old lines no longer count. It fires on this host today ("2 ok lines from before env_root").
  - Evidence: `test_session_start_warns_when_every_ok_line_predates_env_root`; run against the real check.log.

## Restart required

```text
No restart required. After merge, on the primary host, install the pre-push block once:
scripts/install_git_safety_hooks.sh .
```

The session-start summary reminds the next session until that is done.

## Risks / concerns

- Severity: medium. Concern: the MCP matcher is UNVERIFIED on a real MCP call. This session had no GitHub MCP tools loaded. The script's handling is tested with sample payloads. Mitigation: the first session that has GitHub MCP tools should try `create_pull_request` without `draft` and confirm it is refused. The backstop is #4055.
- Severity: medium. Concern: headless FCC lanes do not load project hooks, so this gate does not bind them (named exception in the spec). Mitigation: #4054, #4055.
- Severity: low. Concern: `orion-lane-door` and `orion-office-env` have a template but no live `.env` on this host. Any PR touching their `.env_example` reads as cannot-run, so it needs Juniper's `ORION_ALLOW_PR_NO_ENV_CHECK=1`. The same holds for a brand-new service until its `.env` exists. This is the spec's "cannot run blocks" rule working as written.
- Severity: low. Concern: a later failing `--check` does not cancel an earlier `ok` for the same sha (exit 1 writes no line). Mitigation: the `ok` names the exact commit. A new commit needs a new check.
- Severity: low. Concern: the spec's "restore refuses a backup older than the newest override" is not built. There is no restore command (spec non-goal), only a printed `cp` line.
- Severity: medium. Concern: an ok line is per host. `host=` is recorded but not compared, and check.log lives in each host's `~/.orion`. A session that runs start to finish on a secondary host certifies the PR against that host's `.env`, not the primary host's. So "the live .env matches" means "on the host where the check ran". Mitigation: today sessions run on the primary host (athena). A named primary host or per-host key marker belongs with #4080.
- Severity: medium. Concern: coverage is per lane. The gate binds Claude Code sessions that load this repo's project hooks: the Bash `gh` path (including the `gh.real` and `gh_bot.sh` wrappers) and, once proven, the GitHub MCP tools. It does not bind headless FCC turns started with `--setting-sources` (they load no project hooks; #4054), and it does not bind anything that calls the GitHub API directly. The backstop for all lanes is #4055.
- Side item from the spec: `~/.claude/RTK.md` already ends "Run `rtk --help` for the full command list." Nothing to do.
- Issues opened: #4073, #4079, #4080, #4081 (verify-live: hook install, fresh `make env-check`, live ready refusal, live MCP refusal). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4074

🤖 Generated with [Claude Code](https://claude.com/claude-code)
