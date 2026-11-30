# Env sync hardening: proposal

Date: 2026-11-29. Status: proposal, not built. Scope: `scripts/sync_local_env_from_example.py` and its tests. Not a new metric or a cognition change, so the metric gate does not apply.

## Arsonist summary

The sync script is safe by default. The damage comes from `--force`. That flag rewrites every live value that differs from the template, and it reads the template from whatever branch you are on. A session on an old branch can push old values into production. It has happened at least twice.

Recommendation: delete blanket `--force`. Make the caller name each key to overwrite. Back up before every write. Refuse overwrites from a stale branch. Add a read-only `--check` that only fails on keys your branch changed. One small PR.

## Current architecture

Each claim below is checked against the code in this branch.

- **Default mode only adds.** A key missing from the live `.env` is appended. A key with a different live value is listed as "Diverged" and left alone (`sync_file`, lines 810-830; docstring lines 7-17; origin commit 5f4d72f62).
- **`--force` overwrites every diverged key in scope** (lines 811-815). With `--all-keys`, scope is every template key except `NEVER_SYNC_KEYS` (lines 696-703).
- **Correction:** `NEVER_SYNC_KEYS` is not just `ORION_BUS_URL`. It now holds 15 keys, mostly credentials (lines 80-120). Every other host value is still exposed. Real case: a 2026-09-03 `--force` run flattened `HUB_AITOWN_ADMIN_KEY` and four other keys (`docs/superpowers/pr-reports/2026-09-03-raise-fcc-deadline-chain-pr.md`). Secret-named keys are only masked in output (`display_value`, lines 767-771). They are not protected from writes.
- **Template and live file come from different checkouts.** `.env_example` is read from the current worktree. `.env` is read and written in the primary checkout (lines 52-54, 857-861; commit c559dc950).
- **Nothing automated passes `--force`.** No script, hook, Makefile target or CI job does. CI only runs the unit tests (`.github/workflows/orion-static-gates.yml:79`). People and sessions type it by hand. Five PR reports mention it. One traces two emptied URLs to a `--force` run on 2026-09-08 (`docs/superpowers/pr-reports/2026-10-10-concept-relation-writer-hosts-pr.md:24`).
- **False pass.** The default run visits 39 services and only keys matching `SYNC_PREFIXES`/`SYNC_EXACT`. A read-only key count today (key names only, no values, script not run): 89 services have both files; 2,977 template keys are never looked at by a default run. The run still prints "No changes needed" (lines 899-901). It also exits 0 when keys are diverged (line 915).
- **No lock, no atomic write.** Whole-file read (line 796), whole-file `write_text` (line 833). Two concurrent runs can lose each other's additions. A crash mid-write can leave a half file.
- **Small bug:** "skip X: no .env" is stored in the `updated` list (lines 784-786), so it prints under "Updated:".

## Decisions (Juniper, 2026-11-29: "whatever is most robust")

1. **`--check` is a gate, in this patch, and "cannot run" blocks.** The gate key is the pair (HEAD sha, passing `--check`). `--check` appends `<utc> <branch> <head-sha> ok` to `~/.orion/env-backups/check.log` only on exit 0. Exit 0 means every key the branch touched was compared and matched. Exit 2 (no live `.env`, git error) writes a `cannot-run` line.
   - **Hook rule.** When the PR diff touches any `.env_example`, `gh pr create` and `gh pr ready` are refused unless `check.log` has an `ok` line for the current HEAD sha. Cannot-run, missing log and missing line all refuse. An empty or absent log can therefore never read green. This closes the 2026-07-31 shape end to end.
   - **No live `.env` in the checkout** (for example `/mnt/orion-fcc/repo`, 0 `.env` files): the check cannot run there, so the hook refuses. The session runs `--check --env-root /mnt/scripts/Orion-Sapienform` if that path is mounted. Otherwise the PR waits. Override, Juniper's call only: `ORION_ALLOW_PR_NO_ENV_CHECK=1`, which logs a line to `overrides.log`.
   - **MCP PR tools.** The same gate script gets a second PreToolUse registration in `.claude/settings.json` (versioned) with matcher `mcp__github__(create_pull_request|update_pull_request)`. The build patch includes a deterministic test: feed the script a sample MCP `tool_input` payload and assert it refuses. UNVERIFIED until a live session shows the matcher fires on a real MCP call; that live proof goes in the build PR report. Backstop if matchers cannot see MCP calls: a Hub-side refusal of `ready` for any PR whose thread records no `ok` line. That backstop is a follow-up ticket filed with the build PR, not built here.
   - **Merge is in the matcher.** `mcp__github__merge_pull_request` and `gh pr merge` are refused for sessions (agents never merge; Juniper merges). Named, not implied.
   - **Named exception: headless FCC lanes.** Those lanes set `*_SETTING_SOURCES=user,local`, so project hooks never run there (see https://github.com/junebug-junie/Orion-Sapienform/issues/4054; PR #4020 is the live example). This gate does not bind them. The spec does not claim it does. Fix path: pass the gate per turn through `--settings`, tracked in https://github.com/junebug-junie/Orion-Sapienform/issues/4054; real backstop is Hub-side refusal, https://github.com/junebug-junie/Orion-Sapienform/issues/4055.
   - **Where `--check` runs.** On a host with the live `.env` files and a writable `~/.orion`: the primary-checkout host (Juniper's machine). `check.log` lives there, one path. A container run is read-only against `/mnt/scripts/Orion-Sapienform` and has its own `~/.orion`, so it cannot satisfy the gate; its PRs touching an `.env_example` wait for a host session to run `--check` (or the Hub backstop). That is a refusal on purpose, not a silent pass.
   - **Git hooks are not versioned.** A `pre-push` hook is only an extra layer. `scripts/install_git_safety_hooks.sh` gets a pre-push block; it installs into the shared git dir, so it covers every linked worktree of a host that ran it once. It does not cover a separate clone such as the FCC container. A session-start hook line warns when pre-push is missing. Nothing relies on pre-push: the `check.log` rule above is the gate.
2. **Direct edits to a live `.env` are not locked.** The lock and backup cover script runs only. A guard for direct edits is a separate follow-up ticket, not part of this patch.
3. **The stale-branch guard has a per-command, logged override**, `ORION_ALLOW_STALE_ENV_OVERWRITE=1`, matching the repo's other `ORION_ALLOW_*` escape hatches. Every use appends a line (timestamp, service, keys) to `~/.orion/env-backups/overrides.log`. There is no config-file or default-on override.
4. **`CLAUDE.md` lines are deferred.** PR #4022 is rewriting the same Implementation-mode steps. The two-line rule lands in a follow-up after #4022 merges.

## Missing questions

1. Answered in decision 1: `--check` runs from the draft-PR hook and a `pre-push` hook. CI cannot run it, because CI has no live `.env`. `make agent-check` does not exist (`Makefile:46-52` says so).
2. The lock only covers sync runs. A session using the Edit tool on a live `.env` does not take it. Is that acceptable?
3. What `--check` would flag today. In default scope: 0 missing, 11 diverged. Examples: `orion-kev:KEV_GPU_DEVICE_ID`, `orion-curiosity-peer:ORION_CURIOSITY_GRAPH_HOST`, `orion-durable-runs:DURABLE_RUNS_GRAPH_HOST`. These look like deliberate host values. A check that fails on all divergence would fail every day. Nobody would trust it.

## Proposed schema / API changes

No bus, schema or env-key changes. CLI changes only:

1. **`--force-keys A,B`** overwrites exactly those keys. It needs explicit service names as arguments, because a key like `LOG_LEVEL` exists in many services. It refuses a key in `NEVER_SYNC_KEYS`. It works even when the key is outside the prefix list, because naming the key is the decision. It refuses to replace a non-empty live value with an empty value or a `CHANGE_ME` value. That rule protects credentials nobody has listed yet.
1a. **List/object values need a superset.** For a key whose live value parses as a JSON list or object (or a comma list), `--force-keys` refuses when the template value lacks a member the live value has. It prints the missing members. This is the `SQL_WRITER_SUBSCRIBE_CHANNELS` shape (live four channels longer than a stale template, in the other direction it would shorten a working contract). Escape: edit by hand.
2. **`--force`** stays only as a stub. It exits 2 and prints the diverged keys plus the `--force-keys` command to use instead.
3. **Stale-template guard.** Any overwrite first runs `git fetch origin main` (10 s timeout), then `git merge-base --is-ancestor origin/main HEAD`. Exit 0 (branch contains main) goes ahead. Exit 1 refuses: "rebase on origin/main first". If the fetch fails (no network), use the cached `origin/main` ref and print its age. If there is no `origin/main` ref, refuse. Adding missing keys does not need the guard, because adding cannot destroy a value.
4. **Backup before any write**, adds included. Path: `~/.orion/env-backups/<service>.env.<UTC YYYYmmddTHHMMSSZ>`. Directory 0700, file 0600, because `.env` holds secrets. Keep the newest 30 per service; prune older. Print the path and the restore command (`cp -p <backup> <live .env>`).
5. **Lock and atomic write.** Take `fcntl.flock` on `~/.orion/env-sync.lock` for the run. Re-read each `.env` under the lock. Write a temp file in the same directory, copy the old mode, then `os.replace`. No compose file bind-mounts a `.env` as a single file (grep of `services/*/docker-compose*.yml`), so a new inode is safe. `flock` dies with the process, so no stale locks.
6. **`--check`** writes nothing and prints no values (it reuses `display_value` from 4ea411c7b). It exits 1 only when:
   - a key this branch added or changed in any `.env_example` (diff against the merge-base with `origin/main`) is missing from the live `.env` or differs there; or
   - an in-scope key is missing.
   Divergence on keys the branch did not touch is printed as a count, not a failure. This avoids an allowlist or a "keep" marker. Today's data does not justify either: all 11 divergences are untouched keys. It also fixes the prefix blind spot for exactly the keys you changed, whatever their prefix.
6a. **Relation to `check_env_template_parity.py`.** It sits beside it. The parity script stays the deploy-time gate (`safe_docker_build.sh`) and keeps its BLOCK/WARN split. `--check` answers a different question: did *this branch's* change reach the live `.env`. It does not replace the parity script. Neither sees inside a value for drift. `--check` compares the live value to the template value for touched keys only, so a touched list key that is four members short fails. A key the branch never touched with a short list is not caught by either; the audit sweep (below) covers today's instances.
7. **Honest summary.** Every run ends with "Checked N keys in M services. Not checked: K keys in J services (outside the default list). Use `--all-keys` to see them." Replace "No changes needed" with that line. "Not checked" counts services with a template but no live `.env` too, listed by name. Census command (read-only, key names only): `for t in services/*/.env_example; do s=$(dirname $t); grep -Ec '^[A-Za-z_][A-Za-z0-9_]*=' $t; done` and `ls services/*/.env_example | wc -l` (today: 91 templates; the earlier "89" counted services with both files).
8. **`--env-root PATH`** and **`--backup-dir PATH`** (defaults: primary checkout, `~/.orion/env-backups`). These are test seams for the live proof below.

**CLAUDE.md, Implementation mode.** Steps 6-9 shrink to two lines:

> If you changed any `.env_example`, run `python scripts/sync_local_env_from_example.py` (adds new keys), then `--check` (must exit 0).
> To change an existing live value, name it: `--force-keys KEY <service>`, from a branch that contains `origin/main`. The script backs up first.

Section 7's command block changes the same way.

## Files likely to touch

- `scripts/sync_local_env_from_example.py`
- `tests/scripts/test_sync_local_env_from_example.py`
- `CLAUDE.md` (Implementation mode steps 6-9, section 7)
- `Makefile`: one `env-check` target that runs `--check`.

Migration: old PR reports are history. Leave them unchanged. No live instruction file tells anyone to use `--force` (grep of `*.md`, `*.py`, `*.sh`, Makefile and workflows). The `--force` stub is the migration: a pasted old command fails and prints the new one.

## One-shot audit sweep (done before the build patch is called done)

Read-only. For the keys named in the 2026-09-03 and 2026-09-08 PR reports (`HUB_AITOWN_ADMIN_KEY` and four others, two emptied URLs), print each live value's *shape only* (empty / placeholder / length / host part) next to the template's. Any empty or placeholder live value for a key the template fills is fixed by hand and listed in the build PR report. The sweep output goes in the PR report, no values.

## CLAUDE.md window

Until the CLAUDE.md rewrite lands (after #4022), line 235 still says `--all-keys <service>`. That stays valid: it is the add-only path, and the new lock and backup apply to it (one backup per service actually written, not per service visited; a run that changes nothing writes no backup). The build PR's script `--help` and first-run output print the new rules, so a session that obeys today's line still sees them. Expected backups: only for services with changes, not 91 per run.

## Non-goals

- No `agent-check` target, no restore subcommand, no versioning of `.env`.
- No change to which keys the default run adds.

## Acceptance checks

New tests, in the existing `tmp_path` style:

- `test_force_flag_exits_with_force_keys_usage`
- `test_force_keys_overwrites_only_named_key`: two diverged keys, one named; the other is unchanged.
- `test_force_keys_refuses_never_sync_key`
- `test_force_keys_refuses_empty_or_change_me_over_live_value`
- `test_overwrite_refused_when_branch_lacks_origin_main`: a real bare "origin" repo plus a clone in `tmp_path`; the test pushes a new commit to origin, so the real `git fetch` and real `git merge-base --is-ancestor` run. No mocked exit code.
- `test_backup_written_0600_before_add_and_pruned_to_cap`
- `test_check_writes_nothing_and_never_prints_secret_values`
- `test_check_fails_on_branch_changed_key_and_passes_on_untouched_divergence`
- `test_summary_reports_unchecked_key_count`
- `test_concurrent_runs_keep_both_additions`: two real `subprocess.Popen` runs started together, each adding a different new key. A barrier file makes both hold the lock window open until both started, so `flock` is truly contended. Both keys land. A control assertion shows the test fails if the lock call is removed.
- `test_force_keys_refuses_list_missing_live_members`
- `test_check_exits_2_when_no_live_env`: root with a template and no `.env`; exit 2, not 0.
- `test_backup_not_written_when_nothing_changes`
- **Lifecycle test:** add a key, then diverge it by hand, then `--check` fails, then `--force-keys` fixes it, then `--check` passes. Finally copy the backup over the live file and assert it matches the pre-write bytes exactly.

Live proof, never the real `.env`: build `/tmp/env-sync-proof/services/orion-hub/.env` from the template plus one hand edit (no secrets). Run with `--env-root /tmp/env-sync-proof --backup-dir /tmp/env-sync-proof/bk`. Show the add, the refusal of bare `--force`, the `--force-keys` overwrite, the backup's mode, and `cmp` after restore. Delete the directory after.

## Recommended next patch

One PR, about 200 lines of script and 200 lines of tests: items 1-8 above, the CLAUDE.md lines and the Makefile target. The hook wiring (draft-PR hook plus `pre-push`) is in this patch, not a later one, so the rule is a gate from day one.

### Side item: `~/.claude/RTK.md`

Its last line, "Refer to CLAUDE.md for full command reference.", points at nothing. Change it to "Run `rtk --help` for the full command list." (`rtk --help` works on this host.) This is a global file. It affects every project and is not in this repo, so the PR cannot carry it. `rtk init` may regenerate the file and undo the edit (UNVERIFIED).

## Rollback and failure modes

- **Rollback:** `git revert` the PR. No data or schema changes. Backups stay in `~/.orion/env-backups`.
- **A bad write still happens:** restore from the printed backup path.
- **The guard blocks an urgent fix:** use `ORION_ALLOW_STALE_ENV_OVERWRITE=1` for that one command (logged, decision 3), or edit the live `.env` by hand.
- **Fetch hangs:** the 10 s timeout falls back to the cached ref and prints its age.
- **The backup directory fills or is unwritable:** the script refuses to write. It never writes without a backup.
- **Backup secrecy:** 0600 files in a 0700 directory, same exposure as the live `.env`.
- **Backups cannot be resurrected by a sweep.** `~/.orion` is on the root volume (`ubuntu--vg-ubuntu--lv`), not on `/mnt/storage-warm` or `/mnt/storage-lukewarm`. Build step 0: confirm no sync/replication job covers `~/.orion` (grep `scripts/` and systemd units for `.orion`). Test: prune a backup, then confirm it stays gone after the next run. The restore command prints the backup's age, and refuses a backup older than the newest `overrides.log` entry for that service.
