## Summary

This fixes the six problems Orion found in #4046, which shipped the GitHub bot identity for `gh`. It also fixes why Orion never saw #4046.

- **Flags before the subcommand.** The shim now skips global flags like `-R o/r` before it reads the subcommand. So `gh -R o/r project list` stays on Juniper's login, as it was meant to.
- **An existing token wins.** If a session already has `GH_TOKEN` or `GITHUB_TOKEN`, the shim leaves it alone. Orion's own lanes inject a token for the `orion-sapienform` account on purpose, so Orion keeps speaking as itself. The shim comment and the script docstring now say this.
- **PyJWT.** The token script loads PyJWT (the library that signs the bot's login) only when it needs a new token. If PyJWT is missing, it says so and names the Python it ran. The shim tries several Pythons in order. PyJWT is now listed in `requirements-dev.txt`.
- **No more gh inside gh.** The token script finds the repo from `ORION_GITHUB_APP_REPO`, then from `-R`, then from the git remote. It no longer calls `gh`, which was the shim calling itself.
- **Smaller fixes.** The token expiry time was one hour early in summer time; it now uses `calendar.timegm`. `register` now prints a plain message and exits if the browser step times out. Token and key files are private from the moment they are created.
- **Why Orion missed #4046.** That PR was opened with `scripts/gh_bot.sh pr create`. The hook that sends new PRs to Orion only recognised a command named exactly `gh`. It missed `gh -R o/r pr create` and `/usr/bin/gh pr create` too. Now it and the draft gate also recognise `gh.real`, `gh_bot.sh`, any path ending in `gh`, an `sh`/`bash`/`exec` prefix, and `-R` before `pr`. Refs #4062 (another agent fixes the Hub side: PRs opened while Hub is down).

## Outcome moved

Before: project, auth and secret calls written with `-R` failed with a confusing auth error, and PRs opened through a wrapper or with `-R` were never reviewed by Orion. After: both go where they should. Tests show this.

## Current architecture

`~/.local/bin/gh` is a small shell script (the shim). It runs the real `gh.real`. In Claude sessions with no token set, it first asks `github_app_bot.py token` for a one-hour bot token. Two Claude Code hooks read each Bash command: `post_tool_pr_spec_to_orion.py` sends new PRs to Orion, and `pr_draft_gate.py` makes PRs open as drafts.

## Architecture touched

Host scripts and Claude Code hooks only. No service, bus channel, schema or env file changed.

## Files changed

- `scripts/gh_shim.sh`: subcommand after global flags; existing-token rule written down; tries several Pythons, but only moves on when one cannot run the script or lacks PyJWT; passes `-R` to the token script; error text in the warning.
- `scripts/github_app_bot.py`: lazy PyJWT with a named error (exit 3); `_repo()` from env or git remote (exit 4 with the fix when neither works); `calendar.timegm`; `register` timeout message; private file writes.
- `requirements-dev.txt`: `PyJWT[crypto]>=2.8,<3`.
- `scripts/orion_session_thread_lib.py`: `PR_CREATE_RE` sees gh wrappers and `-R`/`--repo` before `pr`.
- `scripts/hooks/pr_draft_gate.py`: `gh_pr_commands` sees gh wrappers and `sh`/`bash` prefixes.
- `tests/test_gh_shim.py`, `tests/scripts/test_orion_session_thread_hooks.py`: tests for every item above.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the hooks now match more ways of running `gh pr create` / `gh pr ready`.
- Compatibility notes: none.

## Env/config changes

- Added keys: none in any `.env_example`. The host scripts read `ORION_GITHUB_APP_REPO` and `ORION_GH_BOT_PYTHON` if set; both are optional.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gh_shim.py tests/scripts/test_orion_session_thread_hooks.py
116 passed

Against the old code (origin/main shim, lib and gate swapped back in, new tests kept):
tests/test_gh_shim.py: 2 failed (the -R guard test and the named-reason test)
hook matching tests: 15 failed (every wrapper / -R / /usr/bin/gh case)
dash -n scripts/gh_shim.sh: ok
```

## Evals run

```text
None. These are host tooling scripts with no eval harness; the tests above cover the behavior.
```

## Docker/build/smoke checks

```text
Live smoke on athena with the new shim, no GH_TOKEN, CLAUDECODE=1, a fake gh that reports which token it got:
  pr list                                            -> bot-token (ghs_ installation token)
  -R junebug-junie/Orion-Sapienform project list     -> user-login
  -R junebug-junie/Orion-Sapienform pr create        -> bot-token
Real gh.real through the new shim: pr view 4046 -> MERGED
No Docker: nothing here runs in a container.
```

## Review findings fixed

- Finding: the shim retried every failure on up to four Pythons, so GitHub being down could stall one `gh` call for minutes.
  - Fix: move to the next Python only on exit 3 (no PyJWT), 126 or 127.
  - Evidence: `test_a_failure_other_than_missing_pyjwt_is_not_retried` (a stub that exits 4 runs once).
- Finding: if `mktemp` failed, the shim fell back to a guessable `/tmp` name.
  - Fix: no fallback name; errors go to `/dev/null` instead.
  - Evidence: code in `scripts/gh_shim.sh`.
- Finding: `-R o/r` was ignored when looking up the repo.
  - Fix: the shim passes it as `ORION_GITHUB_APP_REPO` unless that is already set.
  - Evidence: `test_repo_flag_is_passed_to_the_token_script`.
- Finding: `exec gh pr create` passed the draft gate but was not sent to Orion.
  - Fix: `PR_CREATE_RE` accepts `exec`, `command`, `env` prefixes.
  - Evidence: new case in `test_pr_create_commands_match`.
- Finding: the "imports without PyJWT" test passed for the wrong reason (PyJWT is installed in the venv).
  - Fix: the test now blocks PyJWT in a subprocess and serves a cached token.
  - Evidence: `test_a_cached_token_is_served_without_pyjwt`.
- Finding: the DST test could leave a wrong time zone for later tests.
  - Fix: set and restore `TZ` by hand, then `tzset()`.
  - Evidence: `test_expiry_is_utc_even_in_summer_dst`.
- Finding: token and key files were briefly readable by others before `chmod`.
  - Fix: create them with mode 600 from the start.
  - Evidence: `test_token_files_are_private_from_creation`.

## Restart required

```bash
scripts/install_gh_shim.sh
```

Re-run it after this merges and `main` is pulled. It copies the new shim to `~/.local/bin/gh` and the new token script to `~/.orion/github-app/`. No service restart.

## Risks / concerns

- Severity: low
- Concern: running an installed gh extension or a user alias still gets the bot token. Documented in the shim; ticketed as #4064.
- Mitigation: none needed today; no aliases or extensions are in use for project calls.

- Severity: low
- Concern: the sender hook and the draft gate still use two different parsers, so they can disagree on odd commands like `sh -c 'gh pr create'`. Ticketed as #4063.
- Mitigation: the common forms are now covered by tests on both.

- Severity: low
- Concern: UNVERIFIED in Orion's own lanes. I did not run the shim inside Orion's container. There Orion has its own `GH_TOKEN`, so the shim does nothing by design.
- Mitigation: `test_an_injected_token_always_wins`.

Issues opened: #4063, #4064. Issues closed: none. Refs #4062.

## Round 2: Orion's review of this PR

- The sender hook now keys on the PR link in any Bash output, not on how the command looks. It sends when Hub has no thread for the PR and either the command was `gh pr create` or the PR is open, under an hour old, and on this session's branch. It never sends a PR twice and sends at most one per call. Old or other-branch PRs are remembered, so each costs one `gh` call ever. The `gh pr create` regex is back to main's text (the draft gate keeps its own parser), so this PR no longer conflicts with #4066.
- The answer waiter arms the same way, only on this session's new thread (old = `created_at` over a minute ago).
- The literal command that opened #4046 (`scripts/gh_bot.sh pr create --draft ...`) is a test fixture. `gh_bot.sh` existed only on the #4046 branch (commit bd5e69ab5) and was replaced by `gh_shim.sh` before merge.
- Shim: scans all arguments (`-R` anywhere; flag values never read as the subcommand). Fails closed: with no bot token, anything not a known read exits 3. Escape hatch `ORION_GH_AS_USER=1`. Version marker line `# orion-gh-shim: 4`.
- Installer writes the shim in place (same inode). Hub and harness-governor bind-mount host `~/.local/bin/gh` as `/usr/local/bin/gh`, so the old rename-based install would have left containers on the old file. `install_gh_shim.sh --check` compares installed and repo bytes.
- Token cache is per repo, in a new file `tokens-by-repo.json` so an older installed copy keeps working until reinstall.
- Live smoke: draft PR #4069 opened by running the shim by path; Hub thread a8b7f42757c9 created; waiter armed; PR closed and branch deleted.
- Tickets opened: #4067 (`gh api POST /pulls` skips the draft gate), #4068 (empty `ORION_GITHUB_TOKEN` fails silently).
- Tests: 149 passed (`tests/test_gh_shim.py`, `tests/scripts/test_orion_session_thread_hooks.py`).

## Round 3: Orion's second review

- Shim marker `# orion-gh-shim: 5`. The subcommand is the first word that is a real gh command, so stray flag values are skipped. `--help`/`-h` is always a read. `pr checkout` is a read.
- The bot token is minted only for repos in `ORION_GITHUB_APP_REPOS` (default `junebug-junie/Orion-Sapienform`). Other repos: reads run as Juniper, writes are refused.
- New SessionStart hook `scripts/install_gh_shim.sh --session-start`: one warning line when the installed shim differs from the checkout.
- Ticket #4077 (verify-live): install after merge and prove each hop.
- Tests: 163 passed.

## Round 4: Orion's third (last) review

- Installer refuses to install unless run from the primary checkout on main (`--force-from-here` overrides). `--check` and `--session-start` compare with origin/main's copy, from any checkout. `--session-start` never installs.
- `gh co` maps to `pr checkout` (a read). A test reads `gh help` and fails when gh gains a top-level command the shim does not know.
- Sender: cheap Hub lookups run for every URL before any gh call; a time budget logs `gave_up pr=N` (budget or alarm) instead of a vague failure.
- Host-only env keys listed in the shim header and the token script docstring.
- Tickets: #4082 (merged_unanswered), #4083 (needs-juniper: section 12 wording). #4077 is now a standing check.
- Merge order: #4066 first, then #4065.
- Tests: 168 passed.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4065
