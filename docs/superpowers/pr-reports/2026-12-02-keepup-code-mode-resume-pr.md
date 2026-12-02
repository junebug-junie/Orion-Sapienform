## Summary

- Keep-up runs now turn Code Mode on (`--settings '{"env":{"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE":"1"}}'`), so they can resume the author session's transcript. Before, every resume failed in 1 to 2 seconds and the run started fresh, without the author's memory of the PR.
- The deny rule `Bash(gh api:*merge*)` becomes `Bash(gh api *merge*)`. Claude Code warned that a `:*` in the middle is read as a literal colon plus a wildcard.

## Outcome moved

Keep-up runs start with the author session's context instead of from nothing. Live on 2026-12-02 at 11:15Z, the first cron tick after #4185 started runs on #4187, #4061 and #4020. Every log shows: "Failed to resume session: This session was started in Code Mode (experimental), which is off in this run ... # resume failed in 1s (exit 1); starting fresh".

## Current architecture

`scripts/orion_review_keepup.py` builds `claude -p --permission-mode auto --disallowedTools ...` and falls back to a fresh run when `--resume <owner> --fork-session` fails. Sessions on this host run in Code Mode, and `-p` without the setting refuses to resume them.

## Architecture touched

- The command line of the keep-up runner only.

## Files changed

- `scripts/orion_review_keepup.py`: Code Mode setting on the run, and the deny-rule syntax.
- `tests/scripts/test_orion_review_keepup.py`: a test for the setting and the rule syntax.
- `docs/superpowers/pr-reports/2026-12-02-keepup-code-mode-resume-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: runs resume the author's transcript as a fork.
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not applicable
- skipped keys requiring operator action: none

## Tests run

```text
pytest tests/scripts/test_orion_review_keepup.py -q   -> 38 passed
```

## Evals run

```text
None: plumbing. Live repro below.
```

## Docker/build/smoke checks

```text
claude -p --settings <code mode on> --session-id S "Remember the word heron."           -> ok
(from /tmp) claude -p --settings <code mode on> --resume S --fork-session "What word?"  -> heron
(from /tmp) claude -p --resume S --fork-session "What word?"                            -> "Failed to resume session: ... started in Code Mode"
```
This also settles the cross-folder question from the #4185 review: a resume finds the session from another directory.

## Review findings fixed

- Finding (UNVERIFIED in review): the Code Mode setting from `--settings` might be read too late for a resume.
  - Fix: none needed.
  - Evidence: the live repro above. With the flag, the resume from another folder recalled "heron". Without it, the resume failed.
- Argument order with the variable-length `--disallowedTools` list, and the JSON quoting: checked, fine.

## Restart required

```text
No restart required. Cron runs main's script; a git pull on main applies it.
```

## Risks / concerns

- Severity: low. Concern: Code Mode is experimental. Mitigation: a run that fails to resume still starts fresh.
- Live: UNVERIFIED until a cron run after merge logs a resume with no "starting fresh" line.
- Issues opened: none. Issues closed: none.

## PR link

(below)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
