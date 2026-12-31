# PR report: Claude resume readable briefs

## Summary

- `claude-reopen` / `claude-resume` shows `/rename`, first prompt, and last prompt instead of only `cc-main-….`
- When Claude exits, a map-style brief is written under `~/.orion/dev-universe/ended/<tmux>.brief.txt` (handoffs, specs, PRs, issues, Orion review rounds `N/3`).
- Dead pane: **Enter** leaves; **`r`** resumes via a claimable flag consumed by both `claude()` and `claude-reopen`.
- Install pins the checkout path (`@REPO@` / `__orion_cc_repo`) so the inlined bashrc can still run the helper.

## Outcome moved

Resume picking is usable from the terminal. Exit is leave-or-resume with a brief, without inventing new cognition — same snapshot + Hub thread data the map already uses.

## Current architecture

Tmux wrap listed sessions by socket name only. Ended metadata stored session id/cwd/status. Map snapshot and `custom-title.json` existed but were unused by reopen. Dead pane only killed on Enter.

## Architecture touched

- Host-only: `orion/dev_universe/session_brief.py` + `scripts/claude_tmux.*` + install.
- Read-only: snapshot.json, custom-title.json, Hub `GET /api/session-threads?pr=N` (+ turns for rounds).
- No services, bus, schema, or env keys.

## Files changed

- `orion/dev_universe/session_brief.py`: labels + brief + CLI
- `orion/dev_universe/tests/test_session_brief.py`: helper tests
- `scripts/claude_tmux.bash`: list labels; consume resume after claude and reopen
- `scripts/claude_tmux_hook.sh`: write brief; preserve resume flag
- `scripts/claude_tmux.conf`: Enter leave; `r` set resume + kill
- `scripts/install_claude_tmux.sh`: inject repo path for helper
- `orion/dev_universe/tests/test_claude_tmux_*.py`: wrap/hook/resume tests
- `orion/dev_universe/README.md`: operator notes
- `docs/superpowers/specs/2026-12-03-claude-resume-readable-briefs-design.md`
- `docs/superpowers/plans/2026-12-03-claude-resume-readable-briefs.md`

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none (existing Hub GET only)
- Compatibility notes: local `ended/*.brief.txt` only

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/dev_universe/tests/test_session_brief.py \
  orion/dev_universe/tests/test_claude_tmux_wrapper.py \
  orion/dev_universe/tests/test_claude_tmux_hook.py -q
54 passed in 11.46s
```

## Evals run

```text
No eval harness for this host wrap; unit/integration tests cover labels, brief, Hub-down, and r-resume claim.
```

## Docker/build/smoke checks

```text
No Docker. Live: re-run scripts/install_claude_tmux.sh then open a new shell (UNVERIFIED until operator installs).
```

## Review findings fixed

- Finding: list second line compared last prompt to first prompt, hiding prompts under rename
  - Fix: compare to line-1 primary label (`d75cf4cdf`)
  - Evidence: tests in `test_session_brief.py` for rename + same/different last prompt
- Finding: `r` only resumed inside original `claude()`, not after `claude-reopen` attach
  - Fix: shared `__orion_cc_consume_resume` with mv-claim; called from both paths (`16970afc9`)
  - Evidence: wrapper tests for reopen resume and single-winner claim

## Restart required

```bash
# From a checkout that has this branch (or main after merge):
scripts/install_claude_tmux.sh
# Then open a new shell (or source ~/.bashrc) so the inlined functions and conf load.
```

## Risks

- Snapshot freshness: briefs use the last map snapshot; may lag live transcripts.
- Hub down: Orion rounds show `unavailable` (does not block exit).
- Browser-only attach: `r` closes the pane; a waiting shell (`claude` or `claude-reopen`) is required to start resume.
- Issues opened: none
- Issues closed: none

## Status

`DONE`
