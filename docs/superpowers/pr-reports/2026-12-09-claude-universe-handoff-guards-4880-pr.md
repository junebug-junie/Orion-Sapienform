## In plain words

A handoff starts a new Claude session that carries on from an old one. Three things could go wrong after PR #4807 shipped:

- **Old worktree.** A handoff into a worktree whose branch is older than PR #4807 starts a session that never shows up on the map. The control plane now refuses it with "merge main into that worktree first".
- **Two successors.** A second handoff from the same session, while the first new session still runs, put two sessions in one folder editing the same files. The control plane now refuses it while the first successor's tmux runs.
- **Nagging.** After a session handed off, the budget hook kept nudging it to hand off. It now stays quiet once a marker file says the handoff happened.

## Summary

- `control/server.py`: `submit_handoff` returns 409 when `can_bind(folder)` is false or the earlier successor's tmux still runs; writes `budget/<sid>.handed_off` after success.
- `scripts/hooks/dev_universe_budget.py`: returns no nudge when that marker exists.
- Tests for all three cases in `test_control_server.py`.

This is commit 2e0f325fad, which landed on the PR #4807 branch after it merged. It is cherry-picked onto main unchanged.

## Evidence

- `pytest orion/dev_universe/tests -q`: 286 passed.
- Live: PR #4807 is deployed (control plane `/health` ok, flag_ticks rising). This fix is UNVERIFIED live until merged and `install.sh` reruns.

## Risks

- A handoff into an old worktree now fails loudly instead of quietly. That is the point, but a caller must merge main first.
- Issues: closes issue #4880. Issue #4826 (live checks for PR #4807) stays open.

## Review findings fixed

- The review pass on PR #4807 raised these cases; this PR is the fix.

Fixes #4880

🤖 Generated with [Claude Code](https://claude.com/claude-code)
