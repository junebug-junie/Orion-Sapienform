## Why this exists

A handoff starts a fresh Claude session that carries on from an old one. After PR #4807 shipped, three cases went wrong. A handoff into an older worktree started a session the map never showed. A second handoff from the same session put two sessions in one folder, editing the same files. And a session that had handed off kept getting nudged to hand off again. The code is in `orion/dev_universe/control/server.py`.

## The broader arc

The Claude universe design (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): a map of Juniper's Claude sessions, plus handoffs, tangents and a Prime seat that watches them all. This PR hardens the handoff part.

## What came before

PR #4192 built the map and the browser terminal. PR #4807 added workers, handoffs and the Prime seat; this fix was pushed to its branch after it merged, so it never reached main.

## Related tickets

- Handoffs could create an invisible session or two sessions in one folder, and the nudge did not stop after a handoff: issue #4880 (this closes it).
- Live checks still owed for PR #4807: issue #4826 (stays open).

## What this changes

A handoff into an old worktree fails with "merge main into that worktree first" instead of silently starting an invisible session. A second handoff waits until the first successor ends. A session that handed off stops getting the handoff nudge. This only affects Juniper's coding tools, not Orion.

## What this does not do

It does not merge main into old worktrees for you. It does not stop the old session; you still close it. It is not verified on the running system until it merges and `install.sh` runs again.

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
- Issues: closes issue #4880; opened issue #4915 (services need a manual install.sh after a merge) and issue #4923 (map shows no refusals; no stop verb). Issue #4826 (live checks for PR #4807) stays open.

## Review findings fixed

- The review pass on PR #4807 raised these cases; this PR is the fix.
- Orion round 1 on this PR: the nudge marker also stopped the budget count (the handoff event lost its window/reason facts). Fix: the hook keeps counting and only skips the nudge. Evidence: `test_one_live_successor_per_session_and_the_nudge_stops`.
- Orion round 1: a refused handoff left no trace. Fix: a `handoff_refused` event, shown in the digest as "handoff refused: ...". Evidence: the two refusal tests.
- Orion round 1: `can_bind` passed a checkout whose hook file exists but is not registered. Fix: it also needs `dev_universe_poke.py` in that checkout's `.claude/settings.json`. Evidence: `test_can_bind_reads_the_checkouts_own_poke_hook`.
- Orion round 1: nothing proved which build runs. Fix: `/health` reports `commit`. Evidence: `test_health_reports_finished_flag_ticks`.
- Orion round 2: `can_bind` ignored user and local settings scope. Fix: it also reads `.claude/settings.local.json` and `~/.claude/settings.json`. On athena neither registers the hook today (checked). Evidence: the can_bind test.
- Orion round 2: `/health.commit` had no reader. Fix: `install.sh --check` reports "stale" when the running commit differs from main or is missing. Evidence: `test_check_passes_when_health_answers`. The health test now pins the start-time value.
- Orion round 2: a stuck successor blocks every later handoff with no stop path. Fix here: the 409 names the exact `tmux -L <name> kill-server` command. A stop verb and map view are issue #4923.
- Orion round 3: an unreadable main HEAD let `--check` print "ok". Fix: it is now its own failure line and exit 1. Repeated refusals now collapse to one digest line with a count. The refusal says how to check stuck-vs-working (`capture-pane`) before the kill command. A new test checks that the bind refusal comes before the live-successor refusal.
- Not fixed here: services are not restarted after a merge (issue #4915); the map does not show refusals (issue #4923).

Fixes #4880

🤖 Generated with [Claude Code](https://claude.com/claude-code)
