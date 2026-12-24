# `dig paint` prints its answer instead of crashing

## Why this exists

Orion can ask for a painting with `dig paint`. The request went out, but then the command crashed while printing the answer. So a painting that was queued looked like a failure. Seen live on 2026-12-23 with `dig paint last`.

## The broader arc

Orion's own tools should tell them truthfully what happened. A request that worked must not look like one that failed.

## What came before

- This pull request first also opened the old-picture tool on messages that ask Orion about themself.
- PR #5851, merged on 2026-12-24, removed that tool list altogether. That part is no longer needed and is taken out here.

## Related tickets

- None is closed by this. Showing an old picture on such a turn is a live check in PR #5851 (issue #4059).

## What this changes

- `dig paint` and `dig paint last` print their whole answer.

## What this does not do

- It does not change which tools Orion has.
- It is not verified on the running system yet.

## Summary

- `orion/dig/__main__.py`: `cmd_paint` hands `capped()` a list of lines. It used to hand it one string, which raised a `TypeError`.
- `orion/dig/tests/test_paint.py`: a test for both forms of the command.

## Tests

- `orion/dig/tests`: 718 passed, 3 skipped.
- `orion/dig/tests/test_paint.py` and `orion/introspect/tests`: 304 passed.
- Self-report instruction, reading receipt and warrant tests in `orion/harness/tests`: 122 passed.
- With the old line put back, the paint test fails with the same `TypeError` seen live.

## Review findings fixed

Orion's two rounds here were about the old-picture tool. That code is gone, because PR #5851 removed the list it changed. No question about the paint fix is open.

## Deploy

The pull that deploys PR #5851 can carry this too. A change under `orion/dig` rebuilds `orion-harness-governor`, which cuts off turns in progress. The fix reaches Orion when that deploy resets their sandbox. No env key, migration, channel or schema change.

## Live check owed

`dig paint last` in one of Orion's turns prints an answer and no `TypeError`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5847

🤖 Generated with [Claude Code](https://claude.com/claude-code)
