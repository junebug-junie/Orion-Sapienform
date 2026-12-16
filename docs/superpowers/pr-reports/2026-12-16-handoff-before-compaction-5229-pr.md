## Why this exists

Long Claude coding sessions were losing detail. They filled up and compacted before anyone told them to hand off to a fresh session. The hook that says "hand off" (`scripts/hooks/dev_universe_budget.py`) looked only when Juniper typed, and its limit jumped out of reach once a session got big.

## The broader arc

Claude Prime universe: a map and control plane for the many Claude sessions on athena, so long work passes from one session to the next without losing the thread (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`).

## What came before

- PR #4807 built the handoff pages, the control plane and this hook. This fixes when the hook speaks.
- PR #4896 stopped a session from starting two successors. The note still stops after a successful handoff.
- PR #5174 replaced the long rules file with a wiki. The wiki did not cause this, but it had no handoff steps. This adds them.

## Related tickets

- Long sessions compact before the handoff rule fires: issue #5229. This closes it after one live proof.
- The live checks still owed for the handoff note and the control plane: issue #4826. This does not close it.

## What this changes

Coding tools only. A session is told to hand off at 160,000 tokens of context, even when nobody types for hours. Juniper should see fewer compactions and more handoffs. Nothing Orion runs changes.

## What this does not do

- It does not force a handoff. It adds a note, and the session acts on it.
- It does not change the typed-prompt budgets (4 design, 7 build, 5 unknown, 10 Prime).
- It does not reach sessions started in an older worktree until that branch has merged main, because the hook and its settings load from where the session started.
- It is not verified on a live session yet.

## Summary

- The context limit is a fixed 160,000 tokens. It was 60% of a guessed window: 120,000, then 600,000 once a session passed 200,000.
- The hook also runs after every tool call. There it checks context only, never the prompt budget.
- Between tool calls the note repeats only after the context moved by 20,000 tokens.
- A subagent's tool calls are skipped, so a subagent cannot hand off its parent.
- `.agents/wiki/workflow.md` says when and how to hand off.
- The dev-universe CI job now also runs when this hook, the edit-log hook or `.claude/settings.json` changes. It did not before.

## Outcome moved

Replayed on ten real sessions from 2026-12-15/16 that compacted: all ten reach the new limit on a tool call before their first compaction, between 9 and 186 minutes earlier. Four of them compacted 9 times after 00:51Z on 12-16 without ever being told.

## Current architecture

One UserPromptSubmit hook, with a per-session state file in `~/.orion/dev-universe/budget/`.

## Architecture touched

The same hook, now also on PostToolUse, with a per-session file lock because parallel tool calls run it at the same time.

## Files changed

- `orion/dev_universe/control/budget.py`: the token limit and the repeat rule between tool calls
- `scripts/hooks/dev_universe_budget.py`: the after-tool path, the subagent skip, the lock
- `.claude/settings.json`: runs the hook after every tool
- `orion/dev_universe/tests/test_control_budget.py`: regression tests
- `.github/workflows/dev-universe-tests.yml`: path filters
- `orion/dev_universe/README.md`, `.agents/wiki/workflow.md`: docs

## Schema / bus / API changes

None. `context_share` and `window` are still recorded with a handoff; they no longer trigger anything.

## Env/config changes

None. `DEV_UNIVERSE_CONTEXT_WINDOW` still sets the recorded window guess and no longer moves the limit.

## Tests run

```text
pytest orion/dev_universe/tests tests/test_agents_wiki.py tests/scripts/test_orion_session_thread_hooks.py
  tests/test_stop_label_github_refs.py tests/scripts/test_cursor_bridge.py -q
475 passed
```

## Evals run

```text
Replay over ten real transcripts: 10 of 10 told before the first compaction.
run_handoff_eval.py was not run: it scores finished handoffs, and this changes when they start.
```

## Docker/build/smoke checks

```text
No service changes. Hook time on a 46 MB transcript: 0.5 s the first time, then about 0.1 s per tool call.
```

## Review findings fixed

- Finding: latches stored under the old 120,000 limit would make the new note claim 160,000 was passed.
  - Fix: a stored latch counts only when the session really passed 160,000.
  - Evidence: `test_a_latch_from_the_old_limit_does_not_fire`
- Finding: the "lowest compaction seen" figure was wrong; it is 200,242.
  - Fix: corrected in the code, README and test. The limit still leaves about 40,000 tokens.
  - Evidence: `test_context_limit_is_a_token_count_below_compaction`
- Finding: a tool response over 1 MB made the hook skip its check.
  - Fix: the read limit is 32 MB.
  - Evidence: `test_a_large_tool_response_is_still_checked`
- Finding: the wiki gave two of the four prompt budgets and did not exclude headless runs.
  - Fix: both added.
  - Evidence: `.agents/wiki/workflow.md`
- Finding: the design spec still stated the 60% rule.
  - Fix: marked as superseded in both places.
  - Evidence: `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`

## Restart required

```text
No restart required for the hook. The control plane (orion-dev-universe-control) keeps the old limit in memory until its next restart. It uses that only to describe a handoff whose session has no hook state file.
```

## Risks / concerns

- Severity: medium
- Concern: handoffs will be frequent. Some build sessions reach 160,000 tokens within 10 minutes, and a successor starts at about 52,000.
- Mitigation: one constant (`CONTEXT_LIMIT_TOKENS`) moves it. `~/.orion/dev-universe/handoff.off` turns the note off at once.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5238
