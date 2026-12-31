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
- It has been seen live once, on this branch and not yet from main: session 57bc5165, started in this worktree, got the note after a tool call at 161,803 tokens, before any compaction.
- It does not block a compaction. A session that jumps from under 160,000 past the compaction point in one step can still compact before the note. Blocking once does work (tested on a throwaway session, see Evals); using it is issue #5255.
- It does not limit how often a lineage hands off. The most so far is 7 handoffs in one hour across all sessions (73 in total).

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
- `scripts/hooks/dev_universe_budget.py`: the after-tool path, the subagent skip, the lock, one log line when a check fails
- `orion/dev_universe/control/server.py`, `orion/dev_universe/control/flags.py`: a handoff records its token count, and Prime's digest shows that instead of a share of a guessed window
- `.claude/settings.json`: runs the hook after every tool
- `orion/dev_universe/tests/test_control_budget.py`, `orion/dev_universe/tests/test_control_server.py`: regression tests
- `.github/workflows/dev-universe-tests.yml`: path filters
- `orion/dev_universe/README.md`, `.agents/wiki/workflow.md`: docs

## Schema / bus / API changes

No bus or schema-registry change. The control plane's handoff record gains `context_tokens`; older records lack it and the digest says "size not recorded". `context_share` and `window` are still recorded with a handoff; they no longer trigger anything.

## Env/config changes

None. `DEV_UNIVERSE_CONTEXT_WINDOW` still sets the recorded window guess and no longer moves the limit.

## Tests run

```text
pytest orion/dev_universe/tests tests/test_agents_wiki.py tests/scripts/test_orion_session_thread_hooks.py
  tests/test_stop_label_github_refs.py tests/scripts/test_cursor_bridge.py -q
487 passed
```

## Evals run

```text
Replay over ten real transcripts: 10 of 10 told before the first compaction.
The handoff scoring in run_handoff_eval.py was not run: it scores finished handoffs, and this changes when they start.
```

**The number to watch after the deploy.** Before: 30 automatic compactions in 12 interactive sessions from 2026-12-15 10:00Z to 2026-12-16 10:00Z, and 23 of them, in 9 sessions, came with no handoff note first. The same command gives the number after:

```text
PYTHONPATH=. python orion/dev_universe/evals/run_handoff_eval.py --compactions-since 2026-12-15T10:00:00Z
{"compactions": 30, "sessions": 12, "untold": 23, "untold_sessions": 9}
```

**Can a PreCompact hook block once?** Yes, tested once: a headless Haiku session with the window set to 100,000 and a hook that exits 2 the first time. The compaction at about 72,000 tokens was skipped, the next request went through with the full context, and the next step compacted at 85,744. Not tested on an interactive session near its real limit.

## Docker/build/smoke checks

```text
No Docker service changes. The control plane is a systemd user service; its changed code was tested, not restarted. Hook time on a 46 MB transcript: 0.5 s the first time, then about 0.1 s per tool call.
```

## Review findings fixed

- Finding: latches stored under the old 120,000 limit would make the new note claim 160,000 was passed.
  - Fix: the hook no longer reads a stored latch. Only a session that really passed 160,000 counts.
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

From Orion's first review:

- Finding: a lost state file made a session that had passed the limit go quiet.
  - Fix: the trigger is read from the highest context in the transcript, not from a stored flag.
  - Evidence: `test_a_lost_state_file_does_not_cancel_the_trigger`, `test_a_shrunk_transcript_keeps_the_highest_context_seen`
- Finding: a payload over 32 MB skipped the check with no trace.
  - Fix: one line in `hook_errors.log`, without the payload's text. The largest transcript line in 400 sessions is 2.8 MB.
  - Evidence: `test_a_payload_over_the_read_limit_leaves_one_line`
- Finding: the parallel test could pass without a lock.
  - Fix: a new test holds the lock from outside. The parallel test also checks the note count now, but that alone would not catch a missing lock.
  - Evidence: `test_a_tool_call_that_finds_the_lock_held_leaves_at_once`
- Finding: Prime's digest showed a share of a guessed window.
  - Fix: it shows tokens.
  - Evidence: `test_the_digest_shows_a_handoffs_tokens_not_a_share_of_a_guessed_window`
- Finding: "hand off anyway" had no meaning when the control plane is down.
  - Fix: the wiki says what to do.
  - Evidence: `.agents/wiki/workflow.md`

From Orion's second review:

- Finding: the error log stopped recording at 1 MB.
  - Fix: it rotates and keeps one old file.
  - Evidence: `test_the_error_log_rotates_and_keeps_recording`
- Finding: replies without token counts would make the check blind, with no trace.
  - Fix: one log line per session, and the eval counts handoffs that carry tokens.
  - Evidence: `test_replies_without_token_counts_are_logged_once`
- Finding: the hook scanned and wrote after every tool call even for sessions it can never tell, and it relied on settings alone to stay out of Orion's turns.
  - Fix: it leaves at once in both cases.
  - Evidence: `test_no_work_for_orions_turns_or_for_a_tool_call_that_can_never_be_told`

From a subagent review of the second-round fixes:

- Finding: a session outside a cc-* tmux recorded old facts when it handed off, because the hook no longer saved after its tool calls.
  - Fix: the control plane reads the session's transcript first, continuing from the hook's saved place. The hook's file is the fallback.
  - Evidence: `test_budget_facts_read_past_a_hook_file_that_is_old`
- Finding: the "no token counts" line could fire on replies whose counts are all zero, and missed counts that stopped partway.
  - Fix: it fires after three replies in a row with no count at all.
  - Evidence: `test_replies_with_all_zero_counts_are_not_a_blind_check`, `test_replies_without_token_counts_are_logged_once`
- Finding: two processes moving the full error log at once could lose a line.
  - Fix: one moves it under a lock; the other only adds its line.
  - Evidence: `test_a_busy_rotation_still_records_the_line`
- All four tests fail on the code before these fixes.

From Orion's third review:

- Finding: nobody had counted the sessions told at the pull.
  - Fix: counted, see Risks. One active session.
- Finding: nothing would show that this worked.
  - Fix: `--compactions-since` in the handoff eval, with the number from before.
  - Evidence: `test_untold_compactions_counts_only_automatic_ones_with_no_note_first`
- Finding: blocking a compaction was ruled out from the docs alone.
  - Fix: tested. It works once. The spec row and this report say so.

## Restart required

```text
The hook needs no restart. The control plane (orion-dev-universe-control) needs one to record token counts, to read them fresh from the transcript, and to drop the old 60% wording. Until then the digest keeps showing the share. Restart it with the pull, after Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: handoffs will be frequent. Some build sessions reach 160,000 tokens within 10 minutes, and a successor starts at about 52,000.
- Severity: medium
- Concern: some sessions may still compact before they finish. After a note, 10 of the last 12 sessions handed off within 30,000 tokens; the other two took 57,000 and 98,000.
- Mitigation: the note repeats every 20,000 tokens.
- Severity: low
- Concern: at the pull, open sessions that ever passed 160,000 tokens are told at their next check, even if they have compacted since. Counted 2026-12-16 10:02Z: 60 sessions are open and 33 of them ever passed the limit. Five of those already handed off. The pull reaches the 19 that started in the primary checkout. The other 9 wait until their own branch merges main.
- Mitigation: only 1 of the 19 worked in the last 24 hours. The other 18 last replied between 12-03 and 12-10, and hear it only if someone uses them again. So the pull needs no `handoff.off` first. Nothing is forced.
- For the first concern: one constant (`CONTEXT_LIMIT_TOKENS`) moves it. `~/.orion/dev-universe/handoff.off` turns the note off at once.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5238
