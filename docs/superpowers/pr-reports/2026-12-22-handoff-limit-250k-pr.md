## Why this exists

Claude coding sessions are told to hand off so early that each new one spends much of its room re-reading what the last one knew. Juniper had 70 handoffs to follow on 2026-12-22, and one piece of work went through 19 sessions. The limit is one number in `orion/dev_universe/control/budget.py`.

## The broader arc

Claude Prime universe: a map and control plane for the many Claude sessions on athena, so long work passes from one session to the next without losing the thread (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`).

## What came before

- PR #5238 set the limit at 160,000 tokens and checked it after every tool call. This keeps the check and moves the number.
- PR #4807 built the handoff pages, the control plane and the hook. This does not change them.

## Related tickets

- Long sessions compacted before anyone told them to hand off: issue #5229, closed. It chose 160,000 from the lowest compaction seen, without separating idle sessions from working ones.
- Blocking a compaction once, so a session can hand off first: issue #5255. This does not build it, but it would cover the cases listed below.

## What this changes

Coding tools only. A session is told to hand off at 250,000 tokens of context, not 160,000. Juniper should see fewer, longer sessions; roughly 40 to 50% fewer handoffs is an estimate, not a measurement. Nothing Orion runs changes.

## What this does not do

- It does not reach a session started in an older worktree. The hook reads the limit from its own checkout, so that worktree and its successors keep 160,000 until the branch merges main. 121 checkouts had the old number at review time. This was read from the code, not tested live.
- It does not warn a session that sits idle for about 54 minutes between 200,000 and 250,000 tokens. That session compacts with no context note.
- It does not change the typed-prompt budgets.
- It does not show that work quality improves. Re-reading and cost were measured; quality was not.
- It is not verified on the running system.

## Summary

- `CONTEXT_LIMIT_TOKENS` goes from 160,000 to 250,000.
- The reason and its evidence are in the comment beside it.
- Tests, the wiki, the README and the design spec name the new limit.

## Outcome moved

Room for work per session. Measured in transcripts from the last 7 to 8 days:

- Working sessions compacted at 362,864 tokens or more. Every lower compaction (201,192 and up) came after about 54 minutes idle.
- Since 2026-12-16, 29 idle compactions fell between 200,000 and 250,000 tokens. 22 of those sessions had already handed off. Under the new limit such a session gets no context note first.
- A successor starts at about 41,000 tokens. The median successor made its first edit at about 117,000.
- About two thirds of the first files a successor opened (median) were files its predecessor had already opened.
- A rough cost model puts 250,000 between 20% cheaper and 4% dearer than 160,000 for the same work, depending on how much is re-read.

## Current architecture

A hook runs on each typed prompt and after each tool call. Past the limit it adds a note that asks the session to hand off. It never blocks.

## Architecture touched

The one constant. The hook and the control plane both import it.

## Files changed

- `orion/dev_universe/control/budget.py`: the limit, and why
- `orion/dev_universe/tests/test_control_budget.py`, `test_control_server.py`: the new number, with room checked against the lowest working compaction
- `orion/dev_universe/evals/run_handoff_eval.py`, `tests/test_handoff_eval.py`: mean context tokens per kind of session
- `orion/dev_universe/README.md`, `.agents/wiki/workflow.md`, `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`: the new number

## Schema / bus / API changes

- Added / removed / renamed: none
- Behavior changed: the note comes later. `context_share` on a context-triggered handoff now reads about 0.25, where it read 0.8 or more, because the guessed window is 1,000,000 past 200,000 tokens. It triggers nothing, but `mean_context_share` in `run_handoff_eval.py` does not compare across this change, so the eval now also prints `mean_context_tokens`. After the control plane restarts, a handoff from an older worktree between 160,000 and 250,000 tokens is recorded with its true token count but a blank `reason`, because the control plane judges it by its own limit.
- Compatibility notes: saved session state needs no migration.

## Env/config changes

None.

## Tests run

```text
pytest -q orion/dev_universe/tests
313 passed in 74.51s (0:01:14)
```

## Evals run

The count to compare after the deploy, `run_handoff_eval.py --compactions-since 2026-12-16T18:00:00Z`, under the old limit:

```text
{"compactions": 32, "sessions": 26, "untold": 3, "untold_sessions": 2}
```

It says nothing about the new limit until sessions have run on it.

## Docker/build/smoke checks

None. No service image contains this.

## Review findings fixed

- Finding: the comment said sessions go at most about 60,000 tokens past the limit. False: the median is 30,000, the 90th percentile 66,000, and two went past 114,000.
  - Fix: the comment gives those figures, and the test uses the 90th percentile.
  - Evidence: 161 handoffs since 2026-12-16 18:00Z.
- Finding: the test named an idle compaction (363,988) as the lowest working one.
  - Fix: the review gave 363,801. Orion then asked about three compactions with no known cause. They are copies of lines in other transcripts: two were idle and one, at 362,864, was a working session. The test uses 362,864.
  - Evidence: compaction lines in the transcripts.
- Finding: the comment capped idle compactions at 310,000; they reach 365,762.
  - Fix: reworded.
  - Evidence: the same lines.
- Finding: older worktrees keep the old limit, and the docs did not say so.
  - Fix: said in the README and above.
  - Evidence: `.claude/settings.json` runs the hook from the session's own checkout.
- Finding: the old-latch test covered only the 120,000 limit.
  - Fix: it now uses 200,000, which was over the last limit and is under this one.
  - Evidence: the test passes.

## Restart required

After merge, each needs Juniper's yes: a pull on the primary checkout, which makes the limit live for sessions started there, and a restart of the control plane, so handoff records use the new number:

```bash
systemctl --user restart orion-dev-universe-control
```

## Risks / concerns

- Severity: low
- Concern: a session that runs far past the note could compact before it hands off. Two of 161 went far enough.
- Mitigation: the note repeats every 20,000 tokens. The number is one line to lower.
