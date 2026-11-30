## Summary

- SessionStart agent-board context shrinks from 73.9 KB to a few KB (measured on one host's live board; see Tests).
- "This worktree" notes and other-worktree presence are capped at 5 rows of 160 chars. Only active worktrees are listed; stale ones are one count line.
- Global strip (blockers, Juniper escalations) and collision warnings are never capped or truncated.
- `agent_board.py checkin` (manual) still prints the full board.

## Outcome moved

Every session start no longer loads ~74 KB (about 18k tokens) of mostly stale-worktree rows.

## Current architecture

`session_start_agent_board.py` called `render_checkin_context()`, which printed every open item and every active/stale worktree (270 stale = 46 KB; this-worktree notes = 22 KB).

## Architecture touched

- `scripts/agent_board_lib.py`: `render_checkin_context(compact=False)` plus `_compact()` helper.
- `scripts/hooks/session_start_agent_board.py`: passes `compact=True`.
- `tests/scripts/test_agent_board_lib.py`: new `test_compact_checkin_caps_sections_and_full_keeps_everything`.

## Schema / bus / API changes

None. No env changes.

## Tests run

```text
pytest tests/scripts/test_agent_board_lib.py tests/scripts/test_session_agent_board_hooks.py -q  -> 42 passed
hook run against this host's live board: 73954 B -> see commit message for final figure (measured on one host; bounded by the caps, not a fixed 1 KB)
new: 12 active + 40 stale worktrees, 8 notes, 7 escalations -> compact < 6000 B, full far larger; hook-level test pins compact=True and manual checkin full
```

## Evals run

No eval harness for the board hooks; the byte measurement above is the check.

## Docker/build/smoke checks

Not applicable (no service change).

## Review findings fixed

- Finding (Orion): collision warnings and global strip were capped/truncated.
  - Fix: both now print in full in compact mode.
  - Evidence: test_compact_render_caps_bulk_sections_but_keeps_global_strip_whole.
- Finding (Orion): no hook-level or full-mode test.
  - Fix: test_session_start_hook_passes_compact_and_manual_checkin_stays_full; helper test renamed honestly.
- Code-review skill: see PR thread.

## Restart required

No restart required.

## Risks / concerns

- Severity: low. Concern: this-worktree notes past the first 5 and active worktrees past the first 5 are hidden at session start. Mitigation: the omitted-count line names the full command.
