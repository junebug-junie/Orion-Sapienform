## Summary

- SessionStart agent-board context shrinks from 73.9 KB to ~1.1 KB (measured against the live board).
- Each section is capped at 5 lines of 160 chars. Only active worktrees are listed; stale ones are one count line.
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
hook run against live board: 73954 B -> 1136 B
```

## Evals run

No eval harness for the board hooks; the byte measurement above is the check.

## Docker/build/smoke checks

Not applicable (no service change).

## Review findings fixed

Code-review skill not yet run on this branch.

## Restart required

No restart required.

## Risks / concerns

- Severity: low. Concern: a worktree with open items past the first 5 is hidden at session start. Mitigation: the omitted-count line names the full command.
