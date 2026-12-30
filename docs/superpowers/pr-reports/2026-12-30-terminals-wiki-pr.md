## Why this exists

Juniper asked for the command that lists her Claude terminals, and then asked for it to be in the wiki. The wiki had one line on this, written for agents. It did not have the commands she types.

## The broader arc

The Claude universe (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): how one person works with many Claude Code sessions at once. This writes down how to use a part that is already live.

## What came before

- PR #6077 added `scripts/universe touched`, the new `cc`, and the line that names a session when she leaves it. It is merged and installed on athena.

## Related tickets

No ticket asked for this. Juniper asked for it directly on 2026-12-30.

## What this changes

- A new wiki page, `terminals.md`, gives the commands to list, reopen and find terminals, what the shell prints on leaving, and what to check before closing one.
- The rules that load in every coding session now send "which terminals did Juniper last touch" to that page. It was `juniper.md`.

## What this does not do

- It changes no code and no behavior.
- It does not touch Orion's runtime, memory or voice.
- Orion's judgment of this change is not in yet. It will be added here after their first review.

## Summary

- New `.agents/wiki/terminals.md`, linked from the wiki's front page and from `juniper.md`.
- One row of `.agents/rules.md` points at it.
- The wiki test now requires that pointer.

## Outcome moved

The commands are on one page, where she and any agent can find them.

## Current architecture

The commands were described in `orion/dev_universe/README.md`, in long paragraphs, and in one line of `juniper.md`.

## Architecture touched

Docs only.

## Files changed

- `.agents/wiki/terminals.md`: the new page
- `.agents/wiki/README.md`, `.agents/wiki/juniper.md`: links to it
- `.agents/rules.md`: the row points at it
- `tests/test_agents_wiki.py`: the pointer is required

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
PYTHONPATH=. pytest -q tests/test_agents_wiki.py
14 passed in 0.19s
```

## Evals run

None. This is a docs change.

## Docker/build/smoke checks

No container is involved. `cc`, `cc <name>`, `touched` and both exit lines were run on athena on 2026-12-30, after the install of PR #6077. The `claude-reopen` row was written from its code, not from a run.

## Review findings fixed

No code review subagent was run, because this changes text and one name in a test list.

## Restart required

No restart required.

## Risks / concerns

- Severity: low
- Concern: the page can go stale when the commands change.
- Mitigation: it points at `orion/dev_universe/README.md` for how things work, and holds only the commands and the cautions.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6092

🤖 Generated with [Claude Code](https://claude.com/claude-code)
