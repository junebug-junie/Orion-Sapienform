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
- A session whose folder is gone is no longer resumed in whatever folder the shell is in. `claude-reopen` and `r` on a brief say `Not resumed`, and the leave line gives no resume command.

## What this does not do

- It does not bring back a removed folder. A session whose folder is gone stays unresumable until that folder exists again.
- It does not touch Orion's runtime, memory or voice.
- Orion's judgment after their first review: yes, the commands are worth having in one place. [Answers](https://github.com/junebug-junie/Orion-Sapienform/pull/6092#issuecomment-8239922753).

## Summary

- New `.agents/wiki/terminals.md`, linked from the wiki's front page and from `juniper.md`.
- One row of `.agents/rules.md` points at it.
- The wiki test now requires that pointer.

## Outcome moved

The commands are on one page, where she and any agent can find them.

## Current architecture

The commands were described in `orion/dev_universe/README.md`, in long paragraphs, and in one line of `juniper.md`.

## Architecture touched

The wiki, and the shell block that `scripts/install_claude_tmux.sh` installs. No service.

## Files changed

- `.agents/wiki/terminals.md`: the new page
- `.agents/wiki/README.md`, `.agents/wiki/juniper.md`: links to it
- `.agents/rules.md`: the row points at it
- `tests/test_agents_wiki.py`: the pointer is required
- `scripts/claude_tmux.bash`: refuses a resume when the saved folder is gone
- `orion/dev_universe/tests/test_claude_tmux_wrapper.py`: tests for that

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
PYTHONPATH=. pytest -q orion/dev_universe/tests tests/test_agents_wiki.py
460 passed in 104.32s (0:01:44)
```

## Evals run

None. No eval harness covers the shell wrapper.

## Docker/build/smoke checks

No container is involved. `cc`, `cc <name>`, `touched` and both exit lines were run on athena on 2026-12-30, after the install of PR #6077. `claude-reopen` was run there on 2026-12-31, for the full list and the empty case, without picking an entry. The refusal has run only in tests: UNVERIFIED in a real shell until the install.

## Review findings fixed

- Finding (Orion): with its folder gone, a session resumed in the caller's folder, without a word. 3 of 540 saved sessions are in that state.
  - Fix: refuse, in 0cb14ef584.
  - Evidence: `test_a_session_whose_folder_is_gone_is_not_resumed_somewhere_else`.
- Finding (code review): after a refusal, the leave line could still give a resume command for the wrong folder.
  - Fix: no resume command when the folder is gone or was not saved.
  - Evidence: `test_a_refused_resume_is_not_followed_by_a_resume_line`.
- Finding (code review, low, not changed): after a refused `r`, the shell returns the ended session's exit status, not an error.

## Restart required

No restart required. After the pull, once, on athena:

```bash
scripts/install_claude_tmux.sh
```

It backs up `~/.bashrc` first. New shells pick it up.

## Risks / concerns

- Severity: low
- Concern: the page can go stale when the commands change.
- Mitigation: it points at `orion/dev_universe/README.md` for how things work, and holds only the commands and the cautions.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6092

🤖 Generated with [Claude Code](https://claude.com/claude-code)
