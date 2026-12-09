# PR report: fold a consult from the text, not only the top line

## Why this exists

A long consult is hard to close. The only close control is a thin line at the top of the text, so she has to scroll back up and find it. She asked to close it from the text she is already reading, and still be able to copy.

## The broader arc

This sits in the consult lane from `docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md`. Orion takes a plumbing question to Claude, and their turns show in Hub chat, before one brief reaches her. The arc is that conversation. This change is only how a long one folds so the thread stays readable.

## What came before

PR #4691 folded each live consult into one line and opened or closed it from that line. Orion's review on that same pull request kept clicks in the text from folding, so a double-click could select a word. That is the rule this change loosens: a plain click in the text now folds, after a short wait, and a double-click or a drag still does not.

## Related tickets

Issue #4722 asks someone to watch one real consult fold in Hub after PR #4691. This does not close it. The check on that ticket still wants a person's eyes on a live consult. Its step that says only the top line folds is now out of date: a click in the text folds too.

## What this changes

In Hub chat, a click in the open consult text folds the whole consult. The top line also stays pinned to the top of the thread while she reads, and a click on that line still folds at once. A double-click or a drag still selects the words.

## What this does not do

It does not change briefs that are waiting for a Yes or No. It does not change the one-line summaries that appear after a reload. It is not verified on the running Hub until this is on main and the page is reloaded.

## Summary

- A click in the open consult text folds the chain. She no longer has to scroll back to the top line.
- That fold waits a short moment, so a double-click can still select a word.
- A drag that is selecting text does not fold the chain.
- The top line stays pinned to the top of the thread while the consult is open.

## Outcome moved

Closing a long consult happens where she is reading. Copying the text still works.

## Current architecture

Live consult turns already fold into one line. Only a click on that top line opened or folded the chain. A click in the text did nothing, so a long consult meant scrolling back up to find the line.

## Architecture touched

- Hub chat rendering in `static/js/consult.js` only.

No bus channel, schema, or API change.

## Files changed

- `services/orion-hub/static/js/consult.js`: a click in the open text folds the chain after the double-click window, and the top line sticks while the thread scrolls
- `services/orion-hub/tests/test_consult_js.py`: a body click folds; a double-click that has a selection does not
- `services/orion-hub/README.md`: the chat sentence matches the new click

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a click in the open consult text folds it
- Compatibility notes: a page already open keeps the old script until it reloads

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, no env change
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-hub/tests/test_consult_js.py -q
22 passed in 6.67s
```

## Evals run

```text
No eval. The node tests drive the body click, the double-click, and the drag.
```

## Docker/build/smoke checks

```text
Not run. Static JavaScript only. Hub serves it from the main checkout's static mount.
```

## Review findings fixed

- Finding: none in this pass. The new test failed before the click handler changed, then passed.
  - Fix: none
  - Evidence: 22 tests passed

## Restart required

```text
No restart required. After this is on main, reload the Hub page.
```

## Risks / concerns

- Severity: low
- Concern: a click in the text waits about half a second before the chain folds, so a double-click can select a word. Live behavior is UNVERIFIED until this is on main and the Hub page is reloaded.
- Mitigation: the wait is covered by the node tests. A click on the top line still folds at once.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4917
