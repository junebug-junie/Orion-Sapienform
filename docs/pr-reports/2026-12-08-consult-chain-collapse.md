# PR report: fold a live consult into one line

## Summary

- A live consult no longer paints every reply in full. Turns of one consult fold into a single line: who spoke last, how many turns, and the first sentence.
- A click opens the chain. A later click folds it.
- A double-click or a drag selects the text and does not fold it, so the words can be copied.
- A brief that is waiting for Yes or No stays open. The one-line summaries already shown after a reload stay as they were.
- The folded text still has no turn id and no message body, so it stays out of Orion's chat context.

## Outcome moved

The Hub thread stays readable while a consult is running. Opening a consult is a click. Copying its text still works.

## Current architecture

`consult_turn` frames arrive on the Hub chat socket and `renderTurn` in `services/orion-hub/static/js/consult.js` appended one full block per reply. After a reload, `GET /api/consults` already showed other consults as one collapsed line. The live path did not.

## Architecture touched

- Hub chat rendering in `static/js/consult.js` only.

No bus channel, schema, or API change.

## Files changed

- `services/orion-hub/static/js/consult.js`: group live turns of one consult into a collapsed chain, and ignore a click that is selecting text
- `services/orion-hub/tests/test_consult_js.py`: the chain, the click, the double-click, and a drag-selection
- `services/orion-hub/README.md`: the chat sentence matches the live fold

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: live consult turns render as one collapsed chain per consult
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
14 passed in 3.98s
```

## Evals run

```text
No eval. The node tests drive the click, the double-click, and the drag-selection.
```

## Docker/build/smoke checks

```text
Not run. Static JavaScript only. Hub serves it from the main checkout's static mount.
```

## Review findings fixed

- Finding: none. Review of the uncommitted diff found no bugs.
  - Fix: none
  - Evidence: 14 tests passed

## Restart required

```text
No restart required. Hub reads static files from the main checkout and rebuilds the script address from the file time on each page load. After this is on main, reload the Hub page.
```

## Risks / concerns

- Severity: low
- Concern: a single click waits about half a second before the chain opens or folds, so a double-click can select a word instead. Live behavior is UNVERIFIED until this is on main and the Hub page is reloaded.
- Mitigation: the wait is covered by the node tests. A brief that needs an answer is not folded.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4691
