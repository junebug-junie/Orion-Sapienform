## Why this exists

Prime never got a chore offer, and dragging an Open card on the Hub chores board did not move it. The offer crashed in `orion/chores/now_read.py` because that file imported `requests`, and live `orion-mind` does not have that package. The drag never named the card on the drop, and Open-column places were applied to the full saved list.

## The broader arc

No GitHub epic. The design is `docs/superpowers/specs/2026-12-18-orion-chores-design.md`. That arc puts open GitHub issues on a Hub board, lets Juniper sort Open, and has Prime offer one issue a Denver day. This patch unblocks the offer and the Open-column drag so that arc can actually run.

## What came before

- PR #5375 put the open GitHub issues on a Hub board and let Juniper save her Open order.
- PR #5425 added the daily Prime offer, the two-hour carry after a yes, and the chores now read before the offer is seated.
- PR #5461 moved a card to Done when its stored pull request merged.

## Related tickets

- No dedicated ticket was found for the crash or the Open drag. Searched GitHub issues for `now_read`, `prime_chore_offer_failed`, `chores drag`, and `Open column drag`.
- The first live chore turn is still unproven, and this crash stopped the offer before that turn could start: issue #5450.
- The chores now read still changes no decision, and code still picks its cites. This patch only lets that read run: issue #5448.
- A rank without a yes, a turn that ends with neither a pull request nor a block, and a chore GPU lease that outranks a promise stay undecided: issue #5443, issue #5444, issue #5457.

## What this changes

Prime can finish the chores now read inside `orion-mind` and seat the daily offer. Juniper can drag or arrow an Open card among the other Open cards, including after some cards have left Open.

## What this does not do

- Does not deploy, restart, or prove the live offer. That stays UNVERIFIED until Hub and `orion-mind` run this code.
- Does not make the now read change which issue is offered (issue #5448).
- Does not add cross-column drag. Cards still leave Open only when Prime or a merge moves them.
- Does not change `orion/dig/project_now.py` or `services/orion-attention-runtime/app/goal_now.py`, which still import `requests` in processes that already have it.

## Summary

- Default `read_chore_now` uses a stdlib urllib client, built inside the existing try, so a missing `requests` cannot abort the offer.
- `services/orion-hub/tests/test_chore_now_read.py` hides `requests`, hits a local HTTP server, and asserts a failed default read returns None.
- Open arrows and drags call `reorderOpen`, so Open places are not applied to the full saved order.
- Dragstart calls `dataTransfer.setData`, and title and pull-request links are not drag sources.
- The chores spec and Hub README name the Open-only drag and the new now-read test.

## Outcome moved

The live offer crash `prime_chore_offer_failed` / `ModuleNotFoundError: No module named 'requests'` is covered by a test that fails on the old import. Open-column drag writes Juniper's order among Open cards.

## Current architecture

`_chore_offer_step` in `services/orion-mind/app/prime_loop.py` reads `GET /api/chores`, calls `read_chore_now`, then seats a concern. `read_chore_now` imported `requests` when no client was injected. `orion-mind` requirements have no `requests`. Hub's `chores.js` dragged Open cards with Open indexes against the full saved list, and dragstart never called `setData`.

## Architecture touched

- Shared chores now read: `orion/chores/now_read.py`
- Hub chores board script: `services/orion-hub/static/js/chores.js`
- Hub tests, README, and the chores design spec

## Files changed

- `orion/chores/now_read.py`: stdlib default HTTP client inside the existing try
- `services/orion-hub/static/js/chores.js`: `reorderOpen`, `setData`, links not draggable
- `services/orion-hub/tests/test_chore_now_read.py`: default read without `requests`
- `services/orion-hub/tests/test_chore_routes.py`: Open drag and `reorderOpen` coverage
- `services/orion-hub/README.md`: Open-only drag and the new test
- `docs/superpowers/specs/2026-12-18-orion-chores-design.md`: Open drag acceptance check
- `docs/superpowers/pr-reports/2026-12-20-chore-now-read-and-drag.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: default now-read HTTP client; Open-column reorder
- Compatibility notes: injected `http=` clients still work. `GET /api/chores` and `PUT /api/chores/order` are unchanged.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `python3 scripts/sync_local_env_from_example.py --check` exited 0. Keys this branch added or changed in `.env_example`: 0 in 0 services.
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<worktree>:<worktree>/services/orion-hub .venv/bin/python -m pytest -q -p no:cacheprovider services/orion-hub/tests/test_chore_now_read.py services/orion-hub/tests/test_chore_routes.py services/orion-hub/tests/test_chore_board.py services/orion-hub/tests/test_chore_turn.py orion/prime/tests/test_chore_adapter.py
-> 48 passed, 4 warnings in 3.03s

PYTHONPATH=<worktree>:<worktree>/services/orion-hub .venv/bin/python -m pytest -q -p no:cacheprovider --durations=20 services/orion-hub/tests
-> 6366 passed, 301 skipped, 400 warnings in 303.49s
(local venv has no pytest-timeout; CI installs it and passes --timeout=180 --timeout-method=thread)

node --test $(find services/orion-hub/static/js -name '*.test.js' | sort)
-> 542 pass, 84 skip, 0 fail

PYTHONPATH=. .venv/bin/python -m pytest tests/test_no_personal_terms.py -q -p no:cacheprovider
-> 7 passed in 30.61s

git diff --check -> exit 0
python3 scripts/sync_local_env_from_example.py --check -> exit 0
python3 scripts/check_env_template_parity.py -> PASS
```

Break-the-code checks from the earlier session: hiding the stdlib client restored `ModuleNotFoundError: import of requests halted`; removing `setData` failed the drag test with `assert '' == '4'`; leaving title links draggable failed with `assert True is False`.

## Evals run

```text
No eval harness covers the chores now read or the Open-column drag. Deterministic Hub tests and the Hub frontend node tests ran above.
```

## Docker/build/smoke checks

```text
Not run. No Dockerfile, dependency, compose, or boot-time config change. Live orion-mind and Hub were not rebuilt. UNVERIFIED on the running system.
```

## Review findings fixed

- Finding: the drag test could not catch missing `draggable = false`, because the mock defaulted every element to not draggable and no card had a pull-request URL.
  - Fix: the mock starts anchors as draggable, Open card 4 and Working card 8 have pull-request URLs, and the test asserts `linkDraggable is False`.
  - Evidence: breaking the two `draggable = false` lines failed with `assert True is False` at `test_chore_routes.py`.
- Finding: a second read-only review of the uncommitted branch found no material issue. It re-ran the new tests against `origin/main` and they failed there.
  - Fix: none needed.
  - Evidence: old `now_read.py` raised `ModuleNotFoundError` for `requests`; old `chores.js` saved order `[8, 10, 4]` after the Open drag the new test expects as `[4, 8, 10]`.

## Restart required

```text
No restart in this pull request. After merge, Hub and orion-mind need the normal rebuild before the live offer and drag can be checked. That deploy waits on Juniper's yes.
```

## Risks / concerns

- Severity: medium
  - Concern: the live offer and the live drag are UNVERIFIED until deploy.
  - Mitigation: tests hide `requests` and replay an Open drag with a Working card still in the saved order. Issue #5450 remains the live-turn proof.
- Severity: low
  - Concern: `orion/dig/project_now.py` and `services/orion-attention-runtime/app/goal_now.py` still import `requests` the old way.
  - Mitigation: those callers run in processes that already list `requests`. Left out of this patch.

## PR link

(pending draft PR creation)
