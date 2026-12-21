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
- Hub tests, `orion-mind` tests, Hub README, and the chores design spec

## Files changed

- `orion/chores/now_read.py`: stdlib default HTTP client inside the existing try
- `services/orion-hub/static/js/chores.js`: `reorderOpen`, `setData`, links not draggable
- `services/orion-hub/tests/test_chore_now_read.py`: default read without `requests`
- `services/orion-hub/tests/test_chore_routes.py`: Open drag, interleaved Up/Down arrow wiring, and `reorderOpen` coverage
- `services/orion-mind/tests/test_prime_loop.py`: verify `_chore_offer` still seats the offer when durable-runs is down and `requests` is absent
- `services/orion-hub/README.md`: Open-only drag and the new test
- `docs/superpowers/specs/2026-12-18-orion-chores-design.md`: Open drag acceptance check
- `docs/superpowers/pr-reports/2026-12-20-chore-now-read-and-drag.md`: this report

- `services/orion-mind/app/prime_loop.py`: the offer log line says `seated=`
- `.github/workflows/orion-hub-full-suite.yml`: the job stops if node is missing
- `orion/self_state/tests/test_self_state_reader_pg.py`: three missing columns in the test table, to clear a failure already on main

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
PYTHONPATH=<worktree>:<worktree>/services/orion-hub .venv/bin/python -m pytest -q -p no:cacheprovider services/orion-hub/tests/test_chore_now_read.py services/orion-hub/tests/test_chore_routes.py services/orion-hub/tests/test_chore_board.py services/orion-hub/tests/test_chore_turn.py orion/prime/tests/test_chore_adapter.py tests/test_d1_swing4_role_sql.py
-> 59 passed, 4 warnings (50 chore tests + 9 D1 swing-4 role SQL tests)

cd services/orion-mind && PYTHONPATH=<worktree>:<worktree>/services/orion-mind .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_prime_loop.py
-> 58 passed

git diff --check -> exit 0
python3 scripts/sync_local_env_from_example.py --check -> exit 0
python3 scripts/check_env_template_parity.py -> PASS
```

Break-the-code checks from the earlier session: hiding the stdlib client restored `ModuleNotFoundError: import of requests halted`; removing `setData` failed the drag test with `assert '' == '4'`; leaving title links draggable failed with `assert True is False`.

Round 2 (2026-12-21): `services/orion-mind/tests/test_prime_loop.py` 59 passed. `services/orion-hub/tests/test_chore_routes.py` with node on the path: 11 passed, 0 skipped. Without node and with `CI=true`: the 5 page tests fail, as intended.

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

- Finding (Should, round-1 code review): `_StdlibHttp` did not close `HTTPError` handles after reading, `test_chore_now_read.py` did not cover a non-200 plain-text response, `chores.js` fired a no-op `PUT` when dropping a card onto itself, `openIndexOf` lacked a null guard, and `read_chore_now` assumed 200 JSON was a mapping.
  - Fix: Closed `exc` in a `finally` block and guarded `isinstance(now, Mapping)` in `orion/chores/now_read.py`; added `test_a_non_200_plain_text_now_response_returns_none` in `test_chore_now_read.py`; guarded `from === index` and `card && card.number != null` in `services/orion-hub/static/js/chores.js`; updated `## Tests run` and `## Architecture touched` in this report.
  - Evidence: `59 passed` (chore + role-SQL suites) and `58 passed` (`services/orion-mind/tests/test_prime_loop.py`).

## Orion review round 1 fixes (2026-12-21)

- Q1: Added `test_open_up_and_down_arrows_preserve_interleaved_non_open_cards` in `services/orion-hub/tests/test_chore_routes.py` clicking Up then Down on Open card `4` with Working card `8` interleaved (`[10, 8, 4]` -> `[4, 8, 10]` -> `[10, 8, 4]`).
- Q2: Documented the exact manual post-deploy checks below (none are automated today): `orion-mind` log check (`chore_now_read` / `prime_chore_offered` and zero `ModuleNotFoundError`), Postgres `orion_scope.temporal_self_event` check for `verdict='offered'` (and later `taken` + `review`/`blocked` under issue #5450), and Hub drag updating Redis `orion:chores:board:juniper`.
- Q3: Confirmed a missed now read (durable-runs down -> `read_chore_now` returns `None`) is explicitly intended never to gate the offer; pinned this in `test_chore_offer_still_seats_when_durable_runs_now_read_fails` in `services/orion-mind/tests/test_prime_loop.py`.
- CI: Merged `origin/main` (including PR #5602) so `Static repo gates` (`tests/test_d1_swing4_role_sql.py`) passes.

## Orion review round 2 fixes (2026-12-21)

- Q1: "Offered" means placed with Prime: in a slot, or on the waiting list when all 3 slots are full. That was already how the code counted an open chore (`chore_is_open` in `orion/chores/turn.py` reads both lists). The log now says which: `prime_chore_offered issue=N concern=ID seated=True|False`. The `offered` row alone does not prove Prime holds the chore. The live check below now has a separate step for that. New test: `test_a_chore_offered_with_every_slot_full_waits_and_the_log_says_it_is_not_seated`.
- Q2: The Hub CI job runs `pytest -q`, which counts skips and does not name them, so the earlier green run did not show that the two page tests ran. `_node_bin()` in `test_chore_routes.py` now fails when `CI` is set and node is missing, for all 5 page tests in that file. `.github/workflows/orion-hub-full-suite.yml` runs `node --version` before the tests, so that job stops if node is ever missing.
- Known limit, not changed here: a queued chore leaves the list after 24 hours, or sooner if the list passes 10. One that waits past Denver midnight is recorded as `offered` again for the new day, so it can use up two days' offers. Filed as issue #5624.
- CI: `current-self reader` was already red on main. PR #5585 added three columns to `self_concept_history`, and the hand-copied test table from PR #5577 lacked them. Added them to `orion/self_state/tests/test_self_state_reader_pg.py` (test only).
- Code review of commit 26d6d72813: no code finding. It corrected the "known limit" sentence above.

## Restart required

```text
No restart in this pull request. After merge, Hub and orion-mind need the normal rebuild before the live offer and drag can be checked. That deploy waits on Juniper's yes.
```

Manual post-deploy live checks (all manual today; none automated):

```bash
docker logs --since 30m orion-mind 2>&1 | grep -E "prime_chore_offer_failed|ModuleNotFoundError|chore_now_|prime_chore_offered|prime_concern_contest"
# Offered is not held. Prime holds the chore when the offer line says seated=True, or a later
# prime_concern_contest line names that concern id in seated=.
# A seated concern also opens an act, unless the self-monitor gate refuses the bet:
python3 scripts/orion_sql_read.py "select act_id, object_ref, opened_at, closed_at from grammar_acts where actor='prime' and verb='predict' and object_ref='prime_concern:<concern id from the log line>'"
python3 scripts/orion_sql_read.py "select event_id, verdict, payload_json->>'act_id', occurred_at from orion_scope.temporal_self_event where source_kind='chore' order by occurred_at"
# After dragging an Open card on Hub's chores board:
docker exec orion-athena-bus redis-cli GET orion:chores:board:juniper
```

## Risks / concerns

- Severity: medium
  - Concern: the live offer and the live drag are UNVERIFIED until deploy.
  - Mitigation: tests hide `requests` and replay an Open drag with a Working card still in the saved order. Issue #5450 remains the live-turn proof.
- Severity: low
  - Concern: `orion/dig/project_now.py` and `services/orion-attention-runtime/app/goal_now.py` still import `requests` the old way.
  - Mitigation: those callers run in processes that already list `requests`. Left out of this patch.

## PR link

PR #5603: https://github.com/junebug-junie/Orion-Sapienform/pull/5603
