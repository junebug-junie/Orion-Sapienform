## Why this exists

A reverie question that misses the daily curiosity cap is kept and never offered again. In the 7 days before the design, that happened 19 times, and none of those 19 later reached curiosity. The wait list that already exists is only for a full focus slot, so the pause that stops new questions never sees a cap hit.

## The broader arc

Reveries that ask: quiet-time daydreams start from real material and leave one question for curiosity (`docs/superpowers/specs/2026-11-18-reverie-questions-design.md`). The spec names the integration epic as issue #3434. This build is the path in `docs/superpowers/specs/2026-12-25-reverie-focus-cap-wait-design.md`.

## What came before

- PR #3736 wrote the design: a reverie leaves a question for curiosity.
- PR #3814 shipped the quiet gate and the first seeds.
- PR #3997 shipped waiting for a full focus slot, dig read-back, and threads.
- PR #4558 shipped the pause that stops new focus-bound questions when 3 are already waiting.
- PR #5929 started the 14-day dice trial. This build must not go live until that trial ends.
- PR #5960 narrowed rehearse to Juniper's last turn only.
- PR #5986 merged the design: cap hits wait, the pause stays 3, old cap hits are not adopted.

## Related tickets

No related ticket found. Searched issues for "reverie focus cap", "reverie waiting", and "focus cap reached". The integration epic is issue #3434: one now, hunger, projects, and choice. This build does not close that epic. Issue #4598 asked whether rehearse doubles the owed-intent lane; it is closed, and this build does not change rehearse. Issue #3984 asked Juniper to read about 10 reverie questions; it is closed. Issue #3442 asked for curiosity lines of inquiry that persist across runs; it is closed.

## What this changes

After this is merged and deployed, a reverie question that hits the daily cap of 3 waits and is offered again, instead of being kept and never sent. New focus-bound questions pause once 3 are waiting. Hub's reverie tab and the day letter already say a waiting question is waiting to be offered again. This is not verified on the running thought service.

Orion's review 1/3: they approve the wait, and they do not approve landing the pause with the cap-wait until the dice interaction is measured. Comment: https://github.com/junebug-junie/Orion-Sapienform/pull/6135#issuecomment-8276315425

## What this does not do

- It does not raise the daily cap of 3, or the pause of 3.
- It does not put the old cap hits onto the wait list.
- It does not change dice, or keep a daily dice place.
- It does not go live with this pull request. Deploy waits until after 2027-01-09 04:21Z, and needs Juniper's yes.
- It is not verified on the running system.

## Summary

- A cap hit with threads on is stored as `waiting`, with the note `waiting to be offered again: the daily cap is reached`.
- Hub's cap refusal on a fresh mint waits the same way, through `REVERIE_CAP_REFUSED` and `is_cap_refusal`.
- An unreadable 24 h count does not route and does not wait. Its note is `focus count unreadable, not routed`.
- With threads off, a cap hit still reads `focus cap reached` and does not wait. The pause of 3 applies only while threads are on.
- The start-up sweep still adopts only Hub's slot-full notes. Old `focus cap reached` rows stay as they are.
- Waiting and lapse words no longer claim the slot was the reason. The dig is told when the question was asked.

## Outcome moved

A cap hit stays eligible for curiosity, and the wait list cannot grow without bound. The live leak is still present until deploy.

## Current architecture

`_run` in `services/orion-thought/app/reverie.py` stores a cap hit as `routed_to = none` with `offer_status` empty. Patch 3 waiting is only for a full slot. The backlog pause counts `offer_status = waiting`.

## Architecture touched

- `orion-thought`: mint, wait, pause, lapse, and the asked-time `why`.
- `orion-hub`: cap refusal words, and the reverie tab waiting phrase.
- Shared constant in `orion/curiosity/focus.py`.
- No new table, column, channel, or env key.

## Files changed

- `orion/curiosity/focus.py`: `REVERIE_CAP_REFUSED`
- `orion/reverie/questions.py`: waiting and lapse words
- `services/orion-thought/app/reverie.py`: cap wait, unreadable-count note, pause only with threads on, asked time
- `services/orion-thought/app/reverie_threads.py`: `is_cap_refusal`, lapse note
- `services/orion-thought/app/reverie_seeds.py`: comment
- `services/orion-thought/app/settings.py`: comments for the existing keys
- `services/orion-thought/.env_example`: comments only
- `services/orion-thought/README.md`: cap wait and pause
- `services/orion-hub/scripts/curiosity_focus_listener.py`: refusal built from the constant
- `services/orion-hub/static/js/reverie-tab.js`: waiting phrase
- tests in thought and Hub
- CI workflows so those tests run
- design spec status lines
- this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a cap hit waits when threads are on; Hub's refusal words stay the same
- Compatibility notes: thought and Hub can deploy in either order, because Hub's sent words do not change

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: comments only, in `services/orion-thought/.env_example`
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --check`: ok for this HEAD; 0 keys added or changed
- skipped keys requiring operator action: none

## Tests run

```text
git diff --check: clean
python3 scripts/sync_local_env_from_example.py --check: ok for this HEAD
python3 scripts/check_env_template_parity.py: PASS

cd services/orion-thought && PYTHONPATH=<worktree> pytest tests/test_reverie_questions.py tests/test_reverie_threads.py -q
112 passed

cd services/orion-thought && PYTHONPATH=<worktree> pytest tests/test_reverie_thin_import_boundary.py -q
3 passed

cd services/orion-hub && PYTHONPATH=<worktree> pytest tests/test_curiosity_focus.py tests/test_reverie_routes.py -q
62 passed

Throwaway postgres:16 on 127.0.0.1:55443, then:
ORION_MEMORY_EPISODE_TEST_DATABASE_URL=... pytest tests/test_reverie_store_pg.py -q
5 passed
Container stopped and removed. Live database was not used.
```

## Evals run

```text
cd services/orion-thought && PYTHONPATH=<worktree> pytest evals -q
31 passed, 1 failed:
  evals/test_reverie_question_cite_replay.py::test_the_replay_matches_rows_exactly_as_the_server_does
  NOW_HELD_SQL on origin/main is an f-string; the eval still reads it as a plain string.
  This branch does not touch that file. Same failure as on main.

cd services/orion-hub && PYTHONPATH=<worktree> pytest evals/test_curiosity_focus_eval.py -q
1 passed

No eval covers the new wait path.
```

## Docker/build/smoke checks

```text
No image build. Runtime change is in thought and Hub; live deploy is held until after the dice trial.
```

## Review findings fixed

- Finding: CI never ran `test_reverie_threads.py`.
  - Fix: add that file to `shed-not-failure-tests.yml` and `temporal-self-readers-tests.yml`, and `test_reverie_routes.py` to `orion-reading-tests.yml`.
  - Evidence: those workflow files on this branch.

- Finding: a later review of this branch found no Critical or Important code defect.
  - Fix: none needed for the draft.
  - Evidence: unit tests above; Postgres sweep test `test_the_start_up_sweep_adopts_only_slot_full_rows`.

- Finding: CI job `reading` failed because `test_reverie_routes.py` was added to that slim job, and `test_router_registered_on_api_routes` imports Hub's `api_routes`, which needs `aiohttp`.
  - Fix: skip that one test when `aiohttp` is missing. Hub's full suite still runs it with Hub's own requirements.
  - Evidence: with `aiohttp` blocked, that test skipped and the waiting-words test passed. With `aiohttp` present, 62 Hub tests passed.

- Finding: Orion asked for a test that holds a waiter at count 3, then sends it when the count has room.
  - Fix: `test_a_cap_waiter_is_sent_once_the_24h_count_has_room`.
  - Evidence: that test passed; `test_reverie_questions.py` and `test_reverie_threads.py` together, 112 passed.

- Finding: Orion review 2/3 asked for a test that mints a cap waiter and later sends that same id.
  - Fix: the drain test now mints the cap waiter first, then holds and sends that id.
  - Evidence: that test, and the thought thread suite.

- Finding: a later review of this branch at `0e60508abf` found no Critical or Important code defect.
  - Fix: none needed.
  - Evidence: the drain test; Hub suite 62 passed; GitHub checks on this HEAD.

Minor notes left as they are: `focus_why` is not captured from a live Hub offer; Hub tab lapse still shows `route_note`.

## Restart required

```text
No restart for opening this pull request.
After merge, and not before 2027-01-09 04:21Z, a pull would rebuild orion-thought and orion-hub. That is a deploy and needs Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: waiting questions take free cap room before a dice question can be dealt, and a full list pauses dice. Live during the dice trial, this build would often cost the dice their one daily turn.
- Mitigation: do not deploy before 2027-01-09 04:21Z. If the dice are kept after the trial, they need a kept daily place first. That is not in this patch.

- Severity: low
- Concern: the deploy changes the focus `why` words once. A question whose reply was lost just before deploy could be dug twice.
- Mitigation: one-time, small. The spec names it.

- Severity: low
- Concern: the live leak is still present. Cap hits still drop until this is deployed.
- Mitigation: hold the deploy for the dice trial, then deploy with Juniper's yes.

- Severity: low
- Concern: `test_the_replay_matches_rows_exactly_as_the_server_does` already fails on main because `NOW_HELD_SQL` is an f-string. This pull request does not touch that eval. No ticket.
- Mitigation: leave it for a separate fix. After deploy, prove a cap wait drains by one `question_id` whose wait note was `waiting to be offered again: the daily cap is reached`, or whose last re-offer was a Hub cap refusal, moving from `waiting` to `focus:%`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6135
