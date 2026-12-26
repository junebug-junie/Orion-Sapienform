## Why this exists

A reverie question that misses the daily curiosity cap is kept and never offered again. In the last 7 days that happened 19 times, and none of those 19 later reached curiosity. The wait list that already exists is only for a full focus slot, so the pause that stops new questions never sees a cap hit.

## The broader arc

Reveries that ask: quiet-time daydreams start from real material and leave one question for curiosity (`docs/superpowers/specs/2026-11-18-reverie-questions-design.md`). The spec names the integration epic as issue #3434.

## What came before

- PR #3736 wrote the design: a reverie leaves a question for curiosity.
- PR #3814 shipped the quiet gate and the first seeds.
- PR #3997 shipped waiting for a full focus slot, dig read-back, and threads.
- PR #4558 shipped the pause that stops new focus-bound questions when 3 are already waiting.
- PR #5960 narrowed rehearse to Juniper's last turn only. This design sits on that main.

## Related tickets

No related ticket found. Searched issues for "reverie focus cap" and "reverie waiting". The integration epic is issue #3434: one now, hunger, projects, and choice. This design does not close that epic.

## What this changes

This pull request adds a design only. After a later build, a cap hit would wait and be offered again, and new focus-bound questions would pause once 3 are waiting. Nothing in the running system changes with this pull request.

## What this does not do

- It does not change reverie, Hub, or curiosity code.
- It does not raise the daily cap of 3, or the pause of 3.
- It does not put the 36 old cap hits from the last 14 days onto the wait list.
- It is not verified on the running thought service. Nothing is built yet.

## Summary

- Design: cap hits wait, the existing pause of 3 stays, old cap hits are not adopted.
- Live numbers refreshed 2026-12-26: 19 cap hits in 7 days, 2 slot-full waits now, 36 cap hits in 14 days.
- After Orion's first review: an unreadable count gets its own note, the cap refusal words get one shared constant and two tests, the pause ignores leftover rows when threads are off, and the dig is told when the question was asked.

## Outcome moved

None on the live system. The design records the path that will not grow an unbounded wait list.

## Current architecture

`_run` in `services/orion-thought/app/reverie.py` stores a cap hit as `routed_to = none` with `offer_status` empty. Patch 3 waiting is only for a full slot. The backlog pause counts `offer_status = waiting`.

## Architecture touched

Docs only: the new design spec.

## Files changed

- `docs/superpowers/specs/2026-12-25-reverie-focus-cap-wait-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-26-reverie-focus-cap-wait-design-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
Docs only. git diff --check on the design commit: clean.
The two reverie test files on the unchanged code: 103 passed.
A throwaway run of the current code with the test file's fakes showed:
  threads off, 3 waiting rows: no question minted, reason backlog_waiting
  threads back on, 3 rows 15 days old: all 3 lapsed on the first poll, then a question minted
  unreadable count: note "focus cap reached (3 of 3 in 24 h)"
  dice due, 2 of 3 sent, nothing waiting, slot free: the dice are dealt
  dice due, 2 of 3 sent, 1 waiting, slot free: the waiting question is sent, no dice
  dice due, 2 of 3 sent, 1 waiting, slot full: the dice are dealt
  dice due, 2 of 3 sent, 3 waiting, slot full: no dice
  dice due, 3 of 3 sent, 1 waiting: no dice
  dice due, 2 of 3 sent, 2 waiting but refused by Hub in the last 15 min, slot free: the dice are dealt
```

## Evals run

```text
No eval harness for a design-only change.
```

## Docker/build/smoke checks

```text
No service change. No build.
```

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: a later build that adopts the old 36 cap hits would fill curiosity for well over a week, because last 7 days sent about 2 questions a day.
- Mitigation: the design forbids that dump.

- Severity: medium
- Concern: waiting questions take free cap room before a dice question can be dealt, and a full list pauses dice. Live during the dice trial, the build would often cost the dice their one daily turn.
- Mitigation: the spec says the build goes live after the trial, not before 2027-01-09 04:21Z. If the dice are kept after it, they need a kept daily place first. That is not in this patch.

- Severity: low
- Concern: drift in waited questions is not measured. The dig will see the question's age, but nothing checks whether it uses it.
- Mitigation: compare set-aside counts for waited and fresh questions after the build.

## Review findings fixed

- Finding: the test plan named a questions-file test whose Fake has threads off.
  - Fix: flip only the threads-on test; keep the threads-off "does not route" case; Fake must keep `offer_status`.
  - Evidence: `test_reverie_questions.py` Fake defaults `threads_enabled` off; `test_reverie_threads.py` sets it on.
- Finding: lapse display still says the slot is full.
  - Fix: waiting and lapse words cover both a full slot and a cap.
  - Evidence: `orion/reverie/questions.py` `OFFER_WORDS`.
- Finding: "about 5 questions a day" is below a live day.
  - Fix: cite 7 cap hits on 2026-12-19 and 6 on 2026-12-21.
  - Evidence: live `reverie_question` rows read 2026-12-26.

- Finding (subagent review of the amended spec): four checks named the wrong tests or could pass without proving anything, and the deploy changes the focus words once.
  - Fix: the spec names each test and what its fake must do, moves the sweep check to Postgres, and states the one-time risk.
  - Evidence: `test_reverie_threads.py`, `test_reverie_questions.py`, `store.py` `sweep_waiting_reverie_questions`.

### Orion's first review

- Finding: an unreadable count is stored as a true cap hit.
  - Fix: its own note, `focus count unreadable, not routed`.
  - Evidence: run of the current code. Live, all 83 stored cap notes had at least 3 routes in their 24 h window, so no false one was found.
- Finding: Hub's cap refusal words are matched across services but not named.
  - Fix: constant `REVERIE_CAP_REFUSED` in `orion/curiosity/focus.py`, `is_cap_refusal`, and one test in each service.
  - Evidence: spec section "The cap refusal contract".
- Finding: rows left waiting after a rollback.
  - Fix: the pause applies only with threads on. The first poll after threads return lapses the old rows.
  - Evidence: run of the current code: 3 leftover rows with threads off stop focus-bound questions.
- Finding: the poll interval was missing.
  - Fix: 60 s, with the worst cases.
  - Evidence: `run_reverie_worker`, and the live `.env` file.
- Finding: is oldest first right?
  - Fix: kept, with reasons. The dig is told when the question was asked.
  - Evidence: 47 re-offered questions, median wait 18 h, longest 82 h.

### Orion's second review

- Finding: what is stored when the count is unreadable?
  - Fix: already in the spec since e227f13f84. Added what each display shows for that row.
  - Evidence: `routed_words` in `orion/reverie/questions.py`, `renderQuestion` in `reverie-tab.js`, `sweep_waiting_reverie_questions` in `store.py`.
- Finding: the 18 h and 82 h figures cannot be seen in the waiting rows.
  - Fix: the spec says they are finished slot waits, not cap waits, and holds the query.
  - Evidence: rerun 2026-12-26 13:31Z: 47 rows, median 18.0 h, longest 81.9 h.
- Finding: is a pause of 3 the intended dice gate?
  - Fix: no, not during the trial. New section "The dice trial": the build goes live after it.
  - Evidence: a throwaway run of today's code with the test fakes, six cases.
- Finding (own check): "about 6 questions a day" counted refused and empty ones.
  - Fix: about 5 accepted a day, 37 in 7 days.
  - Evidence: live `reverie_question` rows read 2026-12-26.

- Finding (subagent review of this amendment): the dice also have their own wait gate, and the pause change reaches dice when threads are off.
  - Fix: both added to the spec, and all six probe results listed under Tests run.
  - Evidence: `dice_due` in `reverie_dice.py`, `focus_paused` in `reverie.py`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5986
