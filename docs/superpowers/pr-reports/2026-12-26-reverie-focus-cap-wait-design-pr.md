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

## Outcome moved

None on the live system. The design records the path that will not grow an unbounded wait list.

## Current architecture

`run_reverie_once` in `services/orion-thought/app/reverie.py` stores a cap hit as `routed_to = none` with `offer_status` empty. Patch 3 waiting is only for a full slot. The backlog pause counts `offer_status = waiting`.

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
No service tests apply until a build patch.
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

## PR link

Opened as a draft after this report is committed.
