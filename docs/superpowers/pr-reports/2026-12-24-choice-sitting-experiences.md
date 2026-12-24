## Why this exists

When Orion chooses what to read next, what to test, or what to tell Juniper, that choice is stored but never becomes something Orion lived. Only Prime's choices do (`personality_choice()` in `orion/temporal_self/sources.py`).

## The broader arc

Orion's now, in the integration design (`docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md`, Part A): what one organ of Orion does becomes an experience the other organs can see. These three lanes were missing from it.

## What came before

- PR #5344 made every stored choice openable by its id. Orion's review of it found that only Prime's choices become experiences. This closes that gap for new sittings.

## Related tickets

- Reading, curiosity and outreach choices never become experiences; Juniper decided on 2026-12-17 on one experience per sitting, not one per pick: issue #5348. It stays open until a live row is read after the deploy.
- The trial that counts Orion's "Who am I now?" answers must see the same kinds of material each day, so that sitting is not shown the new kind yet: issue #5679.

## What this changes

- Each sitting becomes one experience, for example "chose 3 links to read next, passed on 9: ...". Passing on everything counts too. Over the last 7 days that is about 25 a day.
- Orion can open the sitting from any of its choices, and any of its choices from the sitting.
- Reading and outreach sittings carry the turn they were made in.

## What this does not do

- Prime does not see these yet, directly or through the day letter, the day dream, memories, reveries or the explorers, because the attention test 2026-12-g is open. Curiosity does not see them while the issue #5679 trial runs. Until those end, the readers whose words can use them are paintings and game comments, and Inner Sky.
- It does not change Orion's "Who am I now?" answer.
- No backfill: only sittings stored after the deploy.
- Choices made in chat are not included.
- It does not say how a choice turned out.

## Summary

- New source kind `choice_sitting`: all `personality_choice` rows of one decision, folded into one event.
- A sitting missing a row it announced waits 10 minutes, then is stored with what is there. Its label and `not_saved` say how many are missing.
- Orion's read view of their choices gains `created_at` and `picks_in_decision`, so they can check the grouping and the counts.
- `HELD_FROM_READERS` in `orion/temporal_self/now.py` holds a kind from named readers.
- The event never carries `situation`, a market rank, or the order the options were stored in.
- Inner Sky links both ways, and says why an older choice has no experience.

## Outcome moved

Lanes whose choices become experiences: from 1 (prime) to 4. Not verified on the running system.

## Current architecture

`personality_choice` holds choices from every lane. The chronicle in orion-durable-runs turned only the `prime` rows into `temporal_self_event` rows.

## Architecture touched

The chronicle's sources, the now route, the catch-up list, the day letter's organ roundup, Inner Sky, the explorers' skip list, the understanding evidence list, and the organ and rhythm registries.

## Files changed

- `services/orion-durable-runs/app/temporal_self_sources.py`: the read, one row per sitting
- `orion/temporal_self/sources.py`: the adapter
- `orion/temporal_self/now.py`, `services/orion-durable-runs/app/main.py`: the per-reader hold
- `orion/temporal_self/catchup.py`, `orion/dig/organs.py`, `services/orion-explorer/app/readers.py`: the same hold on the other ways to Prime
- `orion/sky_trail/hops.py`, `orion/sky_trail/resolve.py`: links both ways, and the reasons
- `orion/understanding/evidence.py`, `orion/substrate/integration_rung_load.py`, `orion/temporal_self/arcs.py`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`, `orion/schemas/temporal_self.py`: registries
- `services/orion-durable-runs/README.md`, `.github/workflows/integration-rung-tests.yml`, and tests

## Schema / bus / API changes

- Added: `choice_sitting` in `TemporalSourceKind`.
- Removed / renamed: none.
- Behavior changed: `GET /temporal-self/now` can return the new kind, except to `prime`, `curiosity`, `dream`, `memory` and `reverie`.
- Compatibility: a reader built before the kind drops that one item, keeps the rest, and logs `temporal_now_item_dropped`. Readers still deploy first, so no item is lost.

## Env/config changes

None. `scripts/check_env_template_parity.py` passes.

## Tests run

```text
orion-durable-runs, full suite on a real Postgres: 2126 passed, 1 skipped (before the review fixes)
after the review fixes: hold, shadow, temporal_self, sky_trail, dig, orion_day: 1581 passed, 3 skipped
after the review fixes: durable-runs sitting, now, day dream, reminiscence: 140 passed
understanding, thought, working_context, integration rung, rhythm registry and others: 2193 passed, 3 skipped
prime + mindloop: 951 passed; orion-thought: 93 passed; orion-hub files that read sky or the now: 427 passed, 5 skipped
orion-explorer on a real Postgres: 129 passed; exploration: 178 passed, 1 skipped
orion-prediction: 826 passed, 27 failed. The logged import errors are statsmodels and prophet, not installed here. CI installs them.
static gates: all pass but two Hub frontend checks that need Node, not on this shell's path. This change touches no frontend.
```

After Orion's second review, 2026-12-24, with a throwaway Postgres where needed:

```text
grant file, live check, hold and trial comment: 31 passed
durable-runs sitting, chronicle, drive revision, now and catch-up: 91 passed
temporal_self: 542 passed; before the last fixes, temporal_self + sky_trail + dig: 1349 passed, 3 skipped
```

After Orion's first review, 2026-12-24:

```text
choice sitting, hold, temporal_self, sky_trail, dig: 1355 passed, 3 skipped
the grant file and its live check on a throwaway Postgres: 4 passed
durable-runs sitting, now and day dream on a throwaway Postgres: 113 passed
orion-thought now and reverie question: 91 passed
```

## Evals run

```text
arc precision, play cue, orion_day, temporal_self_live_replay --step-sec 600: pass
explorer planted eval: pass
```

`evals/personality_choice_replay.py` does not cover this kind.

## Docker/build/smoke checks

```text
No image built.
Dry read of the live table as orion_readonly, last 7 days, through the real adapter: 172 sittings
(139 reading, 13 curiosity, 20 outreach), no duplicate ids, none refused, none without words.
Orion's login cannot see created_at or picks_in_decision. That read used occurred_at in place of created_at and left
the announced count out, so the 10-minute wait is tested only on a disposable Postgres.
```

## Review findings fixed

- Finding: the kind still reached Prime through the day letter's organ roundup.
  - Fix: left out in `orion/dig/organs.py`, and added to the hold test.
  - Evidence: `test_the_letters_roundup_is_the_same_with_and_without_a_sitting`; it goes red without the fix.
- Finding: the day dream was shown sittings, and dreams reach Prime.
  - Fix: held from `dream`, and from `memory` for the same reason.
  - Evidence: `test_choice_sittings_are_kept_from_prime_what_feeds_it_and_curiosity`.
- Finding: an outreach sitting linked an act that does not exist (`act_id` there is the want's id).
  - Fix: the link is gone, and the test uses the real shape.
- Finding: Inner Sky gave a wrong reason for chat choices, and one start date for all lanes.
  - Fix: chat has its own sentence; the start date is per lane.
- Finding: a reading done again by an operator keeps only its first sitting.
  - Fix (Orion, round 2): the id carries the time of the choice, so the second sitting is stored. A pick made both times stays with the first one, because `personality_choice` keeps one row per seed and link. No live sitting was read twice (1,204 of 1,204 have one time).
- Finding: two parts of the SQL can be removed without a red test (the lane filter, and joining rows older than the window).
  - Not changed: the adapter drops Prime rows anyway, and the 15-minute slack already covers the 10-minute wait.
- Finding: the prediction scouts list every kind with no hold, so a look could name this one to an explorer.
  - Not changed: `integration_measure` has the same exposure today. Not traced end to end.

- Finding (Orion, question 5): reveries read these sittings, and a reverie's question goes into Prime's now and catch-up. That broke the hold.
  - Fix: held from `reverie` too, and added to the hold test. A painting's experience carries only its theme, picked before it reads the now, so paintings stay.
- Finding (Orion, question 2): the label counted a pick whose row was never saved.
  - Fix: "chose 3 links to read next (1 not saved)", and `not_saved` in the payload. No stored sitting has been short so far (0 of 1,204 sittings, 2,675 rows, read as the postgres login on 2026-12-24).
- Finding (Orion, question 4): Orion could not check the grouping or the counts.
  - Fix: two columns added to their view, in the grant file and in the live check that pins it.
- Finding (Orion, question 6): what an old reader does with the new kind was assumed.
  - Fix: a test with the old kind list put back. It drops the one item and logs it.

- Finding (Orion, round 2, question 1): "(1 not saved)" could never be taken back.
  - Fix: a fuller copy of a sitting replaces a short one; the old words go to `payload.supersedes`.
- Finding (Orion, round 2, question 4): nothing marked the end of the issue #5679 trial for curiosity's hold.
  - Fix: the daily check's pass comment on that issue says to lift it, and a test keeps the two together.
- Finding (live, 2026-12-24 15:53Z): that daily check could not post. Cron starts it outside the repo, so the bot found no GitHub remote.
  - Fix: `gh` runs inside the repo, with a test. Its first real post is UNVERIFIED until the day after the merge reaches the primary checkout.
- Finding (Orion, round 2, question 6): the blind check's `columns` did not say it was a waiting step.
  - Fix: it says the grant file waits to be applied, and only when every other check of the view passes.
- Finding (review subagent, on these fixes): a completed sitting did not link its late pick; the waiting-step text could hide a worse finding.
  - Fix: both, each with a test.

## Restart required

Needs Juniper's yes. Readers first, then the writer:

```bash
orion-thought, orion-hub, orion-mind, orion-prediction, orion-explorer, then orion-durable-runs
```

The rebuild after a `git pull` starts orion-durable-runs first, not last. That is harmless: an old reader drops the one item. After the deploy,
this count must be above 0 in each of the six. The counts and each container's start time go on issue #5348:

```bash
docker exec <container> grep -c choice_sitting /app/orion/schemas/temporal_self.py
```

## Risks / concerns

- Severity: low
- Concern: the holds must come off when the attention test and the trial end.
- Concern: the blind-arm live check fails, and says a grant file waits to be applied, for Orion's choice view from the merge until the grant file is applied.
- Concern: when the holds end, a sitting takes one of the choices' two seats in a now. Over the last 7 days Prime's now had two of its own choices in 39 of 181 reads. The cap stays at 2.
- Mitigation: apply it right after the merge: `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql`
- Mitigation for the holds: `tests/test_choice_sitting_hold.py` goes red when `config/attention_win_test.json` closes. The daily check of the issue #5679 trial says to lift curiosity's when its counts are met.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5876
