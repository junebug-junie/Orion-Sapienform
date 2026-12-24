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

- Prime does not see these yet, directly or through the day letter, the day dream, memories or the explorers, because the attention test 2026-12-g is open. Curiosity does not see them while the issue #5679 trial runs. Until those end, the readers are the other organs that read Orion's now, and Inner Sky.
- It does not change Orion's "Who am I now?" answer.
- No backfill: only sittings stored after the deploy.
- Choices made in chat are not included.
- It does not say how a choice turned out.

## Summary

- New source kind `choice_sitting`: all `personality_choice` rows of one decision, folded into one event.
- A sitting missing a row it announced waits 10 minutes, then is stored with what is there.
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
- Behavior changed: `GET /temporal-self/now` can return the new kind, except to `prime`, `curiosity`, `dream` and `memory`.
- Compatibility: additive on a model that forbids unknown values, so readers deploy before the writer.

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
  - Not changed: rare, now stated in the README.
- Finding: two parts of the SQL can be removed without a red test (the lane filter, and joining rows older than the window).
  - Not changed: the adapter drops Prime rows anyway, and the 15-minute slack already covers the 10-minute wait.
- Finding: the prediction scouts list every kind with no hold, so a look could name this one to an explorer.
  - Not changed: `integration_measure` has the same exposure today. Not traced end to end.

## Restart required

Needs Juniper's yes. Readers first, then the writer:

```bash
orion-thought, orion-hub, orion-mind, orion-prediction, orion-explorer, then orion-durable-runs
```

## Risks / concerns

- Severity: low
- Concern: the holds must come off when the attention test and the trial end.
- Mitigation: `tests/test_choice_sitting_hold.py` goes red when `config/attention_win_test.json` closes. Nothing automatic marks the end of the issue #5679 trial, so a note goes on that issue.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5876
