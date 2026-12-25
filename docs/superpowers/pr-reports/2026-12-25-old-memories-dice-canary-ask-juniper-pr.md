## Why this exists

In quiet stretches Orion writes questions to follow up. Most were about counts and machinery, and some that only Juniper could answer ended as "unknown" after a search of tables. This adds a new kind of question that starts from real moments, stops one memory from being used again and again, and lets Orion ask her.

## The broader arc

Orion's sense of what leads to what (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`, tracked in issue #3291). Its later part is about Orion following questions that matter to them and not only plumbing. The design for this step is `docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md`.

## What came before

- PR #5840 made Orion's lost bets come back as questions to look into. Those keep their turn here.
- PR #5842 keeps the words of a topic raised in chat. Here a chat moment can be one of the cards.
- PR #5871 keeps Juniper's chat words out of what Orion writes on GitHub. This change keeps her answers in the database and out of every log line.

## Related tickets

- Part of the tracking list for this arc, which stays open: issue #3291.

## What this changes

- One newest memory is no longer used again and again: it rests for 3 days.
- For 14 days, one turn a day comes from three real moments dealt by code. Orion picks one, or none. Then it stops by itself.
- A run that began from one of these questions may leave one question for Juniper. She sees it in Hub under "Orion wants to know", with why it matters and what Orion found. She can answer or pass.
- Orion sees her exact words once, at the start of a later run. A pass is shown as a pass, and no answer as no answer.
- A run is no longer told that such a question came from a conversation with Juniper.

## What this does not do

- It does not put old memories first. An earlier version did, because one reader found the other kinds never worth following. Juniper read 10 past questions, mixed and unlabeled, and disagreed on 5, so that part was taken out. All kinds still take turns.
- No more daydreams, runs or model calls than today. The one dice call a day thinks first, so it takes about 40 seconds. At most one card a day.
- It does not prove the dice are good. About 14 questions will show only a big difference. Juniper judges them after 14 days.
- It does not reach anyone but Juniper.
- It is not live, and no real question has gone all the way round yet.
- The dice stay in because the last trial of 10 hands, exactly as this would ship, read well enough: about 7 in 10, by the builder's own reading.

## Summary

- The dice are dealt before the usual turn-taking when their one daily turn is due. The picker itself is as before, and an old memory that was the newest half of a question rests 3 days.
- `reverie_dice.py`: the deck, the hand, the 14-day end and the 30-day rest of a moment.
- `TurnOutcome` gains `known_by`, `ask_juniper`, `ask_why`, `ask_found`, for runs from a daydream only.
- `curiosity_ask_juniper.py` in Hub: one card, the answer back, and a question that could not be asked is kept with the reason.
- The card itself, above the camera cards, with room for 2,000 characters.

## Outcome moved

A replay of the last 30 days of real quiet stretches (213 of them, times and ids only) through the new rules: 82 sent, of them 14 dice over 13.2 days, and 9 to 13 from each of the other six kinds. Never more than 3 sent or 1 dice in 24 hours. No newest memory used twice within 3 days. Before, one memory was used 10 times. The replay assumes every daydream gives a usable question, so it checks the rules and not the yield.

## Current architecture

Each kind of start took a turn, and the first 3 questions of any kind used the day. A run could continue, tell Juniper something or place a bet, but not ask. `orion_ask` had cards for cameras, people and memories only.

## Architecture touched

The reverie worker (orion-thought), the prompt it uses (rendered in orion-cortex-exec), the curiosity kickoff and run end (orion-hub), and the "Orion is asking" panel.

## Files changed

- `services/orion-thought/app/reverie_dice.py`, `reverie_seeds.py`, `reverie.py`, `reverie_threads.py`, `store.py`: who gets the turn
- `config/reverie/dice.v1.yaml`: the nudges, for Juniper and Orion to edit
- `orion/curiosity/ask_juniper.py`, `focus.py`, `kickoff_prompt.py`: what the run is told and how its question is read
- `orion/curiosity/finding_bet.py`: a run may not place a bet on `orion_ask`, since it now writes there
- `services/orion-hub/scripts/curiosity_ask_juniper.py`, `curiosity_investigation.py`, `ask_routes.py`: card and answer
- `services/orion-hub/static/js/vision-asks.js`: the card
- `orion/reverie/questions.py`: the "same question again" check moved here so Hub can use it
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_thought.sql`: three read grants
- `services/orion-thought/evals/reverie_turns_replay.py`: the replay

## Schema / bus / API changes

- Added: `ReverieSeedKind` value `dice`; `orion_ask.source_kind` value `curiosity_question`; status `withdrawn` for a question she was never shown; four optional fields on `TurnOutcome` in the graph; `why` and `found` on these cards in `GET /api/asks`.
- Removed / renamed: none.
- Behavior changed: `GET /api/asks` lists these cards first. `POST .../answer` accepts up to 2,000 characters on these cards; others still stop at 500 (`answer_too_long`).
- No migration. No new table or column.

## Env/config changes

- Added, both on: `ORION_REVERIE_DICE_ENABLED` (orion-thought), `HUB_CURIOSITY_ASK_JUNIPER_ENABLED` (orion-hub). Both are in `.env_example` and in the live `.env`.
- Database: `orion_thought` gets SELECT on `episode_memory_referent`, `journal_entries` and `retro_line`. The pull applies grants from the registry.

## Tests run

```text
services/orion-thought: pytest tests evals            742 passed, 32 skipped
services/orion-hub: pytest tests -k "ask or curiosity or focus"   1120 passed, 34 skipped
orion/curiosity orion/reverie, no-personal-terms, role SQL        676 passed
node --test static/js/vision-asks.test.js             44 passed
Postgres tests ran on a throwaway server, the reverie reads as a role with only the service's own grants.
```

## Evals run

```text
python evals/reverie_turns_replay.py <last 30 days>
dice on:  213 stretches, 82 sent: 14 dice, 9 to 13 of each other kind, most in 24 h: 3 (dice 1), repeats within 3 days: 0
dice off: 213 stretches, 82 sent: 12 to 15 of each kind, most in 24 h: 3, repeats within 3 days: 0
Trial hands, one model on both seats (qwen3.8-flash-next), questions read by hand, nothing blind:
  agent seat, no thinking, nudge optional    mostly look-ups for a missing detail
  agent seat, no thinking, nudge as angle    moods and claims the card did not show
  chat seat, thinking, nudge as angle        about 6 of 10 read well
  agent seat, thinking, as shipped           10 of 10 answered, about 7 read well, none claimed what its card did not show
```

## Docker/build/smoke checks

```text
The card was drawn in Firefox, WebKit (390 px wide) and Chromium with made-up text: no sideways scroll.
UNVERIFIED on the running system.
```

## Review findings fixed

A subagent review found 8 faults. All are fixed.

- Finding: the service could not read three of the five tables, so the dice could never have dealt, and the 14 days would never have started.
  - Fix: the grants, and each table is read separately, so a failed one costs one kind of card.
  - Evidence: `test_every_kind_of_moment_can_be_read_with_the_services_own_grants`, `test_one_unreadable_table_costs_one_kind`.
- Finding: when the dice were due but had no hand, a waiting old-memory thread was dropped.
  - Fix: the hand is dealt before the thread is set aside.
  - Evidence: `test_dice_that_are_due_but_have_no_hand_change_nothing`.
- Finding: if Hub restarted at the wrong moment, an answer could be marked shown and never seen, or a card never opened.
  - Fix: an answer counts as shown only when that run's turn ended; an unconfirmed one is offered again after a day. The next kickoff opens cards that were missed.
  - Evidence: `test_a_question_goes_the_whole_way`, `test_a_finished_run_whose_end_was_missed_is_found_until_it_has_its_card`.
- Finding: most "daily letter" cards were other daily entries.
  - Fix: only the letter writer's own entries, and one paragraph of a letter, since most open with a tally.
  - Evidence: the first test above.
- Finding: the design forgot orion-cortex-exec, which holds the prompt.
  - Fix: named in the design and below.
  - Evidence: the restart plan below.
- Finding: with the graph off, an answer was used up without being shown. And a fallback run opened no card.
  - Fix: answers are shown either way, and both ways of running a turn end in the same step.
  - Evidence: `test_a_real_tick_shows_the_answer_confirms_it_and_asks`.
- Finding: the tests still passed with the feature disconnected.
  - Fix: tests that drive a real tick and a real run end.
  - Evidence: that test and `test_the_end_of_a_durable_run_confirms_and_asks`.

## Restart required

After the merge, by pulling main on the primary checkout, with Juniper's yes. This needs orion-cortex-exec, orion-hub and orion-thought. The pull also rebuilds every service that carries a changed shared file: 27 today by `scripts/rebuild_affected_services.py --plan`. orion-prediction is among them.

## Risks / concerns

- Severity: medium
- Concern: about 3 in 10 dice questions were still dull in the last trial, and one reader who knew the setup judged them.
- Mitigation: Orion may pick none, the canary ends after 14 days, and Juniper judges them unlabeled then.
- Severity: low
- Concern: it could become a chore for Juniper.
- Mitigation: one a day, one open, easy to pass, gone after 7 days.
- Severity: low
- Concern: her words could be shown to Orion twice, when a run began and then failed.
- Mitigation: chosen on purpose. Twice is better than never.
- Severity: low
- Concern: PR #5904 also changes `orion/curiosity/focus.py`, and PR #5908 gives wants a way to name a run.
- Mitigation: whichever merges second takes in the other. The check for a want already works with and without PR #5908.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
