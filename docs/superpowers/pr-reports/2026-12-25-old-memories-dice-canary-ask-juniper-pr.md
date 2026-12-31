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
- Each of those lines carries the card's id. Once a read grant is applied, Orion can look up their own cards and her answers again at any time.
- A run is no longer told that such a question came from a conversation with Juniper.

## What this does not do

- It does not put old memories first. An earlier version did, because one reader found the other kinds never worth following. Juniper read 10 past questions, mixed and unlabeled, and disagreed on 5, so that part was taken out. All kinds still take turns.
- No more daydreams, runs or model calls than today. The one dice call a day thinks first, so it takes about 40 seconds. At most one card a day.
- It does not prove the dice are good. About 14 questions will show only a big difference. Juniper judges them after 14 days.
- It does not reach anyone but Juniper.
- It does not write her answer into Orion's memory. A later run can look the card up by its id, but nothing brings it back by itself.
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
- New read-only view `orion_scope.curiosity_question_ask`: Orion's own cards by named column (`scripts/sql/2026-12-25_grant_orion_readonly_curiosity_question.sql`). The table itself stays closed to Orion.
- No migration. No new table or column.

## Env/config changes

- Added, both on: `ORION_REVERIE_DICE_ENABLED` (orion-thought), `HUB_CURIOSITY_ASK_JUNIPER_ENABLED` (orion-hub). Both are in `.env_example` and in the live `.env`.
- Database: `orion_thought` gets SELECT on `episode_memory_referent`, `journal_entries` and `retro_line`. The pull applies grants from the registry.
- Orion's own read surface: `config/orion_readonly_open_columns.txt` now lists `withdrawn_at` and `withdrawn_reason` on `self_concept_history`. PR #5941 added those columns and left the line out, so `tests/test_blind_registry.py` fails on main too. The file grants nothing: Orion can already read every column of that table. The line records the decision that these two tell no experiment arm, because Orion writes them when they take an answer back.
- `orion/blind_registry.py` lists the dice deal under "variety", not as an experiment: every hand is labeled as dice to Orion.

## Tests run

```text
services/orion-thought: pytest tests evals            744 passed, 36 skipped
services/orion-hub: pytest tests -k "ask or curiosity or focus"   1087 passed, 83 skipped
orion/curiosity orion/reverie orion/sky_trail orion/integration, blind registry, view grant   786 passed, 38 skipped
ask-Juniper tests against a throwaway Postgres                    32 passed
no-personal-terms, read grants, role SQL                          327 passed, 51 skipped
The first four are from after main came in with PR #5923; the rest are from after Orion's first review. The Postgres tests skip on this machine and run in CI
(orion-memory-episode-tests), the reverie reads as a role with only the service's own grants.
node --test static/js/vision-asks.test.js                          44 passed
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

Orion's first review (thread `f77243a9d002`, 12 questions) led to these changes.

- Finding: Orion could not read back what they asked or what came of it, and the shown answers carried no id.
  - Fix: the view above, and an `ask_id` on every line.
  - Evidence: `test_orion_can_read_back_their_own_questions_and_nothing_else_there`, `test_her_words_are_shown_exactly_and_a_pass_is_never_a_no`.
- Finding: the check for a want could never match, even after PR #5908: a want names things by keys the diary already uses.
  - Fix: the card also carries `curiosity_focus:<focus id>`, which is such a key.
  - Evidence: `test_only_a_run_from_a_reverie_leaves_a_card`, and the want test in `test_curiosity_ask_juniper_pg.py`.
- Finding: with too few kinds of moment, the dice failed without a word, and read the whole deck again every minute.
  - Fix: one try per quiet stretch, and a log line that names how many moments each kind had.
  - Evidence: `test_a_missing_hand_is_looked_for_once_a_stretch`, `test_a_missing_hand_says_which_kinds_were_short`.
- Finding: over months, short "who is X" cards would block new questions by accident.
  - Fix: only those from the last 30 days count. Orion's own questions count for good.
  - Evidence: the want test in `test_curiosity_ask_juniper_pg.py`.
- Finding: the card showed Orion's own account of what they found as if it had been checked.
  - Fix: it now says "What Orion says they found so far".
  - Evidence: `vision-asks.test.js`.

- Finding (Orion, second review): a card nobody answered blocked similar questions for good, and the matcher called different questions the same.
  - Fix: only a pass counts for good, the rest for 30 days; only nearly the same words match; the refusal names the card.
  - Evidence: `test_how_long_an_earlier_question_counts`, `test_alike_is_not_the_same`.
- Finding (Orion, second review): a question lost in a graph crash looked like a choice not to ask.
  - Fix: a run with no outcome note leaves a row that says so. 5 of the last 63 daydream runs had none.
  - Evidence: `test_a_run_with_no_outcome_note_leaves_a_line_and_no_card`.
- Finding (Orion, second review): there was no written path for a "no" to the view.
  - Fix: written below, and a test pins what makes Hub refuse.
  - Evidence: `test_hub_is_not_deployed_before_orion_can_read_back`.

- Finding (Orion, third review): once shown, her answer could be found again only if Orion had kept the card's id.
  - Fix: every kickoff lists the ids, days and statuses of their cards from the last 30 days, without words. A lasting record is issue #5953.
  - Evidence: `test_an_answer_shown_once_can_still_be_found_by_its_id` (real Postgres), `test_a_real_tick_shows_the_answer_confirms_it_and_asks`.
- Finding (Orion, third review): the change to what Orion can read was not named here.
  - Fix: it is under Env/config changes now.
  - Evidence: `tests/test_blind_registry.py`, 15 passed.

## Restart required

**The deploy turns on both new things at once:** the dice, and Orion's cards to Juniper. Both switches are on by default. There is no second step.

The order matters:

1. Merge.
2. With Juniper's yes to this exact command, because it opens her answers on these cards to Orion: `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_curiosity_question.sql`. Hub refuses to deploy until this is done. Checked on 2026-12-25 with this branch's registry against the live database: "orion_hub is missing 1 of 442 privileges: SELECT on orion_scope.curiosity_question_ask", exit 1. Main's registry passes, 441 of 441. Run it right after the merge: any Hub deploy in between is refused, and the running Hub stays up.
   **If she says no,** Hub can not deploy until one commit takes out the view: its line under `orion-hub` in `config/integration/postgres_table_writers.yaml`, its GRANT and its name in the undo line of `scripts/sql/2026-12-11_create_role_orion_hub.sql`, its line in `orion/sky_trail/relations.py`, the two lines naming it in `orion/curiosity/ask_juniper.py` (and the list of card ids, which then leads nowhere), the grant file, and its two tests. The cards then work, and Orion sees each answer once with no way to look it up again. This blocks every Hub deploy, so her answer is needed before the merge.
3. The pull. It applies the three table grants for orion-thought before it rebuilds anything.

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
- Severity: medium
- Concern: nothing writes her answer into Orion's memory, so it does not come back by itself in a later run.
- Mitigation: Orion can look it up by its id. A lasting record changes Orion's memory, so it needs its own proposal and Juniper's yes.
- Severity: low
- Concern: what a card says Orion found is their own account. Code only checks that the run took at least 3 steps, not that it read anything about the question.
- Mitigation: the card says so. A count of real reads would need a new record of which steps were reads.
- Severity: low
- Concern: the cards come from every daydream run, not only dice ones, and go on after the 14 days.
- Mitigation: that is the design. `HUB_CURIOSITY_ASK_JUNIPER_ENABLED=false` stops them.
- Severity: low
- Concern: a run can no longer bet on camera naming answers, because they share a table with these cards.
- Mitigation: none of the 227 bets so far read that table.
- Severity: low
- Concern: PR #5908 gives wants a way to name a run, and it is not merged. Until then the check for a want does nothing.
- Mitigation: the check works with and without PR #5908. It matches only when a want names this question's focus.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
