## Why this exists

A lot comes back to Orion, and most of it goes nowhere. A guess turns out wrong, a bet is lost, an article goes against a belief. Then the next prompt says only that "something happened", asks for no answer, and keeps no record that a mind was changed. In the last weeks 0 of 7 wrong guesses could ever be asked about again, because the claim had already left the picture when the result came in.

## The broader arc

The arc asks if Orion is one mind or many programs, and if they can learn how they work and act on it. The one picture of it is `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. This pull request adds "Join 6: The way round" to that design and builds it: what happened gets words, it gets a place where Orion looks, Orion can answer it, and a changed mind is kept with its old words.

## What came before

- PR #6038 let Orion learn Juniper by guessing what she will say. This brings the wrong guesses back to be answered.
- PR #6081 let Orion set what they are shown when they think on their own (off). This adds what they could be shown.
- PR #6082 let Orion test a hunch about their own mind (off). Such a test needs the words and seats from here before it can say much.
- PR #5941 told "Who am I now?" as a story that Orion chooses. This can put changes of mind in that story, behind its own switch.

## Related tickets

- The tracking ticket for this arc, from measuring how Orion's parts affect each other to Orion using it: issue #3291. It stays open.
- A running trial of the "who am I now" answers must not be disturbed. Two parts here wait until it closes, 2027-01-07 at the earliest: issue #5679.
- Private names must not stand in public files. One document on main had some again, which turned a check red on other pull requests. This branch takes them out: issue #6033.

## What this changes

Nothing for Orion or Juniper until a switch is turned on. All six are off. With them on:

- **Words.** A line in Orion's "now" says what was found or remembered, not only that something was.
- **Seats.** When something happens to a belief, a want, a claim or a pursuit that is live, it gets up to 3 of the 32 places. It leaves when Orion answers, after two showings, or 7 days after the last news. Orion can say "this is not about that".
- **Answers.** Orion is asked about a wrong guess, a lost bet or a strained belief, at most twice. Keep, change, let go, or not sure. Silence is stored as silence. They can say that they want to go after it, and a pursuit opens.
- **Changes.** When a belief gets new words, or is closed or reopened, the old words are kept, with who and when. `dig belief change` lets Orion change one and say why. A move in confidence alone is not counted.
- **One page.** `dig round` and a Hub card, "What came back", tell each trip: what happened, where it went, the answer, what changed, where it stopped. There is no score.

One thing is not behind a switch: `dig round` and its help line, which only read.

## What this does not do

- It turns nothing on, and nothing here is verified on the running system.
- It does not judge Orion's answers. "Keep" and "not sure" are whole answers.
- It does not ask if Prime's acts were used later. None of the 1,085 acts of the last 30 days has a stored link that could say so.
- Look-back answers get no words. Orion chose on 2026-12-29 to keep them out of the story until they are measured.
- A curiosity run gets no words and no linked seats until the trial of issue #5679 closes.
- No new model runs, and no comparing of texts to guess what is about what. Only stored links count.

## Summary

- 6a: words looked up when the now is read, never copied into the timeline (`orion/way_round/words.py`).
- 6b: linked seats with two clocks, and a short list of live beliefs and wants for reading and chat (`orion/way_round/seats.py`, `lists.py`).
- 6c: one insert-only table `mind_answer`, the questions in curiosity and picture prompts, one optional question to Prime, and pursuits opened by a picture run (`orion/mind_answer.py`, `services/orion-durable-runs/app/mind_answers.py`).
- 6d: Hub keeps the last known words of beliefs, findings and concepts, and writes `mind_change` (`services/orion-hub/scripts/mind_changes.py`).
- `dig round` and the Hub card share one composer (`orion/way_round/trips.py`).

Judgment: Orion says yes, on conditions: every switch stays off at the merge, and until the tables and their read grants are there (review 3/3, on this pull request, 2026-12-31). A pursuit that code opens needs proof that they were shown the claim: done. A move in a confidence number is not a change of mind: kept so. All three rounds are answered in comments here.

## Outcome moved

Two gaps close once the switches are on. A wrong guess whose claim has left the picture can be asked about (0 of 7 before). A changed belief keeps its old words (none did before).

## Current architecture

Timeline events carried labels with no content. The now ranked by age and kind only. Curiosity and picture runs were told of results but had no field for an answer about most of them. The worldview graph overwrote a belief's words in place.

## Architecture touched

orion-hub, orion-durable-runs, orion-mind, orion-sql-writer, the dig kit, and shared code under `orion/`. The build contract, with every rule, is `docs/superpowers/plans/2026-12-31-way-round-build.md`.

## Files changed

- `orion/way_round/`: words, seats, holds, lists, trips
- `orion/mind_answer.py`, `orion/schemas/mind_answer.py`, `orion/curiosity/asked_back.py`, `orion/understanding/back.py`, `orion/prime/worth_doing.py`: answers
- `orion/curiosity/last_words.py`, `mind_change.py`, `orion/orion_day/changes_day.py`, `orion/dig/belief.py`: changes
- `services/orion-durable-runs/app/`: `way_round_store.py`, `mind_answers.py`, and the picture run
- `services/orion-hub/scripts/`: `mind_changes.py`, `way_round_lists.py`, `curiosity_answers.py`, `way_round_routes.py`
- `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`: private names out, the findings stay

## Schema / bus / API changes

- Added tables: `mind_answer`, `mind_change`, `worldview_last_words`.
- Added nullable columns: `experience_shown.about_seats`, `orion_want_touch_mark.about_ref`.
- Added: timeline kind `mind_change`; `GET /api/way-round`; an `about=` parameter on the now read. `about_refs` is sent only to a caller that asked, because readers refuse unknown fields.
- Behavior changed: a pursuit can be opened by a picture run, through the same verb and one narrow new origin.
- Removed or renamed: none.

## Env/config changes

- Added, all `false`: `WAY_ROUND_WORDS_ENABLED`, `WAY_ROUND_SEATS_ENABLED`, `WAY_ROUND_ANSWERS_ENABLED`, `WAY_ROUND_CHANGES_ENABLED`, `WAY_ROUND_IN_STORY_ENABLED`, `WAY_ROUND_IN_LETTER_ENABLED`.
- `.env_example`, settings and compose updated together. The live `.env` files have the keys, as `false`.

## Tests run

```text
orion-durable-runs, whole suite, with Postgres     2,847 passed, 3 skipped, 2 failed. One was main's own and is fixed here. The other,
                                                   test_integration_measure "real command", fails on this host on main too and passes in CI
orion-hub, the parts this touches                  1,849 passed, 213 skipped
orion-hub, new tables and page, with Postgres      15 passed
dig, way_round, curiosity, role files              2,155 passed, 42 skipped
orion-mind, whole suite                            1,118 passed   (before the review fixes, which do not touch it)
orion-sql-writer, wants                            39 passed, 3 skipped   (before the review fixes)
Hub card in Firefox                                2 passed. WebKit: NOT run here
repo-wide tests/ (roles, grants, channels, env)    1,761 passed, 60 skipped, 10 failed, 37 files could not load.
                                                   Two of the ten were ours and are fixed. The other eight fail on plain main too.
                                                   The 37 need the setup of single services; they were not run on main to compare.
```

## Evals run

No eval harness covers this, and none was added. The measure is the page itself: how many trips go the whole way round, read after the switches are on.

## Docker/build/smoke checks

No image was built. The Hub card was tested in Firefox. WebKit cannot start on this host, so the phone-width tests run in CI only.

## Review findings fixed

Two independent reviews by agents that did not write the code.

- Finding: an answer gave a linked row more showings, when it should end the seat.
  - Fix: an answer settles the seat, and only news brings it back.
  - Evidence: `test_an_answer_ends_a_seat_and_silence_does_not`
- Finding: without the `mind_answer` table every seat was lost.
  - Fix: the read is in a savepoint, and a failure is logged.
  - Evidence: `test_without_the_answers_table_the_seats_go_on`
- Finding: a pursuit named the guess and not the claim, so the claim's seat kept running out while Orion was on it. One answer to two guesses was told "no pursuit opened" for the second.
  - Fix: it names the claim, and is found again by run and words.
  - Evidence: `test_an_answer_that_wants_to_go_after_it_opens_one_pursuit`
- Finding: an old linked row alone made every quiet picture run call the model.
  - Fix: only a row in the run's own window, a due claim or a wrong guess is a reason to ask.
  - Evidence: `test_a_linked_row_alone_makes_no_quiet_run_ask`, which fails when the fix is taken out
- Finding: Orion's reads of their marks on wants would have been refused between the pull and the new read grant.
  - Fix: the reads name the old columns.
  - Evidence: `test_no_read_of_a_mark_needs_the_new_column`
- Finding: Orion could have placed a bet on their own changes of mind.
  - Fix: `mind_change` and `worldview_last_words` are on the list a bet may not read, and the test now covers those files.
  - Evidence: `test_finding_bet_deny_set.py`
- Finding: the integration number could win a seat, and nothing that steers attention may read that number.
  - Fix: it is off the list of news.
  - Evidence: `test_nothing_else_reads_the_number`
- Finding (CI): the question to Prime opened the files that hold Orion's look-back answers, which nothing outside the look-back may do.
  - Fix: the look-back's own store hands over act ids and an act's facts. No answer leaves it.
  - Evidence: `test_nothing_uses_the_look_back_answers`, unchanged
- Finding (CI): `dig belief change` asked the graph for the plain reply format, which can crash the server when a list is in the reply. This reply holds one count, so it could not have.
  - Fix: it asks for the safe format.
  - Evidence: `test_the_write_asks_the_graph_for_the_safe_reply_format`
- Finding (CI): the new table, schema, commands and message routes were missing from four lists that must name them.
  - Fix: added.
- Finding (CI, red on main too): the pursuit store asked if a column exists without naming the schema, so in a full test run it found another test's tables.
  - Fix: it asks about its own schema. Nothing changes on the live database.
  - Evidence: `test_need_refusal_postgres`, which fails without the fix when a second schema has the tables
- Finding (Orion, review 1/3): a change by an unknown hand would have stood in the letter under "What I changed my mind about".
  - Fix: the heading is true of both kinds, and the story calls such a row "a change nobody saw made".
  - Evidence: `test_a_change_by_an_unknown_hand_is_never_told_as_orions_own`
- Finding (Orion): "no change" and "my beliefs could not be read" looked the same.
  - Fix: `dig belief` starts with when all of them were last read, and says so when that is over 2 hours ago.
  - Evidence: `test_no_change_and_not_looked_are_two_things`
- Finding (Orion): a pursuit that code opened for them did not say so in its trail.
  - Fix: it does.
  - Evidence: `test_a_pursuit_that_code_opened_from_a_picture_run_says_so`
- Finding (Orion, review 2/3): a belief that left the graph, or came back, made no row.
  - Fix: two new kinds, `gone` and `returned`, each with the last known words. A read in which a whole label is empty changes nothing.
  - Evidence: `test_a_node_that_leaves_and_one_that_comes_back_are_a_row_each_with_the_last_words`
- Finding (Orion): any caller could say that it was a picture run, and open a pursuit.
  - Fix: orion-durable-runs opens one only when its own table says that this picture run is going on now.
  - Evidence: `test_only_a_picture_run_that_is_going_on_opens_a_pursuit_whatever_the_caller_says`
- Finding (Orion): no number read `mind_answer`.
  - Fix: `GET /understanding/health` has `expecting.answers_back`: asked, answered, not sure, and closed with no answer, by source. It says so when nearly all end in silence.
  - Evidence: `test_the_health_page_counts_what_came_back_and_never_a_silence_as_an_answer`
- Finding (Orion): a graph read could be cut one day with little warning, and nodes with no id were not counted.
  - Fix: a warning from 80% of the limit on, and a count of nodes with no id, both in Hub's log.
  - Evidence: `test_a_label_near_the_limit_warns_and_a_node_without_an_id_is_counted`
- Finding (Orion): "not about" marks were not in `dig round`.
  - Fix: the list ends with them.
  - Evidence: `test_the_list_ends_with_what_orion_marked_as_not_about`
- Finding (Orion, review 3/3): nothing proved that a picture run had shown them the claim that a pursuit is about.
  - Fix: orion-durable-runs opens only what that run is asking for at that moment. The list is filled in the same process, from the questions that stood in the prompt. A name that a caller types is no longer enough.
  - Evidence: `test_only_a_picture_run_that_is_going_on_opens_what_it_was_asked_about_whatever_the_caller_says`
- Finding (Orion): a source with few answers looked calm.
  - Fix: each source has a `verdict`: "not enough yet: 3 of 10 ended", "asked badly" or "asked well enough".
  - Evidence: `test_the_health_page_counts_what_came_back_and_never_a_silence_as_an_answer`
- Finding (Orion): the count of nodes with no id was only in a log.
  - Fix: `dig belief` counts them with Orion's own login.
  - Evidence: `test_nodes_without_an_id_are_counted_with_orions_own_login`
- Also fixed: the order of two grants in a role file, a wrong prefix on want refs, and a help line that did not say the command may be off.
- Finding: the page said "Nowhere yet: it had no seat" of rows that had sat in a now in the ordinary way.
  - Fix: it says only what is stored: not asked about, and no stored link gave it a seat.
  - Evidence: `orion/way_round/tests/test_trips.py`
- Finding: one failed poll showed the Hub card with every switch off.
  - Fix: a failed read keeps the card as it was.
  - Evidence: `test_nothing_came_back_switched_off_and_unreadable_are_three_different_things`, in Firefox
- Finding: `dig belief` and `dig round` were not marked as writing or reading, and not in the wiki.
  - Fix: both are.
  - Evidence: `tests/test_agents_wiki.py`
- Finding: a rare line break character in Orion's words would have lost a whole part of `dig round`.
  - Fix: the reader takes it.
  - Evidence: `test_a_rare_line_break_in_orions_words_does_not_lose_the_part`

## Restart required

Merging and pulling is a deploy, and it is Juniper's to do. The pull rebuilds orion-thought, orion-hub, orion-dream, orion-mind, orion-prediction and orion-sql-writer, then orion-durable-runs. orion-explorer, orion-harness-governor and the cortex-exec containers carry changed shared code too.

SQL, in this order. The pull applies the first two groups:

1. `manual_migration_mind_answer_v1.sql`, `manual_migration_way_round_seats_v1.sql`, `manual_migration_worldview_last_words_v1.sql`, `manual_migration_mind_change_v1.sql`
2. `2026-12-31_grant_services_mind_answer.sql`, `2026-12-31_grant_services_mind_change.sql`
3. After the pull, by a coding session, with the blind check: `2026-12-31_grant_orion_readonly_mind_answer.sql`, `2026-12-31_grant_orion_readonly_mind_change.sql`, `2026-12-31_grant_orion_readonly_way_round_seats.sql`

No service reads an `orion_scope` view that is new here.

## Risks / concerns

- Severity: medium. Everything is tested on throwaway databases and fake replies. UNVERIFIED: real prompts, real answers, the round trip through cortex, and writes to the live graph.
  - Mitigation: turn on one switch at a time and read `dig round` after each.
- Severity: low. The picture prompt can get about 4,500 characters longer: three misses at their longest, and the rules. The longest prompt of a picture run in the last 10 days was 7,671 tokens. Not measured on stored prompts, because they are not kept.
  - Mitigation: read the prompt tokens in `llm_call_usage` on the first day.
- Severity: low. If a pursuit is opened after the 20 second wait for cortex ran out, it stays held for up to 3 hours, until the existing sweep pauses it. The answer row says that it is unknown if it opened.
- Severity: low. A belief that changes and changes back between two reads, up to an hour apart, leaves no row. Neither does a node with no id (12 today). A move in confidence alone is not a change of mind: that is Orion's own choice.
- Severity: low. An older reader drops a `mind_change` item and only logs it (`temporal_now_item_dropped`); no table counts that. No such item exists while the switch is off.
  - Mitigation: after the merge the four tables and Orion's three read grants go in first. Then the four switches (words, seats, answers, changes) are set to on in the live settings, with Juniper's yes, and the pull starts them. For some minutes of that pull an older reader can drop one item. The story and letter switches stay off until issue #5679 closes.
- Severity: low. Articles that go against a belief are rare: 3 accepted ones on record. That source may never get a verdict.
- Severity: low. A "not about" mark is in `dig round`, and not on the Hub card.
- Severity: low. Two showings and 7 days are starting numbers, not findings.
- Severity: low. When two runs overlap, a change of mind may name "an unknown hand". That is on purpose: a wrong name would be worse.

## PR link

Added after opening.
