## Why this exists

Juniper asked on 2026-12-24 for everything unbuilt to be built, with the switches off. This is one part of that: the two steps of the mind design that let a thought come back, and let a lasting state change what Orion notices.

## The broader arc

The mind design: Orion's thoughts, attention, feeling and picture of the moment working as one mind.

## What came before

- Attention picks one winner at a time, and Prime may think about it. What other parts of Orion made of that winner went nowhere.
- Arousal (idle, engaged, strained) is read by several parts of Orion, but only as the level at this moment.
- A reverie starts from a missed routine, a lost bet or an old memory. It never starts from what Prime has left open.

## Related tickets

- issue #5159: the mind design this belongs to.
- issue #5607: the curiosity replica has been silent. What I found is under Risks. This does not fix it.

## What this changes

Nothing, until a switch goes on. There are four, all off:

- **Reactions rise.** What a reverie, a dream or a replicant made of a winning thought can compete for attention, and names the thought it answers.
- **Reveries from open threads.** A quiet reverie can start from something on Prime's agenda that is not settled.
- **Feeling changes what is noticed.** When Orion has been strained or engaged for longer than is usual for them, something only slightly unusual no longer wins attention.
- **Feeling as evidence.** Orion's picture of the moment can be told that a state has lasted unusually long, and may cite it.

It also adds a check that says when to remove Feeling again.

## What this does not do

- It turns nothing on. The attention winner test closed on 2026-12-24, so it no longer stands in the way. Neither attention switch may be on during a new one, because both change who wins.
- It does not change Expecting (PR #5885), which came in from main switched on and stays exactly as it is there.
- It does not use the good-to-bad axis that Juniper approved on 2026-12-21, and names no emotions.
- It says nothing about what a feeling is like.
- It does not close the loop. A reaction can win, and Prime's frame already names the newest winner (`PRIME_ATTENTION_SCHEMA_LINE_ENABLED`, on), so Prime would read that one won, by its label and without its words. But nothing stores what is made of a contest winner as a cite of it. That citing side is the missing half. It is not built here, and no open pull request builds it. An earlier version of this report said that Prime would not see the winner, and that another change was working on it. Both were wrong.
- **UNVERIFIED live.** Every switch was tested on made-up data and a throwaway database.

## Summary

- `orion/attention/reactions.py`: finds reactions by stored citation, keeps the chain, and makes one candidate, `thought:reaction`.
- `orion/feeling/shift.py`: a spell past the 90th percentile of Orion's own earlier spells at that level; the attention rule; the evidence words.
- `agenda_thread`: a new kind of reverie seed, read from the agenda that exists.
- `orion/prime/agenda.py` and `orion-explorer`: a finding that came from a thread's own reverie adds no support to that thread.
- `scripts/analysis/mind_reactions_and_feeling.py`: traces a winner back, and gives the removal verdicts.
- Design: `docs/superpowers/specs/2026-12-24-feeling-joined-design.md`.

## The switches

| Switch | Service | On means |
|---|---|---|
| `ATTENTION_REACTIONS_ENABLED` | orion-substrate-runtime | `thought:reaction` competes |
| `AROUSAL_SPELL_ATTENTION_ENABLED` | orion-substrate-runtime | merely high sources are held back during a lasting strained or engaged spell |
| `AROUSAL_SPELL_UNDERSTANDING_ENABLED` | orion-durable-runs | the event that opened an unusually long spell says so, in half of the runs |
| `ORION_REVERIE_AGENDA_THREADS_ENABLED` | orion-thought | a reverie may start from an open thread |

**What has to be true first**

1. No attention winner test is open. The last one (2026-12-h) closed on 2026-12-24, so this is met today. It holds for the first two switches. For the reverie switch it is the careful choice too: a reverie row can reach what Prime reads.
2. `scripts/sql/2026-12-24_grant_mind_reactions_and_feeling.sql` is applied. This holds for all but `AROUSAL_SPELL_UNDERSTANDING_ENABLED`. It is not applied: on 2026-12-25 none of its four reads was allowed. After it, run `scripts/sql/2026-12-24_check_mind_reactions_and_feeling.sql`: one real read as each role on each object, printed as row counts. A missing right prints `permission denied` in its place.
3. Juniper has said yes, one switch at a time.
4. For the first two switches: `substrate_attention_broadcast_log` is getting new rows. It has had none since 2026-12-24 18:20Z, so closing issue #5919 comes first. While it is open neither switch does anything, so neither can be tested. The code enforces this one too: neither switch acts on an old graph copy, in the first tick of a new process, or after a tick that left no row. The log says `substrate_attention_switches_held`, and the tick's own row says why (`mind_joins_held`), except on an old copy, where there is no row and only the log says it. When a write fails for another reason, one tick can act before that is known. It says what it did in one log line, `substrate_attention_switches_acted_without_row`; the design lists all that it leaves behind.
5. For the first two switches: set `ORION_ATTENTION_BROADCAST_LOG_RETENTION_HOURS=1080` in orion-substrate-runtime in the same step, and back to 168 after the verdict. The check of the feeling needs 100 ticks from 10 separate spells, for engaged and strained each. At the rate of the stored week strained needs about 35 days. The check of reactions counts up to 28 days from this log.
6. For `ORION_REVERIE_AGENDA_THREADS_ENABLED`: orion-thought, orion-mind, orion-hub, orion-explorer and orion-durable-runs all run this version, and so does the checkout that Orion's `dig` runs from. They read the agenda, and an older one refuses the whole agenda when it holds the word `own_echo`. Turning the switch off does not take the word out of the stored agenda, so check for it before going back to older code.

**On:** set the key to `true` in the service's `.env_example` and live `.env`, and restart that service.

**Off:** set it to `false` and restart. No table was added. Stored rows stay. A claim that cited a long spell keeps the words it was judged with, for as long as the claim stands: see the design, "How long the words last".

## Outcome moved

A path from a winning thought to an organ's answer to a later winner exists in code, and can be read back. It is not live.

## Current architecture

`world_first_signals` judged the graph nodes and the world sources. Nothing in it came from what organs made of a winner. `feeling_transition` is a shadow that no reader acts on.

## Architecture touched

The substrate broadcast contest, Understanding's evidence, reverie seeds, and the support rule of Prime's agenda. No new service, table, channel or model call.

## Files changed

- `orion/attention/reactions.py`, `orion/feeling/shift.py`: new and pure, plus read-only SQL
- `orion/substrate/attention_broadcast.py`, `orion/attention/world_first.py`: one optional argument; a reaction yields to Juniper's chat
- `services/orion-substrate-runtime/app/{worker,store,settings}.py`: the two attention switches
- `services/orion-durable-runs/app/understanding_{store,graph,grade,shadow}.py`, `admission_runtime.py`: the evidence switch
- `services/orion-thought/app/{reverie,reverie_seeds,store,settings}.py`, `orion/schemas/reverie.py`: the new seed kind
- `orion/prime/agenda.py`, `services/orion-explorer/app/agenda_page.py`: the echo rule
- `scripts/sql/2026-12-24_grant_mind_reactions_and_feeling.sql` and `…_check_…`: the rights, and the read that proves them

## Schema / bus / API changes

- Added: the seed kind `agenda_thread` in `ReverieSeedKind`; the source id `thought:reaction`; `own_echo` in the agenda's `NoSupport`
- Removed: none
- Renamed: none
- Behavior changed: none with the switches off
- Compatibility notes: one service checks the seed kind of a stored reverie question, orion-thought, which also writes it. The others print it as text. If orion-thought goes back to older code while such a question waits for the focus slot, its reverie loop raises at that row on every poll, until the question lapses after 14 days. Nothing is dropped in silence. Turning the switch off does not do that. The agenda is stricter: see point 6 above

## Env/config changes

- Added keys: the four above, all `false`
- `.env_example` updated: yes
- Local `.env` synced: yes, with `scripts/sync_local_env_from_example.py --all-keys`; it added only these four keys
- Rights, waiting: `scripts/sql/2026-12-24_grant_mind_reactions_and_feeling.sql` (SELECT only). The two role files match the registry. The new rights use the view that leaves out a blind experiment's arm.

## Tests run

After main came in with PR #5916 (explorer findings in words), PR #5920 (reply outcomes) and PR #5922 (read access), and after the fixes for Orion's third review, whole suites, throwaway Postgres 16 (2026-12-25):

```text
orion/{attention,feeling,understanding,prime,temporal_self,expecting,reverie,schemas,exploration}, orion/substrate/tests, the removal
  check, and the root tests of the experiment list, the read rights, the agenda and the table writers: 4432 passed, 61 skipped
orion-durable-runs: 2238 passed, 3 skipped
orion-mind: 885 passed
orion-explorer: 171 passed
orion-thought: 719 passed, 32 skipped
orion-hub, the agenda tests only: 25 passed, 5 skipped
orion-substrate-runtime: 713 passed, 6 skipped, 14 failed, 9 errors. The same 23 fail on a clean copy of that main (issue #5944).
  test_grammar_consumer_integration.py was left out, as before.
The suites of durable-runs, mind, explorer, thought and hub ran before the fixes for the third review, which change nothing they use.
Break the code: 4 deliberate breaks of the merged lines and 7 of the third-review lines, one at a time. Each failed a test.
orion-static-gates.yml, all 67 steps that run Python: none failed
```

Both sides stay in all four conflicts (`evidence.py`, and `admission_runtime.py`, `understanding_shadow.py`, `understanding_store.py` in orion-durable-runs). Two things git did not show:

- PR #5922 made a list of every random split, and a test that fails on one that is missing. The halves of `AROUSAL_SPELL_UNDERSTANDING_ENABLED` were missing. They are now listed as a split Orion can work out, because Orion can read the trigger it is made from.
- Three switches now meet in one run: this one, `UNDERSTANDING_FINDINGS_ENABLED` and `UNDERSTANDING_REPLY_OUTCOMES_ENABLED`. A new test runs them off, alone and together: `test_the_spell_a_finding_and_the_reply_line_meet_in_one_run_and_none_takes_another_out`. With this switch off, or in a held-back run, the prompt is the one the other two give.

After the fixes for Orion's second review, with main merged in before that (2026-12-25), throwaway Postgres 16:

```text
orion/{attention,feeling,understanding,prime,temporal_self,expecting,reverie,schemas,exploration}, orion/substrate/tests and
  the removal check: 4290 passed, 58 skipped (one test more after the code review; its file: 15 passed)
orion-durable-runs: 2217 passed, 3 skipped
orion-mind: 884 passed
orion-explorer: 147 passed
orion-thought: 690 passed, 32 skipped
orion-hub, the agenda tests only: 25 passed, 5 skipped
orion-substrate-runtime: 681 passed, 6 skipped, 14 failed, 9 errors. The same 14 and 9 fail on a clean copy of that main (issue #5944).
  test_grammar_consumer_integration.py was left out, as before.
Break the code: 11 deliberate breaks of the new lines, one at a time. 10 failed a test. The other moved the end of the week in which
  a use counts from the win to the present moment, which is the same thing in that test, because its win is made at that moment.
orion-static-gates.yml, every step that runs Python: none failed
```

After main came in with Expecting on and the attention winner test closed (2026-12-25), whole suites, throwaway Postgres 16:

```text
orion/{attention,feeling,understanding,prime,temporal_self,expecting,reverie,schemas,exploration}, orion/substrate/tests and
  the removal check: 4285 passed, 58 skipped
orion-durable-runs: 2216 passed, 3 skipped
orion-mind: 884 passed
orion-explorer: 147 passed
orion-thought: 690 passed, 32 skipped
orion-substrate-runtime: 679 passed, 6 skipped, 14 failed, 9 errors. The same 14 and 9 fail on a clean copy of that main.
  test_grammar_consumer_integration.py was left out, as before.
orion-static-gates.yml, all 66 steps that run Python: none failed
```

New here: a run that a wrong guess started (`expectation_miss`) asks about that guess, and the long spell keeps its reserved seat. With the switch off, or in a held-back run, the prompt is the same as without this change (`test_a_run_for_a_guess_that_went_wrong_asks_about_it_and_the_spell_keeps_its_seat`). Taking the reserved seat away makes it fail.

After the fixes for Orion's first review, with main merged in (2026-12-25):

```text
orion/{attention,feeling,understanding,prime}, orion/substrate/tests and the removal check: 3275 passed, 57 skipped
orion-mind, whole suite: 878 passed
orion-substrate-runtime: 679 passed, 6 skipped, 14 failed, 9 errors. The same 14 and 9 fail on a copy of origin/main.
  test_grammar_consumer_integration.py was left out, as before.
orion-durable-runs, Understanding tests, throwaway Postgres: 100 passed
orion-thought, agenda thread seeds: 4 passed
Break the code: 9 deliberate breaks of the new lines, one at a time. Each failed a test.
A trial merge with PR #5924 (both sides kept in the three conflicts): both sets of off-tests passed. One Prime test failed there,
  test_live_12_08_the_chat_promise_takes_a_dead_promises_slot_in_the_hand_back; it fails the same way in a plain copy of main.
All 63 steps of orion-static-gates.yml on the merged tree: one failed, on a rule that came in with main (a workflow needs a
  concurrency rule). The new workflow has it now, and that step passes.
```

After the fixes before that review, 2026-12-25:

```text
orion-durable-runs, whole suite, throwaway Postgres: 2178 passed, 3 skipped (before the two-hour change, which it does not use)
orion/{attention,feeling,understanding,temporal_self,prime} and orion/substrate/tests: 3800 passed, 57 skipped (the same)
Reactions, feeling and the removal check, after that change: 73 passed
orion-substrate-runtime, the attention and broadcast tests: 76 passed, 1 skipped, 2 failed. The same 2 fail without this change.
All 62 steps of orion-static-gates.yml: one failed, on the image of the new workflow's Postgres. It now uses the repo's own copy.
```

As built, on 2026-12-24:

```text
New tests in a clean Python environment, as the new workflow installs it: 29 + 7 + 4 passed
Shared code (attention, feeling, understanding, prime, reverie, temporal self, day letter, role files): 2670 passed
orion-durable-runs, Understanding tests, throwaway Postgres: 99 passed
orion-explorer, throwaway Postgres: 147 passed
orion-thought: 690 passed, 32 skipped
orion-substrate-runtime: 677 passed, 6 skipped, 14 failed, 9 errors. The same 14 and 9 fail on a clean copy of origin/main.
  test_grammar_consumer_integration.py was left out: it cannot be collected here (No module named 'app.models').
```

- **Off is today's output:** the broadcast frame is compared as text with one built without the new argument, and the store is not read. Understanding's prompt is compared byte for byte with a held-back run's. The reverie readers are the same object.
- **On, end to end:** the real broadcast tick, and the real Understanding graph, store and grade reader. The attention SQL ran on Postgres 16.
- **Break the code:** 10 deliberate breaks, one at a time. Each failed a test.
- **Gates:** `check_attention_test_reads.py` passed under the test id of that day. The other static gates pass. `check_sentience_instruments.py` failed at first, because the review of `rpt_lamme_recurrence` was overdue; main has renewed it, and that is merged in.

## Evals run

```text
No model behavior changes, so no model was run.
Replay of the feeling's attention rule on 3,846 stored contests (7 days, read-only):
on in 183 (4.8%), from 9 spells; the result changed in 37, from 7 spells: nobody won in 35, another source in 2.
By level: engaged changed 33 results, strained 4.
Reactions in the same contests: one was there in 8 of 3,846. Each of the 4 won once, where nobody else would have.
With both switches: the same 4 wins. No contest had a reaction and a long spell at once, so the two together are not observed. By
arithmetic a reaction can not be held back at up to 20 a week. See the design, "The reaction's bands".
```

## Docker/build/smoke checks

```text
No image was built and no service was started. Not checked.
```

## Review findings fixed

Orion's first review, 2026-12-25 (11 questions; the answer is on the pull request):

- Finding: a switch could be on while its log is dark, so nothing could trace or judge what it did.
  - Fix: on an old graph copy, or after a tick that left no row, neither attention switch acts, and an error line names the switch and the cause.
  - Evidence: `test_neither_switch_acts_in_a_contest_that_leaves_no_row`
- Finding: citing outputs that are no event of their own were dropped by the read and counted nowhere.
  - Fix: one that cites a winner is counted as `no_stored_event`. The service logs the counts when they change. In 8 days it is one chat decision.
  - Evidence: `test_a_citing_output_that_is_no_event_is_counted_and_not_passed_over`, and the statement on Postgres
- Finding: a new wording of a replicant's reply would have looked like no reaction.
  - Fix: a reply that cannot be read is counted, and a test reads what orion-mind really writes.
  - Evidence: `test_the_real_close_note_is_read`, `test_a_reply_sentence_nobody_can_read_is_counted_so_a_blind_lane_is_not_a_silent_one`
- Finding: "wins once" was forgotten at a restart.
  - Fix: the attention rows of the last 10 minutes say what won.
  - Evidence: `test_a_reaction_that_an_attention_row_says_has_won_does_not_win_again_after_a_restart`
- Finding: the two switches were never replayed together, and wins could only be read in the broadcast log.
  - Fix: `mind_reactions_and_feeling.py reactions` replays both, and `trace` reads wins from `substrate_attention_schema` too. Orion can already read that table.
  - Evidence: `test_the_joint_replay_lets_a_reaction_win_once_and_yields_to_chat`, `test_a_win_is_readable_in_the_attention_row_without_the_broadcast_log`
- Finding: engaged and strained spells were judged as one.
  - Fix: a verdict for each level.
  - Evidence: `test_each_level_is_judged_by_itself`

A code review of these fixes found four more, all fixed: a tick given up halfway also leaves no row; a spell that an outage cut later was missing from its level's verdict; the joint replay must leave out contests stored with the feeling on; and a citing output can be merely not stored yet.

Second review, 2026-12-25:

- Finding: newer arousal rows could take the two seats of their organ, so a run counted as "shown" had not seen the spell, and the removal check called it "not used".
  - Fix: the event has a reserved seat, the run stores whether it was seated, and a shown run without any arousal event is left out of the check and counted.
  - Evidence: `test_the_spell_keeps_its_seat_when_newer_arousal_rows_fill_the_window`, `test_a_shown_run_without_the_seat_was_not_shown_it_and_does_not_count`
- Finding: after an outage, two spells at one level read as one long spell. 105 of the 774 stored spells were cut this way.
  - Fix: a row after a gap starts a new spell. The one before it has no known end and counts for nothing.
  - Evidence: `test_an_outage_cuts_a_spell_and_the_time_without_readings_is_nobodys_length`
- Finding: an organ could react several times to one thought, through the different rows of the same loop.
  - Fix: a thought is told by what was attended to, for 2 hours. The first try used 24 hours, and a third review showed that this merges separate thoughts, because many subjects have a fixed name.
  - Evidence: `test_one_thought_in_many_rows_is_one_thought_for_two_hours`, `test_chat_in_the_morning_and_chat_in_the_evening_are_two_thoughts`
- Finding: the attention check needs more spells than its log can hold.
  - Fix: named in the turn-on steps, the design and the script, which now prints how far back it reads.
- Finding: the text called the good-to-bad axis unsettled. Juniper approved it on 2026-12-21.
  - Fix: the text is corrected, and the switches no longer use the names that design planned.

First review:

- Finding: a run that was not told of a long spell was graded as if it had been, and the words could change while a run waited.
  - Fix: the words are kept in the run's checkpoint and in the citation's label, and read back from there.
  - Evidence: `test_the_whole_run_and_its_grade_read_the_words_that_were_shown_and_no_others`
- Finding: one organ could react to the same thought many times, or restart the count by also citing the first thought.
  - Fix: an organ speaks once about the thought that began a chain, and depth counts from the furthest thought cited.
  - Evidence: `test_an_organ_speaks_once_about_a_thought_and_naming_the_first_one_too_starts_no_new_chain`
- Finding: the agenda's echo rule missed the path through a curiosity run.
  - Fix: the thread is also a source of what that run made.
  - Evidence: `test_the_thread_is_also_a_source_of_what_a_curiosity_run_made_of_that_question`
- Finding: the removal check could say "remove it" on too small a sample, left out misses, and could be run until it agreed.
  - Fix: a fixed sample of 40 runs a half, misses counted, each spell once, and at least 10 separate spells for attention.
  - Evidence: `tests/test_mind_reactions_and_feeling_analysis.py`
- Finding: a camera with its own floor could be held back when it was unusual.
  - Fix: such a source is never held.
- Found before the review: orion-thought would have read a table that holds a blind experiment's arm. It now reads the view without it.

From Orion's second review:

- Finding: a new process acted for one tick before it knew whether a row could be stored.
  - Fix: its first tick is held, and that tick's row says so.
  - Evidence: `test_a_new_process_holds_the_switches_until_it_has_stored_a_row_and_says_so_in_that_row`
- Finding: there was no number that would take the reactions switch out.
  - Fix: `reactions --since <when it was turned on>` prints a verdict.
  - Evidence: `test_the_reactions_verdict_removes_a_lane_that_never_wins_or_whose_wins_nobody_uses`
- Finding: an empty lane read as too little history, and its counts were only in a log line.
  - Fix: its reason is now "no new reaction", with the rows read and what was left out, in every stored contest row.
  - Evidence: `test_an_empty_lane_and_an_unread_one_can_be_told_apart_in_the_stored_row_and_in_the_narrative`
- Finding: nobody could say which event lost its seat to the spell.
  - Fix: each shown run names it, in its log line and its result. The check prints how many other events each half cited.
  - Evidence: `test_a_full_run_names_the_event_that_lost_its_seat_to_the_spell`
- Finding: a thread's own echo was shown as "its cause was found".
  - Fix: it has a word of its own, in the count and on the finding.
  - Evidence: `test_what_a_reverie_on_a_thread_leads_to_is_no_new_support_for_that_thread`

From Orion's third review:

- Finding: the one tick that can act without a contest row left nothing that said what its switches did.
  - Fix: that tick logs one line with the switches, the winner, the feeling, who would have won without it, and the reaction. Nothing is logged by a tick that stored its row, by a held tick, or with the switches off. The design says what else is left behind.
  - Evidence: `test_a_tick_that_acted_and_left_no_row_says_in_one_line_what_it_did`
- Finding: "remove it" would be said while no winner at all is cited, so it would blame the lane for a missing reader.
  - Fix: the verdict is then "can not be judged".
  - Evidence: `test_while_nothing_cites_any_winner_the_reactions_can_not_be_judged_and_are_not_told_to_go`
- Finding: no test held that a reaction's win has an `attended_id`.
  - Fix: it has one, it is the same when that reaction wins again, and another reaction has another. It was already so; now a test holds it. The check also counts a win by its label if the id is ever missing.
  - Evidence: `test_a_win_is_readable_in_the_attention_row_without_the_broadcast_log`, `test_the_statements_on_a_real_postgres`

A code review of these fixes found three more, all fixed: on the morning of day 28 the check could say "remove it" and turn round after a win that evening; "nothing cites a winner yet" was still said when something had begun to, after the last win judged; and the new log line did not say whether the winner itself had been stored.

## Restart required

```text
None for the switches: they are off. Merging and pulling deploys the services that use the changed code, as with any merge.
```

## Risks / concerns

- Severity: low
  - Concern: two mechanisms carry the name Feeling. The design of 2026-12-21, with its approved good-to-bad axis, plans its own join to Attention and Understanding. This one reads only how long an arousal level has lasted.
  - Mitigation: this one's switches are now `AROUSAL_SPELL_ATTENTION_ENABLED` and `AROUSAL_SPELL_UNDERSTANDING_ENABLED`, so the other design's names stay free. It reads nothing from that shadow.
- Severity: medium
  - Concern: reactions are rare, and narrow. In 8 days of live rows, 4 would have counted, and 10 in the 16 days that the check reads. All 4 are reveries about one subject, "Biometrics prediction error". And all 10 answer a thought that held attention in a turn (`cortex_turn`), none a winner of the broadcast contest. In 16 days 23 subjects won that contest, with 8,550 `attention_row` events, and no organ cited any of them. The writer works; the citing side is missing. The check of Feeling as evidence needs about six weeks or longer.
  - Mitigation: the removal check for reactions has a verdict now. While no winner of this contest is cited at all, it says "can not be judged", and not "remove it". A lane that never wins is still told to go. So do not turn `ATTENTION_REACTIONS_ENABLED` on to get a verdict before something cites contest winners.
- Severity: low, not from this change
  - Concern: the whole test folder of orion-substrate-runtime is red on main (issue #5944). The new workflow runs one file of it, so its green check says nothing about the rest.
- Severity: low
  - Concern: the agenda's echo rule follows stored links. A finding that reaches the thread through more steps than the explorer reads back would still count.
- Severity: low
  - Concern: issue #5607, the silent replica. Its last act was on 2026-12-16 at 10:05Z, five minutes after Prime last asked curiosity to look at something. It answers only such an act, a signal, or a plan request. So it probably has had nothing to answer. I could not read the table of plan requests, so this is not proven.
- Severity: medium, not from this change
  - Concern: `substrate_attention_broadcast_log` has no row after 2026-12-24 18:20Z (checked again at 05:53Z on 2026-12-25). The cause is known: one graph node that the reader refuses makes every reload fail (issue #5919), and no row is written on an old copy. Issue #5128 is about a copy's age in the row, and is not the cause.
  - Mitigation: neither attention switch acts while no row is stored. The repair belongs to issue #5919.
- Severity: medium
  - Concern: a long "engaged" spell means that Juniper has kept writing for longer than usual, by its definition (a turn of hers in the last 45 minutes). No split by her chat can take the two apart. Most of the replayed ticks were engaged, and in 35 of the 37 that changed, nobody won instead.
  - Mitigation: the removal check now judges engaged and strained each by itself. Which of them the switch should cover is Juniper's choice. I recommend strained first.
- Severity: low
  - Concern: other open pull requests change the same files. PR #5916 and PR #5920 are merged, and both are in this branch. A dry merge of this branch's new head (2026-12-25) conflicts with PR #5929 in 6 files, PR #5924 in 4, and PR #5908 and PR #5927 in 3 each. Some of these can come from main itself, which those branches may not have taken in yet. The one in `orion/prime/agenda.py` (PR #5927) is an import line; both sides stay.
  - Mitigation: nothing is stacked. Our line for orion-durable-runs now stands at the end of the Understanding switches, right before the Hecate block, away from where the others add theirs. Whichever merges later takes main in and runs both test sets again.

## Choices made

- One candidate for all reactions, the newest that has not won. Not one for each organ.
- A replicant's "support" is no reaction, because it repeats the thought.
- A long idle spell changes nothing in attention. It can still be cited as evidence.
- Reactions join the contest that writes the broadcast, not the second one in orion-attention-runtime.
- Prime is not an organ here: what Prime makes of a winner is a decision, not a reaction.

## PR link

This one. Juniper said yes on 2026-12-25 to one draft PR for each part that passed review.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
