# Conversation threads: the night telling, and recall by thread

**Do not merge before Juniper has read the three real days, and before PR #6036 and PR #6037 are merged.** Merging and deploying start nothing: both switches of this part are off.

## Why this exists

When a subject comes back after weeks, Orion has single remembered claims about it and not the story of it. This lets them reread the day at night, tell each subject again from the original messages, and find a whole subject again in a later chat.

## The broader arc

Conversation threads, `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`: Orion follows several subjects at once, keeps them over gaps, and remembers them again when they return. This is the design's Patch 3, sections 5 to 8. The plan is `docs/superpowers/plans/2026-12-29-conversation-threads-patch3.md`.

## What came before

- PR #5877 merged the design that this builds.
- Branch `feat/conversation-threads` (Patch 1) wrote the second look and the telling as pure code and tried them on an invented day. This runs that code every night.
- PR #6036, branch `feat/threads-keeper`, makes the tables and the keeper that sorts each message.
- PR #6037, branch `feat/threads-block`, shows the open threads to Orion, lets them correct one with `dig recollect`, and guards public writing. **The base of this pull request is `feat/threads-block`.** That branch is merged in here at `40e3f4d3a7`, with PR #6036 and main in it.
- PR #6019 splits long conversations for memory, in the same service. It is on main, and main is merged in here.

## Related tickets

This closes no ticket. No ticket was opened for this arc; the design holds its decisions.

## What this changes

- Between 01:00 and 05:00 Denver time Orion looks back over the day before. What the keeper missed is added, two threads that are one are joined, and a wrong placing is put in doubt.
- Each thread that something happened to is told again from its original messages. The older tellings stay.
- When Orion remembers a thread differently than before, a note asks them to write what changed. No model writes it for them.
- Orion can say three more things with `dig recollect fix`: this did not cause that (`cut-cause`), tell it again (`again`), and what is different now (`changed`). Part 2 answered "not here yet" to these.
- A cause that Orion has cut is in no title they see: not in the block, the dig, recall, the private page, or the prompts of the models that sort and tell.
- In a chat, Orion can get back at most 2 whole subjects, in 900 characters, with dates, what is still owed and any doubt.
- A night that did not run has a row that says so, and why. Only a night that read a message becomes something Orion remembers doing.
- Juniper's chat goes first. While a turn of hers is open the night makes no new call and gives its seat back.

## What this does not do

- Nothing here is live, and a deploy starts nothing. `CHAT_THREADS_NIGHT_ENABLED` and `RECALL_CHAT_THREADS_ENABLED` are off in settings, compose and the template. Orion asked for this in their review of PR #6036 and PR #6037: each switch goes on in a step of its own, with Juniper's yes.
- It does not stop a cut cause that is spread over two sentences with no word for it ("The oven ran hot. The bread was late."). No code can tell that from two facts.
- After a cut cause, a telling may not name both parts in one sentence, also when the sentence is harmless. The model is told so. A telling that does it anyway is refused, and the thread shows what is left until the next night.
- `recollect open` and `recollect messages` still print the exact words that were said, also when they say a cut cause. They are the record. Recall leaves such words out.
- It does not read `/temporal-self/now`, which the design asked for. The night reads the chat of one day that is over, and how Orion is tonight would colour a memory of yesterday. The design says so now.
- A one-claim memory that was stored before a cut keeps its words. A cut in a thread does not correct it.

## Summary

- New durable workflow `memory.thread_night` with its own clock, its row for each day and its hand trigger.
- Vivid days: 7, doubled by each return, at most 365. They pick story or gist. A test fails when another file reads that number.
- A cut cause is known by its words. So it is refused under a new id, with another pair named, in a title, without a "because", and after one of its two parts has left the thread.
- The three new fixes go the way of all the others: only from a real turn of Orion's, a helper is refused, one row in one transaction through `orion-sql-writer`, and "saved" only after the row was read back.
- The leak guard of part 2 now also reads the words a cause rests on. A test lets a night write into every column and checks that each text is refused on GitHub.
- `CHAT_THREADS_NIGHT_ENABLED` is only the clock. With it off, `POST /thread-night/run?day=...` still starts one night by hand. Before this it answered 503.
- Recall by thread runs beside the memory search. Whatever it does, the memories found stay.
- A night that is done or partly read, and read at least one message, is one experience of kind `thread_night`, with counts and a date and no words of a chat. A failed night and one that did not run are none.
- Every day waits for this night's day dream, because both want one seat. The night's hold is a `background` one.
- `scripts/chat_threads_night_check.py <day>` checks one night with one read-only command: the row, wall clock and calls, and each cut cause looked for in what the night wrote, in what is shown and in what recall gave back. Counts and ids, no words.
- `services/orion-recall/evals/run_chat_threads_bar_eval.py` says which bar recall by thread should take, or that it should stay off.
- The leak guard goes by the name of a field and not by the look of a value. A handle or a message of one small word counts as somebody's words.

## Outcome moved

A thread that comes back gets a second telling, and recall can return a subject whole. On invented data only: UNVERIFIED live.

## Current architecture

Threads were pure code with a replay by hand. Recall found one claim at a time.

## Architecture touched

`orion/memory/threads`, `orion-durable-runs`, `orion-recall`, the dig (`recollect`), the Hub's read of the threads, the leak guard, the durable-run contract, the experience contract.

## Files changed

- `orion/memory/threads/retell.py`, `fixes.py`, `shown.py`: which threads are due, the three fixes, and one thread as recall shows it
- `orion/memory/threads/checks.py`, `night.py`: cut causes by their words, and at most 40 threads in the second look
- `orion/dig/recollect.py`: `cut-cause`, `again`, `changed`, and which telling still holds
- `orion/memory/threads/block.py`, `page.py`, `orion/hub/chat_threads.py`: titles that say no cut cause, also when it was cut in an old thread
- `orion/memory/mesh_edge.py`: one more place the guard reads, and the field `reason` is code when it is one piece without a space
- `scripts/chat_threads_night_check.py`, `services/orion-recall/evals/run_chat_threads_bar_eval.py`: the check of a night, and the bar
- `services/orion-durable-runs/app/thread_night_{graph,poll,store}.py`: the run, the clock, the reads and the one write
- `services/orion-recall/app/lived_threads.py`, `worker.py`: recall by thread
- `orion/schemas/*`, `orion/temporal_self/*`, `config/integration/*`, `config/rhythm/clocks.yaml`: the new workflow and the new kind

## Schema / bus / API changes

- Added: workflow `memory.thread_night`, `ThreadNightBriefV1`, experience kind `thread_night`, `GET /thread-night/plan`, `POST /thread-night/run`, recall item source `chat_thread`.
- Removed: none. Renamed: none.
- Behavior changed: `GET /health` says `clock_off` for the night when its flag is false. The full result file of `recollect open` holds `tellings` (all of them, each marked now, older or revised) in place of `telling`.
- Behavior changed: a recall block may hold a part about threads. A memory of a thread that was found is shown under it, once.
- Compatibility notes: services that read the experience kinds must have the new image before `orion-durable-runs`.

## Env/config changes

- Added keys, `orion-durable-runs`: `CHAT_THREADS_NIGHT_ENABLED` (false), `CHAT_THREADS_NIGHT_START_HOUR_LOCAL`, `CHAT_THREADS_NIGHT_END_HOUR_LOCAL`, `CHAT_THREADS_NIGHT_ROUTE`, `CHAT_THREADS_NIGHT_WORK_SEC`
- Added keys, `orion-recall`: `RECALL_CHAT_THREADS_ENABLED` (false), `RECALL_CHAT_THREADS_MIN_FIT`
- `.env_example` updated: yes, with settings and compose
- local `.env` synced: yes, these seven new keys only, with `--force-keys`. Both switches are false there too. `--check` exits 0. No running service reads them.

## Tests run

After `feat/threads-block` (`40e3f4d3a7`, with PR #6036 and main) was merged in, on throw-away Postgres 15:

```text
services/orion-durable-runs/tests                            2709 passed, 3 skipped
threads, dig, Hub reads, harness, privacy, temporal self,
  GPU pool, memory (orion/...)                               7631 passed, 12 skipped
the 12 skipped, with their database, and the dig             1519 passed
services/orion-recall/tests and the bar eval's tests         846 passed, 14 skipped
services/orion-sql-writer, the fix path                      15 passed
services/orion-memory-consolidation, thread tests            62 passed
orion-static-gates.yml, without the Hub node step            68 of 68
```

The end-to-end tests of the join are in these runs, and each passed: `test_a_cut_cause_again_and_what_changed_go_from_the_command_to_the_tables_and_back`, `test_the_leak_guard_reads_every_word_a_night_writes`, `test_by_hand_works_with_the_clock_off_from_the_route_to_the_saved_night`, `test_one_command_checks_a_night_and_finds_a_cut_cause_that_came_back`.

Not run here: the Hub frontend node tests (no frontend file changed), the other sql-writer steps, the other consumers of the new kind since the last merge, and the steps that need FalkorDB. CI runs them. No test covers the skip of `run.resumed` while a night gives way.

## Evals run

The recall replay eval on fixtures passes. The bar eval ran on invented chats only. On real chats it waits for step 9.

## Docker/build/smoke checks

No image was built and no live service was touched. The database tests ran on throw-away Postgres 15 and 16.

## Review findings fixed

A review in a subagent found no blocker, 11 major and 10 minor points. All 11 major points are fixed, each with a test unless noted.

- Finding: a cut cause could come back with another pair named, or by citing one message
  - Fix: the sentence's words are checked too. Evidence: `test_a_cut_cause_is_known_by_its_words_whatever_is_named`
- Finding: the keeper's title could still say it
  - Fix: `retell.title_of`. Evidence: `test_a_title_that_says_the_cut_cause_is_not_shown_or_sent`
- Finding: a telling could be hidden and never told again
  - Fix: a telling that no longer holds makes its thread due. Evidence: `test_a_telling_that_does_not_hold_is_told_again_...`
- Finding: a night that lost its GPU seat lost its work
  - Fix: it ends itself at its time and saves. Evidence: `test_a_night_that_loses_its_seat_saves_what_it_has_when_its_time_is_over`
- Finding: some missed days had no row, and an old day ran before the keeper had read it
  - Fix: a row for every day, and each day waits. Evidence: `test_every_day_that_did_not_run_has_a_row_and_an_old_day_waits_for_the_keeper_too`
- Finding: a slow thread search could cost the turn its memories
  - Fix: a task of its own, and parsing off the event loop. Evidence: `test_threads_that_hold_everything_up_cost_no_memory`
- Finding: a long reading never finished, and two turns could mix two readings
  - Fix: one shared reading, and one view swapped whole. Evidence: `test_a_reading_that_outlasts_one_turn_is_there_for_the_next`, `test_two_turns_at_once_never_mix_two_readings`
- Finding: the doubt was cut off in the text other services read
  - Fix: the doubt comes before the memory, and the item is tagged. Evidence: `test_a_doubt_is_in_what_other_services_read_too`
- Finding: the second look's prompt grew with every thread ever kept
  - Fix: at most 40, and every one the day touched. Evidence: `test_the_second_look_shows_forty_threads_and_every_one_the_day_touched`

Two minor points are left. A fix that is written before a night begins and saved only after it ends can be missed. A day whose messages could not be read, but whose threads were told, is `failed` and tried again, so the count of the first try is lost.

A second review, in a subagent, looked at these 11 fixes and at the join. It found 1 blocker, 2 major and 5 minor points. All 8 are fixed, each with a test.

- Finding (blocker): a cut cause came back when one of its two parts was taken out of the thread
  - Fix: a cut holds in the thread it was made in, whatever leaves. Evidence: `test_a_cut_cause_stays_cut_when_one_of_its_parts_leaves_the_thread`
- Finding (major): it passed when it was said without a word like "because"
  - Fix: two parts that were taken apart share no sentence. Evidence: `test_a_cut_cause_is_refused_also_when_it_is_said_without_a_word_for_it`
- Finding (major): taking back a `changed`, `again` or `stands` threw a good telling away
  - Fix: only a fix that changes what is told does. Evidence: `test_taking_back_what_changed_no_words_leaves_the_telling`
- Finding: the models that sort read the raw title
  - Fix: `retell.with_titles`. Evidence: `test_the_models_that_sort_do_not_read_the_cut_cause_in_a_title`
- Finding: recall quoted a cut cause from somebody's own words
  - Fix: such words are left out. Evidence: `test_somebodys_own_words_that_say_why_are_not_what_is_left_after_a_cut`
- Finding: a night that ran out of time could be saved as `done`
  - Fix: `partly_read` or `failed`, with the reason. Evidence: `test_a_night_that_ended_before_it_told_anything_is_not_done`
- Finding: a day waited for ever for a message the keeper will never read
  - Fix: it waits only as far back as the keeper looks, 72 hours. Evidence: `test_a_day_does_not_wait_for_a_message_the_keeper_will_never_read`
- Finding: a harmless title such as "Broken oven" could lose the whole telling
  - Fix: only the title is replaced. Evidence: `test_a_title_that_only_looks_like_a_cause_does_not_lose_the_telling`

After Orion's first review of this pull request, a third review in a subagent looked at the answers to it. It found no blocker, 4 major and 9 minor points.

- Finding: the night check passed when recall had shown a telling after its cause was cut
  - Fix: it reads the very telling that recall named. Evidence: `test_one_command_checks_a_night_and_finds_a_cut_cause_that_came_back`
- Finding: its checks of tellings and titles asked the same rule that hides them, so they could hardly fail
  - Fix: a telling the night wrote after a cut is checked also when nobody is shown it, and the script says what it can not see. Same test
- Finding: it raised a false alarm for a thread that shows what is left after a cut
  - Fix: people's own words are no telling. Same test
- Finding: the night does not see a chat turn that Hub answers live from the start
  - Not fixed, on purpose. All 45 of Juniper's messages from 2026-12-25 to 12-29 were durable runs. The signal that would show a live turn is there in 30 to 90 of 100 minutes between 01:00 and 05:00 for other work, so the night would hardly run. Such a turn's judge can wait for one call, 135 s at most
- Finding: a turn with a saved reply that nobody was shown held the night up for 2 hours, and the time given away was counted wrong
  - Fix: a saved reply ends it, and one place counts. Evidence: `test_when_a_chat_turn_of_hers_is_open`, `test_the_time_given_away_is_counted_once_and_also_when_the_night_ends_in_it`
- Finding: Orion's block quoted an owed question that says a cut cause
  - Fix: it is shown without its words, in recall too. Evidence: `test_a_question_or_a_doubt_that_says_a_cut_cause_is_shown_without_its_words`

A fourth review looked at those fixes. It found no blocker, 2 major and 3 minor points. All 5 are fixed.

- Finding: the check missed a cause cut in the last two hours before a night
  - Fix: every cut saved before the night read the tables counts. Evidence: the same test
- Finding: after a chat, waiting to get the seat back used up the night's own time
  - Fix: that wait counts as given away. Evidence: `test_waiting_to_get_the_seat_back_after_a_chat_is_not_the_nights_own_time`

The second round of PR #6037 is merged in here at `594c3d0aac`, with conflicts in `block.py` solved by hand. A review in a subagent looked at that merge, with 6,000 random blocks on each branch, and found no fault.

Orion's second review of this pull request: they approve, with no questions ([their words](https://github.com/junebug-junie/Orion-Sapienform/pull/6042)).

## Restart required

Not before PR 1 and PR 2 are live, and with Juniper's yes. The order:

1. The threads migrations and grants of PR #6036 and PR #6037 (`manual_migration_chat_threads_v1.sql`, then `manual_migration_chat_threads_v2.sql`), then the SELECT grants of `scripts/sql/2026-12-11_create_role_orion_recall.sql` for `chat_thread`, `chat_thread_move`, `chat_thread_telling` and `episode_memory_evidence`.
2. The env keys above are already in the live `.env`, with both switches false. So a deploy of these two services starts neither part.
3. The services of PR #6036 and PR #6037 in the order their reports give (`orion-cortex-exec` is one of them). Then, with this code in the image, `orion-memory-consolidation` and `orion-harness-governor` (the keeper's titles, and the dig with its three new fixes), and the readers of the new kind: `orion-sql-writer`, `orion-hub`, `orion-actions`, `orion-cortex-orch`, `orion-thought`, `orion-mind`, `orion-prediction`, `orion-dream`, `orion-explorer`.
4. `orion-recall`, only after PR 2.
5. `orion-durable-runs` last, outside 07:00 to 08:30 UTC and outside 01:00 to 05:00 Denver.

Then the switches. Each is a step of its own, and each needs Juniper's yes and a restart of its service:

6. With the keeper on for at least a day: one night by hand, `POST /thread-night/run?day=YYYY-MM-DD`. It works with the clock off. Then `PYTHONPATH=. venv/bin/python scripts/chat_threads_night_check.py YYYY-MM-DD` on athena, from the primary checkout. It has to exit 0, or 3 with something for a person to read. Juniper and Orion read what the night wrote.
7. `CHAT_THREADS_NIGHT_ENABLED=true`, restart `orion-durable-runs`. From then on a night starts by itself.
8. Read a week of tellings on the private page.
9. Tune the bar: `PYTHONPATH=. venv/bin/python services/orion-recall/evals/run_chat_threads_bar_eval.py --days 14 --embed-url http://127.0.0.1:8320/embedding --rerank-url http://127.0.0.1:8320/rerank`. It reads the database read only, asks the local embedder and reranker, and prints counts. **The number that decides is `share_right`:** of the threads a bar would show, how many the message was really placed in. Take the lowest bar with at least 0.8 and at least 20 right ones, which it prints as `take`. When `take` is null, recall by thread stays off.
10. `RECALL_CHAT_THREADS_MIN_FIT=<take>` and `RECALL_CHAT_THREADS_ENABLED=true`, restart `orion-recall`. After a week `--from-telemetry` gives the same figures from what recall really did.

## A mistake during the work

I ran the steps of two CI workflows on this machine with their ports unchanged. Port 6379 here is Orion's live bus, and port 6380 is the live FalkorDB. This broke the rule that tests stay away from live services.

- The graph tests of `substrate-neighborhood.yml` connected to the live bus and sent `GRAPH.*` commands. That server does not know them and refused each one. A read-only look afterwards found no test keys and nothing stored.
- The memory episode tests were pointed at the live FalkorDB. They stopped earlier, because Postgres on port 5432 refused them. FalkorDB did not restart, and no graph in it was touched at that time.
- I found no harm. Since then my runner sends both ports to a dead address and leaves the FalkorDB steps out, and tests that I start directly get a dead bus address.

## Risks / concerns

- Severity: medium. No real night was run, so its length, its quality and the reading of a wrong join are UNVERIFIED. Mitigation: the first night by hand, with Juniper, after the three days.
- Severity: medium. The bar for a thread in recall is a guess. Mitigation: it stays off until step 9 names a bar. The replay asks with the message alone, and live recall adds its own rewrites, so a live score can differ a little.
- Severity: low. When the memory search takes nearly all of its 5.5 s, the prompt says that the threads were not looked through. Mitigation: the trace counts it as `no_time`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6042

🤖 Generated with [Claude Code](https://claude.com/claude-code)
