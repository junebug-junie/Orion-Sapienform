## Why this exists

A builder that joins Orion's memories into events could mix two stories into one, and the test that should catch that never tried it. Five questions about what counts as passing were open, and Juniper answered all five on 2026-12-23. Two more came up in review, and she answered those the same day. This puts her answers into the test.

## The broader arc

The event graph design, `docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`: memories that know what they were part of. The builder must pass a test on ten real stories before anything it makes is stored. If it fails twice, the design ends and no table is created.

## What came before

- PR #5777 merged the story test. It refused the steps that waited for Juniper's answers, and this takes those refusals out.
- PR #5764 fixed the wrong day on memory cards. It is part of the same design and does not depend on this.

## Related tickets

- Five choices about what passing the story test means were waiting for Juniper. She said yes to all five suggestions. Fixes #5796
- Orion cannot yet read the names behind their memory links, so they cannot fully check this work themselves. That needs Juniper's own yes and is not part of this: issue #5756.

## What this changes

Juniper can start on the ten stories after this merges, because no step waits for an answer any more. The test is also harder to pass: the builder is shown events from other stories and must leave them alone. On the two stories she groups herself first, she now also writes down the causes and meanings she sees. Orion sees no change yet.

## What this does not do

- It stores nothing in Orion's memory, adds no table, and changes no running service.
- It has not run on a real story or a real model. No score exists yet.
- It does not show how the builder does with Orion's whole memory. It is offered three events from other stories at most, and live it could be offered eight.

## Summary

- **An event made in the story that has none fails the test.** In the other stories, a detail Juniper left out that lands in an event is only reported.
- **Wrong times are only reported.**
- **Causes before drafts.** On the two "group first" stories Juniper writes down causes and meanings, or ticks that she sees none, before a draft is made. The result says how many causes only appeared after the draft, and how many of those the draft had. This decides nothing.
- **Events from other stories.** Each chat is offered up to 3 events that the same builder made from the tuning stories. Joining one counts as a blend, and so does a sentence that rests on a link of one. The limit is 0.
- **One false cause or meaning drawn to another story's event fails the test.** It counts in the same row, with the same limit of 0. Any other new link to one is a wrong link.
- **Joins are counted twice.** The builder's code counts what it took from other stories, and the scorer counts again from the graph as it was before. If they disagree there is no result.
- **The report also says** how many events each story was offered, how many other links were drawn to another story, and a hash of the model seat's settings.
- **Before she locks,** the page lists tuning stories that share a person or a place with another story, because they could be the same event.
- **A builder changed after a pass** needs six new stories and has two tries. If both fail, the builder that passed stays.
- **Other settings of the model server are another builder.** The builder's hash now covers its profile in `config/llm_profiles.yaml` and the defaults file named there. It also covers the line the server is launched with. So a pass does not cover changed settings. The running server's own report is compared too: a held-out run is refused if it differs from the tuning run, or from when the run began. CI runs the check when any of those files change.
- **One addition Juniper did not choose:** the tuning stories are offered other stories' events too, each from the tuning stories before it. A wrong join then shows before it costs one of the two held-out tries.

## Outcome moved

The ten stories are no longer blocked by open questions. No live number moved.

## Current architecture

The test offered the builder only earlier events of the same story. `OPEN_CHOICES` in `store.py` refused the first drafts, the lock and the held-out run while Juniper's answers were missing. After a pass, no further held-out run was possible.

## Architecture touched

Only `orion/memory/events/` and its one script. No service imports it.

## Files changed

- `orion/memory/events/build.py`: offers events from other stories, counts what was joined, and takes them out again before scoring
- `orion/memory/events/score.py`: the new row, the new counts, and the comparison of causes before and after a draft
- `orion/memory/events/store.py`: `OPEN_CHOICES` is gone, first causes are saved, and a pass closes a round
- `orion/memory/events/runner.py`: picks the other stories' events, and keeps them when a run is carried on
- `orion/memory/events/page.py`: the lines for causes and meanings on the first grouping page, and the same-event list
- `orion/memory/events/checks.py`: a small event that is dropped leaves nothing in the account of the event around it
- `orion/memory/events/evals/story_page_browser.py` and `orion/memory/events/tests/`: the checks
- `scripts/event_graph_story_test.py`: says plainly which stories wait for Juniper
- `.github/workflows/orion-memory-episode-tests.yml`: also runs when the builder's model settings change
- `orion/memory/README.md` and the spec: the same rules in words

## Schema / bus / API changes

- Added, removed, renamed: none in `orion/schemas`, nothing on the bus
- Compatibility notes: the private file of a first grouping has a new required field, `causes`. An older file is refused with the name of the field. The folder `~/.orion/event-graph-gold` did not exist on the host on 2026-12-23 at 19:58 UTC, so there is none.

## Env/config changes

None.

## Tests run

```text
pytest orion/memory/events      294 passed, 1 skipped (needs a test database)
pytest the rest of orion/memory 3485 passed, 55 skipped (before the last two choices, which touch only events/)
2,000 rounds of random answers  11,167 chats with outside events, 6,699 joins: the two counts never disagreed
```

## Evals run

```text
None on real stories. They start after this merges.
```

## Docker/build/smoke checks

```text
python -m orion.memory.events.evals.story_page_browser   16 of 16 ok (Chromium, phone width, invented stories)
```

## Review findings fixed

A subagent reviewed the first commit.

- Finding: a sentence that borrowed another story's cause was dropped and counted nowhere, so a builder that mixed two stories could pass.
  - Fix: it is counted as a blend.
  - Evidence: `test_a_sentence_that_takes_its_cause_from_another_story_fails_the_test`
- Finding: seven rules had no test.
  - Fix: each has one now. The last two are that a link the builder was only shown is not counted as its own, and that a joined event's other links follow it to its new name.
  - Evidence: `test_taking_an_outside_event_apart_keeps_this_story_and_skips_what_was_only_shown` fails when either of those two rules is switched off. The others are in `test_store_and_runner.py` and `test_page.py`.
- Finding: a first grouping saved before this change would not load.
  - Fix: none. No such file exists.

Orion's first review, seven questions:

- Finding: only the builder's own code counted joins.
  - Fix: the scorer counts again from the saved graph.
  - Evidence: `test_joins_are_counted_twice_and_a_difference_gives_no_result`
- Finding: nothing recorded what the model seat was set to.
  - Fix: a hash of its profile and server defaults is saved with every answer.
  - Evidence: `test_the_settings_of_the_seat_are_recorded`
- Finding: a story that was offered nothing looked like one that refused.
  - Fix: the count is on each story's line.
- Finding: the same-event risk rested on one line of text.
  - Fix: the page lists the pairs to look at.
  - Evidence: `test_locking_then_judging_from_the_page`
- Finding: no test saved a first look with no causes, and an old file would fail unclearly.
  - Fix: a test for each.

A second subagent reviewed all fixes up to that point:

- Finding: a mixed story could pass. A small event inside another story's event was dropped for its title, but a sentence about it stayed in the outer event, uncounted. The live builder would have kept that sentence too.
  - Fix: titles are settled first, so no sentence can cite a dropped event's details.
  - Evidence: `test_a_small_event_that_is_dropped_leaves_nothing_in_the_account_of_the_event_around_it`
- Finding: a run carried on under other seat settings reported only the first.
  - Fix: settings are part of the builder now, so a run cannot be carried on under others.
  - Evidence: `test_other_settings_of_the_model_server_are_another_builder`

Orion's second review, seven questions:

- Finding: a zero for mixed stories could stand on very few offers.
  - Fix: the held-out run needs at least 3 events to offer, and the row shows how many were offered.
- Finding: after a wrong join in tuning, an event that code had re-made could be offered later.
  - Fix: only a run that joined nothing is used, or the story is left out.
  - Evidence: `test_an_event_that_a_wrong_join_left_behind_is_never_offered`
- Finding: settings were read after the GPU time was spent, and only from the repo.
  - Fix: they are read first, with the commit. The live server's own settings, engine and model file name are recorded too.
  - Evidence: `test_the_builders_seat_is_checked_and_recorded`
- Finding: when the two join counts disagreed, neither was kept.
  - Fix: both are in the record, and the report says so.
- Finding: causes had no denominators.
  - Fix: each first look says that it was taken, how many causes it had, how many lines there were, and how many matched only by a shared detail.

A subagent then reviewed that commit:

- Finding: if the counts disagreed because of the builder, the held-out run could never end.
  - Fix: such a run is void. It is not one of the two failures. A mended scorer finishes it without asking a model, and a mended builder needs six new stories.
  - Evidence: `test_joins_are_counted_twice_and_a_difference_gives_no_result`
- Finding: a newer disagreement was hidden behind an older result.
  - Fix: the report shows the newest.

A subagent then reviewed the commit with Juniper's last two answers. It found no way past the false-cause rule.

- Finding: a held-out run could be finished on a server with other settings, if only the repo was put back.
  - Fix: what the server reports is compared before any answer is asked for. The live server gave the same report six times in a row.
  - Evidence: `test_a_server_that_reports_other_settings_may_not_finish_or_start_a_held_out_run`
- Finding: a launch option such as the cache precision was outside the hash.
  - Fix: the launch line is in it.
  - Evidence: `test_the_settings_of_the_seat_are_recorded`
- Finding: CI watched one settings file by name.
  - Fix: it watches the folder and the compose file.

Nobody else reviewed these last three fixes.

Orion's third review, two questions:

- Finding: a model server that answered with an empty report was recorded as if it had said what it runs, and two such servers would look like the same one.
  - Fix: a report without its file, engine, settings, chat template or model name is refused before anything is asked.
  - Evidence: `test_the_builders_seat_is_checked_and_recorded`

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
  - Concern: if a tuning story is about the same event as a held-out one, joining them is right, and the test would call it a blend.
  - Mitigation: the page lists the pairs that share a person or a place and asks her to check before she locks. It cannot see a pair that shares neither.
- Severity: low
  - Concern: the other stories' events are chosen to be tempting. Those that share a person or place with the chat come first, but with four tuning stories there may be none.
  - Mitigation: the result says how many were offered, not how tempting they were.
- Severity: low
  - Concern: the settings that count are the ones in the repo. After a pass, a new engine version, or a server that runs with other settings than the repo says, does not make another builder by itself.
  - Mitigation: what the running server said is in the report, and the spec has Patch 2 compare it before the shadow period.
- Severity: low
  - Concern: once the event tables exist, a change to the agent lane's settings for any reason fails CI until the builder has passed again on six new stories.
  - Mitigation: none, this is what the choice means. The profile's name for display and its notes do not count.
- Severity: medium
  - Concern: the model server reports its settings, its engine and the name of its model file, but no size or hash. A new file under the same name does not show.
  - Mitigation: by hand. The README asks for a `sha256sum` of the model's files before the tuning run and after the held-out run.
- UNVERIFIED: the model seat's check under a real GPU lease. No real model has been run.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5834
