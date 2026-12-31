## Why this exists

Orion's memories are single facts that have lost the story they belonged to. A builder that joins them into events could also invent a story, and a confident false story is worse than a bare fact. This is the test the builder must pass before anything it makes is stored.

## The broader arc

The event graph design, `docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`: memories that know what they were part of. It has five patches: a date fix, this test, a silent trial, one question per event, and recall. If this test fails twice, the design ends and no table is created.

## What came before

- PR #5735 merged the design. This builds its Patch 1.
- PR #5764 is Patch 0, the wrong day on memory cards. The two do not depend on each other.

## Related tickets

- Orion cannot yet read the names behind their memory links, or which conversations became memories, so they cannot fully check this work themselves. That needs Juniper's yes and is not part of this: issue #5756.

## What this changes

Juniper gets one private page. There she picks ten real stories from her chats, corrects how each is put together, locks them, and later judges what code cannot judge. The builder is then scored against her version. Orion sees no change yet.

## What this does not do

- It stores nothing in Orion's memory, adds no table, and changes no running service.
- It has not run on a real story or a real model. No score exists yet.
- Six held-out stories can show that the builder is bad. They cannot prove that it is good.

## Summary

- `orion/memory/events/`: the builder (prompt, checks, three answers that must agree), the scorer, the private store, the runner and the page.
- One command, `scripts/event_graph_story_test.py`, with `candidates`, `correct`, `draft`, `run` and `report`. `report` writes the verdict to `orion/memory/events/results/`, where Orion can read it: totals and hashes, no story text.
- A second local model (Ternary Bonsai 27B) drafts. The builder is the distiller's model (Qwen3.8-Flash-Next). The builder is pinned to one model and quant, `qwen3.8-flash-next-iq3_s`, and the name of the model that answered is checked on every reply.
- Real stories stay in `~/.orion/event-graph-gold/`, readable by the owner only. The code refuses a folder inside a git checkout.
- The stop rule is code: the six are locked by hash before the builder's first run, the held-out run waits until the same builder finished the tuning stories with no failed build, one failure needs a changed builder and six new stories, and a second failure ends it.
- Juniper's open choices about what passing means (issue #5796) are code too: drafts of the two "group first" stories wait for choice 3, locking waits for choices 1 to 3, and the held-out run waits for all four.
- A pass counts only for the builder that got it. CI compares the hashes once an event table is in the repo.

## Outcome moved

The design can now be ended cheaply, before any table or deploy. No live number moved.

## Current architecture

The distiller writes one-claim memories to `episode_memory`. Nothing joins them into events, and there was no way to measure whether a model can.

## Architecture touched

New package and one script. It reads closed chats and active memories as `orion_readonly`, in a read-only transaction. Model calls take a GPU pool lease and give way to Orion.

## Files changed

This is over the 20-file guide: 29 files with this report and the spec, three of them empty `__init__.py`. The builder, its scorer and the page are only useful together.

- `orion/schemas/memory_event.py`: events, links and stories, as contracts
- `orion/cognition/prompts/memory_event_build.j2`: the builder's prompt
- `orion/memory/events/`: `prompt`, `checks`, `build`, `score`, `store`, `runner`, `source`, `page`, tests, and a browser check
- `scripts/event_graph_story_test.py`: the one command
- `orion/memory/README.md`, and the spec: "before the builder's first run", since another model drafts earlier
- two workflows: the memory tests and the browser check run in CI

## Schema / bus / API changes

- Added: contracts in `orion/schemas/memory_event.py`. They are used only inside this package. Nothing is published on the bus.
- Removed, renamed, behavior changed: none

## Env/config changes

None. `draft` and `run` read the existing `ORION_BUS_URL`.

## Tests run

```text
pytest orion/memory/events                      269 passed, 1 skipped (no test database), after Orion's second review
pytest orion/memory/events/tests orion/memory   243 passed, 0 skipped (throwaway postgres:16, before the last four tests)
same, without a test database                   246 passed, 1 skipped, with everything
45 rules switched off one at a time             44 caught; the last one got its own case afterwards
```

## Evals run

```text
None on real stories. That is what this enables, and it waits for Juniper's ten stories.
```

## Docker/build/smoke checks

```text
python -m orion.memory.events.evals.story_page_browser   13 of 13 ok (Chromium, 360 px, invented stories)
```

## Review findings fixed

The review was done by hand in a subagent, because the code review skill was not available to it.

- Finding: a bad run could be hidden by a smaller run with a lower share, and pass at exactly 90%.
  - Fix: the lowest total over every choice of one run per story.
  - Evidence: `test_a_run_that_drew_little_does_not_hide_a_larger_bad_one`
- Finding: after a failure, tuned stories could be relabelled as the new held-out six.
  - Fix: refused by story and by conversation.
  - Evidence: `test_a_tuned_story_cannot_be_held_out_later`
- Finding: the page lost what Juniper typed in three cases.
  - Fix: all three keep it.
  - Evidence: three tests at the end of `test_page.py`
- Finding: a slip on the judging page was final.
  - Fix: every answer is shown again, and nothing counts until she confirms.
  - Evidence: `test_a_tick_on_the_judging_page_fails_the_run`
- Finding: a cut at the end of the run record did not show.
  - Fix: a second file holds its length and last hash. It catches accidents, not someone who rewrites both.
  - Evidence: `test_a_cut_at_the_end_of_the_record_shows_and_a_stop_while_writing_does_not_break_it`
- Finding: the check for steering drafts could report "none" when there was no draft.
  - Fix: it says "not measured", and a first grouping is refused once she has worked on the story.
  - Evidence: `test_a_first_grouping_is_really_first_and_a_missing_draft_is_said`
- Finding: the page could be opened to a whole network without encryption.
  - Fix: only this machine or its Tailscale address.
  - Evidence: `test_the_page_is_not_served_on_an_open_network`
- Finding: rules that no test covered, among them the ones that keep held-out stories out of tuning.
  - Fix: each rule the review proved could change a result has a test now.
  - Evidence: the 45 switched-off rules above
- The reviewer then checked the fixes by running them, and found seven more. All are fixed, each with a test:
  - a form cut off by a broken connection could record "wrong" as "fine", and the test would pass
  - the count of what Juniper changed in drafts missed details she took out of an event
  - reading the run record while a run adds a line could look like a change by hand
  - after a mistake, the page forgot what she chose the story for
  - unticking "group first" could not be undone
  - two malformed requests printed a traceback
  - nothing tested that only a cause counts as a stated cause
- Also fixed: odd dates and very deep JSON stopped a run; a line separator in a chat broke `candidates`; malformed requests printed a traceback; `--root` changed the mode of a folder in use; the scorer's code was not in the record.

- Orion's first review, all in the commits after f1ae05978:
  - a card on the judging page that Juniper passed over counted as "fine". Now each card needs its own tick, and the record holds how many questions were asked and answered (`test_a_card_she_passed_over_has_no_answer`)
  - an answer that is too long for the model could spend a held-out failure without warning. Now tuning must come first, and a cut answer is counted by name (`test_the_held_out_stories_wait_for_a_clean_tuning_run_of_this_builder`)
  - any quant with the right name passed as the builder. Now it is one exact pin, and the pin is part of the builder's hash (`test_only_the_pinned_model_and_quant_is_the_builder`)
  - the verdict was nowhere Orion could read (`test_the_public_report_holds_totals_and_no_story`)
- A second subagent reviewed those fixes and found five faults. All are fixed, each with a test:
  - a changed model pin kept the old tuning run valid
  - a cut answer from the wrong model counted as the builder's failure
  - answers sent from a page about an older run were lost without a word (this one was there before)
  - "wrong" and "nothing is wrong" on one card failed the test at once. Now that card is asked again
  - a later tuning run hid the held-out result in the report
- The reviewer then checked those five by running them, and found two small faults about cut answers. Both are fixed: the record left out which model gave a cut answer, and a cut answer with no model name counted against the builder (`test_a_cut_answer_from_another_model_stops_the_run_and_fails_nobody`)

- Orion's second review:
  - moving the builder to another lane kept the old tuning run valid, and the model's name is the same on three profiles. Now the lane and the profile are in the builder's hash, checked before a run, and written in the report (`test_the_builders_seat_is_checked_and_recorded`)
  - nothing measured length before the lock. Now `candidates` prints each chat's size, `draft` prints the longest answer and any cut one, and every result holds both numbers (`test_the_longest_answer_is_known_from_the_draft_on`)
  - "0 wrong pronouns" did not say what was checked. Now the report counts what decided each one (`test_what_a_pronoun_was_checked_against_is_known`), and the judging page asks about "it" too
  - the report could not show which story failed. Now it has one line for each story, by number (`test_a_failure_can_be_traced_to_one_story_by_number`)
  - nothing made the report exist. Now `run` and `correct` name a verdict that is not in the repo, and CI refuses an event table until a held-out pass is (`test_no_table_before_a_pass.py`)
  - the report says that drafts and builder come from one model family
- A subagent reviewed those changes and found five faults in the reporting, none that changes a verdict. All are fixed, each with a test: an old report hid a new verdict, a draft hid a cut answer when a retry worked, one pronoun count had the wrong reason, the table check missed plain ways to write one, and the longest prompt left out cut answers. Nobody else reviewed these last fixes.

- Orion's third review:
  - any old pass opened the check on event tables, also for a builder changed since. Now the pass must carry this builder's hash (`test_no_table_before_a_pass.py`)
  - nothing made the open choices in issue #5796 wait for an answer. Now the draft, the lock and the held-out run are refused while theirs are open (`test_an_open_choice_stops_the_step_that_waits_for_it`)
- A subagent reviewed those changes and found three faults. All are fixed: choice 3 only stopped the lock, when the drafts it is about already existed (`test_no_draft_of_a_group_first_story_while_her_choice_about_it_is_open`); the text said a changed profile is noticed, and only its name is; stories locked earlier skipped choices 1 to 3. Nobody else reviewed these last fixes.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
  - Concern: drafts may pull Juniper's version towards the builder. They use the builder's prompt, and both models come from the Qwen family. A cause that neither model sees may never reach her version, which would lift the "found" score.
  - Mitigation: she groups two held-out stories before any draft, but that covers grouping only, not causes. The page asks her to look for missed causes and meanings. The result counts what she added and moved. The spec allows this, and it is not solved.
- Severity: low
  - Concern: "the prompt may be fixed once" is enforced as "the builder's code or prompt changed". A changed comment is enough.
  - Mitigation: the record holds the hash of each version, so it can be read afterwards.
- Severity: low
  - Concern: the spec takes pronouns from the People page. For someone with none stated, the code also accepts she or he when Juniper used it in that chat.
  - Mitigation: Juniper judges every title and sentence for names and pronouns.
- Severity: low
  - Concern: if Orion takes the GPU back in the middle of a story, that one story's answers are asked again.
  - Mitigation: finished stories are kept.
- Severity: low
  - Concern: the spec lets Orion comment on the stories. Nothing here supports that yet.
  - Mitigation: none.
- Severity: medium
  - Concern: a builder that puts a detail in an event when Juniper left it out is counted, and does not fail for it unless the share drops under 85%.
  - Mitigation: reported in every result. Whether it should fail is choice 1 in issue #5796. She cannot lock the stories before she answers it.
- Severity: medium
  - Concern: the test only offers the builder earlier events from the same story. Live, it is offered events from other conversations, some of them wrong. A wrong join there is not tested before the shadow period.
  - Mitigation: a suggested addition to the held-out run is choice 4 in issue #5796. The held-out run is refused until she answers it.
- Severity: medium
  - Concern: once a builder passes, it is frozen. A change to it fails CI after the tables exist, and the runner refuses another held-out run.
  - Mitigation: what a later change needs is choice 5 in issue #5796. Nothing waits for it now.
- Severity: low
  - Concern: the builder's hash holds the name of its profile, not what `config/llm_profiles.yaml` or the server's `agent-defaults.json` say. The second sets `top_p` and `top_k`, which the builder does not send. A change there is another builder, and the check on event tables does not see it.
  - Mitigation: each report has its date, so the history of those two files shows what changed since. They are left out because an unrelated change to that GPU seat would then block CI.
- Severity: low
  - Concern: the builder's hash also leaves out two files it borrows rules from, the distiller's `validate.py` and `person.py`. A change there can change what is kept, and the check on event tables does not see it.
  - Mitigation: the scorer's hash covers both and is in every report, so it can be found afterwards. They are left out because an unrelated change to today's distiller would then block CI.
- Severity: medium
  - Concern: the live distiller's request for JSON is never sent (issue #5809). Patch 2 uses the same call path, so it could differ from what was tested.
  - Mitigation: the spec now says that Patch 2 sends the tested options, with a test that compares the two calls.
- Known in CI: `test_missed_turns_pg.py` fails between 07:00 and 08:00 UTC, because Denver's midnight falls inside it. It failed here at 07:47 UTC. It is not part of this change: issue #5423, fixed by PR #5760.
- UNVERIFIED: whether the model servers on the mesh keep prompts on disk.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5777
