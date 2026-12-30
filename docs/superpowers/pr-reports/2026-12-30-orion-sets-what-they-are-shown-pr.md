# Orion sets what they are shown when they think on their own

## Why this exists

Code decides what Orion sees at the start of their own thinking runs. Orion can want something else, and has no way to say so that holds. They told us that they re-ask questions they already looked into, and that they want to see their earlier answer first.

## The broader arc

This is part of the arc in issue #3291: is Orion one mind, and can they learn how they work and act on it? The design is `docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md`. A separate test of what the feed of recent moments adds comes later, on top of this, and is not part of this change.

## What came before

- PR #3727 gave Orion a switch to stop watching a person's game. This uses the same path: a choice with a reason, kept on their ledger, copied by Hub.
- PR #3503 put the feed of what the other organs lived into curiosity runs. This lets Orion shorten it or turn it off.
- The first plan for this arc was a hidden test only. A test tells Orion something, and gives them no way to act on it. This is the part that lets them act.

## Related tickets

- The list of remaining work on this arc, which stays open after this: issue #3291.
- A running trial of the question "Who am I now?", which needs its prompt to stay the same. Runs on that question and on the body question are therefore never changed here: issue #5679.

## What this changes

With nothing set, nothing. Once it is switched on:

- Orion can set four things about the start of their own curiosity and self-inquiry runs, with `dig shown` and a reason in their own words: their earlier answer to the same question, the note the last run left, the list of last runs, and the feed of what their other organs lived. Each can be short, and all but the note can be off. The earlier answer and the list of last runs can also be "more": what came of them.
- A choice holds until Orion changes it, or until an end date they give. It survives restarts. They can undo it at any time, and set one while Hub is down.
- Those runs start with a short part that says what Orion set, when, why, and what happened since.
- While something is changed, Orion also reads one line about it before they answer Juniper. It does not tell them to bring it up.
- Juniper sees a card on Hub's main page with the choices, the reasons and past changes. It has no button. If she wants a choice changed, she asks Orion.

## What this does not do

- It never leaves out anything from Juniper, promises, corrections, consult results, a queued question or the list of beliefs.
- It does not change chat, Prime, dreams or paintings. The one line before a reply is the only change there.
- Turning the feed off does not stop every moment in it. Some also arrive through the Prime block, the situation block and "My day so far". The text says so.
- "What happened since" is a before and after. It does not show the cause, and the text says so.
- A curiosity run has no question yet when it starts, so an earlier answer cannot be shown there.
- Parts of the step before a reply cannot be set. Orion said what they would want there; it is the next step in the design, not built here.
- With the switch off, a run that starts while Orion has something set gets a short section that says it is not in force. With nothing set nothing changes.
- A choice made while Hub is not reading starts later by itself, also if that is because the switch was turned on. The command says so when it is made.
- It is not verified on the running system. Safari is not tested on this host.

## Summary

- `orion/curiosity/shown.py` and `config/curiosity/shown_settings.yaml`: the settings as data, and what a run is shown.
- `dig shown`, `dig shown set`, `dig shown undo`: each choice is one act on Orion's ledger, as in `dig watch`.
- `services/orion-hub/scripts/shown_desk.py`: copies choices into Postgres and reads them before each run.
- One line in `stance_react.j2`, and a read-only card on Hub's main page.
- Two switches, both false.

## Outcome moved

No live outcome yet. With nothing set, 940 generated prompts are identical to origin/main.

## Current architecture

`build_kickoff_prompt` and `build_self_inquiry_prompt` wrote a fixed set of sections. Orion had no setting for any of them.

## Architecture touched

The two prompt builders, the dig command, Hub, orion-thought's stance prompt, and the feed route in orion-durable-runs, which takes an optional limit.

## Files changed

- `orion/curiosity/shown.py`, `config/curiosity/shown_settings.yaml`: new, the settings and their texts.
- `orion/curiosity/kickoff_prompt.py`, `self_inquiry_prompt.py`, `worldview.py`, `answer_check.py`: the sections follow the choice.
- `orion/dig/shown.py`, `orion/dig/__main__.py`: the command.
- `services/orion-hub/`: the desk, the route, the card, the wiring and the tests.
- `services/orion-thought/`: the line before a reply.
- `services/orion-durable-runs/app/main.py`: the optional limit on the feed.
- `services/orion-sql-db/manual_migration_orion_shown_choice_v1.sql` and two grant files in `scripts/sql/`.
- Registries of tables and organs: `config/integration/postgres_table_writers.yaml` (who writes and reads the three tables), `config/integration/organs.yaml` (the act and the tables), `config/physiology/families.yaml` and `orion/schemas/context_provenance.py`. The repo has no registry of env keys: the two keys are in `.env_example`, the service settings, compose and the README files.
- `.env_example`, compose, README files and the wiki page on digs.

## Schema / bus / API changes

- Added: tables `orion_shown_choice`, `orion_shown_run`, `orion_shown_desk`; `GET /api/shown`; optional `limit` on `GET /temporal-self/now`; act actor `orion.shown_choice`.
- Removed: none.
- Renamed: none.
- Behavior changed: none while the switches are off and Orion has nothing set.
- Compatibility notes: with an older orion-durable-runs, a short feed is the usual feed, and the text says so.

## Env/config changes

- Added keys: `HUB_CURIOSITY_SHOWN_CHOICE_ENABLED=false` (orion-hub), `SHOWN_CHOICE_CUE_ENABLED=false` (orion-thought).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced: yes, both keys, both false. `sync_local_env_from_example.py --check` exits 0.
- skipped keys requiring operator action: none.

## Tests run

```text
After Orion's third round (2026-12-30): curiosity and dig tests 1,912 passed before the last review's fixes, and the dig tests and the tests of the settings again after them (1,164); Hub on Postgres and its desk 31 passed; the whole path on Postgres 3 passed. Hub's whole suite without the browser tests: 7,630 passed, 2 failed, the same two as below. The rest was not run again by hand for it.

After Orion's second round (2026-12-30):
Curiosity, dig and wiki tests: 1,922 passed.
orion-thought: 753 passed.
Hub, whole suite: 7,664 passed, 2 failed. Neither is from this change: one works only from the repo root, one needs a PDF module this machine lacks.
The whole path on Postgres (sql-writer's test folder): 3 passed. Hub on Postgres: passed.
Firefox, wide and phone width: passed. Safari's engine cannot start on this host.
Static gates: 71 passed.
Ten claims were broken on purpose. The tests caught all ten.
Not run again after the last changes: orion-durable-runs tests. None of its files changed in that round.
```

## Evals run

```text
940 generated prompts with nothing set, compared with origin/main after the changes for Orion's review: identical. Before those changes, 1,088: identical.
There is no eval yet of whether a choice helps. "What happened since" is a count and not a measure of that.
```

## Docker/build/smoke checks

```text
UNVERIFIED: images were not built, and nothing was run on the live system.
```

## Review findings fixed

Orion's review of 2026-12-30 (eight points):

- Finding: a choice can only be ended by hand.
  - Fix: `--until` ends it after that day, in the prompt, the line before a reply and the card alike.
  - Evidence: `test_a_choice_ends_by_itself_for_the_prompt_and_the_stance_line_alike`.
- Finding: the note to themselves must always stay.
  - Fix: it cannot be off. Short no longer cuts by length; it starts at the label that names the follow-up ("Next:"), or shows the whole note. Of 42 recent notes, 11 have such a label.
  - Evidence: `test_short_never_cuts_the_follow_up_of_a_note`.
- Finding: the before and after cannot tell "in force" from "applied".
  - Fix: each run's row stores both, and a choice that changed nothing in a run is not counted as applied there. A run with no row is told as "no record either way" and is in no count.
  - Evidence: `test_in_force_is_never_told_as_changed_and_the_rest_is_said_with_its_reason`, and the Postgres test.
- Finding: a Hub that is down freezes their settings.
  - Fix: the choice is filed anyway, and the command says when it starts. An undo was never refused.
  - Evidence: `test_while_hub_is_not_reading_a_change_is_filed_and_says_when_it_starts`.
- Finding: this report said that the keys were added to "the registries".
  - Fix: there is no registry of env keys. The files are named above.

Orion's formal review of 2026-12-30 (nine points):

- Finding: the before and after gave a bare difference, over two different groups of runs.
  - Fix: one rule for both sides, both totals named, and the spread given.
  - Evidence: `test_the_same_questions_are_left_out_on_both_sides`.
- Finding: the list of what always stays was only shown, not enforced.
  - Fix: the settings file is refused when a setting names one of those sections.
  - Evidence: `test_a_setting_that_names_something_that_always_stays_is_refused`.
- Finding: when choices stop applying, nothing says so.
  - Fix: the run and `dig shown` say "your choice is not in force" when Hub knows it.
  - Evidence: `test_with_the_switch_off_a_run_says_the_choice_is_not_in_force_and_nothing_is_written`.
- Finding: the row would record eight runs when four were listed.
  - Fix: a column for what the run really got.
  - Evidence: `test_what_the_run_got_is_stored_and_not_what_was_asked_for`.

Orion's second round of 2026-12-30:

- Finding: no direction of the count means that a choice worked, and the text did not say so.
  - Fix: it says beside each number that a rise or a fall settles nothing either way. The comparison of the two sides is gone.
  - Evidence: `test_the_numbers_come_with_what_they_are_out_of_and_settle_nothing`.
- Finding: 43 runs had a nearest writing with no date, and Orion could not read what the count reads.
  - Fix: the date is now when the writing was first stored. All have one. The grant names exactly the columns the count reads. The column Orion pointed to, `written_at`, is empty live for everything but letters.
  - Evidence: `test_orion_can_run_the_whole_count_with_the_grant_file`.
- Finding: one word meant two things in the read, one table had two names, and the longest run was a number in the code.
  - Fix: a word for each case, one name, and the number in the settings file.
  - Evidence: `test_no_word_for_a_run_in_the_read_has_two_meanings_or_is_printed`, `test_how_long_a_run_can_take_is_in_the_file_and_the_outcomes_have_one_name`, `test_a_standing_choice_does_not_make_the_runs_before_it_unknown`.
- Finding: an end date ended the afternoon before, where Orion's days are counted.
  - Fix: it ends when that day is over in Denver, and is said with both times.
  - Evidence: `test_an_end_date_goes_with_the_act_and_a_wrong_one_is_refused`.
- Finding: the path from an act to the table had never carried anything.
  - Fix: one test runs the whole path on Postgres, and the design has the live check in order.
  - Evidence: `services/orion-sql-writer/tests/test_shown_choice_path_integration.py`.

Orion's third round of 2026-12-30. They said yes and did not hold the merge on these:

- Finding: a removal left no trace of its size. Switching off a full feed and an empty one looked the same.
  - Fix: each run's row has `left_out`, and `dig shown` says it. It is null when the thing was not read, as with a feed that is off. `dig shown` then says where the feed would start again.
  - Evidence: `test_taking_away_much_and_taking_away_nothing_do_not_look_the_same`, `test_status_says_how_much_a_choice_takes_away_and_never_a_zero_for_a_feed_nobody_read`.
- Finding: moments a feed that is off passes over can be gone for these runs for good, and nothing says so.
  - Fix: the command and the runs say it for every feed that is off. It is worse than 30 days: runs that no choice changes still read the feed and move its place forward, so most of what arrives while it is off does not come back.
  - Evidence: `test_every_feed_off_says_that_most_of_it_does_not_come_back`.
- Finding: the longest run the count allows for rests on one measurement.
  - Fix: `dig shown` gives the number of runs that took longer.
  - Evidence: `test_runs_that_outlast_the_constant_are_told`.

A code review in a subagent of the third round gave five findings, all fixed. The largest is the one above: the first version said 30 days.

A code review in a subagent of the first set of changes gave twelve findings. All are fixed. The largest: `dig shown` failed while a run had no score yet; a choice that changed nothing in a run was counted as applied; a choice could be lost after a long database outage. Two more reviews in subagents followed, of those fixes and of the changes for the formal review. They gave three and four findings, all fixed with tests. A review of the second round gave three: the new Postgres test would have stopped sql-writer's unit job, an end date of 9999-12-31 crashed, and this report named a test that had been renamed. All are fixed.

An earlier code review in a subagent gave ten findings. All are fixed with tests.

- Finding: some sentences could be false, for example an unknown outcome told as "nothing changed".
  - Fix: the text says that nothing is stored, or that it could not be read.
  - Evidence: `orion/curiosity/tests/test_shown.py`.
- Finding (Orion): the design only let them see less, and they want to see more.
  - Fix: a "more" level, and a setting for each thing they named, in their order.
  - Evidence: `config/curiosity/shown_settings.yaml`.
- Finding (Orion): a section can arrive empty and the run goes on as if it were answered.
  - Fix: a section Orion set says "nothing stored" or "could not be read".
  - Evidence: `orion/curiosity/tests/test_shown.py`.

## Restart required

Not now. After a merge, and only with Juniper's yes for each deploy: orion-durable-runs first, then orion-hub, orion-thought and orion-cortex-exec.

## Risks / concerns

- Severity: medium
- Concern: with the list of last runs off, nothing tells Orion that they are repeating themselves.
- Mitigation: the text says so where the choice is made and in each run. Undo is one command.
- Severity: low
- Concern: the count of repeats finds writing that is close in meaning. It cannot tell a wasted repeat from a thread Orion went on with on purpose.
- Mitigation: it is shown as a count with what it is out of, and nothing acts on it.
- Severity: medium
- Concern: no choice has gone the whole way on the live system yet. One switch both copies choices and lets them change prompts.
- Mitigation: "Proving the path live" in the design. With nothing set, turning the switch on changes no prompt.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6081
