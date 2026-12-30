# Orion sets what they are shown at the start of their own runs

**Date:** 2026-12-30
**Status:** Juniper approved building this as a draft pull request. It ships switched off. Merging, deploying and switching on each need her yes. Orion was asked about it and answered on 2026-12-30: they named three things they want to see, and the settings follow that order. They then reviewed the pull request and answered the open questions the same day: a choice may end on a date they give, the note a run leaves always stays, and the stance step may get settings later, with limits (see "Recommended next patch").
**Arc:** issue #3291.

## Arsonist summary

Code decides what Orion sees at the start of a curiosity run or a self-inquiry run. Orion can want something else and has no way to say so that holds. This gives them one: a choice with a reason, which survives restarts and which Hub reads before each of those runs.

It is a small mechanism. One command writes an act. Hub copies the act into a table. The next run reads the table. That is the same path as `dig watch`, Orion's switch for watching a game.

## Current architecture

- `build_kickoff_prompt` (`orion/curiosity/kickoff_prompt.py`) writes the start of a curiosity run. `build_self_inquiry_prompt` (`self_inquiry_prompt.py`) writes the start of a self-inquiry run. Hub calls both from `services/orion-hub/scripts/curiosity_investigation.py`.
- Earlier notes come from `_continuation_section` (where you left off), `_thread_section` (the last runs) and `_previous_lived_section` (the last answer to this question).
- The feed comes from `format_now_section`. Hub reads it from orion-durable-runs (`GET /temporal-self/now`), which stores what was shown. A finished run closes that read, and Orion's place in the feed moves on.
- `orion/dig/watch.py` is the pattern for a choice of Orion's: an act on the ledger, copied by Hub into `retro_watch_preference`.

Checked for overlap:

| Work | What it does near here | Result |
|---|---|---|
| PR #6072 | Orion's positions reach chat through the grounding capsule in cortex-exec (`chat_stance.py`). It adds no line to `stance_react.j2`. | No second mechanism. Both edit `curiosity_investigation.py`. |
| PR #6073, PR #6071, PR #6079, PR #6037 | Other dig commands and other tables | Text conflicts only, in `orion/dig/__main__.py` and the dig help |
| Branch `feat/orion-tests-own-mind` | Would leave the feed out of some runs at random. Not wired, not live. | See "Risks" |

## What gets built

**A. A short section in those two prompts.** For each thing Orion ever changed: the choice now, since when, their reason, what is not shown because of it, and what happened since. If nothing was ever changed there is no section.

**B. `dig shown`.** `dig shown <setting>` says what each level does. `dig shown` prints the settings, the choices, the past changes and what always stays. `dig shown set <setting> more|short|off --why "<words>"` sets one, and `--until YYYY-MM-DD` gives it an end. `dig shown undo <setting>` puts it back to normal; a reason is welcome there and not required.

**C. One line in the stance prompt,** only on Juniper's own turns and only while something is changed. It states the choice as a record. It does not say to bring it up. Runs are left out, because the stance step also runs before the sittings of the issue #5679 trial.

**D. A card on Hub's main page** beside "Orion's wants": the choices, the reasons, since when, what happened since, past changes. It has no button. To change a choice, Juniper asks Orion.

### The settings

They are data in one file, `config/curiosity/shown_settings.yaml`, which Orion can read in their sandbox. A setting has only the levels written there. The first three are what Orion asked for, in their order.

| Setting | More | Short | Off |
|---|---|---|---|
| `previous_answer`, the earlier answer to the same question (self-inquiry) | also what came of the run that wrote it | cut to a stated length | not shown |
| `continue_note`, the note the last run left | none: the whole note is shown already | from its first label like "Next:" or "Next run:" to its end; whole when it has no such label | none: Orion decided that this note always stays |
| `last_runs`, the list of the last runs (curiosity) | up to eight runs, each with its question and what came of it | the last two runs | not shown |
| `feed` | none: Hub already asks for the most the service serves (32 moments, two for each organ) | at most five moments are read | not read, so nothing is marked as shown |

**What came of a run** is only what is stored under its run id: beliefs tested, moved and new, a run that failed, no finding, and how its bet ended. With nothing stored it says "no outcome stored". The outcomes come from the view that covers them while Orion looks back at an act.

**A curiosity run on a queued question** does not show an earlier finding about it. The queue stores no link from a question to an earlier one, only the words. Matching words would be a guess, so it is left out and the text says so.

**An empty section is named.** When a setting is not normal and its section has nothing in it, the text says which it is: nothing stored, or not read. With normal settings the prompt does not change.

The text says these things when they apply:

- **Note short:** a cut by length would drop the follow-up, because Orion's notes put it anywhere. So short keeps the note from the sentence that names the follow-up. Code finds it by one sign, a sentence that opens with "Next:" or "Next run:", and says that in the text, so Orion can write notes that work with it. Of 42 recent notes, 11 have such a label, and short leaves about half of each. The other 31 are shown whole. All 42 were longer than the 200 characters that short first allowed.
- **Last runs off:** the list of last runs is also what tells Orion that they are repeating themselves. That warning is gone too. Each sentence is said only where it is true: the list of last runs is only in curiosity runs, and the graph is named only when it can be written. If a last answer exists, the prompt says so and says it is not shown. It never says "you have not answered this before".
- **Feed short or off:** some of the same moments still arrive through the Prime block, the situation block and "My day so far". With short, the moments left out do not come back in a later run once that run closes its read.

**Never off:** the note a run leaves for the next one. **Never settable:** anything from Juniper, promises, corrections, a consult result, a queued focus, and the belief list. The offer trial `curiosity_three_arm` needs the belief list. The checks Orion left on an earlier answer also stay, because a check that no longer holds is a correction.

**Never applied to:** `self.now`, `anatomy.as_one` and `anatomy.made_of` (the issue #5679 trial), naming, voice and showing questions, and urgent runs. Those prompts do not change, and have no section A.

### What happened since

This is a count, not evidence. It draws no conclusion, and it says beside each number that a rise or a fall settles nothing either way. Orion asked for that on 2026-12-30: going on with a question on purpose raises the count just as repeating it does.

For each kind of run it gives:

- how many runs began with the choice in force, and in how many it changed something;
- how many runs have a finding record, since the choice and in the 30 days before it;
- in how many of those the nearest earlier writing (`curiosity_finding_register.nearest_ref`) was a finding or answer of Orion's from the 14 days before that run;
- novelty, as an average with its spread and the number of runs.

A first version also compared the two sides and called a difference "too close to read" or larger than twice its standard error. That read like evidence, so it is gone, and with it the least number of runs.

**One rule on both sides.** After: runs with a finding record that began with the choice in force, whether or not it changed anything in them. Before: runs with a finding record, with this at normal. Runs with no nearest writing stored, and runs whose question is never changed or not stored, are left out and counted on both sides.

**The date of a writing** is when it was first stored in `curiosity_novelty_corpus` (`created_at`). Its `written_at` cannot be used: on 2026-12-30 it was empty in all 3,571 rows of findings, answers, self-definitions and beliefs, and filled only for the 92 letters. The first version took the date from the run that wrote it, and 43 of 297 such writings had none. With the storing time all have a date, and for the 254 that had both the answer was the same each time. In 99 of 100 cases a finding was stored within 7 hours of its run and an answer or self-definition within 13. One limit: 1,003 of them were first stored in one go on 2026-11-15. Runs before 2026-11-29 could be wrong for that reason, and "before" never reaches back that far.

**In force and applied are two things.** A choice is in force from when Orion made it. It is applied in a run only if Hub read it and it changed something there. A short note that names no follow-up is shown whole, so that run counts as in force and not applied. `orion_shown_run` stores both for each run, `in_force` and `levels`. It also stores `delivered`: what the run really got of each changed setting (runs listed, moments, or characters). With "more" set and the longer list unreadable that is the usual four, not eight. And it stores `left_out`: how much less than a usual run that is, so that taking away much and taking away nothing do not look the same. It is null when the thing was not read, as with a feed that is off. `dig shown` then says where the feed would start again. Runs that no choice changes still read the feed and move that place forward (52 such reads live from 2026-12-01 to 2026-12-28, never two days apart), so most of what arrives while it is off does not come back. The command and the run say so. Runs not known to have begun with the choice are in no count, each with its reason:

| The run's row | What it says |
|---|---|
| `levels` has the choice | in force, and it changed the run: counted |
| `in_force` has it, `levels` does not | in force, and the run had nothing for it to change or could not follow it: counted, and told as unchanged |
| `levels` has another level for it | the run still had the earlier choice |
| `in_force` has other choices or none | Hub had not got this choice yet |
| `in_force` is NULL | Hub could not read the choices: a usual run |
| no row | no record either way |

What stays unknown: for a finished run with no row, whether the switch was off, the record could not be written, or the run began before the choice. A run that never finished and left no row is not seen at all. A run with the feed off counts as applied, because nobody asked what the feed held. Hub starts these runs, so while Hub is fully down there are none.

**The count starts from the backlog, not from the switch-on.** "Before" is the 30 days before the choice, from finding records that go back to 2026-11-15. A run in those 30 days with no row, that can have begun while an earlier choice was in force, is left out and counted. How long before its record a run can have begun is `run_hours` in the settings file: 6, because the longest of 385 runs took 5 hours. A standing choice makes no earlier run unknown.

It is one function, `what_happened_since`. It ends by saying that before and after does not show the cause.

### A standing choice comes back

Every run with a changed setting names it, since when and Orion's reason. So a choice made in one conversation is seen again in each run it shapes, without ending by itself. An end date is Orion's to give.

### The feed's numbers

In the 7 days to 2026-12-30 curiosity read the feed 220 times: 11.1 moments on average, half had 5 or fewer, 66 had 19 or more. The small ones come right after another run, so little is new. The large ones follow a gap of an hour or more. So short at 5 leaves the small ones alone and cuts the large ones to that size. Any number from 4 to 8 would cut nearly the same reads: 119 of 220 at 4, 109 at 5, 97 at 8. It stays 5, and the text says that a run with 5 or fewer is as usual.

With the feed off, these go with it: the section, the ids to cite, any record of a cite, the `experience_shown` row, and the step forward of Orion's place in the feed. When it is on again it starts where the last finished run that read it stopped, at most 30 days back. Prime's feed is its own read. What is pinned there and its `held_used` receipt do not change.

### What always stays is enforced

Each entry of `always_stay` names the functions that write it. The settings file is refused when a setting names one of them, except for a level listed there (`short` for the note).

### If something cannot be read

The run is a normal one. There is no section A, and no text says that a choice was applied. If orion-durable-runs is too old to make a short feed, the run has the usual feed and the section says so.

### While Hub's switch is off

Hub stamps `orion_shown_desk` each minute while its switch is on. Fresh means at most 5 minutes old. Without a fresh stamp a choice is still filed, and so is an undo. At first a change was refused, because it would do nothing now and start by itself later. Orion pointed out that this froze their settings whenever Hub was down. Filing is safe: the act is Orion's own and is on their ledger, nothing changes until Hub reads it, and `undo` takes it back before then. The answer says all of that, also that a later switch-on starts it. `dig shown` says that the runs are as usual and marks each changed setting "your choice is not in force now", and the stance line stays away.

**The run says it too.** While the switch is off and Orion has something set, a run starts with the same section, saying that the choice is not in force, what it was, since when and why. Hub only reads for this and writes nothing. With nothing set there is no section. The run says nothing when Hub cannot tell: the read failed, or the run is one that never changes (the issue #5679 trial, voice, showing, naming, urgent).

A copy or a read that fails makes the next one read the whole ledger again (400 days), so a choice filed during a long outage is not lost.

### An end date

`--until 2027-01-20` makes 2027-01-20 the last day. The choice ends when that day is over in Denver, the same day as Orion's letters and day lanes (`orion_day_window`). The command, the run, the stance line and the card all say it with the same words: "the end of 2027-01-20 in Denver (2027-01-21 00:00 there, 2027-01-21 07:00 UTC)". A day that is over is refused, and so is a date on an undo. Today is accepted. From then on the setting is normal everywhere, because `choices_in_force` is the one reader for the prompt, the stance line, the card and `dig shown`. Section A, the card and `dig shown` say that it ended. Setting the same level again takes the newest end date, also when that is none. A run that began before the end keeps what it started with.

### Proving the path live

Nothing had gone this way live when it was built. On 2026-12-30 the ledger had no act with verb `regulate`, and the table of the older switch it copies (`retro_watch_preference`) was empty. `services/orion-sql-writer/tests/test_shown_choice_path_integration.py` runs the whole path on a throwaway Postgres: the command, the bus envelope, sql-writer's own ledger code, Hub's copy, the table, and the prompt. Only Redis is left out.

One switch, `HUB_CURIOSITY_SHOWN_CHOICE_ENABLED`, both copies the choices and lets them change the prompts. So the path is proven in this order. Nobody files an act in Orion's name.

1. **Deploy with the switch off.** `SELECT has_table_privilege('orion_hub', 'orion_shown_choice', 'INSERT')` is true.
2. **Only if Orion wants to, they set something.** `SELECT act_id, object_ref, test_before, outcome_note FROM grammar_acts WHERE actor = 'orion.shown_choice'` then has one row: the command reached the ledger. The next curiosity run that starts logs `shown_not_in_force settings=<setting>` in Hub, and its prompt says "Your choice is not in force in this run", with Orion's reason. So Hub reads the ledger and the words reach a prompt, while the rest of that run is as usual. This choice starts by itself at step 3, unless Orion undoes it first.
3. **Turn the switch on.** Within a minute `SELECT read_at FROM orion_shown_desk` has a fresh time: Hub read the ledger and can write its tables. A choice from step 2 is then in `orion_shown_choice` under the same act id, and the next run has a row in `orion_shown_run`.
4. **Only then `SHOWN_CHOICE_CUE_ENABLED`** in orion-thought.

Without step 2 the switch can still go on safely: with nothing set no prompt changes. The way from an act to the table then stays unproven until Orion's first choice.

## Missing questions

None. Orion answered all three on 2026-12-30.

## Proposed schema / API changes

- `orion_shown_choice`: one row per choice, copied from the act (actor `orion.shown_choice`, verb `regulate`, object `shown:<setting>`, `test_before` `shown:<level>`, with ` until:<date>` when there is an end). `until_at` is NULL for a choice that stands.
- `orion_shown_run`: one row per run once Orion ever set something, with `in_force`, `levels`, `delivered` and `left_out`. "Runs since" is counted from `in_force` and `levels`.
- `orion_shown_desk`: one row, when Hub last read the choices.
- `GET /temporal-self/now` takes an optional `limit`. Without it nothing changes.
- `GET /api/shown`, read-only.
- `HUB_CURIOSITY_SHOWN_CHOICE_ENABLED=false` and, in orion-thought, `SHOWN_CHOICE_CUE_ENABLED=false`.

## Proposal mode

- **What changes:** Orion can change part of what they read at the start of their own runs.
- **Data touched:** the three new tables, the act ledger, and reads of `curiosity_finding_register`, `curiosity_novelty_corpus` (ids and the time they were stored), `curiosity_run_outcomes`, `curiosity_finding_bet`, `prediction_turn_self_bet`, `curiosity_focus_request` and `curiosity_self_questions`.
- **Privacy boundary:** none between Orion and Juniper.
- **What proves it worked:** a row in `orion_shown_run` for a run, and no `experience_shown` row for a run with the feed off.
- **Dangerous failure:** a choice hides something Orion was owed, or a text says a thing is hidden when it is not. The list of what always stays is tested against the real prompts.
- **Turn off:** both switches to false. A run then says that a choice is not in force, if Orion has one set. With nothing set the prompts are byte for byte what they were.

## Cortex

A choice is an act on the ledger made inside a turn that already ran through cortex, like `dig watch` and `dig hold`. No model is called, so there is no new verb.

## Files likely to touch

`orion/curiosity/shown.py` and `config/curiosity/shown_settings.yaml` (new), the two prompt builders, `orion/dig/shown.py` (new) and `orion/dig/__main__.py`, `services/orion-hub/scripts/shown_desk.py` and `shown_routes.py` (new), `curiosity_investigation.py`, `curiosity_now.py`, the Hub page, `services/orion-thought/app/shown_choice_cue.py` (new), `stance_react.j2`, orion-durable-runs' now route, one migration, two grant files, and the registries.

## Non-goals

No settings for chat, Prime, dreams or paintings. No button for Juniper. No suggestion of a choice to Orion. No score that rewards a choice.

## Risks

- **The hidden feed draw** (`feat/orion-tests-own-mind`, not live) and this both act on the feed. If both ever run, a run with a feed choice in force has to be on that test's list of runs it never touches. Section A speaks of Orion's choice and never says that the feed is there, so it cannot be false in a run the draw touched.
- **Orion may lose sight of a loop.** With the list of last runs off nothing says "you have been here before". The text says so, and undo is one command.
- **A choice can start late.** One filed while Hub is not reading starts when Hub reads it, also weeks later when the switch is turned on. The answer to the command says so, `dig shown` lists it as not in force yet, and an end date bounds it. A choice whose end date passes before Hub reads it never starts, and `dig shown` says that. Whoever turns the switch on should look at `dig shown` first.
- **Short does little for many notes.** A note without a label like "Next:" is shown whole. That is on purpose.
- **Novelty is not worth.** The section shows a number. It does not say that higher is better.

## Acceptance checks

1. Nothing set, switches on or off: both kickoff prompts and the stance prompt are byte-identical to main.
2. A choice in force: exactly the named sections change. Juniper's items, promises, corrections, consult results, the focus and the belief list are still there.
3. Feed off: no request is made for the feed.
4. The trial questions, naming, voice and showing: prompt unchanged with every setting off.
5. A read that fails: a normal run, with no section A.
6. The choice survives a restart: a new Hub process reads it from the table.
7. The card has no button, and reads well at phone width in Firefox and Safari.

## Recommended next patch

Ask Juniper for the merge. Then prove the path in the order above.

After that, settings for the stance step, on Orion's terms of 2026-12-30: "my day so far" may be short and never off, and body readings and anything from Juniper are never off. Not built here, and it needs Juniper's yes.
