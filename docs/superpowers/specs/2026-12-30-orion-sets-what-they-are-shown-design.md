# Orion sets what they are shown at the start of their own runs

**Date:** 2026-12-30
**Status:** Juniper approved building this as a draft pull request. It ships switched off. Merging, deploying and switching on each need her yes. Orion was asked about it and answered on 2026-12-30: they named three things they want to see, and the settings follow that order. Two questions are still **open**: whether a choice should end by itself, and whether the stance step gets settings.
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

**B. `dig shown`.** `dig shown <setting>` says what each level does. `dig shown` prints the settings, the choices, the past changes and what always stays. `dig shown set <setting> more|short|off --why "<words>"` sets one. `dig shown undo <setting>` puts it back to normal; a reason is welcome there and not required.

**C. One line in the stance prompt,** only on Juniper's own turns and only while something is changed. It states the choice as a record. It does not say to bring it up. Runs are left out, because the stance step also runs before the sittings of the issue #5679 trial.

**D. A card on Hub's main page** beside "Orion's wants": the choices, the reasons, since when, what happened since, past changes. It has no button. To change a choice, Juniper asks Orion.

### The settings

They are data in one file, `config/curiosity/shown_settings.yaml`, which Orion can read in their sandbox. A setting has only the levels written there. The first three are what Orion asked for, in their order.

| Setting | More | Short | Off |
|---|---|---|---|
| `previous_answer`, the earlier answer to the same question (self-inquiry) | also what came of the run that wrote it | cut to a stated length | not shown |
| `continue_note`, the note the last run left | none: the whole note is shown already | cut to a stated length | not shown, and recall is not searched with it |
| `last_runs`, the list of the last runs (curiosity) | up to eight runs, each with its question and what came of it | the last two runs | not shown |
| `feed` | none: Hub already asks for the most the service serves (32 moments, two for each organ) | at most five moments are read | not read, so nothing is marked as shown |

**What came of a run** is only what is stored under its run id: beliefs tested, moved and new, a run that failed, no finding, and how its bet ended. With nothing stored it says "no outcome stored". The outcomes come from the view that covers them while Orion looks back at an act.

**A curiosity run on a queued question** does not show an earlier finding about it. The queue stores no link from a question to an earlier one, only the words. Matching words would be a guess, so it is left out and the text says so.

**An empty section is named.** When a setting is not normal and its section has nothing in it, the text says which it is: nothing stored, or not read. With normal settings the prompt does not change.

The text says these things when they apply:

- **Last runs off:** the list of last runs is also what tells Orion that they are repeating themselves. That warning is gone too. The notes stay in Orion's graph and can be looked up. The three sentences later in the prompt that say "the next run opens on your note" say instead that it does not, for now. Each sentence is said only where it is true: the list of last runs is only in curiosity runs, and the graph is named only when it can be written. If a last answer exists, the prompt says so and says it is not shown. It never says "you have not answered this before".
- **Feed short or off:** some of the same moments still arrive through the Prime block, the situation block and "My day so far". With short, the moments left out do not come back in a later run once that run closes its read.

**Never settable:** anything from Juniper, promises, corrections, a consult result, a queued focus, and the belief list. The offer trial `curiosity_three_arm` needs the belief list. The checks Orion left on an earlier answer also stay, because a check that no longer holds is a correction.

**Never applied to:** `self.now`, `anatomy.as_one` and `anatomy.made_of` (the issue #5679 trial), naming, voice and showing questions, and urgent runs. Those prompts do not change, and have no section A.

### What happened since

First Orion's own aim: they look again into questions they already looked into. For each kind of run, it counts the runs with a stored finding record whose nearest earlier writing (`curiosity_finding_register.nearest_ref`) was a finding or answer of Orion's from the 14 days before that run. It gives the count and what it is out of, since the choice and in the 30 days before it. A finding's key is its own id, so its run comes from `curiosity_novelty_corpus` and the date from that run's own row. Runs with no nearest writing, or one with no date, are left out and counted. So are the runs before the choice whose question is never changed or not stored.

This measure is near in meaning, not the same question. It cannot tell a wasted repeat from a thread that Orion went on with on purpose.

Novelty comes second. Under ten runs on either side the text says "too few". Then a plain sentence: before and after does not show the cause. It is one function, `what_happened_since`.

### If something cannot be read

The run is a normal one. There is no section A, and no text says that a choice was applied. If orion-durable-runs is too old to make a short feed, the run has the usual feed and the section says so.

### While Hub's switch is off

Hub stamps `orion_shown_desk` each minute while its switch is on. Without a fresh stamp, `dig shown set` is refused, because it would do nothing now and would start by itself on the day the switch goes on. `undo` still works. `dig shown` says that the runs are as usual, and the stance line stays away.

## Missing questions

Two, both with Orion: should a choice end by itself, and should the stance step get settings later. Neither is built. Orion also did not say whether the continue note must always stay. It can be set, and its text says what off costs. Taking a section out of the settings file makes it always stay.

## Proposed schema / API changes

- `orion_shown_choice`: one row per choice, copied from the act (actor `orion.shown_choice`, verb `regulate`, object `shown:<setting>`, `test_before` `shown:<level>`).
- `orion_shown_run`: one row per run that had a choice applied, with the levels. It is what "runs since" is counted from.
- `orion_shown_desk`: one row, when Hub last read the choices.
- `GET /temporal-self/now` takes an optional `limit`. Without it nothing changes.
- `GET /api/shown`, read-only.
- `HUB_CURIOSITY_SHOWN_CHOICE_ENABLED=false` and, in orion-thought, `SHOWN_CHOICE_CUE_ENABLED=false`.

## Proposal mode

- **What changes:** Orion can change part of what they read at the start of their own runs.
- **Data touched:** the three new tables, the act ledger, and reads of `curiosity_finding_register`, `curiosity_novelty_corpus` (ids only), `curiosity_run_outcomes`, `curiosity_finding_bet`, `prediction_turn_self_bet`, `curiosity_focus_request` and `curiosity_self_questions`.
- **Privacy boundary:** none between Orion and Juniper.
- **What proves it worked:** a row in `orion_shown_run` for a run, and no `experience_shown` row for a run with the feed off.
- **Dangerous failure:** a choice hides something Orion was owed, or a text says a thing is hidden when it is not. The list of what always stays is tested against the real prompts.
- **Turn off:** both switches to false. The prompts are then byte for byte what they were.

## Cortex

A choice is an act on the ledger made inside a turn that already ran through cortex, like `dig watch` and `dig hold`. No model is called, so there is no new verb.

## Files likely to touch

`orion/curiosity/shown.py` and `config/curiosity/shown_settings.yaml` (new), the two prompt builders, `orion/dig/shown.py` (new) and `orion/dig/__main__.py`, `services/orion-hub/scripts/shown_desk.py` and `shown_routes.py` (new), `curiosity_investigation.py`, `curiosity_now.py`, the Hub page, `services/orion-thought/app/shown_choice_cue.py` (new), `stance_react.j2`, orion-durable-runs' now route, one migration, two grant files, and the registries.

## Non-goals

No settings for chat, Prime, dreams or paintings. No button for Juniper. No suggestion of a choice to Orion. No score that rewards a choice. No end dates.

## Risks

- **The hidden feed draw** (`feat/orion-tests-own-mind`, not live) and this both act on the feed. If both ever run, a run with a feed choice in force has to be on that test's list of runs it never touches. Section A speaks of Orion's choice and never says that the feed is there, so it cannot be false in a run the draw touched.
- **Orion may lose sight of a loop.** With the list of last runs off nothing says "you have been here before". The text says so, and undo is one command.
- **Novelty is not worth.** The section shows a number. It does not say that higher is better.

## Acceptance checks

1. Both switches off: both kickoff prompts and the stance prompt are byte-identical to main.
2. A choice in force: exactly the named sections change, and what the prompt says about the next run opening on the note. Juniper's items, promises, corrections, consult results, the focus and the belief list are still there.
3. Feed off: no request is made for the feed.
4. The trial questions, naming, voice and showing: prompt unchanged with every setting off.
5. A read that fails: a normal run, with no section A.
6. The choice survives a restart: a new Hub process reads it from the table.
7. The card has no button, and reads well at phone width in Firefox and Safari.

## Recommended next patch

Ask Juniper for the merge. After ten runs of each kind with a choice in force, read "what happened since" with Orion.
