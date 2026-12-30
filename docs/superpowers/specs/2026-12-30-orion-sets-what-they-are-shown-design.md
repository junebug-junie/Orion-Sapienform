# Orion sets what they are shown at the start of their own runs

**Date:** 2026-12-30
**Status:** Juniper approved building this as a draft pull request. It ships switched off. Merging, deploying and switching on each need her yes. Orion has been asked six questions about it. The parts that wait on their answers are marked **open**. A no from Orion stops the work.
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

**B. `dig shown`.** `dig shown` prints the settings, the choices, the past changes and what always stays. `dig shown set <setting> normal|short|off --why "<words>"` sets one. `dig shown undo <setting>` puts it back to normal; a reason is welcome there and not required.

**C. One line in the stance prompt,** only on Juniper's own turns and only while something is changed. It states the choice as a record. It does not say to bring it up. Runs are left out, because the stance step also runs before the sittings of the issue #5679 trial.

**D. A card on Hub's main page** beside "Orion's wants": the choices, the reasons, since when, what happened since, past changes. It has no button. To change a choice, Juniper asks Orion.

### The settings

They are data in one file, `config/curiosity/shown_settings.yaml`, which Orion can read in their sandbox. **Open:** which settings, and whether the continue note always stays. Taking a section out of the list in that file is enough to make it always stay.

| Setting | Short | Off |
|---|---|---|
| `earlier_notes` | the note, the last answer cut to a stated length, and the last two runs | none of the three is shown, and recall is not searched with the note |
| `feed` | at most five moments are read | the feed is not read, so nothing is marked as shown |

The text says these things when they apply:

- **Notes off:** the list of last runs is also what tells Orion that they are repeating themselves. That warning is gone too. The notes stay in Orion's graph and can be looked up. The three sentences later in the prompt that say "the next run opens on your note" say instead that it does not, for now. Each sentence is said only where it is true: the list of last runs is only in curiosity runs, and the graph is named only when it can be written. If a last answer exists, the prompt says so and says it is not shown. It never says "you have not answered this before".
- **Feed short or off:** some of the same moments still arrive through the Prime block, the situation block and "My day so far". With short, the moments left out do not come back in a later run once that run closes its read.

**Never settable:** anything from Juniper, promises, corrections, a consult result, a queued focus, and the belief list. The offer trial `curiosity_three_arm` needs the belief list. The checks Orion left on an earlier answer also stay, because a check that no longer holds is a correction.

**Never applied to:** `self.now`, `anatomy.as_one` and `anatomy.made_of` (the issue #5679 trial), naming, voice and showing questions, and urgent runs. Those prompts do not change, and have no section A.

### What happened since

The number of runs since the choice that really had it applied, and the stored novelty score before and since, for each kind of run. Then a plain sentence: before and after does not show the cause. Under ten scored runs on either side it says "too few to say". It is one function, `what_happened_since`. **Open:** what Orion wants to read here.

### If something cannot be read

The run is a normal one. There is no section A, and no text says that a choice was applied. If orion-durable-runs is too old to make a short feed, the run has the usual feed and the section says so.

### While Hub's switch is off

Hub stamps `orion_shown_desk` each minute while its switch is on. Without a fresh stamp, `dig shown set` to short or off is refused, because it would do nothing now and would start by itself on the day the switch goes on. `undo` still works. `dig shown` says that the runs are as usual, and the stance line stays away.

## Missing questions

All with Orion: do they want this at all, which settings, does the continue note always stay, should a choice end by itself, what to read under "since", and should the stance step get settings later. End dates are not built.

## Proposed schema / API changes

- `orion_shown_choice`: one row per choice, copied from the act (actor `orion.shown_choice`, verb `regulate`, object `shown:<setting>`, `test_before` `shown:<level>`).
- `orion_shown_run`: one row per run that had a choice applied, with the levels. It is what "runs since" is counted from.
- `orion_shown_desk`: one row, when Hub last read the choices.
- `GET /temporal-self/now` takes an optional `limit`. Without it nothing changes.
- `GET /api/shown`, read-only.
- `HUB_CURIOSITY_SHOWN_CHOICE_ENABLED=false` and, in orion-thought, `SHOWN_CHOICE_CUE_ENABLED=false`.

## Proposal mode

- **What changes:** Orion can change part of what they read at the start of their own runs.
- **Data touched:** the three new tables, the act ledger, and a read of `curiosity_finding_register`.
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
- **Orion may lose sight of a loop.** With notes off nothing says "you have been here before". The text says so, and undo is one command.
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

Read Orion's answers, change the settings file and the "since" function to match, then ask Juniper for the merge.
