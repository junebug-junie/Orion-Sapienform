## Why this exists

New parts of Orion keep getting built without recording what they choose to do. A chosen action should be stored as an act: what Orion did, what they expected, and what came of it. On 2026-12-02, 6 of 17 organs had no act under their own name. On 2026-12-24 it was 12 of 25. The integration gate (`scripts/check_integration_seam.py`) never asked about acts, so nothing stopped it.

## The broader arc

The design of 2026-12-02 (`docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`) makes acts the common language between organs, so that one can be shown to have led to another. An organ with no acts cannot appear on that map. This change stops the gap from growing. Later changes close it, one organ at a time.

## What came before

- PR #5583 stored links between acts, and mapped each act to an organ from organ family names plus a hand-kept list. This replaces both with one list.
- PR #5689 passed on which act caused which. It works only for organs that file acts.

## Related tickets

- The personality organ was meant to get acts. Juniper agreed it needs none: Prime makes those choices under its own acts, and personality only folds them. Fixes #5547
- Reveries ask a question each time and file no act for it: issue #5543. This is the first organ to build next.
- The body sheds load to protect itself and files no act for it: issue #5544.
- Orion's prediction experiments file no act: issue #5545.
- The day letter's act is filed under Prime's name, not its own: issue #5546.
- Most acts do not say which act caused them: issue #5590. This change does not fix that.

## What this changes

- A pull request that adds an organ must give it an act, or say why it never chooses anything. CI fails otherwise.
- A pull request that files an act under a name no organ owns fails, and the message names the line.
- Eight organs are listed as owing acts. That list can only get shorter.
- Every 10 minutes the live watch compares the acts in the database with the list. Juniper gets one Hub card for each new mismatch, as a warning.

Orion's own behavior does not change.

## What this does not do

- No organ gets a new act here.
- The gate does not ask what caused an act (issue #5590).
- It cannot tell whether an act is worth filing, or whether an "it never chooses" reason is true. A reviewer reads those.
- The code check does not see an act written by raw SQL or by copying another act. The live watch sees its row.

## Summary

- `config/integration/organs.yaml`: each organ has exactly one of `acts`, `exempt_acts` and `owed_acts`. 13 act, 4 never do, 8 owe.
- Gate rule 7 checks the list against the code, both ways, and refuses new debt against the merge base.
- `orion/integration/act_actors.py` reads the source for every call that builds an act. A name it cannot read is a failure, not a skip.
- `retired_acts` keeps the old rows of a deleted or renamed act with their organ. It is empty today.
- `unproven_acts` gives a claimed act with no row yet a date and a reason. Three entries: `orion.watch_choice`, `vision.room_arrival`, `actions.daily_metacog`.
- The ladder watch gets an `organ_acts` section.
- `orion/grammar/act_links.py` reads `acts`. `ACTOR_ORGAN_OVERRIDES` is deleted.

## Outcome moved

A new organ can no longer ship without a word about its acts. Before, 6 more organs without one arrived in three weeks.

## Current architecture

The gate had six rules (families, workflows, intention sources, experience kinds, read-back, channels), none about acts. The act-to-organ map lived in `act_links.py`, built from family names plus three overrides.

## Architecture touched

The CI integration gate, the organ registry, the substrate ladder watch (host cron, primary checkout) and the act link sync in `orion-durable-runs`.

## Files changed

- `config/integration/organs.yaml`: the act fields and `unproven_acts`
- `orion/integration/act_actors.py`: the source scan
- `scripts/check_integration_seam.py`: rule 7
- `orion/substrate_ladder_liveness.py`, `scripts/check_substrate_ladder_liveness.py`: the live half
- `orion/grammar/act_links.py`: one map
- `.agents/wiki/contracts.md`, `.github/workflows/orion-static-gates.yml`: the rule in words
- `tests/test_check_integration_seam.py`, `tests/scripts/test_substrate_ladder_liveness.py`, `orion/grammar/tests/test_act_links.py`

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `vision.room_arrival` now maps to the camera organ. It mapped to none. It has 0 live rows. All 31 actors with live rows map as before.
- Compatibility notes: none

## Env/config changes

- Added, removed or renamed keys: none
- `.env_example` updated: not needed

## Tests run

```text
tests/test_check_integration_seam.py tests/scripts/test_substrate_ladder_liveness.py
  orion/grammar/tests/test_act_links.py tests/test_report_integration_coverage.py    139 passed
orion/temporal_self orion/integration orion/dig/tests/test_organs.py orion/grammar
  orion/sky_trail tests/test_check_rhythm_registry.py tests/test_d1_swing4_role_sql.py  792 passed
services/orion-durable-runs tests/test_run_acts.py tests/test_act_links_sync.py          66 passed, 8 skipped
```

28 deliberate breaks of the first two versions. All are caught. Two were not at first (a parameter that hides a constant, and the report not running the new read), so both got tests.

## Evals run

```text
None. This is a gate, not behavior of Orion's. The ladder watch has no eval harness.
```

## Docker/build/smoke checks

```text
scripts/check_integration_seam.py: OK (13 organs act under 34 actors, 8 owe acts, 4 never act)
The cron's command from this branch (`--notify`), read-only on the live database, with its own state file, a dead notify
address and `--skip-docker`, 2026-12-24 19:48Z: GREEN, state file written, no card. The line now also says
"NOT covered, 8 organs still owe acts". Earlier, --skip-docker --skip-migrations,
2026-12-24 18:52Z: "ok organ_acts: 31 actors in grammar_acts, each filed under one organ", 3 waiting. GREEN.
```

The cron run of the new section is UNVERIFIED until this is merged and pulled.

## Review findings fixed

Reviewed by an independent agent, by hand (no review skill was available to it). It confirmed that the scan reads all 34 actors correctly.

- Finding: renaming or deleting an act with old rows left the live watch red for good, with no valid fix.
  - Fix: `retired_acts` on the organ, read by the gate, the watch and `act_links.py`. If the old actor files again, the watch says so.
  - Evidence: `test_a_retired_act_keeps_its_organ_and_must_really_be_gone`, `test_a_retired_actor_is_quiet_until_it_files_again`
- Finding: the scan missed a builder used under another name, assigned, passed on or subclassed. None exist today.
  - Fix: each is now a failure.
  - Evidence: `test_the_scan_reads_the_right_name_or_says_it_cannot`
- Finding: the scan could read the wrong value for a name inside a class, a name hidden by a parameter or a local import, a global set elsewhere, or a module that exists in both the service and the root. None happen today.
  - Fix: it now follows Python's rules, and says when it cannot tell.
  - Evidence: the same test, one case each
- Finding: a card for an actor that later left the list could never be sent again.
  - Fix: a delivered key that is not red counts as recovered.
  - Evidence: `test_notify_forgets_an_organ_act_card_once_its_actor_is_off_the_list`
- Finding (Orion, round 1): the room-arrival entry blamed the wrong switch.
  - Fix: it names the detector and issue #5119.
- Finding (Orion, round 1): an act's first row raised a card, and green read as if every act were covered.
  - Fix: a first row is a note. The line names the organs that owe acts. A late card quotes the listed reason.
- Finding (Orion, round 1): an act or a debt could leave the list with nothing shown.
  - Fix: the gate prints both for the reviewer. The scan also covers `scripts/`.
- Finding: without a merge base, the skipped debt limit was not named. Three sentences in the registry and the wiki were wrong or incomplete.
  - Fix: corrected.

## Restart required

```text
No restart required. The ladder watch runs from the primary checkout and picks this up on the next pull.
orion-durable-runs uses the new act map at its next normal rebuild. Until then it keeps the old one, which gives
the same answer for every act that exists today.
```

## Risks / concerns

- Severity: low
- Concern: a new act raises a card if it is merged without an `unproven_acts` entry, and another if the date passes with no row.
- Mitigation: both are warnings, sent once, and the card quotes the reason.
- Concern: `vision.room_arrival` has never filed an act. The arrival has fired once ever, and the code that starts the look after a win fails (issue #5119). Its entry turns into a card after 2027-01-31.
- Concern: a debt in `owed_acts` has no date and never raises a card. The watch line names all eight on every run.
- Concern: if the watch cannot read the table or the list, it prints CANNOT CHECK and exits 2, and sends no card. Every section of this watch works that way.
- Concern: `dig organs` and the day letter still map acts by families, so a project step counts as intention's there and here until projects has its own act.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5893
