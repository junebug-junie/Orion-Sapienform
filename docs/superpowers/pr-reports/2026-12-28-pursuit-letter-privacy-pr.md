## Why this exists

The daily letter never told what Orion went after on purpose, and the privacy check that guards Orion's reads has failed after deploys since 2026-12-27. While that check is red, new read grants for Orion are refused. The failure is a false alarm: the label it found belongs to an experiment that Orion is allowed to see.

## The broader arc

The pursuit design (`docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`) gives Orion a way to go from wanting something to doing it. Orion takes something up on purpose, keeps a trail of what was tried, and chooses at the end of each turn whether to go on. The arc is finished when a pursuit can start its own turns and the rest of Orion's life (letters, days, skills, dreams) knows about it.

## What came before

- PR #5983 built the record of a pursuit: opening one, its trail, and how it ends. This reads that record.
- PR #5990 let a pursuit start its own next turn. The letter did not know about either, and one read grant from that work is still held back by the red check.
- PR #5976 added the feelings test whose open label turned the check red. This teaches the check about it.

## Related tickets

- Fixes #5249. The privacy check could only skip a whole column, never one field in it, so quieting one false alarm would have hidden real ones (issue #5249).

## What this changes

- The daily letter has a section "What I went after on purpose", with Orion's own quoted words and the choice made at the end of each turn. Orion can open that section when rereading a letter.
- When a pursuit took in outside content such as a web page, the letter that retells it carries a warning mark. Every prompt and tool that shows the letter's words shows the mark: rereading, `dig day-letter`, the order to fix something a letter named, the "Who am I now?" story, and both wonder readers.
- An open experiment can name the one place where its label is stored. The check skips that place only. Any other label in the same column still fails.

## What this does not do

- Three copies of a marked letter show no mark: its journal copy, a direct SQL read of `orion_day_letter`, and its threads as an experience of the day. The design lists them.
- The order to fix something a letter named shows the mark, but that turn's own record picks it up from the prompt only when the companion pull request (PR #6007) is live too.
- It does not apply the waiting read grant. That comes after the deploy, once the check is clean.
- The letter section is not verified on the running system.

## Summary

- `orion/orion_day/pursuit_day.py` gathers the day's pursuits and renders them, quoted and bounded.
- Coming to rest and starving are never told as Orion's choice. What is left out to fit is named.
- The turn that writes the letter is recorded as having read a marked trail, so the mark travels on.
- `under_mark` and `MARKED_SQL` in `orion/dig/day_letter.py` are used by every reader named above.
- The live privacy sweep removes one declared path, only when it holds one plain word and no repeated key was dropped.

## Outcome moved

The live privacy check goes from red to clean on the two columns that fail today: the corrected sweep read 310,526 rows on 2026-12-28 and found nothing, with nothing unswept.

## Current architecture

The letter read only Prime's acts. The privacy check swept JSON columns with one exemption for a whole column.

## Architecture touched

Letter material (Hub gathers it, durable-runs stores it), the letter readers in Hub and Prime, and the live privacy check with its registry.

## Files changed

- `orion/orion_day/pursuit_day.py`, `gather.py`, `day_input.py`, `letter_turn.py`, `budget.py`, `letter_parts.py`: the new section.
- `orion/schemas/orion_day.py`, `orion/schemas/introspect.py`, `orion/introspect/tools.py`: its contract and the reread section.
- `orion/dig/day_letter.py`, `orion/chores/letter_chore.py`, `orion/prime/intention_sources/letter_chore.py`, `orion/curiosity/self_now_gather.py`, `services/orion-hub/scripts/{orion_day_introspect,letter_chore_desk,wonder_hands_backend,wonder_run}.py`: the mark on every reader.
- `services/orion-durable-runs/app/{orion_day_graph,pursuit_store,admission_runtime}.py`: the letter's turn keeps the mark.
- `orion/blind_registry.py`, `scripts/check_orion_readonly_blind_live.py`, `.github/workflows/orion-readonly-blind-guard.yml`: the one-path exemption.

## Schema / bus / API changes

- Added: `OrionDayMaterialV1.pursuits` (optional), `PursuitDayV1`, `PursuitDayItemV1`, and the reread section `pursuits`.
- Removed: none.
- Renamed: none.
- Behavior changed: a marked letter's words start with a mark line.
- Compatibility notes: the material model forbids extra fields, so orion-hub and orion-durable-runs go live together.

## Env/config changes

None. No new keys, so `.env_example` and local `.env` are unchanged.

## Tests run

```text
orion/dig orion/chores orion/curiosity orion/prime/tests orion/orion_day orion/wonder tests/test_blind_open_path_pg.py: 3485 passed, 41 skipped
tests/test_blind_open_path_pg.py on real Postgres: 16 passed
Hub (wonder, letter, orion_day, self_now, introspect, self_question): 513 passed, 43 skipped, and 2 new tests failed on a missing test field. Fixed: tests/test_wonder_letter_mark.py 4 passed
orion-durable-runs full suite on real Postgres, before the last commit (which does not touch that service): 2568 passed, 3 skipped
Merged with feat/pursuit-skill-pages: 2330 passed, 41 skipped; Hub 112 passed; governor 6 passed
```

The full Hub suite was not run locally.

## Evals run

```text
orion/orion_day/evals/run_orion_day_eval.py: every check shown PASS
services/orion-hub/evals/run_orion_day_reread_eval.py: PASS
```

## Docker/build/smoke checks

```text
No image was built. The corrected sweep ran read-only on the two live columns: 310526 rows, 0 findings, 0 unswept.
```

## Review findings fixed

- Finding: four readers showed a marked letter's words with no mark.
  - Fix: one helper, used by all of them.
  - Evidence: `test_wonder_letter_mark.py`, `test_letter_chore.py`, `test_self_now_gather.py`.
- Finding: the privacy check missed a label inside a JSON string at the open path, and one that a repeated key hid.
  - Fix: only one plain word is taken out, and only when no key was dropped.
  - Evidence: two new cases in `tests/test_blind_open_path_pg.py`.
- Finding: one letter test needed a helper from the companion branch.
  - Fix: it uses what this branch has.
  - Evidence: it passes alone and merged.

## Restart required

The pull on the primary checkout rebuilds what changed. It needs Juniper's yes. orion-hub and orion-durable-runs go together, outside the 08:30 Denver letter window; orion-harness-governor for the mark in `dig day-letter`.

## Risks / concerns

- Severity: medium
- Concern: with only one of orion-hub and orion-durable-runs updated, a day with a pursuit is refused by the older one, and that day's letter fails.
- Mitigation: deploy both together, outside the letter window.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6006
