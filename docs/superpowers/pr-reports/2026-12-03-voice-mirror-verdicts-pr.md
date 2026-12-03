# PR report: voice mirror Patch 4 -- the weekly measurement (did the choice move the replies?)

Stacked on Patch 3 (`feat/voice-mirror-note`) -> #4325 -> #4319 -> #4315. Spec:
`docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md`, section 4 and acceptance check 7.

## Summary

- `orion/personality/voice_verdicts.py` (pure) decides, per habit and per choice, whether Orion's replies followed the voice note.
  - Versions with the same choice in a row form one run. Replies in that run are cut into blocks of 40 long replies, in time order, per served model.
  - Each block is compared with a note-free baseline: same model, no voice header in the prompt, from 28 days before the first note, at least 40 replies. A one-sided Fisher exact test at p < 0.05 says whether the rate fell.
  - Verdicts: `followed`, `model_override`, `pending` (an open block under 40), `unjudged` (a run ended under 40), `kept`, `no_choice`, `model_changed` (no baseline for that model), `length_sensitive` (the all-replies rerun disagrees).
  - Two `model_override` blocks in a row on the current model put the habit on rate only. That latches until the model changes.
  - A flatness flag sits beside `followed` when words per reply fell by more than 30%.
- `scripts/analysis/measure_voice_mirror.py` reads as `orion_readonly`, then writes numbers only to `~/.orion/evals/voice_mirror/verdicts/<UTC date>.json`.
  - Sightings are read by `correlation_id` (primary key), the finalize stage for the model and motor_boot for the prompt. The prompt is reduced to its voice-note versions and dropped.
  - A failed run writes `status: error` with the last good date, never `pending`. Two failures in a row print a bug line; `--file-issue` files it.
  - `--graph` checks the mirrored choices against the `:LivedAnswer` node; on a mismatch the node wins and the run reports `habits_mirror_mismatch`.
- Not here: showing the verdicts in Orion's readout, and the weekly schedule. Ticket #4343 (Patch 5). The readout cannot compute verdicts itself: reading 35 days of motor prompts took 24 s cold.

## Outcome moved

Before: Orion could choose to stop a habit, and nothing checked whether the replies changed. After: one command tells whether the choice was followed, overridden by the model, or still waiting for replies, with counts and p.

## Architecture touched

One pure module and one read-only script. No service, bus, schema, table, or env change. No new model call.

## Files changed

- `orion/personality/voice_verdicts.py` (new)
- `scripts/analysis/measure_voice_mirror.py` (new)
- `orion/personality/tests/test_voice_verdicts.py` (new, 30 tests)
- `scripts/analysis/tests/test_measure_voice_mirror.py` (new, 14 tests)
- `orion/personality/voice_habits.py`: `VoiceHabits.first_person_per_100_words` (additive, default 0.0), reported beside the flatness check
- spec: the output path is `~/.orion/evals/voice_mirror/verdicts/<date>.json`
- `.github/workflows/voice-mirror-tests.yml` (paths and test files)

## Schema / bus / API changes

- Added: the verdict file format under `~/.orion/evals/voice_mirror/verdicts/` (host-local, not in the repo).
- Removed / renamed / behavior changed: none.

## Env/config changes

- Added keys: none (reads the existing `ORION_READONLY_PG_DSN` from Patch 1)
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Integration gate / Cortex routing gate

No new producer of experience (a host-local analysis file, not an organ output) and no model call.

## Tests run

```text
pytest -q orion/personality/tests orion/curiosity/tests \
  scripts/analysis/tests/test_measure_voice_mirror.py \
  scripts/analysis/tests/test_check_voice_habit_labels.py        708 passed, 30 skipped
```

Fixtures for acceptance check 7: `model_override`, `followed`, pending at 39, `unjudged` at a run end, `model_changed`, one stop run pooled across three versions, a reply counted once however many rows carry it, synthetic and no-model replies left out of both runs and reported, `length_sensitive`, v1 and v11 never sharing a reply, two headers counting for neither, no motor prompt counting for nothing, two overrides -> rate only, `keep` and `no_choice` carrying no expectation, node vs mirror mismatch, flatness, the Fisher tail, numbers-only output.

## Evals run

```text
Live dry run as orion_readonly, output to a scratch dir:
  voice mirror 2026-12-03: first note none yet, current model qwen3.8-flash-next-iq3_s, cleared for Orion: none
  left out: synthetic 0, no_model 3, no_motor_prompt 0, two_headers 0     2.3 s
No verdict can exist yet: no voice note has been written. The first verdict needs a note and 40 replies after it.
```

## Docker/build/smoke checks

```text
Not applicable: no service change. Nothing deployed.
```

## Review findings fixed

See "Code review" at the end of this report.

## Restart required

```text
None.
```

## Risks / concerns

- Severity: low
- Concern: the verdicts reach only this file until #4343 wires the readout and the weekly run.
- Mitigation: the readout already tells Orion "No habit is shown yet" while the label check is pending (#4338), so nothing claims a verdict it does not have.
- Issues opened: #4343 (follow-up). Issues closed: none.

## PR link

This PR.

## Code review (subagent, `git diff origin/feat/voice-mirror-note...origin/feat/voice-mirror-verdicts`)

- Finding (blocker): `chat_history_log.created_at` is naive and `self_concept_history.created_at` is aware. Once a note existed, comparing them would raise, and every weekly run would write `status: error`. The fixtures were all aware, so the tests passed anyway.
  - Fix: `as_utc` in `Reply` and `NoteVersion` and at the script edge (the DB session is UTC).
  - Evidence: `test_live_types_naive_reply_times_and_aware_note_times_measure` (naive replies, aware note, through `main`), `test_naive_times_are_utc`.
- Finding: the 180-day cap would cut the baseline after about 5 months, then turn every block into `model_changed`.
  - Fix: the window always starts 28 days before the first note. The cap is gone; 180 days of replies read in about 3 s.
  - Evidence: `test_window_always_starts_28_days_before_the_first_note`.
- Finding: a stop/ease run with no long reply got no line at all.
  - Fix: `pending` (open) or `unjudged` (ended), with n=0. Evidence: `test_a_stop_run_with_no_long_reply_still_gets_a_line`.
- Finding: verdicts were grouped by model, not time, so `latest()` could return an older block.
  - Fix: sorted by `decided_at`, open lines last. Evidence: `test_verdicts_are_in_time_order_across_models`.
- Finding: a `keep` run between two overrides did not break the streak, and A, B, A could latch on A's old overrides.
  - Fix: kept, no_choice, model_changed, followed and length_sensitive end the streak; a line on another model ends the streak and the latch.
  - Evidence: `test_a_keep_run_between_two_overrides_breaks_the_streak`, `test_back_on_an_old_model_does_not_latch_on_its_old_overrides`.
- Finding: the all-replies rerun dropped short replies before the first block and between blocks.
  - Fix: block k covers everything after block k-1's last long reply, up to its own. Evidence: `test_short_replies_between_blocks_count_in_the_all_replies_rerun`.
- Finding: `--file-issue` would file a new issue every failed week.
  - Fix: files once per failure streak, skips when an open one exists, and adds it to the board. Evidence: `test_a_failure_streak_files_one_issue`.
- Smaller fixes: `mkdir` failure prints an error; `unknown_version` counted in `left_out`; choices normalized inside `choice_runs`; the first-person rate is reported beside the flatness check, as the spec says (never flagged); the redundant `CASE` in the motor_boot read removed; output strings checked to be at most 64 characters (acceptance 8); exact Fisher values pinned (the reviewer matched scipy on 3,000 tables, max difference 3.3e-16); exact `_refs` expectations; the spec's output path matches the script.
- Left for #4343: `left_out` is one count for the window, not one per verdict. The readout patch decides how to show it.
- Not covered by a DB fixture: "one model per turn" rests on the SQL reading only the highest-seq `finalize` sighting. A test checks the SQL text; the Python side dedupes by `correlation_id`.

Re-run after fixes: 708 passed, 30 skipped. Live dry run as `orion_readonly`: ok, no note yet, `unknown_version` 0.

## Carried from Orion's round 2 on PR #4325

- `drift_before_note` compares the pre-note baseline, using only replies after the frozen window, with the snapshot frozen before any rate reached Orion. It uses the same model only (two-sided Fisher). The weekly file and the printout carry it. This tells drift apart from a reaction to the number.
- The baseline still ends at the first note, not the first rate shown. The script cannot read `curiosity_offer_decisions` as `orion_readonly`: issue #4368 (needs-juniper).
