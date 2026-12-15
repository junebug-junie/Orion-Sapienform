# PR report: voice mirror Patch 1 -- measurement only (", not X"), blind label check

Stacked on #4315 (Patch 0). Orion sees nothing from this patch.

## Summary

- New pure module `orion/personality/voice_habits.py`: `measure_voice_habits`, `voice_rates`, and the detector quality bar. One habit is built: `contrast_not` (", not X"), which reuses the existing `tone_dials` detector unchanged. No word lists.
- Juniper did not approve the two word sets (affirm opener, retelling) on 2026-12-02, so they are not built. The habit registry (`HABITS`) lets a later yes add one entry plus its own labeling round, with no rework elsewhere.
- New `scripts/analysis/check_voice_habit_labels.py`: sample, show (for the blind labeler), freeze, spot-check (Juniper's verdict), check. Labels must be frozen before any detector run on the sample. Private files stay under `~/.orion/evals/voice_mirror/`.
- Blind result, committed as counts only (`orion/personality/voice_habits_quality.json`): `contrast_not` tp=29 fp=2 fn=0 tn=29, precision 0.94, recall 1.0 on 60 replies. It clears the bar (0.8 / 0.6).
- `measure_tone_dial_baseline.py --voice-habits` gives the weekly table from the one frozen detector; the spec table is updated with it. Also fixes a pre-existing timeout in that script.

## Outcome moved

Before: the three voice numbers came from an ad hoc query, and two passes disagreed (Oct 19 week: 8% vs 19%). After: one tested detector, one re-runnable script, and a blind check that the detector agrees with a reader. The frozen detector says Oct 19 week was 19%, not 8%: on the old model (Qwen3.6) the share sat at 18-33%, on flash-next at 51-81%.

## Current architecture

`tone_dials.py` counts ", not X" per reply. `measure_tone_dial_baseline.py` reported a weekly share without a `source` filter and with a 40-character cut. Its history query timed out at 60 s on main (it read the large `raw` JSON of every stage row before checking the stage).

## Architecture touched

No service, contract, bus, schema, or env change. Pure module, two read-only scripts, one committed JSON record, CI workflow paths.

## Files changed

- `orion/personality/voice_habits.py`: the habit registry, rates, confusion counts, and `cleared_habit_names`.
- `orion/personality/voice_habits_quality.json`: the committed check result (hash and counts only).
- `orion/personality/tests/test_voice_habits.py`: detector, rates, bar, clearing, and a gate that fails if the detector or definition changes after the check.
- `scripts/analysis/check_voice_habit_labels.py` and its tests.
- `scripts/analysis/measure_tone_dial_baseline.py` and its tests: `--voice-habits`, `source` column, SQL timeout fix, newest-row order.
- `.github/workflows/personality-tests.yml`: runs the new tests.
- `docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md`: the weekly table from the frozen detector (acceptance check 3).
- This report.

## Schema / bus / API changes

- Added: none (Python only).
- Removed: none.
- Renamed: none.
- Behavior changed: the baseline script's history query now checks the stage before reading `raw` (same rows, 1.2 s instead of a timeout) and orders newest first.
- Compatibility notes: none.

## Env/config changes

- Added keys: `ORION_READONLY_PG_DSN` (root `.env_example`; host analysis scripts; placeholder `CHANGE_ME`. Live root `.env` set on athena from the existing orion_readonly DSN, backup in `~/.orion/env-backups/`)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Metric quality gate (", not X" rate)

1. Provenance: `tone_dials._CONTRAST_NOT_RE` (tone_dials.py:61) over `chat_history_log.response`, `source='hub_orion'`, length > 200. Served model from the highest-seq `finalize` sighting.
2. Independence: one habit only today, so no overlap with another voice rate. It shares its cause (the serving model) with words per reply, which is reported beside it, not combined.
3. Theory anchor: a direct count of a surface frame. It claims nothing deeper. Blind labels confirm the count matches what a reader sees (precision 0.94, recall 1.0).
4. Live sanity: not flat, not saturated. 0% to 33% on Qwen3.6, 51% to 81% on flash-next (table in the spec). Whether it can return to a low rest state on flash-next is unknown; the mirror is the test.
5. Existing mechanism: reuses `tone_dials` and the baseline script.
6. Reversibility: cheap. No schema, no table.

## Labeling (Juniper's decision 1)

- Sample: 60 replies, rule and seed 4096 in the committed record, sample SHA-256 `f40ba1512ef4bbd02bee7147478a6b67f95a7e58905412aaac5d6e668696985f`.
- A separate agent session labeled them from the plain-word definition only. It ran only the `show` command and never saw the detector or its output. Labels froze at 22:57:03Z; the first detector run was 22:57:03.29Z (after).
- Juniper's spot check of the 10 least certain labels: private file on athena, `~/.orion/evals/voice_mirror/spot_check_f40ba1512ef4bbd0.md`. Status: pending. Her verdict is recorded per habit with `check_voice_habit_labels.py spot-check <hash> --habit contrast_not` plus one of `--agree-all`, `--disagree 3,7`, or `--reject-definition --reason "..."`, then `check` re-scores. Since Orion's review, a pending spot check blocks clearing: Orion sees no rate until she checks (ticket #4338).

## Tests run

```text
pytest -q orion/personality/tests scripts/analysis/tests/test_measure_tone_dial_baseline.py \
  scripts/analysis/tests/test_check_voice_habit_labels.py                300 passed (on athena)
  (test_private_fixture_reproduces_committed_counts re-scored the private labels here and
   matched the committed counts; in CI it skips and says so)
python3 scripts/check_integration_seam.py                                OK
python3 scripts/check_cortex_routing.py                                  ok
```

## Evals run

```text
check_voice_habit_labels.py check f40ba151... --write-quality orion/personality/voice_habits_quality.json
  contrast_not: n=60 tp=29 fp=2 fn=0 tn=29 precision=0.9355 recall=1.0 PASS   (host athena)
measure_tone_dial_baseline.py --window-days 75 --voice-habits                (table in the spec)
```

## Docker/build/smoke checks

```text
Not run: no runtime change. Read-only scripts ran against live Postgres through orion.db_readonly.
```

## Review findings fixed

- Finding: a habit stayed cleared after its detector or definition changed, and tiny or negative counts could clear it.
  - Fix: each habit has a detector fingerprint; the record stores it and the definition hash; clearing needs both to match, non-negative integer counts, and at least 60 labels. A gate test fails when the detector changes after the check.
  - Evidence: `test_stale_or_forged_records_do_not_clear`, `test_committed_quality_record_is_consistent_and_aggregates_only`.
- Finding: adding a second habit would need rework (labels for all habits required; quality file overwritten).
  - Fix: `--habits` on show/freeze/check; results merge per habit.
  - Evidence: `test_freeze_then_check_writes_aggregates_only` (another habit's record survives), `test_check_refuses_habits_the_round_did_not_label`.
- Finding: the private-fixture test did not reproduce the counts.
  - Fix: it re-scores without recording a detector run and compares the four counts, fingerprint and definition hash.
  - Evidence: ran on athena, passed.
- Finding: the spot-check verdict had no way to be recorded.
  - Fix: `spot-check` command; `check` applies her corrections.
  - Evidence: `test_spot_check_flips_disagreed_labels`.
- Nits fixed: order rule scope stated in the docstring; private paths inside a git tree refused; `SQL_TEXT` uses the sample's row rule; history newest first; `all` leaves out `<synthetic>` and no-model replies (spec rev 4) and the spec table lists them; `--part` validated; new tests for `check` with no labels and `show` printing no detector output; detectors receive the measured dials instead of measuring twice.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the precision and recall come from one blind session's labels; Juniper's spot check is still pending.
- Mitigation: the spot-check command and re-score path exist; a disagreement re-scores the counts.
- Severity: low
- Concern: the freeze-before-detector order is enforced only inside this script.
- Mitigation: stated in the docstring; the seed is committed, so a re-sample is visible.
- Issues opened: #4338 (spot check, needs Juniper), #4339 (one-word heads), #4340 (commit the label file?, needs Juniper). Issues closed: none.

## PR link

This PR.

## Orion review round 1 (2026-12-03)

1. Orion reproduced the weekly table exactly. No change.
2. Neither of the 2 false positives is the "No, not yet." shape; both are "X — not Y, but Z", labeled no at 0.55 certainty. The definition and detector still disagree on one-word heads. A shape fix also drops real contrasts ("Recent, not present.", a labeled yes), so the detector stays. Bound: 5 of 350 long replies (1.4%) say yes only through one-word heads. Ticket #4339 aligns the definition in the next round.
3. `spot-check --reject-definition HABIT --reason ...` records that the definition misdescribes the habit; the habit cannot clear until a new definition and round.
4. `freeze --labeler-finished-at` is required and kept apart from the freeze time; `check` refuses a labeler that finished after the first detector run. For this round the labeler's own last write was 22:56:32.9Z, 30 s before the first detector run.
5. `attest-labeler` reads the labeler's transcript: 4 `show` calls, 3 reads of its own output, 1 labels write, nothing else (`blind: true`, transcript sha256 in the record).
6. A pending spot check now blocks clearing (`labels.spot_check_status`); today Orion sees no rate. Ticket #4338 asks Juniper.
7. The label file stays private (the build instruction); its sha256 is in the record. Ticket #4340 asks Juniper whether it may be committed.
8. `voice_habits.in_population` is the one population rule; the label script and the weekly table use it, and the Patch 2 readout uses it too.
9. The feedback join now keeps the newest copy. Main's code and this branch on the same 1,016 live rows give identical weekly and feedback sections; no chat correlation_id repeats in 60 days.
10. The spec marks the 8% / 4% / 8% and the agreeing/retelling figures as not reproducible. Both scripts take `ORION_READONLY_PG_DSN` (role `orion_readonly`) and refuse without it; no superuser fallback. The label script runs by hand once per round, never on a schedule.

## Orion review round 2

1. Clearing needs `labels.blind_attestation.blind is true` with a transcript sha256 (`habit_clears`). `check` refuses with no attestation and never falls back to `--labeler-finished-at` (now informational only).
2. The attestation is a best-effort record of what the labeler ran, not proof. Cheap holes closed: every shell segment (`&&`, `||`, `;`, `|`, newline) must be `cd <dir>` or `show <this sample>`; a Read must name a `tool-results` file one of the session's own show calls produced; any relayed agent message into the session, any `Agent` call, or any call after its own final `SubagentHandback` makes it not blind. Tests: `test_attest_transcript_not_blind` (7 cases).
3. Not covered: context injected at startup with no tool call (CLAUDE.md, memory, hooks). The record says `startup_context_covered: false`. Juniper's spot check is the independent gate.
4. `attest-labeler` runs before `check`; `check` pins the transcript sha256 and the attestation file's sha256 in the record. Re-attested under the new rules: still blind (4 show, 3 own-output reads, 1 write, its own handback last).
5. Each habit needs its own verdict (`spot-check --habit NAME`); a verdict on one never marks another. The spot list's sha256 is recorded with her verdict; `check` refuses if the list changed after it, and clearing needs the hash in the record.
6. A rejection records a one-line reason and its sha256 in the committed record. Counts stay readable.
7. The "5 of 350" figure is removed from the code comments: no frozen query reproduces it. The gap itself stays pinned by test; issue #4339 aligns the definition.
8. `ORION_READONLY_PG_DSN` is registered in the root `.env_example`, the analysis README, and the live root `.env`; `readonly_dsn()` reads the root `.env` when the variable is not exported. Round history: `sample`, `show` and `freeze` ran on Dec 2 under the old path (the superuser DSN in a session forced read-only); every `check` that wrote the committed record ran as `orion_readonly`. The feedback fold now sorts newest first itself (`test_feedback_join_uses_the_newest_copy_whatever_the_input_order`).
