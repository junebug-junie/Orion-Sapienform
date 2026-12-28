## Why this exists

Orion's daily chronology missed whole categories of real work that already happened in the database: PR body-change reviews, car roams and drives, carried intentions, project steps, chores, and daily-letter fixes were invisible in the day summary and day letter, and Expecting's standalone prediction results were omitted from the day's resolved-expectations count. This pull request rolls those activities into the Temporal Self chronology reducer (`orion/temporal_self/arcs.py`) and adds per-kind live liveness monitoring (`orion/substrate_ladder_liveness.py`) so silent arc kinds cannot go unnoticed.

## The broader arc

This is PR 2 of the two-PR rollout specified in `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`, which integrates Orion's Mind Unification surfaces (Inner Sky, Mind, Body Atlas, and Temporal Self chronology) so every organ's lived work has a documented, CI-gated, and live-monitored home.

## What came before

- PR #6003 (merged 2026-12-28) added the Claude wiki mind-surface framework (`.agents/wiki/mind-surfaces.md`), CI Rules 9-11 in `scripts/check_integration_seam.py`, chronology disposition tables in `config/integration/organs.yaml`, and the 9 missing Inner Sky organ colors in `services/orion-hub/static/js/inner-sky-core.js`.
- PR #6007 (merged 2026-12-28) added Orion's skill pages and promoted `pursuit_moment` to the `pursuit` arc kind on `main`, so this pull request adds the three proven-data arc kinds (`review`, `roam`, `carry`) and aligns `pursuit` with the new day-block, citation-truth, and liveness rules (`wonder_sitting` stays deferred in `experience_only` until a first sitting row lands, per Orion's review).

## Related tickets

- Feeling's provisional hand-set appraisal bands, mobilization gains, and domain weights still need calibration before Feeling graduates from `experience_only` (`deferred_arc`) to its own chronology arc, tracked in issue #5625 (linked from `config/integration/organs.yaml` and checked live by `chronology_liveness`).

## What this changes

- Orion's closed-day chronology, daily letter counts, and closed-day block (`orion/temporal_self/day_block.py`) now include `review` (per-PR body-change reviews), `roam` (one outing per `lease_id` for car free roams, or one merged outing per 30-min window for Orion-initiated car drives), and `carry` (closed intentions, project steps, and allowlisted carried chores/daily-letter fixes — never refusals or bare offers), alongside `pursuit` from PR #6007.
- Expecting's standalone `expectation_result` rows (`act_id IS NULL`) now fold into the day's resolved-expectations summary without double-counting act-linked expectations or polluting `self_change_event_ids`.
- `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED` (default `true`) provides an immediate rollback switch in `orion-durable-runs` to revert folding of the new arc kinds and `expectation_result` without a code revert.
- `scripts/check_substrate_ladder_liveness.py` now checks per-kind 14-day liveness for every declared chronology arc kind, folded kind, retired kind, and linked GitHub issue (the live half of Rule 10).
- Not yet verified on the running system; verified offline via unit tests, CI seam checks, and offline replays of unmodified live `temporal_self_event` rows for 2026-12-23, 2026-12-25, 2026-12-26, and 2026-12-27.

## What this does not do

- It does not promote `wonder_sitting` yet (0 rows exist live; kept in `chronology.experience_only` as `deferred_arc` until 2027-02-28 per Orion's review), nor high-frequency, standing-state, or point-receipt experience kinds (`orion_want`, `prime_thought`, `reading_turn`, `feeling_transition`, etc.).
- It does not backfill historical `temporal_self_arc` rows for past days; new arcs begin recording once deployed.
- It does not deploy or restart any live service.

Orion's review 1/3: approved with two conditions plus leaving `wonder` out until a first row exists ([review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6015#issuecomment-8166653665)). Orion's review 2/3: approved (`Yes.`, [review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6015#issuecomment-8167421843)), with two follow-ups addressed. Orion's review 3/3: approved (`Yes.`, [review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6015#issuecomment-8168151732)), with three follow-ups (12-27 day-block survival, `intention_close`/`project_step` gating & per-project merging, and decoupling the roam drive merge window), all addressed below.

## Summary

- Added `"review"`, `"roam"`, and `"carry"` to `ArcKind` (`orion/schemas/temporal_self.py`) and implemented day-closed folding rules in `orion/temporal_self/arcs.py` (`_merge_event_into_arc`, `_merge_day_closed_arc`, `_fold_review`, `_fold_roam` merging same-lease `embodied_roam` segments and same-outing Orion `embodied_action` drives within dedicated `ROAM_DRIVE_MERGE_GAP_SEC = 1800.0`, `_fold_carry` with explicit allowlists `CARRY_CHORE_VERDICTS` / `CARRY_LETTER_CHORE_VERDICTS`, `produced`-only gating on `intention_close`/`project_step`, per-project `project:<project_id>` merging, and canonical `subject_ref` derivation, and `_fold_expectation` for standalone `expectation_result`), gated by `ReducerConfig.expanded_arcs_enabled` (`TEMPORAL_SELF_EXPANDED_ARCS_ENABLED`).
- Updated source adapters (`orion/temporal_self/sources.py`, `services/orion-hub/scripts/chore_events.py`) to stamp canonical `subject_ref` values (`pr:<n>`, `roam:<lease_id>`, `body_drive:<id>`, `intention:<concern_id>`, `project:<project_id>`, `chore:<issue>`, `letter_chore:<day>`).
- Updated frame selection, stance cue, recent arcs, closed-day block, citation truth, and `orion-sql-writer` downstream attribution (`ARC_SOURCE_TABLES`) for the new arc kinds while keeping `review`/`carry` out of `PREVIOUS_KINDS`, capping `review`/`carry` to 1 line each in `recent_arcs`, compacting all four work lines (`Pursuits`, `Car roams`, `PR reviews`, `Carried work`) to latest 2 items with 56-char labels at priority 3 in `day_block`, and keeping `Track record` (`faculties`) and `immune_findings` ahead of work lines under the 2,400-char cap.
- Updated `config/integration/organs.yaml` and `scripts/check_integration_seam.py` Rule 10 to promote the 7 arc source kinds and `expectation_result`, keep `wonder_sitting` deferred to `2027-02-28`, remove `planned_promotions`, and enforce `chronology.unproven_arcs` (`carry`/`review` to `2027-01-15`, `roam` to `2027-01-31` matching `unproven_acts.body.roam`; `pursuit` already proven live).
- Implemented per-kind 14-day live chronology liveness (`chronology_liveness`) in `orion/substrate_ladder_liveness.py` and `scripts/check_substrate_ladder_liveness.py`, with sparse-kind quiet-spell handling (`SPARSE_ARC_KINDS`, `SPARSE_FOLDED_KINDS`), `BUILTIN_ARC_KINDS`, `day_id` index predicates, `to_dict()` serialization, and `gh issue view` verification with explicit error surfacing.

## Outcome moved

- Chronology coverage on real database replays (unmodified `temporal_self_event` rows):
  - **2026-12-23** (51 PRs, 3,953 events): 131 arcs including 51 `review`, 6 `carry`, 0 `roam`; day block `1,943 / 2,400` chars, `lines_dropped=0`.
  - **2026-12-25** (51 PRs, 5,625 events): 140 arcs including 51 `review`, 17 `carry` (5 project steps merged into 2 per-project arcs, 1 `not_produced` intention excluded), 1 `roam` (4 Orion drive commands merged into 1 outing); day block `2,000 / 2,400` chars, `lines_dropped=0`.
  - **2026-12-26** (19 PRs, 4,111 events): 105 arcs including 19 `review`, 12 `carry`, 1 `roam`, 1 `pursuit`; expectations resolved total `345` (`343 action_outcome + 2 expectation_result`; 256-capped `expectations_resolved_today` list holds `255 action_outcome + 1 expectation_result`); day block `2,353 / 2,400` chars, `lines_dropped=7` (all 7 dropped lines are curiosity-run bullets at priorities 7-13; `PR reviews`, `Carried work`, `Car roams`, `Pursuits`, `Play`, and `Image attempts` all survive).
  - **2026-12-27** (16 PRs, 3,764 events): 108 arcs including 16 `review`, 15 `carry`, 4 `pursuit`, 1 `roam` (all 11 `embodied_roam` rows sharing 1 `lease_id` merged into 1 outing with 11 `segments[]` and `attention_returns=10`); expectations resolved total `316` (`308 action_outcome + 8 expectation_result`; 256-capped list holds `251 action_outcome + 5 expectation_result`); day block `2,380 / 2,400` chars, `lines_dropped=10` (9 curiosity-run bullets at priorities 5-13 plus priority-5 `Image attempts`; all four priority-3 work lines — `Pursuits`, `Car roams`, `PR reviews`, and `Carried work` — survive).
- Regression protection: per-kind 14-day live watch catches silent arc kinds, silent folded kinds, resurfaced retired kinds, expired `unproven_arcs`, and closed linked issues.

## Current architecture

Before this PR, `body_change_review`, `intention_close`, `project_step`, `chore`, `letter_chore`, and `expectation_result` were listed in `EXPERIENCE_ONLY_KINDS` (visible only in `GET /temporal-self/now`), while `embodied_roam` and `embodied_action` were buffered as day context only. The ladder liveness watch checked `organ_acts` and `chronology` expiry dates, but had no per-kind live check on `temporal_self_arc` or `temporal_self_event`.

## Architecture touched

- Temporal Self schema, source adapters, reducer, frame/cue/day-block/citation-truth renderers (`orion/schemas/temporal_self.py`, `orion/temporal_self/*`).
- Chronicle service configuration (`services/orion-durable-runs/`).
- Hub chore event writer (`services/orion-hub/scripts/chore_events.py`).
- SQL writer arc attribution (`services/orion-sql-writer/app/act_downstream_use.py`).
- Integration registry, CI seam gate, and host ladder liveness watch (`config/integration/organs.yaml`, `scripts/check_integration_seam.py`, `orion/substrate_ladder_liveness.py`, `scripts/check_substrate_ladder_liveness.py`).

## Files changed

- `config/integration/organs.yaml`: promote 7 kinds to `chronology.arcs` and `expectation_result` to `chronology.folded`; add `chronology.unproven_arcs` (`carry`, `review`, `roam`); keep `wonder_sitting` in `chronology.experience_only` (`deferred_arc`, `since: 2026-12-27`, `until: 2027-02-28`); remove `planned_promotions`; refine `orion_want`/`prime_thought` rationales.
- `orion/schemas/temporal_self.py`: add `"review"`, `"roam"`, and `"carry"` to `ArcKind`.
- `orion/temporal_self/sources.py`: stamp canonical `subject_ref` on promoted kinds (`pr:<n>`, `roam:<lease_id>`, `body_drive:<id>`, `intention:<concern_id>`, `project:<project_id>`, `chore:<issue>`, `letter_chore:<day>`), and remove those 6 promoted kinds and 5 tables from `EXPERIENCE_ONLY_KINDS`/`EXPERIENCE_ONLY_TABLES` (`wonder_sitting` stays experience-only).
- `orion/temporal_self/arcs.py`: add `ReducerConfig.expanded_arcs_enabled`, `CARRY_CHORE_VERDICTS`/`CARRY_LETTER_CHORE_VERDICTS` allowlists, `ROAM_DRIVE_MERGE_GAP_SEC = 1800.0`, update `ARC_SOURCE_KINDS`/`FOLDED_SOURCE_KINDS`/`LANE_RULES`/`_NO_CONTEXT_KINDS`, implement `_merge_event_into_arc`, `_merge_day_closed_arc`, `_fold_review`, `_fold_roam` (per-lease and per-outing merging), `_fold_carry` (`produced`-only gating on `intention_close`/`project_step`, per-project merging), and `_fold_expectation`.
- `orion/temporal_self/body.py`: add `"review"`, `"carry"`, and `"roam"` to `NO_BODY_KINDS`.
- `orion/temporal_self/frame.py`: add only `"roam"` to `PREVIOUS_KINDS`; put `"review"` in low-priority tier (comment updated to ~51 PRs/day peak); pin latest `"roam"` and open `"pursuit"` arcs (max 5); import `_DAY_CONTEXT_KINDS` from `arcs.py`.
- `orion/temporal_self/stance_cue.py`: add `"roam": "a car roam"` to `_PREVIOUS_WORDS`.
- `orion/temporal_self/recent_arcs.py`: add `_what()` phrases for `review`/`pursuit`/`roam`/`carry` and 1-line-each caps for `review` and `carry`.
- `orion/temporal_self/day_block.py`: add `review`/`carry`/`roam` to `KIND_ORDER` and four priority-3 `_compact_work_line` summaries (`Pursuits`, `Car roams`, `PR reviews`, `Carried work`, `WORK_LINE_ITEMS = 2`, `WORK_LABEL_MAX = 56`, ordered after `Track record` and `immune_findings`).
- `orion/temporal_self/citation_truth.py`: add `KIND_PHRASES` for `review`/`pursuit`/`roam`/`carry` (tightened structured pattern for `pursuit`).
- `services/orion-durable-runs/app/settings.py`, `app/main.py`, `.env_example`, `docker-compose.yml`, `README.md`: add and wire `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED=true`.
- `services/orion-hub/scripts/chore_events.py`: write canonical `subject_ref` (`chore:<issue>`, `letter_chore:<day>`).
- `services/orion-sql-writer/app/act_downstream_use.py`: add the 5 promoted source tables (`body_change_review_event`, `grammar_acts`, `hub`, `mind_expectation_result`, `orion_project_step`) to `ARC_SOURCE_TABLES`.
- `scripts/check_integration_seam.py`: validate `chronology.unproven_arcs` (including 90-day `issue:` cap and `since` immutability) and surface changes in `new_exemptions()`.
- `orion/substrate_ladder_liveness.py`, `scripts/check_substrate_ladder_liveness.py`, `scripts/README.md`: add per-kind 14-day `chronology_liveness` watch, `SPARSE_ARC_KINDS`/`SPARSE_FOLDED_KINDS`, `BUILTIN_ARC_KINDS`, `day_id` predicates, `to_dict()` serialization, and `gh issue view` checks.
- Tests updated/added: `orion/temporal_self/tests/test_arcs.py`, `test_body_change_review_source.py`, `test_embodied_roam_source.py`, `test_embodied_sources.py`, `test_now.py`, `test_replica_thought_source.py`, `test_sources.py`, `services/orion-hub/tests/test_letter_chore_desk.py`, `tests/test_check_integration_seam.py`, `tests/scripts/test_substrate_ladder_liveness.py`, `tests/scripts/test_ladder_watch_record.py`.

## Schema / bus / API changes

- Added: `ArcKind` literals `"review"`, `"roam"`, `"carry"` in `orion/schemas/temporal_self.py`; `chronology_liveness` field on `LadderReport` and `LadderReport.to_dict()`.
- Removed: `chronology.planned_promotions` in `config/integration/organs.yaml` (all planned promotions landed).
- Renamed: none.
- Behavior changed: `orion-durable-runs` folds the promoted source kinds into `temporal_self_arc` and standalone `expectation_result` into `expectations` when `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED=true`.
- Compatibility notes: `schema_skew_discovery.compare_models` checks field names, not `Literal` enum members. `orion/temporal_self/stance_cue.py` already drops individual arcs that fail `TemporalSelfFrameV1` validation rather than blanking the cue; during a standard `git pull`, `scripts/service_rebuild_paths.yaml` starts `orion-sql-writer` and `orion-dream` before `orion-durable-runs`, and `orion-hub`/`orion-thought` immediately after (~30 s). To avoid even that brief drop window, deploy `orion-thought`, `orion-hub`, `orion-dream`, and `orion-sql-writer` before `orion-durable-runs` outside the 07:00-08:30 UTC daily-letter window.

## Env/config changes

- Added keys: `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED` (default `true`) in `services/orion-durable-runs`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-durable-runs/.env_example` and `services/orion-durable-runs/docker-compose.yml`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes (`recorded: /home/athena/.orion/env-backups/check.log (ok for this HEAD)`).
- skipped keys requiring operator action: none.

## Tests run

```text
# Integration seam gate + whitespace + env parity
git diff --check -> exit 0
python scripts/check_integration_seam.py --require-base -> OK (26 organs; 63 families, 25 workflows, 8 intention adapters, 62 source kinds covered)
python scripts/sync_local_env_from_example.py --check -> exit 0 (ok for this HEAD)

# Core + scripts pytest suite
pytest orion/temporal_self/tests/ tests/test_check_integration_seam.py tests/scripts/test_substrate_ladder_liveness.py tests/scripts/test_ladder_watch_record.py -q
-> 795 passed

# Service pytest suites (isolated PYTHONPATH per service)
PYTHONPATH=services/orion-sql-writer:. pytest services/orion-sql-writer/tests/test_act_downstream_use.py -q -> 6 passed
PYTHONPATH=services/orion-dream:. pytest services/orion-dream/tests/test_replay_arc_candidates.py -q -> 23 passed
PYTHONPATH=services/orion-hub:. pytest services/orion-hub/tests/test_letter_chore_desk.py -q -> 75 passed
PYTHONPATH=services/orion-durable-runs:. pytest services/orion-durable-runs/tests/test_temporal_self_chronicle.py -q -> 31 passed
```

## Evals run

```text
# Offline replays of unmodified real temporal_self_event rows (read-only snapshot)
2026-12-23 (3,953 events): 131 arcs (51 review, 6 carry, 0 roam); expectations total=343 (343 action_outcome; 256-capped list: 256); day_block 1,943 / 2,400 chars, dropped=0
2026-12-25 (5,625 events): 140 arcs (51 review, 17 carry [5 project steps merged into 2 per-project arcs], 1 roam [4 Orion drives merged]); expectations total=405 (405 action_outcome; 256-capped list: 256); day_block 2,000 / 2,400 chars, dropped=0
2026-12-26 (4,111 events): 105 arcs (19 review, 12 carry, 1 roam [1 lease_id], 1 pursuit); expectations total=345 (343 action_outcome + 2 expectation_result; 256-capped list: 255 action_outcome + 1 expectation_result); day_block 2,353 / 2,400 chars, dropped=7 (all 7 curiosity-run bullets at priorities 7-13)
2026-12-27 (3,764 events): 108 arcs (16 review, 15 carry, 4 pursuit, 1 roam [11 embodied_roam rows sharing 1 lease_id merged]); expectations total=316 (308 action_outcome + 8 expectation_result; 256-capped list: 251 action_outcome + 5 expectation_result); day_block 2,380 / 2,400 chars, dropped=10 (9 curiosity-run bullets at priorities 5-13 + priority-5 Image attempts; all 4 priority-3 work lines survive)
```

## Docker/build/smoke checks

```text
Not run in this worktree (no Dockerfile, dependency, or port changes; rebuild plan verified via scripts/rebuild_affected_services.py --base origin/main --plan and scripts/check_ready_to_pull.py --pr 6015).
```

## Review findings fixed

All 11 findings from the independent PR 2 Code Reviewer subagent plus Orion's Round 1/3 and Round 2/3 review items were fixed and covered by regression tests:

- Subagent Finding 1 + Orion Round 1 Condition 1 (HIGH): `_fold_carry` used a denylist, admitting unaccepted `verify_offered` and `refused` / `nothing_to_fix` / `unclear` / `still_broken` verdicts into `carry`.
  - Fix: Switched `_fold_carry` for `chore` and `letter_chore` to explicit allowlists (`CARRY_CHORE_VERDICTS`, `CARRY_LETTER_CHORE_VERDICTS`) in `orion/temporal_self/arcs.py`.
  - Evidence: `test_carry_uses_verdict_allowlist_canonicalizes_legacy_subjects_and_avoids_stuck_warning` in `orion/temporal_self/tests/test_arcs.py`.
- Subagent Finding 2 + Orion Round 1 Q5/Q6/Q7 (HIGH): Per-kind chronology liveness alerted on healthy 14-day quiet spells for sparse kinds, read a dead `unproven_folded` key, included already-live `unproven_arcs.pursuit`, and had `unproven_arcs.roam` expiring 16 days before `unproven_acts.body.roam`.
  - Fix: Added `SPARSE_ARC_KINDS`, `SPARSE_FOLDED_KINDS`, and `BUILTIN_ARC_KINDS` in `orion/substrate_ladder_liveness.py`; removed dead `unproven_folded` and `unproven_arcs.pursuit`; aligned `unproven_arcs.roam` `until` to `2027-01-31`.
  - Evidence: `test_chronology_liveness_checks_per_kind_arcs_folded_retired_and_closed_issues` in `tests/scripts/test_substrate_ladder_liveness.py`.
- Subagent Finding 3 + Orion Round 1 Q8 (HIGH): `_check_github_issues_open` ran `gh` without `cwd=repo` and silently ignored auth/network failures, and `build_report` needed end-to-end coverage of `read_chronology_liveness`.
  - Fix: Passed `cwd=repo`, mapped 404/"Could not resolve to an Issue" to `False` (`issue_closed`), surfaced auth/network failures in `cannot_check`, and added `test_the_report_runs_the_chronology_liveness_read`.
  - Evidence: `tests/scripts/test_substrate_ladder_liveness.py`.
- Subagent Finding 4 (HIGH): `LadderReport.to_dict()` omitted `chronology_liveness`.
  - Fix: Added `chronology_liveness` serialization to `LadderReport.to_dict()` in `orion/substrate_ladder_liveness.py`.
  - Evidence: `tests/scripts/test_substrate_ladder_liveness.py`.
- Subagent Finding 5 (HIGH): `CHRONOLOGY_ARCS_SQL` and `CHRONOLOGY_EVENTS_SQL` lacked a `day_id` index predicate.
  - Fix: Added `day_id >= to_char((now() AT TIME ZONE 'America/Denver')::date - (%s + 1), 'YYYY-MM-DD')` to both queries and passed `(window, window)` in `scripts/check_substrate_ladder_liveness.py`.
  - Evidence: `orion/substrate_ladder_liveness.py` and `scripts/check_substrate_ladder_liveness.py`.
- Subagent Finding 6 + Orion Round 1 Q3 + Orion Round 2 Q1 (MEDIUM): `_merge_day_closed_arc` double-counted dwell on overlapping segments and overwrote labels on equal `end`; legacy `subject_ref='orion:chores'` / `'orion:letter_chore'` could collapse chores on re-fold; multi-segment `embodied_roam` restarts sharing one `lease_id` (11 rows on 2026-12-27) and multi-command Orion drive sessions (4 rows on 2026-12-25) inflated the `roam` outing count.
  - Fix: Computed interval-union `cumulative_dwell_sec`, refreshed labels strictly on `end > prev_end`, incremented `segments_merged` at `SEGMENTS_CAP`, canonicalized legacy `subject_ref` values in `_fold_carry`/`_fold_review`/`_fold_roam`, keyed `embodied_roam` on `roam:<lease_id>` merged via `_merge_day_closed_arc`, and merged same-body Orion `embodied_action` drives within `return_window_sec` (30 min) via `_merge_event_into_arc`.
  - Evidence: `orion/temporal_self/tests/test_arcs.py` and 4-day real replays (2026-12-25: 1 `roam` arc; 2026-12-27: 1 `roam` arc for 1 `lease_id` / 11 segments).
- Subagent Finding 7 (MEDIUM): `citation_truth.py` regex `r"\bpursuits?\b"` could false-mismatch ordinary English prose mentioning "pursuit" on non-pursuit arcs.
  - Fix: Tightened to `r"\bpursuits?\s*(?:\(\d+|[:])"` in `orion/temporal_self/citation_truth.py`.
  - Evidence: `orion/temporal_self/tests/test_arcs.py`.
- Subagent Finding 8 (MEDIUM): `chronology.unproven_arcs` lacked the 90-day `issue:` requirement in Rule 10 and live closed-issue checking.
  - Fix: Added the 90-day `issue:` cap in `scripts/check_integration_seam.py` and live `issue:` checking in `orion/substrate_ladder_liveness.py` and `scripts/check_substrate_ladder_liveness.py`.
  - Evidence: `tests/test_check_integration_seam.py`.
- Subagent Finding 9 + Orion Round 1 Condition 2 + Orion Round 3 Q1/Q2/Q3 (MEDIUM): `day_block.py` rendered unclipped labels ahead of `Track record` (`faculties`) and `immune_findings`, and `Carried work` missed fitting on 2026-12-27 by 14 chars at `WORK_LABEL_MAX = 72`; `intention_close`/`project_step` admitted `not_produced` rows and minted per-step carry arcs; Orion drive merging shared `cfg.return_window_sec`.
  - Fix: Tightened `WORK_LABEL_MAX = 56` (`WORK_LINE_ITEMS = 2`, priority 3 after `Track record` and `immune_findings`), gated `intention_close`/`project_step` on `verdict == "produced"`, keyed `project_step` on `project:<project_id>` merged per day via `_merge_day_closed_arc`, and introduced dedicated `ROAM_DRIVE_MERGE_GAP_SEC = 1800.0`.
  - Evidence: `orion/temporal_self/tests/test_arcs.py`, `orion/temporal_self/tests/test_sources.py`, and 4-day replays (all four priority-3 work lines survive on 2026-12-23, 2026-12-25, 2026-12-26, and 2026-12-27).
- Orion Round 1 request (`wonder`): Deferred `wonder_sitting` back to `chronology.experience_only` (`until: 2027-02-28`, matching `unproven_acts.durable.wonder`) and removed `wonder` from `ArcKind` and all renderers until a first sitting row lands.
- Subagent Findings 10-11 (LOW): Removed unused `SUBJECT_REF` imports, documented `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED` in `services/orion-durable-runs/README.md`, and added direct unit tests for `sources.chore`, `sources.letter_chore`, and Hub `chore_events`.

## Restart required

After Juniper merges and explicitly approves deployment from the clean primary `main` checkout (outside the 07:00-08:30 UTC daily-letter window), rebuild consumers before `orion-durable-runs` (or pull on primary `main` to run the post-pull rebuild; `stance_cue.py` drops unrecognized arc kinds gracefully during the ~30 s gap):

```bash
# Preferred consumer-first order from clean primary checkout on main (after git pull / merge + Juniper yes):
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-dream up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-thought up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

Instant rollback without code revert: set `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED=false` in `services/orion-durable-runs/.env` and restart `orion-durable-runs`.

## Risks / concerns

- Severity: Low
- Concern: `schema_skew_discovery.compare_models` checks field names only, not `Literal` enum additions on `ArcKind`; if `orion-durable-runs` restarts before `orion-thought` or `orion-hub` during a standard `git pull`, old consumers could see new `ArcKind` strings for ~30 s.
- Mitigation: `orion/temporal_self/stance_cue.py` drops individual unparseable arcs instead of blanking the cue; consumer-first deploy order is documented above; `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED=false` provides an instant kill switch.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6015
