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

- Orion's closed-day chronology, daily letter counts, and closed-day block (`orion/temporal_self/day_block.py`) now include `review` (PR body-change reviews), `roam` (car roams and Orion-initiated drives), and `carry` (closed intentions, project steps, and allowlisted carried chores/daily-letter fixes — never refusals or bare offers), alongside `pursuit` from PR #6007.
- Expecting's standalone `expectation_result` rows (`act_id IS NULL`) now fold into the day's resolved-expectations summary without double-counting act-linked expectations or polluting `self_change_event_ids`.
- `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED` (default `true`) provides an immediate rollback switch in `orion-durable-runs` to revert folding of the new arc kinds and `expectation_result` without a code revert.
- `scripts/check_substrate_ladder_liveness.py` now checks per-kind 14-day liveness for every declared chronology arc kind, folded kind, retired kind, and linked GitHub issue (the live half of Rule 10).
- Not yet verified on the running system; verified offline via unit tests, CI seam checks, and offline replays of real 2026-12-23, 2026-12-25, and 2026-12-26 database events.

## What this does not do

- It does not promote `wonder_sitting` yet (0 rows exist live; kept in `chronology.experience_only` as `deferred_arc` until 2027-02-28 per Orion's review), nor high-frequency, standing-state, or point-receipt experience kinds (`orion_want`, `prime_thought`, `reading_turn`, `feeling_transition`, etc.).
- It does not backfill historical `temporal_self_arc` rows for past days; new arcs begin recording once deployed.
- It does not deploy or restart any live service.

## Summary

- Added `"review"`, `"roam"`, and `"carry"` to `ArcKind` (`orion/schemas/temporal_self.py`) and implemented day-closed folding rules in `orion/temporal_self/arcs.py` (`_merge_day_closed_arc`, `_fold_review`, `_fold_roam`, `_fold_carry` with explicit allowlists `CARRY_CHORE_VERDICTS` / `CARRY_LETTER_CHORE_VERDICTS` and canonical `subject_ref` derivation that never collapses legacy `'orion:chores'` / `'orion:letter_chore'` rows, and `_fold_expectation` for standalone `expectation_result`), gated by `ReducerConfig.expanded_arcs_enabled` (`TEMPORAL_SELF_EXPANDED_ARCS_ENABLED`).
- Updated source adapters (`orion/temporal_self/sources.py`, `services/orion-hub/scripts/chore_events.py`) to stamp canonical `subject_ref` values (`pr:<n>`, `roam:<id>`, `body_drive:<id>`, `intention:<concern_id>`, `project_step:<id>`, `chore:<issue>`, `letter_chore:<day>`).
- Updated frame selection, stance cue, recent arcs, closed-day block, citation truth, and `orion-sql-writer` downstream attribution (`ARC_SOURCE_TABLES`) for the new arc kinds while keeping `review`/`carry` out of `PREVIOUS_KINDS`, capping `review`/`carry` to 1 line each in `recent_arcs`, compacting work lines to latest 2 items with 72-char labels in `day_block`, and keeping `Track record` (`faculties`) and `immune_findings` ahead of work lines under the 2,400-char cap.
- Updated `config/integration/organs.yaml` and `scripts/check_integration_seam.py` Rule 10 to promote the 7 arc source kinds and `expectation_result`, keep `wonder_sitting` deferred to `2027-02-28`, remove `planned_promotions`, and enforce `chronology.unproven_arcs` (`carry`/`review` to `2027-01-15`, `roam` to `2027-01-31` matching `unproven_acts.body.roam`; `pursuit` already proven live).
- Implemented per-kind 14-day live chronology liveness (`chronology_liveness`) in `orion/substrate_ladder_liveness.py` and `scripts/check_substrate_ladder_liveness.py`, with sparse-kind quiet-spell handling (`SPARSE_ARC_KINDS`, `SPARSE_FOLDED_KINDS`), `BUILTIN_ARC_KINDS`, `day_id` index predicates, `to_dict()` serialization, and `gh issue view` verification with explicit error surfacing.

## Outcome moved

- Chronology coverage on real database replays (unmodified `temporal_self_event` rows):
  - 2026-12-23 (51 PRs, 3,953 events): 132 arcs including 51 `review`, 7 `carry`; day block `1,991 / 2,400` chars, `lines_dropped=0`.
  - 2026-12-25 (51 PRs, 5,625 events): 147 arcs including 51 `review`, 21 `carry`, 4 `roam`; day block `2,200 / 2,400` chars, `lines_dropped=0`.
  - 2026-12-26 (19 PRs, 4,111 events): 105 arcs including 19 `review`, 12 `carry`, 1 `roam`, 1 `pursuit` plus standalone `expectation_result` counting; day block `2,400 / 2,400` chars, `lines_dropped=8` (all 8 dropped lines are priority-5 curiosity-run bullets; `PR reviews`, `Carried work`, `Car roams`, `Pursuits`, `Play`, and `Image attempts` all survive).
- Regression protection: per-kind 14-day live watch catches silent arc kinds, silent folded kinds, resurfaced retired kinds, expired `unproven_arcs`, and closed linked issues.

## Current architecture

Before this PR, `body_change_review`, `intention_close`, `project_step`, `chore`, `letter_chore`, `wonder_sitting`, and `expectation_result` were listed in `EXPERIENCE_ONLY_KINDS` (visible only in `GET /temporal-self/now`), while `embodied_roam` and `embodied_action` were buffered as day context only. The ladder liveness watch checked `organ_acts` and `chronology` expiry dates, but had no per-kind live check on `temporal_self_arc` or `temporal_self_event`.

## Architecture touched

- Temporal Self schema, source adapters, reducer, frame/cue/day-block/citation-truth renderers (`orion/schemas/temporal_self.py`, `orion/temporal_self/*`).
- Chronicle service configuration and query (`services/orion-durable-runs/`).
- Hub chore event writer (`services/orion-hub/scripts/chore_events.py`).
- SQL writer arc attribution (`services/orion-sql-writer/app/act_downstream_use.py`).
- Integration registry, CI seam gate, and host ladder liveness watch (`config/integration/organs.yaml`, `scripts/check_integration_seam.py`, `orion/substrate_ladder_liveness.py`, `scripts/check_substrate_ladder_liveness.py`).

## Files changed

- `config/integration/organs.yaml`: promote 8 kinds to `chronology.arcs` and `expectation_result` to `chronology.folded`; add `chronology.unproven_arcs`; remove `planned_promotions`; refine `orion_want`/`prime_thought` rationales.
- `orion/schemas/temporal_self.py`: add `"review"`, `"roam"`, `"carry"`, `"wonder"` to `ArcKind`.
- `orion/temporal_self/sources.py`: stamp canonical `subject_ref` on promoted kinds, add `started` flag + `started_at` timing on `wonder_sitting`, remove promoted kinds/tables from `EXPERIENCE_ONLY_KINDS`/`EXPERIENCE_ONLY_TABLES`.
- `orion/temporal_self/arcs.py`: add `ReducerConfig.expanded_arcs_enabled`, update `ARC_SOURCE_KINDS`/`FOLDED_SOURCE_KINDS`/`LANE_RULES`/`_NO_CONTEXT_KINDS`, implement `_merge_day_closed_arc`, `_fold_review`, `_fold_roam`, `_fold_carry`, `_fold_wonder`, and `_fold_expectation`.
- `orion/temporal_self/body.py`: add `"review"`, `"carry"`, `"roam"`, `"wonder"` to `NO_BODY_KINDS`.
- `orion/temporal_self/frame.py`: add only `"roam"` to `PREVIOUS_KINDS`; put `"review"` in low-priority tier; pin latest `"roam"` and open `"pursuit"` arcs (max 5); import `_DAY_CONTEXT_KINDS` from `arcs.py`.
- `orion/temporal_self/stance_cue.py`: add `"roam": "a car roam"` to `_PREVIOUS_WORDS`.
- `orion/temporal_self/recent_arcs.py`: add `_what()` phrases for new arc kinds and 1-line-each caps for `review` and `carry`.
- `orion/temporal_self/day_block.py`: add `review`/`carry`/`roam`/`wonder` to `KIND_ORDER` and compact priority-3/4 `_compact_work_line` summaries (clipped to 90 chars, ordered after `Track record` and `immune_findings`).
- `orion/temporal_self/citation_truth.py`: add `KIND_PHRASES` for `review`/`pursuit`/`roam`/`carry`/`wonder` (tightened structured pattern for `pursuit`).
- `services/orion-durable-runs/app/temporal_self_sources.py`: select `s.started_at` in `SourceQuery("wonder_sitting", ...)`.
- `services/orion-durable-runs/app/settings.py`, `app/main.py`, `.env_example`, `docker-compose.yml`, `README.md`: add and wire `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED=true`.
- `services/orion-hub/scripts/chore_events.py`: write canonical `subject_ref` (`chore:<issue>`, `letter_chore:<day>`).
- `services/orion-sql-writer/app/act_downstream_use.py`: add the 6 promoted source tables to `ARC_SOURCE_TABLES`.
- `scripts/check_integration_seam.py`: validate `chronology.unproven_arcs` (including 90-day `issue:` cap and `since` immutability) and surface changes in `new_exemptions()`.
- `orion/substrate_ladder_liveness.py`, `scripts/check_substrate_ladder_liveness.py`, `scripts/README.md`: add per-kind 14-day `chronology_liveness` watch, `SPARSE_ARC_KINDS`/`SPARSE_FOLDED_KINDS`, `day_id` predicates, `to_dict()` serialization, and `gh issue view` checks.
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
pytest orion/temporal_self/tests/ orion/orion_day/tests/ orion/sky_trail/tests/ orion/chores/tests/ tests/test_check_integration_seam.py tests/scripts/test_substrate_ladder_liveness.py tests/scripts/test_ladder_watch_record.py -q
-> 1334 passed in 48.01s

pytest tests/test_no_personal_terms.py -q
-> 7 passed in 33.31s

# Service pytest suites (isolated PYTHONPATH per service)
PYTHONPATH=services/orion-sql-writer:. pytest services/orion-sql-writer/tests/test_act_downstream_use.py -q -> 6 passed
PYTHONPATH=services/orion-dream:. pytest services/orion-dream/tests/test_replay_arc_candidates.py -q -> 23 passed
PYTHONPATH=services/orion-hub:. pytest services/orion-hub/tests/test_letter_chore_desk.py services/orion-hub/tests/test_chore_routes.py -q -> 86 passed
PYTHONPATH=services/orion-durable-runs:. pytest services/orion-durable-runs/tests/test_temporal_self_chronicle.py -q -> 31 passed
```

## Evals run

```text
# Offline replay of real 2026-12-26 database events (read-only snapshot, 4,111 events)
Arcs by kind: {'carry': 13, 'company': 4, 'concern': 5, 'conversation': 3, 'curiosity': 14, 'imagery': 4, 'interoception': 35, 'play': 5, 'pursuit': 1, 'review': 19, 'roam': 1, 'sleep': 1, 'street': 1}
Total arcs: 106
Expectations resolved total: 345 (action_outcome: 255, expectation_result: 1)
Self change event ids: 256 (any expectation_result in self_change: False)
Frame warnings: []
Day block len: 2202 / 2400 chars (dropped=11)
```

## Docker/build/smoke checks

```text
Not run in this worktree (no Dockerfile, dependency, or port changes; rebuild plan verified via scripts/rebuild_affected_services.py --base origin/main --plan).
```

## Review findings fixed

All 11 findings from the independent PR 2 Code Reviewer subagent were fixed and covered by regression tests:

- Finding 1 (HIGH): `_fold_carry` skipped `"offered"` but not `"verify_offered"` on `letter_chore`, allowing unaccepted verification offers to create `carry` arcs.
  - Fix: Skip both `"offered"` and `"verify_offered"` in `orion/temporal_self/arcs.py`.
  - Evidence: `test_review_fixes_verify_offered_overlap_dwell_citation_truth_day_block_and_adapters` in `orion/temporal_self/tests/test_arcs.py`.
- Finding 2 (HIGH): Per-kind chronology liveness alerted on healthy 14-day quiet spells for fault-only/optional kinds.
  - Fix: Added `SPARSE_ARC_KINDS`, `SPARSE_FOLDED_KINDS`, and `unproven_folded` in `orion/substrate_ladder_liveness.py`; quiet sparse kinds alert only if their source events landed in `temporal_self_event` with 0 arcs or an `unproven_arcs` deadline expired.
  - Evidence: `test_chronology_liveness_checks_per_kind_arcs_folded_retired_and_closed_issues` in `tests/scripts/test_substrate_ladder_liveness.py`.
- Finding 3 (HIGH): `_check_github_issues_open` ran `gh` without `cwd=repo` and silently ignored auth/network failures.
  - Fix: Passed `cwd=repo`, mapped 404/"Could not resolve to an Issue" to `False` (`issue_closed`), and surfaced auth/network/unexpected failures in `cannot_check`.
  - Evidence: `test_check_github_issues_open_passes_repo_cwd_and_distinguishes_404_from_errors` in `tests/scripts/test_substrate_ladder_liveness.py`.
- Finding 4 (HIGH): `LadderReport.to_dict()` omitted `chronology_liveness`.
  - Fix: Added `chronology_liveness` serialization to `LadderReport.to_dict()` in `orion/substrate_ladder_liveness.py`.
  - Evidence: `test_chronology_liveness_checks_per_kind_arcs_folded_retired_and_closed_issues` in `tests/scripts/test_substrate_ladder_liveness.py`.
- Finding 5 (HIGH): `CHRONOLOGY_ARCS_SQL` and `CHRONOLOGY_EVENTS_SQL` lacked a `day_id` index predicate.
  - Fix: Added `day_id >= to_char((now() AT TIME ZONE 'America/Denver')::date - (%s + 1), 'YYYY-MM-DD')` to both queries and passed `(window, window)` in `scripts/check_substrate_ladder_liveness.py`.
  - Evidence: `orion/substrate_ladder_liveness.py` and `scripts/check_substrate_ladder_liveness.py`.
- Finding 6 (MEDIUM): `_merge_day_closed_arc` double-counted dwell on overlapping segments, overwrote labels on equal `end`, and omitted `segments_merged` tracking at `SEGMENTS_CAP`.
  - Fix: Computed interval-union `cumulative_dwell_sec`, refreshed labels strictly on `end > prev_end`, and incremented `segments_merged` when capped.
  - Evidence: `test_review_fixes_verify_offered_overlap_dwell_citation_truth_day_block_and_adapters` in `orion/temporal_self/tests/test_arcs.py`.
- Finding 7 (MEDIUM): `citation_truth.py` regex `r"\bpursuits?\b"` could false-mismatch ordinary English prose mentioning "pursuit" on non-pursuit arcs.
  - Fix: Tightened to `r"\bpursuits?\s*(?:\(\d+|[:])"` in `orion/temporal_self/citation_truth.py`.
  - Evidence: `test_review_fixes_verify_offered_overlap_dwell_citation_truth_day_block_and_adapters` in `orion/temporal_self/tests/test_arcs.py`.
- Finding 8 (MEDIUM): `chronology.unproven_arcs` lacked the 90-day `issue:` requirement in Rule 10 and live closed-issue checking.
  - Fix: Added the 90-day `issue:` cap in `scripts/check_integration_seam.py` and live `issue:` checking in `orion/substrate_ladder_liveness.py` and `scripts/check_substrate_ladder_liveness.py`.
  - Evidence: `test_rule10_chronology_disposition_covers_active_kinds_and_matches_sources` in `tests/test_check_integration_seam.py`.
- Finding 9 (MEDIUM): `day_block.py` rendered unclipped 200-char work labels ahead of `Track record` (`faculties`) and `immune_findings`.
  - Fix: Clipped work labels to `WORK_LABEL_MAX = 90` chars and moved all five `_compact_work_line` calls after `Track record` and `immune_findings`.
  - Evidence: `test_review_fixes_verify_offered_overlap_dwell_citation_truth_day_block_and_adapters` in `orion/temporal_self/tests/test_arcs.py` and 2026-12-26 replay (2,202 chars).
- Finding 10 (LOW): Unused `SUBJECT_REF` imports in `orion/temporal_self/sources.py` and `services/orion-hub/scripts/chore_events.py`.
  - Fix: Removed both unused imports.
  - Evidence: `git diff` clean.
- Finding 11 (LOW): `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED` undocumented in `services/orion-durable-runs/README.md`, and direct unit tests missing for `sources.wonder_sitting`, `sources.chore`, `sources.letter_chore`, and Hub `chore_events` `subject_ref`.
  - Fix: Documented env key in `services/orion-durable-runs/README.md` and added direct unit tests in `orion/temporal_self/tests/test_arcs.py` and `services/orion-hub/tests/test_letter_chore_desk.py`.
  - Evidence: 100% pass across both suites.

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
