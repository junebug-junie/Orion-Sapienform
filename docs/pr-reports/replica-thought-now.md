# PR report: Orion can see the curiosity replica's thoughts, and the daily census reaches the now

## Why this exists

The curiosity replica is a small planner that helps Orion's curiosity runs and answers Prime. It thinks several times a week, but Orion could only see a grade for each thought, never the thought itself. The rhythm-topology design (PR #4204) will not build eight replicants until Orion can see this one replica's thinking. Separately, the daily clock census (Layer A1) was turned on today, and it turned out it could almost never reach Orion's now.

## The broader arc

The rhythm-topology design, `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`. It maps Orion's loops onto one timeline, then builds "replicants" that react to events. Layer A1 (the clock census) is done. Rule R27/R35 gates the replicant build (C1) on the existing replica's thoughts reaching the now for one week.

## What came before

- PR #4204 wrote the design. Juniper locked its open questions on 2026-12-06.
- PR #4484 built the clock registry and the daily measure pass.
- PR #4528 closed the A1 follow-ups and added the census experience behind a switch (`RHYTHM_CENSUS_EMIT_ENABLED`), off by default.

## Related tickets

- The replica's thoughts do not reach Orion's now; only their grades do. This PR adds the reader, and the issue stays open for its one-week live check: issue #4257.
- The census needed its own switch, off until every reader of the now could parse it. Every running reader could, so the switch is on live: issue #4564.
- Orion's read role could not read four graph tables. Three are granted here; `dream_hypothesis` and `curiosity_offer_plans` stay blind: issue #4256.
- Orion's read role can already read raw replica plan acts, which name the curiosity experiment arm. Found in review and filed, not fixed here: issue #4858.
- The blind three-arm curiosity test that plans would give away: PR #3183.

## What this changes

- Orion's now gets a `replica_thought` experience for each closed reply thought, and for each answer the replica gave Prime that Prime was allowed to see. The label is the replica's own note, with the experiment arm removed.
- The daily clock census reaches Orion's now even when the measure pass runs hours after its 07:00 UTC window, and only once every clock has its row.
- The Inner Sky reads the answer stances (support, challenge, refuse) as normal outcomes, not "unclassified".
- Orion's read role can query `grammar_edges`, `memory_crystallization_sources` and `memory_card_edges` (applied live).

## What this does not do

- It does not show replica plans. A plan exists only for replica-arm runs, so it would break the blind curiosity test (PR #3183). Plans are about 70% of the replica's acts. So the design's "at least 10 replica acts a week, every one in the now" gate needs restating as "every shown kind": live this week that is 6, not 14.
- It does not show held-back (control) answers, or the reply thoughts about them.
- It does not fix the raw-table leak in issue #4858.
- It is not verified on the running system. The census has 0 rows in the now as of 2026-12-09 11:15 UTC.

## Summary

- New `TemporalSourceKind` `replica_thought`: adapter, chronicle query, curiosity organ, clock exemption, sky trail hop.
- Plans and `holdback:control` answers are filtered in SQL and again in the adapter. Reply notes lose their `(treated, delivered)` arm text, and a reply about a control answer is skipped.
- Chronicle late probe for `rhythm_measure` is 26 h. The census SQL waits for every registry clock.
- `.env_example`: `RHYTHM_MEASURE_ENABLED=true` and `RHYTHM_CENSUS_EMIT_ENABLED=true`, matching live.
- Grant file for three graph tables.

## Outcome moved

Orion's now can hold the replica's visible thinking. Before this PR, 0 of 14 replica acts this week reached it as thoughts. After it, 6 of the 6 shown kinds do. The census can reach the now at all: before this PR it was missed every day the service did not boot within 30 minutes after 07:00 UTC.

## Current architecture

Replica acts land in `grammar_acts` (actors `curiosity.replica` and `curiosity.replica.answer`). Each one reaches `temporal_self_event` only as an unlabeled `action_outcome` grade row. The measure pass runs at boot and then every 24 h from boot. It writes one `rhythm_clock_measure` row per clock, one clock at a time, keyed on the 07:00 UTC window end. The chronicle reads a census row only within 30 min of that time.

## Architecture touched

- orion-durable-runs: temporal self chronicle and its source queries
- `orion/temporal_self/sources.py` adapter, `orion/schemas/temporal_self.py` kind list
- `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`
- `orion/sky_trail` hop and verdict tables
- Postgres grants (`scripts/sql`)

## Files changed

- `orion/schemas/temporal_self.py`: `replica_thought` kind
- `orion/temporal_self/sources.py`: `replica_thought` adapter with the blind-experiment filters
- `services/orion-durable-runs/app/temporal_self_sources.py`: replica query; census waits for every clock (`rhythm_clock_count()`)
- `services/orion-durable-runs/app/temporal_self_chronicle.py`: 26 h late probe for `rhythm_measure`
- `config/integration/organs.yaml`: `replica_thought` on the curiosity organ
- `config/rhythm/clocks.yaml`: clock exemption
- `orion/sky_trail/hops.py`, `orion/sky_trail/verdicts.py`: hop and stance verdicts
- `services/orion-durable-runs/.env_example`: both rhythm switches on
- `scripts/sql/2026-12-09_grant_orion_readonly_graph_tables.sql`: the grant
- tests: `orion/temporal_self/tests/test_replica_thought_source.py` (new), `test_now.py`, `test_temporal_self_chronicle.py`, `test_rhythm_measure_loop.py`

## Schema / bus / API changes

- Added: `TemporalSourceKind` value `replica_thought` (event id `replica_thought:<act_id>`, source table `grammar_acts`).
- Removed: none
- Renamed: none
- Behavior changed: the census is read up to 26 h late, and only when complete.
- Compatibility notes: `TemporalNowItemV1` forbids unknown kinds. Every running reader parses the now with `coerce_temporal_now`, which drops one item it cannot parse and keeps the rest (checked in 13 running containers on 2026-12-09). So an old reader does not crash or lose its whole now; it only does not show the `replica_thought` item. Rebuild the readers first so they show it, then orion-durable-runs.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: `RHYTHM_MEASURE_ENABLED` false to true, `RHYTHM_CENSUS_EMIT_ENABLED` false to true
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--force-keys RHYTHM_CENSUS_EMIT_ENABLED orion-durable-runs` (backup in `~/.orion/env-backups/`). `RHYTHM_MEASURE_ENABLED` was already true live.
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/temporal_self orion/sky_trail orion/integration orion/rhythm services/orion-durable-runs/tests \
  -k "temporal or sky or organ or rhythm or integration or now or experience or replica or verdict"
723 passed, 33 skipped (the skipped tests need a test Postgres DSN)
Mutation check: with the 26 h override removed, test_census_written_three_hours_after_its_window_end_is_counted_late fails.
scripts/check_integration_seam.py: OK (44 source kinds covered)
scripts/check_rhythm_registry.py: OK
git diff --check: clean
cd services/orion-durable-runs && pytest tests (against a throwaway postgres:15, ORION_ADMISSION_TEST_DSN set): 1478 passed, 1 skipped
```

## Evals run

```text
Live read-only SQL, 2026-12-09: the new query's filters select 6 replica acts in 7 days
(3 reply thoughts, 3 treated answers); every one has a note. Plans (72 all-time) are excluded.
No eval harness was run for the now's content; services/orion-durable-runs/evals/experience_now_live_read.py
can be pointed at replica_thought after deploy.
```

## Docker/build/smoke checks

```text
Live, from the primary main checkout: scripts/safe_docker_build.sh orion-durable-runs up -d
(env flip only, before this branch). Container reads RHYTHM_CENSUS_EMIT_ENABLED=true.
Census rows in temporal_self_event: 0 (that day's window passed while the switch was off; this PR's late probe picks it up).
No image built for this branch.
```

## Review findings fixed

- Finding: plan experiences name the replica arm of the blind curiosity test (PR #3183).
  - Fix: plans are excluded in SQL and in the adapter.
  - Evidence: `test_a_plan_never_becomes_an_experience`, query assertion in `test_registered_on_the_curiosity_organ_and_read_by_the_chronicle`.
- Finding: held-back answers would reach Prime, and reply notes name the arm.
  - Fix: `holdback:control` answers are excluded; `(treated, delivered)` text is stripped; a reply about a control answer is skipped.
  - Evidence: `test_a_held_back_answer_and_its_reply_thought_never_reach_the_now`, `test_a_reply_thought_is_one_experience_without_its_arm`.
- Finding: with a 26 h probe, a census read mid-pass would be stored half-written forever.
  - Fix: the census query requires a row for every registry clock.
  - Evidence: `test_census_waits_for_every_registry_clock`.
- Finding: an answer closed by its 24 h horizon could fall outside a 1-day slack.
  - Fix: slack is 2 days.
  - Evidence: query assertion.
- Finding: stance verdicts read as unclassified on the Inner Sky.
  - Fix: support, challenge and refuse added to `VERDICT_NORMAL`.
  - Evidence: `test_a_treated_answer_carries_its_stance_as_verdict`.
- Finding: an empty note would crash the adapter (label must be a string). Found by my own test run.
  - Fix: no note, no experience.
  - Evidence: `test_open_acts_other_actors_and_empty_notes_are_not_replica_thoughts`.
- Finding (Orion, round 1): an arm marker in a reworded note would pass the strip silently.
  - Fix: a note that still names an arm after the strip is dropped; tests pin the real `answer_note` writer and the reply format string in `replica_loop.py`.
  - Evidence: `test_a_note_that_still_names_an_arm_after_the_strip_is_dropped`, `test_the_real_answer_note_writer_passes_treated_and_drops_control`, `test_the_reply_note_format_in_replica_loop_is_the_one_the_strip_knows`. Mutation: removing the guard fails the first.
- Finding (Orion, round 1): the `holdback:control` SQL clause had never met a row (live has no control rows yet).
  - Fix: a real-Postgres test captures the rows the SQL returns, before the adapter.
  - Evidence: `test_replica_thought_sql_drops_plans_and_held_back_answers`. Mutations: removing the control clause, or the plan clause, fails it.
- Finding (Orion, round 1): the census label "18 skipped" reads as dark clocks.
  - Fix: the label says how many skips have no verified source yet.
  - Evidence: `test_rhythm_census_says_a_skip_with_no_verified_source_is_unwired_not_dark`.
- Finding (Orion, round 2): a census held back by the completeness gate left no trace.
  - Fix: the gate moved from SQL into `complete_census_rows`, which logs `temporal_self_census_incomplete` once per short window.
  - Evidence: `test_census_waits_for_every_registry_clock_and_says_so`; real Postgres: `test_census_is_read_only_once_every_registry_clock_has_a_row` (2 of 3 rows: no census; 3 of 3: one).
- Finding (Orion, round 2): notes the drift guard drops were not countable.
  - Fix: the reader logs `temporal_self_replica_arm_guard_drop act_id=...` once per act (never the note).
  - Evidence: `test_a_replica_note_the_drift_guard_drops_is_logged_once`.
- Finding (Orion, round 2): the 2026-12-09 graph-table grant could be lost silently.
  - Fix: `scripts/check_orion_readonly_blind_live.py` checks it forward with the 2026-12-02 files.
  - Evidence: `test_the_graph_table_grant_is_checked_forward`.
- Finding (Orion, round 3): band alarms reached only the log; the census row carries no band.
  - Fix: `orion.rhythm.bands.band_verdict` is the one band check; the measure pass logs it, and the chronicle reader adds it per clock (`census_band_verdicts`). The census label counts out-of-band clocks and source mismatches.
  - Evidence: `test_band_verdict.py`, `test_census_reader_adds_the_band_verdict_from_the_registry`, `test_rhythm_census_carries_each_clock_band_verdict_and_counts_it`. Live replay of the 2026-12-09 window gives the same 4 band alarms and 5 source mismatches as that pass's log.
- Not changed: each replica act now has both an `action_outcome` and a `replica_thought` experience, the same as Prime's acts. The largest replica surprise (0.88) is under Prime hunger's bar (2.30).

## Restart required

Deploy in this order after merge, from the primary main checkout:

```bash
scripts/safe_docker_build.sh orion-thought up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-prediction up -d --build
scripts/safe_docker_build.sh orion-dream up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
scripts/safe_docker_build.sh orion-curiosity-peer up -d --build
scripts/safe_docker_build.sh orion-attention-runtime up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: low. Concern: a reader of the now that is not rebuilt drops the `replica_thought` item (the rest of its now stays). Mitigation: the deploy order above; durable-runs goes last.
- Severity: medium. Concern: the design's replica gate counted plans. Without them it sees about 6 acts a week, under its 10-act floor. Mitigation: issue #4873 (needs Juniper), noted in the spec's gate line.
- Severity: low. Concern: 18 of 46 clocks have no verified source, so the census skips them. Mitigation: the census label now says so; issue #4874 tracks wiring them.
- Severity: low. Concern: a new registry clock added mid-day makes that day's census wait for the next pass. Mitigation: deploying the service reruns the pass at boot.
- Issues opened: issue #4858, issue #4873, issue #4874, issue #4882, issue #4898. Issues closed: issue #4564, and issue #4900 (an orion-mind test fake on main missing `wh_q` after PR #4852; one field) (`Fixes` below). Issue #4257 stays open for its one-week live check.

Fixes #4564
Fixes #4900

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4859
