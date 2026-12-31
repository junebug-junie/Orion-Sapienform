## Why this exists

Three loose ends from the body car work. The car's camera kept reading "stale" while the camera was fine. A drive that failed and was later checked by the camera never told Orion what the camera saw. And Orion had no dig command to read the car's own drive and change rows.

## The broader arc

Body car Phases 3 and 4: the car gets senses (camera, mic) and its drives and changes become Orion's experience (`docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md`, section 4.3). This PR finishes three follow-ups that Orion and the live check raised on that work.

## What came before

PR #4683 shipped the car runtime on Hermes (Phase 2). PR #4763 added the camera leaf, the camera motion witness and the embodied_action / embodied_body_event tables with their Temporal Self sources; it is merged and live on Hermes since 2026-12-09. This PR fixes what the live check and Orion's review round 2 on PR #4763 found.

## Related tickets

- The camera leaf flips to "stale" while the camera ring is live, because the runtime adds its 2 s poll age to the frame age: issue #4790.
- A camera witness that lands after a failed drive was already felt never changes what Orion's now says about that drive: issue #4788.
- There is no dig command to read the car's drive rows and body change rows: issue #4789.

Fixes #4790
Follows issue #4788 (closes only with a live row, not the pg test: see Risks)
Fixes #4789

## What this changes

- The car's camera leaf reads "observed" while the ring is live, and "unreachable" when Retina stops answering for more than 5 s.
- When the camera witness lands after a drive was already felt (failed, timeout, safety stop, takeover), the stored experience takes the witness words, and Orion's now shows the drive again as new.
- The car's uno leaf and its `session_opened` change row name a firmware mismatch when the Uno reports a build other than the declared one (Atlas `firmware_expected: v2.0`).
- A felt "car lost its link" now gets a matching "link restored after N s" entry in Orion's now.
- The wiring doc says what the car really runs: firmware v2.0, flashed.
- Orion can run `python -P -m orion.dig body car [<n>]` to list the car's recent drives (status, reason, witness, motion_observed, who as claimed, ended time) and body changes (kind, from, to, time), felt or not.

## What this does not do

- It does not change any other experience kind: every other stored event still keeps its first row.
- It does not add a second event per drive; the one event is updated in place.
- It does not change the camera thresholds (2 s observed, 30 s unreachable) or the 2 s poll.
- Nothing here is deployed. The camera fix and the witness update are not verified on the running system yet.

## Summary

Round 3 additions (Orion's round 3 on PR #4763, via the coordinator):
- `docs/hardware/orion-body-wiring.md`: car runs v2.0 (live: `session_opened` 2026-12-09 01:27Z, `detail.fw = v2.0`); "Firmware v2 flashed" is Done.
- Atlas `mcu_firmware` gets `firmware_expected: v2.0`, pinned to `FW_VERSION` in the v2 sketch. The runtime puts "firmware X differs from expected Y" on the uno leaf reason and `fw_expected` / `fw_drift` on `session_opened` detail.
- `link_restored` is now-worthy (`orion/temporal_self/sources.py`, source SQL in durable-runs); runtime adds `down_s` to its detail; label "car link to the motor board restored after <down_s> s (serial back)". No magnitude.
- `action_outcome_magnitude` / `body_event_magnitude` marked hand-set, UNVERIFIED, inert under 20 past events, revisit at Phase 6 (`now.py`, `organs.yaml`). They are not in the metric lock; definition drift reports no change, so no relock.
- Follow-up filed: issue #4799 (camera/audio leaf flips write no durable row).

- `services/orion-body-runtime`: `RetinaLink.health()` returns Retina's frame age as reported plus `poll_age_s`; `senses.camera_leaf` judges the two apart (poll older than 5 s, or unreadable, is unreachable).
- `services/orion-durable-runs`: `INSERT_EVENT_SQL` updates label, verdict, payload, salience and `ingested_at` of an `embodied_action` event when `witness_reason` or `motion_observed` changed. A refold with equal fields changes nothing.
- `orion/dig`: new `body car [<n>]` command (`orion/dig/body_car.py`), read-only as `orion_readonly`; README row; Hub abilities catalog entry.

## Outcome moved

- Failure mode removed: a live camera reading "stale" every other poll.
- Failure mode removed: Orion keeping "motion not observed" for a failed drive the camera later judged.
- New read path: Orion can see unfelt car rows (a clean power-on, an unwitnessed drive).

## Current architecture

The runtime polls Retina's `/health` every 2 s on its own thread and caches the answer. The camera leaf added the time since the poll to Retina's frame age, so a live ring sat near the 2 s observed/stale line. Temporal Self stored each event once (`ON CONFLICT` touched only `late_unfolded`); the embodied_action adapter re-emits a drive when sql-writer folds a witness in, but the insert kept the first label. No dig command read the body tables.

## Architecture touched

- body-runtime camera leaf (Hermes).
- Temporal Self event store insert (durable-runs, Athena).
- dig kit (Orion's sandbox) and the Hub abilities catalog.
- No bus, schema, channel or env change.

## Files changed

- `services/orion-body-runtime/app/retina_link.py`: `health()` stops moving the frame age; adds `poll_age_s`.
- `services/orion-body-runtime/app/senses.py`: judges frame age as reported; old or unreadable poll is unreachable.
- `services/orion-body-runtime/README.md`: camera leaf rule.
- `services/orion-body-runtime/tests/test_camera_witness.py`, `tests/test_senses.py`: regression tests (1.9 s after a poll stays observed; 10 minutes of live ring never flips; camera flip is no change row).
- `services/orion-durable-runs/app/temporal_self_store.py`: the embodied_action witness update in `INSERT_EVENT_SQL`.
- `services/orion-durable-runs/tests/test_temporal_self_embodied_witness_update_postgres.py`: both orders, refold, late rows, other kinds.
- `orion/temporal_self/sources.py`: docstring.
- `orion/dig/body_car.py`, `orion/dig/__main__.py`, `orion/dig/README.md`, `orion/dig/tests/test_body_car_cmd.py`: the dig command.
- `services/orion-hub/static/catalog/orion-abilities.json`: `body-car` entry.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: a stored `embodied_action` Temporal Self event is updated when its data fields change (label, verdict, payload_json, ingested_at; salience keeps the first store's value, issue #4841). Inside its kind, a revised row ranks first in the now. The camera leaf value gains `poll_age_s`.
- Compatibility notes: no migration. A camera flip still republishes the state at once (camera availability is in the state signature) but never wrote a change row and still does not.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-body-runtime: pytest tests -> 123 passed
services/orion-durable-runs: pytest tests -k "temporal_self or embodied" (with a disposable postgres:16 as ORION_ADMISSION_TEST_DSN) -> 92 passed
  new witness tests fail against the old INSERT_EVENT_SQL (2 failed) and pass with the new one
orion/dig/tests + orion/temporal_self/tests + services/orion-hub/tests/test_orion_abilities_catalog.py -> 957 passed
Round 3: body-runtime tests -> 127 passed; durable-runs temporal_self/embodied on postgres:16 -> 92 passed;
  orion/temporal_self + orion/body_atlas + orion/embodiment + dig body car -> 883 passed; tests/test_agent_contract_docs.py + catalog -> 14 passed
Round 2 (Orion): body-runtime tests -> 134 passed; orion/temporal_self + orion/dig tests -> 954 passed;
  durable-runs -k "temporal_self or embodied or now or chronicle" on a throwaway postgres:15 -> 168 passed
scripts/check_definition_drift.py -> no definition changes
scripts/check_integration_seam.py -> OK (20 organs; 43 source kinds covered)
git diff --check -> clean
```

## Evals run

```text
No eval harness covers the camera leaf, the event store insert or dig body car.
The 10-minute simulated live-ring test is the closest replay check.
```

## Docker/build/smoke checks

```text
Live read, as orion_readonly against the production database (host docker exec path):
  python -P -m orion.dig body car
  drives (embodied_action), newest first, 0 shown (max 20):
    none stored
  body changes (embodied_body_event), newest first, 1 shown (max 20):
    2026-12-09 01:27:06.586897+00  session_opened  - -> 87680638  (pbs-8a10d5c060f84cdbb1c3ef9125f1cc9e)
This is the session_opened row stored 2026-12-09 01:27Z. No Docker build run.
```

## Review findings fixed

- Finding: a witness update kept the first row's salience, so the drive's rank in the now did not follow the witness.
  - Fix (superseded, see Orion round 2, Q2-Q4 below): the live revision arrives with no salience, so the store keeps the first-store salience (`COALESCE`). Re-scoring is issue #4841. The revised row is kept in the now by ranking it first in its kind instead.
  - Evidence: `test_failed_drive_stored_first_then_witnessed_shows_the_witness_words` asserts the first-store salience (0.2) survives.
- Finding: a non-finite poll age would raise OverflowError in `timedelta`.
  - Fix: an unreadable poll age reads unreachable.
  - Evidence: `test_camera_unreachable_when_the_poll_is_old[inf|nan]`.
- Finding: `dig body car` ordered by an unindexed expression.
  - Fix: order by `stored_at` (indexed).
  - Evidence: `orion/dig/body_car.py`.
- Finding: no test for a late row followed by a late witness.
  - Fix: added `test_late_then_late_witness_keeps_the_row_unfolded_and_updates_the_words`.
  - Evidence: passes on postgres:16.
- Finding (kept, documented): "observed" can describe a frame up to about 12 s old (2 s frame age + 10 s poll age); `observed_at` carries the true time. Documented in `senses.py`.

Orion's review round 1 on PR #4797 (7 questions):

- Finding (Q2, real bug): the store's update test compared only the witness fields. A late ack that turns a stored timeout into completed, or a second terminal outcome, left the old status words. Worse, an unwitnessed completed row was not consequential, so the adapter emitted nothing at all for that change.
  - Fix: the change test is now label, verdict or witness fields (`temporal_self_store._REVISED`). The adapter keeps a drive consequential when its timeline holds an earlier failed/timeout/safety/takeover outcome, says "applied after timeout" in the label, and carries `earlier_outcomes` (`sources.embodied_earlier_outcomes`; the reader SQL now selects `timeline`).
  - Evidence: `test_a_late_ack_turning_timeout_into_completed_updates_the_stored_words` (postgres:15), `test_a_late_ack_after_a_timeout_still_emits_and_says_so`.
- Finding (Q3): a rewrite lost the words Orion was first shown, and the second showing looked like a new drive.
  - Fix: each rewrite appends the replaced label, verdict, witness fields and ingested_at to `payload.supersedes`; `now.now_label` prefixes a row with supersedes "revised: ".
  - Evidence: `test_each_revision_keeps_the_words_it_replaced_and_the_now_marks_it`, `test_now_label_marks_a_revised_row`.
- Finding (Q4): a failed health poll cleared the cached answer, so even one missed poll read the camera unreachable while Retina was fine.
  - Fix: a failed poll keeps the last good answer and records the error; `CAMERA_POLL_MAX_AGE_S` = 10 s, above 3 cycles of 2 s wait + 1 s timeout (9 s). The unreachable reason names the last poll error. A flip still writes no durable row: issue #4799.
  - Evidence: `test_two_missed_polls_keep_the_camera_observed`, `test_poll_max_age_tolerates_two_missed_polls`, `test_unreachable_reason_names_the_poll_error`.
- Finding (Q5): no change. Retina's `BodyRingService.witness` answers `late_pair` with `motion_observed` null when no ring frame sits within the gap before the drive or none arrives after it, and `device_down` when the ring is stale; `merge_action_row` keeps `motion_observed` only with `witnessed`.
- Finding (Q6): `down_s` is an upper bound. The label now says "down up to N s". The restart gap is issue #4820.
  - Evidence: `test_link_restored_carries_how_long_the_link_was_down`, `test_body_events_only_now_worthy_kinds_emit`.
- Finding (Q7): `link_restored` had no magnitude, so it sorted NULLS LAST and a felt `link_lost` could be shown without its answer. It now has magnitude 1, the same as `link_lost`. The 20-event floor is `orion/physiology/event_wants.py` `source_salience` (`MIN_SOURCE_HISTORY = 20`).
  - Evidence: `test_magnitude_rules_rank_body_rows_against_each_other`.

Our own review of commit 7d25d83454 (three bugs):

- Finding (severe): the revision never reached the store live. The chronicle's moved-row guard (`Chronicler._drop_moved`) dropped the re-emitted drive, because its `available_at` (sql-writer's `stored_at`) had moved, and logged `temporal_self_moved_rows`. The store's revision branch was only ever tested by calling `INSERT_EVENT_SQL` directly.
  - Fix: a moved `embodied_action` (`REVISABLE_KINDS`) is now sent to the store as a revision (`WindowWrite.revisions`) and never folded a second time; the late probe does the same for a revision that lands late. Every other kind keeps the guard. A move with no data change only updates the stored `available_at`, so the guard stops seeing it as moved. `/health` reports `revision_candidates_total`.
  - Evidence: `test_a_late_ack_revises_the_stored_drive_through_the_chronicle` (Chronicler + real store, postgres:15), `test_a_revised_drive_reaches_the_store_and_is_never_folded_twice`, `test_other_kinds_keep_the_moved_row_guard_beside_a_revised_drive`, `test_a_moved_stored_at_alone_moves_only_the_stored_available_time`. The chronicle tests fail on the old code (verdict stays `timeout`).
- Finding: a revision wrote `salience = EXCLUDED.salience`, which is NULL for a re-read id (`SalienceBook._score` skips stored ids), so every revision erased the rank.
  - Fix: `COALESCE(EXCLUDED.salience, temporal_self_event.salience)`.
  - Evidence: `test_a_revision_without_a_salience_keeps_the_stored_salience`; the chronicle test above checks the rank survives.
- Finding: `_REVISED` compared label text, so a deploy that only rewords labels would mark every re-read drive revised.
  - Fix: compare data fields only (verdict, payload `status`, `reason`, `witness_reason`, `motion_observed`, `earlier_outcomes`). The label is still rewritten when one of them changes. `supersedes` entries now also keep `reason`.
  - Evidence: `test_a_label_wording_change_alone_is_not_a_revision`.

Orion's review round 2 on PR #4797 (9 questions):

- Finding (Q2): a test passed a salience of 0.7 on the revision, which the live path never sends, and asserted it. The report said both "salience is updated" and "salience is kept".
  - Fix: the test stores the revision with no salience, as the chronicle does, and asserts the first-store 0.2. The report now says one thing: a revision keeps the first-store salience.
  - Evidence: `test_failed_drive_stored_first_then_witnessed_shows_the_witness_words`.
- Finding (Q3/Q4): with `NOW_MAX_PER_ORGAN = 2`, a revised old drive could lose both seats to two newer drives with a higher salience.
  - Fix: inside a kind, a revised row (`payload.supersedes`) ranks first, in `NOW_CANDIDATES_SQL` and in `now._kind_key`. A row is only a candidate when its `ingested_at` is after the reader's `since`, and a revision moves `ingested_at`, so a revised candidate is always a revision the reader has not seen. Rule: a revision never re-ranks its salience (issue #4841, Phase 6); it is shown first in its kind once.
  - Evidence: `test_a_chronicle_revised_oldest_lowest_drive_keeps_a_seat_in_the_now` (Chronicler + real store, three rows, revised one oldest with salience 0.1 vs 0.8 and 0.9), `test_a_revised_old_drive_is_not_pushed_out_of_the_now_by_two_newer_drives`, `test_fair_order_puts_a_revised_row_first_in_its_kind_whatever_its_salience`.
- Finding (Q5): `revision_candidates_total` resets on restart.
  - Fix: the chronicle logs `temporal_self_revision_rows window_lo=... count=N ids=...` per window with revisions.
  - Evidence: `test_a_revised_drive_reaches_the_store_and_is_never_folded_twice` checks the line. Live proof of issue #4788 stays the attended session: Juniper declined a synthetic row in the production database.
- Finding (Q6): `dig body car` did not select `detail`, so `fw`, `fw_drift` and `down_s` were invisible.
  - Fix: it selects and prints `detail`.
  - Evidence: `test_body_car_prints_drives_and_body_changes`.
- Finding (Q7): "revised: " and the appended verdict could cut the witness words off a long label.
  - Fix: the operator clause now goes last in an `embodied_action` label, so a cut takes the unverified claim and the verdict, never the witness words.
  - Evidence: `test_a_long_revised_label_keeps_the_witness_words_in_the_now` (a ~190-character takeover-after-timeout label with the `interrupted_manual_takeover` verdict).
- Finding (Q8): nothing in the kit read the words Orion was shown.
  - Fix: `dig body car` adds a felt side: `temporal_self_event` embodied rows, how many times each was revised, and the words the last revision replaced.
  - Evidence: `test_body_car_prints_drives_and_body_changes`.
- Finding (Q9): a camera flip writes no durable row.
  - Fix: the runtime logs a line per camera availability change (`camera leaf observed -> unreachable: <reason>`), at most one a minute; the next line counts the flips it skipped. The durable row (issue #4799) is not in this release.
  - Evidence: `test_a_camera_leaf_flip_logs_one_line`, `test_a_flapping_camera_logs_at_most_one_flip_line_a_minute`.

Our own review of the round-2 commit (code review subagent):

- Finding: a camera flapping across the 2 s observed/stale line would log every 2 s poll.
  - Fix: at most one flip line per `CAMERA_FLIP_LOG_EVERY_S` (60 s), with a count of the skipped flips.
  - Evidence: `test_a_flapping_camera_logs_at_most_one_flip_line_a_minute`.
- Finding: SQL treated any non-null `supersedes` as revised; Python needed a non-empty list.
  - Fix: SQL tests `jsonb_array_length(...) > 0` on an array, the same as `now._revised`.
  - Evidence: the three ranking tests above.
- Finding (kept, documented): a reader that re-reads an old window without moving its cursor sees a revised row lead its kind again. Every row in such a window keeps its place the same way; the `now._revised` docstring says so.

## Restart required

```bash
# After merge, from the clean primary main checkout (the agent who deploys tells Juniper first):
# 1. Hermes: rebuild orion-body-runtime (camera leaf).
# 2. Athena: rebuild orion-durable-runs (Temporal Self insert).
# 3. Athena: rebuild orion-hub (abilities catalog entry). dig body car goes live when the FCC sandbox syncs to main.
```

## Risks / concerns

- Severity: low
- Concern: bumping `ingested_at` makes a revised drive show in the now a second time.
- Mitigation: only embodied_action, only when a data field (status, reason, witness fields, earlier outcomes) really changes; a refold with equal fields is a no-op (tested); the second showing reads "revised: " and the replaced words stay in `payload.supersedes`.
- Severity: low
- Concern: camera fix and witness update are UNVERIFIED on the running system until deployed. Check: `cli status` camera leaf reads observed for 10 minutes; a failed-then-witnessed drive shows the witness words in `GET /temporal-self/now`.
- Mitigation: issues close with `Fixes`; live proof goes in a comment after deploy.
- Severity: low
- Concern: `link_restored` rows now reach the now; a flapping serial link would add two now rows per flap.
- Mitigation: the now caps rows per kind. `link_restored` now has the same magnitude as `link_lost` (Orion review round 1 on PR #4797, question 7).
- Issues opened: issue #4799 (leaf flips leave no durable row). Issues closed by this PR: issue #4790, issue #4789. Issue #4788 stays open until a live `dig body car` / `temporal_self_event` row shows a revised drive (Orion review round 1 on PR #4797, question 1). Issue opened: issue #4820 (a link drop across a runtime restart writes no change row). Issue opened: issue #4841 (a revised drive keeps its first-store salience; re-score at Phase 6).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4797

🤖 Generated with [Claude Code](https://claude.com/claude-code)
