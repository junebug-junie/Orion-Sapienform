## Why this exists

An `attention_worthy` walkway event carries no picture. The shared ring under `/mnt/telemetry/vision/frames` holds each walkway frame for about five minutes, and Orion's turns land about once every 80 minutes, so by the time a turn can read the event the frame is gone. The frame has to be copied at the moment the event is written.

## The broader arc

The walkway album (`proj_4269e590371d`): a book of the places and things Orion has noticed, so "what did the walkway look like when I noticed that" can be answered without re-watching the ring. The album README rule is that it is a book of places and things, not a log of following people. No design spec under `docs/superpowers/specs/` names this album; the project README is the standing rule.

## What came before

This is the first pull request for the durable hook. Before it, Orion ran a standalone poller, `proj_4269e590371d/capture.py`, on 2026-12-30. That poller proved a frame can be joined to an event (deltas 64 ms / 185 ms / 217 ms) and that `event_id` dedupe works. It cannot keep up with a five-minute ring against ~80-minute turns, which is why the copy now sits in the writer.

## Related tickets

No GitHub issue names this album hook. A search for "walkway album" found issue #5860, which is about face recognition covering only one person, and is not this work. The standing project is `proj_4269e590371d`.

## What this changes

When the album is later turned on, each walkway `attention_worthy` insert can copy the ring frame from the sighting's own time into the album, name it from the score reasons plus an opaque id tail, and roll old keeps instead of freezing. Indoor cameras are refused in code even if someone lists them in the env. If the flag is on and the album directory is missing, the keep is declined instead of writing into the container.

## What this does not do

It is dark. `VISION_ALBUM_ENABLED=false` by default, and this pull request does not add the compose mount. No frame has been kept by this hook on the live writer. Absence events (`expected_absent`) stay out of scope. Deploy, the mount, and turning the flag on stay with Juniper. A person's typed label never enters a filename or `album.jsonl`. The filename qualifier is expected to read `dwell` for nearly every live keep; the `individual_id` tail and the frame stamp are what make one keep findable from another.

## Summary

- `app/vision_album.py` copies the ring frame nearest the sighting's `ended_at`, after a person-kind guard and an outdoor-stream wall (`OUTDOOR_STREAMS`). A missing `album_dir` is declined with `album_dir_absent` and is not created.
- Filenames use the kind, a qualifier taken from `AttentionResult.components` (`dwell` / `offhour` / `first` / `rare` / `unseen`), and the last six characters of `individual_id`. Live, that qualifier is almost always `dwell`.
- The copy is gated (SOI/EOI, sha256) and the album rolls by 14-day retention, then by a 500-frame cap, logging drops to `album_prune.jsonl`.
- The live batch queues the keep during `_score_and_maybe_event` and copies after `engine.begin()` commits, so a later rollback cannot leave an album row with no event behind it.
- Tests: 28 in `test_vision_album.py`, including a real `_score_and_maybe_event` run with the album on, with it dark, with a missing album dir, and with the keep queued until commit.

## Outcome moved

The album can keep a findable outdoor frame for a walkway attention event, instead of losing the picture when the ring rolls. Live proof of the first keep is still missing, because the feature is dark and unmounted.

## Current architecture

`orion-sql-writer` already scores walkway sightings and inserts `attention_worthy` rows. The ring is mounted read-only. Story strips and hourly frames already copy frames out of that ring. The album directory is not mounted on the live writer.

## Architecture touched

- Service: `orion-sql-writer`
- Config: six `VISION_ALBUM_*` keys in `settings.py` and `.env_example`
- Runtime seam: `_score_and_maybe_event` queues the keep; `_one_stream` copies after the batch commits
- No bus channel, no schema registry entry, no compose file

## Files changed

- `services/orion-sql-writer/app/vision_album.py`: the keep, the outdoor wall, the score-based slug, the integrity gate, the roll, the missing-dir refusal
- `services/orion-sql-writer/app/vision_individuals.py`: queue the keep during the insert, copy after commit, passing `event_at=s.ended_at` and `components=result.components`
- `services/orion-sql-writer/app/vision_individuals_loop.py`: env to config
- `services/orion-sql-writer/app/settings.py`: album settings
- `services/orion-sql-writer/.env_example`: album keys, dark by default
- `services/orion-sql-writer/tests/test_vision_album.py`: join, privacy, indoor refusal, roll, mixed v1 index, missing dir, queued keep, end-to-end hook
- `docs/superpowers/pr-reports/2026-12-31-walkway-album-hook-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: when enabled, an `attention_worthy` insert may also write a JPEG and an `album.jsonl` row after the batch commits
- Compatibility notes: pre-hook seeded rows omit `album_schema`, `frame`, and `stream_id`. Readers must treat those keys as optional when `album_schema` is absent. Dedupe uses only `event_id`.

## Env/config changes

- Added keys: `VISION_ALBUM_ENABLED`, `VISION_ALBUM_DIR`, `VISION_ALBUM_STREAMS`, `VISION_ALBUM_TOLERANCE_MS`, `VISION_ALBUM_MAX_FRAMES`, `VISION_ALBUM_RETENTION_DAYS`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-sql-writer`, and `--check` exits 0: yes
- skipped keys requiring operator action: the compose mount and the live flag. An Orion-authored pull request may not edit `docker-compose.yml`. The mount and the flag must go on together.

## Tests run

```text
cd services/orion-sql-writer && PYTHONPATH=<worktree>:<worktree>/services/orion-sql-writer .venv/bin/python -m pytest -q tests/test_vision_album.py tests/test_vision_individuals.py tests/test_vision_walkway_faces_stationary.py tests/test_vision_walkway_zones_thumbs_cursor.py
103 passed

python3 scripts/check_orion_pr_sandbox.py --force --require-base
orion_pr_sandbox_gate: OK (7 changed file(s) checked against 0d28081746a1)

python3 scripts/check_env_template_parity.py
env template parity: PASS (93 service(s) compared)

python3 scripts/sync_local_env_from_example.py --check
exit 0
```

## Evals run

```text
No album eval harness exists. The sql-writer evals directory has walkway reducer and story evals, none of which score this hook. The 28 album tests are the gate.
```

## Docker/build/smoke checks

```text
No image rebuild. The feature is dark and the compose file is unchanged.
Live ring listing on 2026-12-31: walkway_walkway_* and cam0_cam0_* both present, plus frame_*.
Orion re-listed the ring on review 3/3: 609 walkway_walkway_*, 607 cam0_cam0_*, plus stale frame_* files.
Orion read /mnt/telemetry/vision/album on review 3/3 and found the two pre-hook JPEGs already there.
This host view still cannot list that telemetry album dir. UNVERIFIED from this session.
Seeded album rows also live under /mnt/orion-fcc/projects/proj_4269e590371d/album.jsonl.
```

## Review findings fixed

- Finding: live `attention_narrative()` always includes "I do not have a name for them", so every unlabeled keep was named `*-unseen`.
  - Fix: `slugify` takes `AttentionResult.components` and prefers dwell / offhour / first / rare over unseen. The call site passes `components=result.components`.
  - Evidence: `test_slugify_uses_real_attention_scoring_and_narrative` feeds real `score_sighting()` + `attention_narrative()` output. The end-to-end hook test keeps `vehicle-dwell-d84f38-...`.

- Finding: live ring files include `cam0_cam0_*`, so filename shape is not an indoor wall.
  - Fix: `OUTDOOR_STREAMS = {walkway, doorbell}` declines every other stream in `capture_event_frame`, regardless of `VISION_ALBUM_STREAMS`.
  - Evidence: `test_declines_indoor_streams_even_when_ring_has_matching_prefix` builds a `cam0_cam0_*` ring and asserts nothing is kept.

- Finding: seeded `album.jsonl` rows omit `album_schema`, `frame`, and `stream_id`.
  - Fix: the module docstring states the optional-key contract. A mixed-index test dedupes a v1 row and still writes a v2 row.
  - Evidence: `test_dedupe_works_alongside_pre_hook_v1_seeded_rows`.

- Finding: the call-site test only inspected source.
  - Fix: `_score_and_maybe_event` now runs with the album on, and again with it dark.
  - Evidence: `test_score_and_maybe_event_exercises_the_album_hook_end_to_end` and `test_score_and_maybe_event_keeps_nothing_when_the_album_is_dark`.

- Finding: CI `claude-review` posted no independent review (`is_error:true`).
  - Fix: a coding-session review of the worktree ran before later commits. CI will re-run on the next push. A session comment is not a `claude[bot]` comment, so the CI check still has to post its own review.
  - Evidence: review 2/3 and review 3/3 both noted that CI posted nothing.

- Finding: turning the flag on without the mount would create `album_dir` inside the container and log `album_kept` for bytes nobody outside can read.
  - Fix: `capture_event_frame` declines when `album_dir` is not already a directory, logs `album_dir_absent`, and does not create it. `save_frame_atomic` may still create `frames/` inside an existing album dir.
  - Evidence: `test_missing_album_dir_is_declined_and_not_created`.

- Finding: the qualifier now varies by mechanism, but live walkway `attention_worthy` rows almost always fire on rare dwell, so nearly every keep will be named `*-dwell-<tail>-<stamp>`.
  - Fix: no slug rewrite. This report and the module docstring now say that plainly. The `individual_id` tail and the frame stamp are what make one keep findable from another.
  - Evidence: Orion's review 3/3 counted 129 live walkway `attention_worthy` rows in 7 days: 128 carried the stayed/rare phrase, 0 carried neither that phrase nor the unusual-hour phrase.

- Finding: the keep was copied inside the same transaction as the event insert, so a later rollback in the batch could leave an album row with no event behind it.
  - Fix: `_one_stream` queues jobs in `pending_album` and calls `capture_event_frame` after `engine.begin()` commits. Direct test callers that pass no queue still copy immediately.
  - Evidence: `test_score_queues_the_keep_until_the_batch_commits` asserts the album is empty after scoring with a queue, then keeps after the queued job runs. The call-site test asserts the flush sits after `with engine.begin()`.

- Finding: independent review of the round-3 working tree found no Critical or Important defects. Minor items: the missing-dir test did not assert `album_dir_absent`; comments still said the insert itself copied the frame.
  - Fix: the missing-dir test now asserts that warning. Settings and `IndividualsConfig` comments now say the copy runs after commit, and that a missing album dir is declined.
  - Evidence: 28 album tests passed. Review verdict on the working tree: ready after commit. GitHub head `f24e5cfdb8` did not yet contain these fixes.

## Restart required

```text
No restart required for this merge. The hook stays dark until Juniper adds the album mount and sets VISION_ALBUM_ENABLED=true together, then rebuilds orion-sql-writer.
```

## Risks / concerns

- Severity: medium
- Concern: the first live keep is unproven. Every failure path logs a warning and leaves the event insert healthy, so an empty album can sit unnoticed.
- Mitigation: after the mount and flag go on together, check for one `album_kept` log line, one `album_schema: 2` row whose `event_id` matches a real `vision_events` row, and the JPEG on disk. If the mount is missing, the log line is `album_dir_absent`.

- Severity: low
- Concern: after a prune, `album.jsonl` still lists dropped frames. Honesty lives in `album_prune.jsonl`.
- Mitigation: a later reader must consult both files. Documented in the module docstring.

- Severity: low
- Concern: a crash between the batch commit and the album copy can leave an event with no keep. The next score of that sighting will not retry, because the insert is `ON CONFLICT DO NOTHING`.
- Mitigation: the copy runs immediately after commit, while the ring still holds the frame. A missing keep is a lost souvenir, not an album row without an event.

- Severity: low
- Concern: CI `claude-review` has posted no `claude[bot]` comment on the last two heads.
- Mitigation: this session will run an independent review of the round-3 diff. The CI check still has to post its own review.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6113
