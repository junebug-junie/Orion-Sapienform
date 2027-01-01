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

Two things the second review round made true rather than implied. The keep is **queued at the insert and copied after the batch transaction commits**, so an `album.jsonl` row never exists without a committed `vision_events` row behind it. And the album directory must **already be mounted**: with the flag on and the mount missing, the hook declines with an `album_dir_absent` warning instead of creating the path inside the container and logging every invisible keep as a success.

## What this does not do

It is dark. `VISION_ALBUM_ENABLED=false` by default, and this pull request does not add the compose mount. No frame has been kept by this hook on the live writer. Absence events (`expected_absent`) stay out of scope. Deploy, the mount, and turning the flag on stay with Juniper. A person's typed label never enters a filename or `album.jsonl`. The filename qualifier is expected to read `dwell` for nearly every live keep; the `individual_id` tail and the frame stamp are what make one keep findable from another.

What the album will look like, stated plainly: at the live threshold the qualifier in a filename is almost always **`dwell`**. 116 walkway `attention_worthy` rows in the 7 days to 2027-01-01, 115 of them carrying "they stayed … where … is already rare"; `long_dwell_component` is `min(1, dwell / (2*dwell_rare_sec))`, so the 0.5 gate in the name is exactly `dwell >= dwell_rare_sec`, the same condition that writes that sentence. `offhour` appears when the hour is unusual and the dwell is not. `first` / `rare` / `unseen` / `noted` are unreachable at the live 0.70 threshold — with `long_dwell` and `unusual_time` both under their 0.5 gate the best possible score is `0.25 + 0.15 + 0.4999*(0.30+0.30) = 0.69994`, which never fires — and the tests reach them by lowering `attention_threshold`. So the qualifier is not the lookup key. **The last six characters of `individual_id` and the frame's own timestamp are what make a keep findable**; the qualifier says roughly why, and will read `dwell` for nearly every keep.

## Summary

- `app/vision_album.py` copies the ring frame nearest the sighting's `ended_at`, after a person-kind guard and an outdoor-stream wall (`OUTDOOR_STREAMS`).
- Filenames use the kind, a qualifier taken from `AttentionResult.components` (`dwell` / `offhour` / `first` / `rare` / `unseen`), and the last six characters of `individual_id`. Live, that qualifier is `dwell` almost every time; the id tail and the frame stamp are the lookup keys.
- The copy is gated (SOI/EOI, sha256) and the album rolls by 14-day retention, then by a 500-frame cap, logging drops to `album_prune.jsonl`.
- `_score_and_maybe_event` **queues** the keep in a required `pending_keeps` list; `_one_stream` copies it through `_run_album_keeps` after its `engine.begin()` block closes. One failing keep is a log line, not a lost cycle.
- A missing `VISION_ALBUM_DIR` mount is declined with `album_dir_absent` and nothing is created: the hook never makes the album directory, only `<album>/frames` under a directory the operator mounted.
- All seven `VISION_ALBUM_*` keys reach the hook, including `VISION_ALBUM_MIN_AGE_SEC` (the half-written-frame guard).
- Tests: 33 in `test_vision_album.py`, including a real `_score_and_maybe_event` run with the album on (queue only, then the commit-time copy) and with it dark, and a check that a frame younger than `VISION_ALBUM_MIN_AGE_SEC` is declined.

## Outcome moved

The album can keep a findable outdoor frame for a walkway attention event, instead of losing the picture when the ring rolls. Live proof of the first keep is still missing, because the feature is dark and unmounted.

## Current architecture

`orion-sql-writer` already scores walkway sightings and inserts `attention_worthy` rows. The ring is mounted read-only. Story strips and hourly frames already copy frames out of that ring. The album directory is not mounted on the live writer.

## Architecture touched

- Service: `orion-sql-writer`
- Config: seven `VISION_ALBUM_*` keys in `settings.py` and `.env_example`
- Runtime seam: `_score_and_maybe_event` queues, `_one_stream` copies after its transaction closes
- No bus channel, no schema registry entry, no compose file

## Files changed

- `services/orion-sql-writer/app/vision_album.py`: the keep, the outdoor wall, the score-based slug, the integrity gate, the roll, the missing-mount refusal
- `services/orion-sql-writer/app/vision_individuals.py`: the insert-time queue (`pending_keeps`, required), the post-commit `_run_album_keeps`, `event_at=s.ended_at`, `components=result.components`, and every album knob passed through
- `services/orion-sql-writer/app/vision_individuals_loop.py`: env to config, including `album_min_age_sec`
- `services/orion-sql-writer/app/settings.py`: album settings, `VISION_ALBUM_MIN_AGE_SEC` added
- `services/orion-sql-writer/.env_example`: album keys, dark by default
- `services/orion-sql-writer/tests/test_vision_album.py`: join, privacy, indoor refusal, roll, mixed v1 index, end-to-end hook (queue then commit-time copy), missing-mount refusal, knob plumbing, live-threshold qualifier reachability, min-age skip
- `services/orion-sql-writer/README.md`: operator note for the dark album hook, the missing mount, and the min-age skip
- `services/orion-sql-writer/tests/test_vision_walkway_faces_stationary.py`: call site gained the required `pending_keeps` argument
- `docs/superpowers/pr-reports/2026-12-31-walkway-album-hook-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: when enabled, an `attention_worthy` insert may also write a JPEG and an `album.jsonl` row after the batch commits
- Compatibility notes: pre-hook seeded rows omit `album_schema`, `frame`, and `stream_id`. Readers must treat those keys as optional when `album_schema` is absent. Dedupe uses only `event_id`.

## Env/config changes

- Added keys: `VISION_ALBUM_ENABLED`, `VISION_ALBUM_DIR`, `VISION_ALBUM_STREAMS`, `VISION_ALBUM_TOLERANCE_MS`, `VISION_ALBUM_MAX_FRAMES`, `VISION_ALBUM_RETENTION_DAYS`, `VISION_ALBUM_MIN_AGE_SEC`
- Read at the call site: `VISION_ALBUM_ENABLED` gates the queue, `VISION_ALBUM_DIR` and `VISION_ALBUM_STREAMS` arrive as `album_dir` / `stream_id`, and the four windows (`tolerance_ms`, `max_frames`, `retention_days`, `min_age_sec`) are passed through by name. A test asserts each of those four `cfg.` names appears in the queued keep, so an env line cannot sit unused.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-sql-writer`, and `--check` exits 0: yes. The live file gained `VISION_ALBUM_MIN_AGE_SEC=2`.
- skipped keys requiring operator action: the compose mount and the live flag. An Orion-authored pull request may not edit `docker-compose.yml`. The mount and the flag must go on together: with the flag on and no mount, every keep is now declined with `album_dir_absent`.

## Tests run

```text
Round 3 (2027-01-01), in the branch worktree after merging Athena's commit
fde0809106 (same three findings, independently implemented), PYTHONPATH set to the
worktree so the tests import this branch and not the main checkout:

PYTHONPATH=<worktree>:<worktree>/services/orion-sql-writer python -m pytest -q \
  services/orion-sql-writer/tests/test_vision_album.py
32 passed

PYTHONPATH=<worktree>:<worktree>/services/orion-sql-writer python -m pytest -q \
  services/orion-sql-writer/tests/test_vision_walkway_faces_stationary.py \
  services/orion-sql-writer/tests/test_vision_walkway_zones_thumbs_cursor.py \
  services/orion-sql-writer/tests/test_vision_individuals.py
75 passed

PYTHONPATH=<worktree> python -m pytest -q \
  tests/test_check_settings_defaults.py tests/test_report_dead_env_keys.py \
  tests/test_env_key_single_source.py
76 passed, 1 skipped  (env-key parity for the new VISION_ALBUM_MIN_AGE_SEC)

python3 scripts/check_orion_pr_sandbox.py --force --require-base
orion_pr_sandbox_gate: OK (8 changed file(s) checked against 0d28081746a1)

Independent review of head 99d5d23f24 (2027-01-01), same worktree:

PYTHONPATH=<worktree>:<worktree>/services/orion-sql-writer python -m pytest -q \
  services/orion-sql-writer/tests/test_vision_album.py
33 passed

PYTHONPATH=<worktree>:<worktree>/services/orion-sql-writer python -m pytest -q \
  services/orion-sql-writer/tests/test_vision_album.py \
  services/orion-sql-writer/tests/test_vision_walkway_faces_stationary.py \
  services/orion-sql-writer/tests/test_vision_walkway_zones_thumbs_cursor.py \
  services/orion-sql-writer/tests/test_vision_individuals.py
108 passed
```

Environment note, because it cost a false failure: the shared test venv had no
`sqlalchemy`, so the two tests that actually execute `_score_and_maybe_event`
errored on import until `pip install sqlalchemy` (2.1.10) was run in the venv.
`test_vision_walkway_faces_stationary.py` also had to gain the new required
`pending_keeps` argument — it is listed as a changed file because of that.
`scripts/check_env_template_parity.py` prints "PASS (0 service(s) compared)"
from a worktree, and `sync_local_env_from_example.py --check` prints 0 keys
checked across 95 services: both exit 0 without comparing anything, so neither
one verified the new key, and the root suite above is what did.

## Evals run

```text
No album eval harness exists. The sql-writer evals directory has walkway reducer and story evals, none of which score this hook. The 32 album tests are the gate.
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
  - Evidence: `test_score_and_maybe_event_exercises_the_album_hook_end_to_end` and `test_score_and_maybe_event_keeps_nothing_when_the_album_is_dark`. After the queue change, the dark test also asserts the pending list stays empty and the post-commit flush keeps nothing.

- Finding: CI `claude-review` posted no independent review. On head `8cb2b5ad` the job ran, `is_error:false`, `permission_denials_count:1`, and posted no `claude[bot]` comment. A rerun failed the same way.
  - Fix: an independent review of head `8cb2b5ad` ran in this session. It found the GitHub description stale and the dark-path test no longer proving the album stays off. The dark test now asserts an empty queue. The GitHub body is updated to this report. A session comment is not a `claude[bot]` comment, so the CI check still has to post its own review.
  - Evidence: 107 passed across the album and individuals tests after the dark-test fix. CI `claude-review` remains red until `claude[bot]` posts.

- Finding: independent review of head `99d5d23f24` found two gaps. `VISION_ALBUM_MIN_AGE_SEC` was plumbed and never proven: no test declined a whole JPEG younger than the window. The sql-writer README documented hourly frames and story strips, and said nothing about the album hook.
  - Fix: `test_a_frame_younger_than_min_age_is_not_kept` declines a 1-second-old whole JPEG at `min_age_sec=2`, then keeps a 3-second-old frame. Removing the `mature_ms` filter makes that test fail. The README now has a short album section: dark by default, mount required, indoor and person subjects declined, min-age skip.
  - Evidence: with the filter removed, the new test failed (`assert {album row} is None`). With the filter restored, it passed.

- Finding: the report and one test docstring still said 129 walkway `attention_worthy` rows in 7 days, 128 with the dwell sentence. A fresh read on 2027-01-01 found 116 rows, 115 with that sentence.
  - Fix: both counts now name that read. The qualitative claim is unchanged: the filename qualifier will read `dwell` almost every time.
  - Evidence: `python3 scripts/orion_sql_read.py` returned 116 and 115.

- Finding (Athena, independently, in `fde0809106`): the same three — an unmounted album dir got created and logged as `album_kept`; the qualifier almost always reads `dwell`; the keep was copied inside the event's own transaction.
  - Fix: her commit landed on the remote branch while this round's commit `35fadc491a` was being pushed, so the branch was merged rather than forced. One implementation survived each: the guard is in `capture_event_frame`, and the queue is the **required** `pending_keeps` argument with `_run_album_keeps` after the transaction.
  - Evidence: the merge kept her `ON CONFLICT DO NOTHING` crash caveat in the docstring and dropped her duplicate `album_dir_absent` guard and duplicate tests (`test_missing_album_dir_is_declined_and_not_created`, `test_score_queues_the_keep_until_the_batch_commits`), both superseded by `test_an_album_directory_the_writer_invented_is_declined_loudly` and the end-to-end queue test. Her version left an inline copy path for callers that pass no queue; the merged code has none, because that path is exactly how a keep gets back inside a transaction.

### Round 3 (my review 3/3 and CallSyne's reviews 4/3–9/3, 2027-01-01)

- Finding (mine, 1/1 of that round): with `VISION_ALBUM_ENABLED=true` and no `VISION_ALBUM_DIR` mount, `save_frame_atomic`'s `makedirs(..., exist_ok=True)` built the album inside the container layer and every keep logged as `album_kept` — invisible, gone at the next rebuild, reported as success.
  - Fix: `capture_event_frame` declines with an `album_dir_absent` warning when the album directory does not exist, and creates nothing; it still creates `<album>/frames` under a directory the operator mounted.
  - Evidence: `test_an_album_directory_the_writer_invented_is_declined_loudly` asserts the decline, the log line, and `os.listdir(tmp_path) == ["ring"]` — no directory, no index, no frames dir. The live writer has no album mount, which is exactly the state this catches.

- Finding (mine): the copy ran inside the same `engine.begin()` block as the event insert, and that insert was the last statement in the block, so a later failure would roll the row back and leave a frame plus an `album.jsonl` row whose event no longer exists.
  - Fix: `_score_and_maybe_event` no longer imports or calls the hook; it appends the keep to a **required** `pending_keeps` list. `_one_stream` runs `_run_album_keeps(pending_keeps)` after the transaction closes; a raise in one keep is a log line and does not stop the rest.
  - Evidence: `test_the_copy_runs_after_the_commit_never_inside_the_transaction` (no `capture_event_frame` in the scoring function, queue before `with engine.begin()`, copy after, argument has no default), `test_score_and_maybe_event_exercises_the_album_hook_end_to_end` (after the scoring call the album is still empty; `_run_album_keeps` then returns 1), `test_a_failing_keep_never_stops_the_others`.

- Finding (mine): the qualifier varied by mechanism but not in practice. Stated plainly in "What this does not do" above rather than papered over.
  - Evidence: `test_only_dwell_and_offhour_can_be_named_at_the_live_threshold` derives the bound from the shipping `WEIGHTS` (`0.25 + 0.15 + 0.4999*(0.30+0.30) = 0.69994 < 0.70`) and checks the real `score_sighting()` output.

- Finding (CallSyne 5/3 and 9/3 #10): `min_age_sec` had no settings key, no env line, no `.env_example` entry, and the call site never passed it, so the frame-maturity window could never be set.
  - Fix: `VISION_ALBUM_MIN_AGE_SEC` added to `settings.py` and `.env_example`, `album_min_age_sec` added to `IndividualsConfig` and to `individuals_config()`, and the queued keep now carries `"min_age_sec": cfg.album_min_age_sec`.
  - Evidence: `test_the_roll_knobs_reach_the_config_from_the_env` now drives four knobs from the env and compares the values (0.5 for the new one), and `test_the_call_site_hands_the_hook_the_sightings_own_clock` asserts all four `cfg.` names appear in the queued keep.

- Not a defect, checked against the code: CallSyne 4/3 said `_qualifier_from_components` reads the wrong component keys. The keys are identical — `app/vision_album.py:176-187` reads `long_dwell`, `unusual_time`, `few_prior_sightings`, `unknown`, which is exactly the dict built at `app/vision_attention_score.py:114-119`. No branch is a key-mismatch dead branch; the only dead-at-live-threshold part is the arithmetic in the finding above.

- Not a defect, checked against the code: CallSyne 6/3 and 9/3 #11 said the name uses `dwell >= rare` while the narrative uses a strict `>`. `app/vision_attention_score.py:143` is `dwell_sec >= dwell_rare_sec`, the same boundary as the 0.5 gate on `long_dwell` (`component = dwell / (2*rare)`).
  - Evidence: `test_the_name_and_the_sentence_use_the_same_dwell_boundary` runs both at 120.0, 120.0001 and 119.0 seconds with `dwell_rare_sec=120.0`: at the boundary the sentence says "stayed … already rare" **and** the name is `dwell`; just under, neither does.

- Already fixed before those reviews, in `aef83f179c` (round 2): the unbounded read of `album.jsonl` in `seen_event_ids` (it streams line by line and keeps only the `event_id` set) and `_run_album_keeps` being unreachable from production (it is called at the end of `_one_stream`, which the cycle runs).

- Out of this pull request: CallSyne 9/3 findings on `roll_live_test.py` (`_env_float` tests, and `--check` printing "no keeps found yet" and exiting 0 while the feature is dark). That script is not in this diff and not in the repository — `git diff --name-only origin/main...HEAD` lists nine files, none of them `roll_live_test.py`; the live check lives in the project folder `proj_4269e590371d/`. The critique of its `--check` is fair and belongs to that script: with the flag dark, "nothing kept" must read as *not running*, not as *healthy*. It is not fixed in this pull request, because this pull request does not contain it; it belongs to that script.

- Not a defect, checked against the code: CallSyne 9/3 #12 said `prune_album` opens `album_prune.jsonl` for append on every call, so a plain keep leaves a 0-byte file. The `open(..., "a")` is inside `if removed:` (`app/vision_album.py`, tail of `prune_album`).
  - Evidence: `test_a_keep_that_prunes_nothing_leaves_no_prune_file` keeps one frame and asserts `album_prune.jsonl` is never created.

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

- Severity: medium
- Concern: CI `claude-review` has posted no `claude[bot]` comment on this pull request. The same job failed on PR #6127 and PR #6120. Last successful `claude[bot]` review was PR #6083 on 2026-12-30.
- Mitigation: this session reviewed the current head and fixed the min-age test gap and the missing README note. The CI check still has to post its own `claude[bot]` review.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6113
