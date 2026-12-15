## Why this exists

On every turn, Hub tells Orion "Room: haven't seen anything recently", even when the office camera stored a scene two minutes ago. The lookup behind that line has failed every time since at least 2026-12-09. On 2026-12-15 it failed 174 times by 17:06Z.

The scene itself still reached Orion by another line ("On the office camera just now: ..."). So Orion has been reading two lines that contradict each other. What was missing is a true Room line: how long ago the room was seen, and who is in view.

## The broader arc

Room-arrival attention: noticing someone come in, looking closer, and telling Orion what was seen. Design: `docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md`.

## What came before

- PR #4627 added the "named scene" lookup that fails here.

## Related tickets

- Hub's room lookup fails on every turn: issue #4901. This fixes it.
- A room arrival never starts the closer camera look, so no named scenes exist yet: issue #5119. Not fixed here.

## What this changes

Orion's Room line is true again, for example "Room (seen 2 min ago): Someone has been in view for 10 minutes. Same scene as the camera line below." If the named-scene lookup ever fails again, the Room line still arrives.

## What this does not do

- It does not make named scenes appear. None have ever been stored (issue #5119).
- It is not live until Hub is rebuilt.

## Summary

- The named-scene query now reads the `entities` column as text. The column is `jsonb`, and Postgres has no `LIKE` for that type.
- A failed named-scene query is now rolled back. Before, Postgres refused the room query that came next on the same connection.
- The room query now skips three kinds of row that could have reached the Room line without a label: a named scene that failed its own check, a single-frame camera caption, and a walkway grade.
- A scene that the camera line already says is not repeated on the Room line.
- The placeholder used when no room camera is configured no longer contains a NUL byte, which Postgres refuses.
- New tests run this read against a real Postgres, and CI fails if they do not all run.

## Outcome moved

Failure mode removed, in tests and in a read-only run of the fixed query against the live database. Live turns are UNVERIFIED until Hub is rebuilt.

## Current architecture

`fetch_latest_percept` asks for a recent named scene first, then for the newest room scene, on one connection. The tests ran only on SQLite, which accepts both queries.

## Architecture touched

The shared situation brief in `orion/situational`, and one CI workflow.

## Files changed

- `orion/situational/perception_reader.py`: the query fixes
- `orion/situational/context.py`: the Room line does not repeat the camera line
- `orion/situational/tests/test_perception_reader_pg.py`: Postgres tests on the 11-column live table shape
- `orion/situational/tests/test_hub_situation_perception.py`, `test_room_percept_stream_filter.py`: Room line test; the SQLite table gains `event_type`
- `.github/workflows/session-scope-tests.yml`: runs the Postgres tests on a disposable Postgres
- `docs/superpowers/pr-reports/2026-12-15-named-scene-jsonb-pr.md`: this report

## Schema / bus / API changes

None.

## Env/config changes

None. No `.env_example` change, so no env sync was needed.

## Tests run

```text
test_perception_reader_pg.py on a disposable postgres:15: 12 passed
Without the original fix: the first 6 of these failed. Without the room query's new filter: 3 of 12 failed.
orion/situational/tests without a database: 310 passed, 13 skipped (they need a database)
orion-cortex-exec tests/test_situation_perception_context.py: 56 passed
```

## Evals run

None. This is a broken read, and no eval harness covers it.

## Docker/build/smoke checks

The fixed reader (before the review round's row filter) was run against the live database in a read-only session at 17:17Z on 2026-12-15. It returned the cam0 scene from 17:11:53Z. The first call took 68 ms, later ones 2-3 ms.

## Review findings fixed

- Finding (subagent review): with no room camera configured, the placeholder id held a NUL byte, so Postgres refused both reads.
  - Fix: a plain-text placeholder.
  - Evidence: `test_no_room_cameras_configured_still_reads_legacy_rows`
- Finding (Orion, round 1): the same scene would appear on two lines.
  - Fix: the Room line points to the camera line when the text is the same.
  - Evidence: `test_a_scene_the_camera_line_already_says_is_not_said_twice`
- Finding (from Orion's round 1 question on row types): an ungrounded named scene, a single-frame caption or a walkway grade could reach the Room line unlabelled.
  - Fix: the room query skips them.
  - Evidence: `test_a_newer_row_that_is_not_a_room_percept_never_reaches_the_room_line`
- Finding (Orion, round 1): the test table had 6 columns, the live one has 11; the CI skip check could misread the output.
  - Fix: the table comes from the repo's copy of live column types; CI requires an all-passed summary.

## Restart required

Only `orion-hub` builds this line for chat turns today. Three other services carry the file (`orion-cortex-exec`, `orion-durable-runs`, `orion-vision-council`) and can pick it up at their next rebuild. After merge, from the primary `main` checkout, with Juniper's yes first:

```bash
ORION_DEPLOY_ASK="rebuild orion-hub for the room scene fix; Hub is down about 3 to 4 minutes" scripts/safe_docker_build.sh orion-hub up -d --build
```

The last Hub restart took 3 min 24 s from container start to ready (2026-12-15 16:56:51Z to 17:00:15Z). This fix can wait and share a restart with other Hub work.

Done when the stored prompt of a new turn (`cockpit_turn_sighting`, stage `motor_boot`) has a "Room (seen N min ago)" line, and Hub's log has no `situation_named_scene_read_failed` since the rebuild.

## Risks / concerns

- Severity: low
- Concern: the camera line can still hold two near-identical captions, because it keeps the two newest distinct ones. That is unchanged here.
- Mitigation: none needed for this fix; both captions are true and recent.
- Issues opened: none. Issues closed: issue #4901 on merge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5160
