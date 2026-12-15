## Why this exists

On every turn, Hub tells Orion "Room: haven't seen anything recently", even when the office camera stored a scene two minutes ago. The lookup behind that line has failed every time since at least 2026-12-09. On 2026-12-15 it failed 174 times by 17:06Z.

The scene itself still reached Orion by another line ("On the office camera just now: ..."). So Orion has been reading two lines that contradict each other. What was missing is a true Room line: how long ago the room was seen, and who is in view when the camera sees someone.

## The broader arc

Room-arrival attention: noticing someone come in, looking closer, and telling Orion what was seen. Design: `docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md`.

## What came before

- PR #4627 added the "named scene" lookup that fails here.

## Related tickets

- Hub's room lookup fails on every turn: issue #4901. This fixes it.
- A room arrival never starts the closer camera look, so no named scenes exist yet: issue #5119. Not fixed here.

## What this changes

Orion's Room line is true again, for example "Room (seen 2 min ago): A door, a chair, a table, and a desk are visible in the scene." When the camera sees a person, the line also says how long they have been in view. If the named-scene lookup ever fails again, the Room line still arrives.

## What this does not do

- It does not make named scenes appear. None have ever been stored (issue #5119).
- It does not say who is in view today. The office camera has recorded nobody since 2026-12-09 (issue #5197).
- It is not live until Hub is rebuilt.

## Summary

- The named-scene query now reads the `entities` column as text. The column is `jsonb`, and Postgres has no `LIKE` for that type.
- A failed named-scene query is now rolled back. Before, Postgres refused the room query that came next on the same connection.
- The room query now skips three kinds of row that could have reached the Room line without a label: a named scene that failed its own check, a single-frame camera caption, and a walkway grade.
- A bare "A person was detected on camera." row no longer hides a room scene that is still fresh. It is used only when there is no fresh scene. Who is in view comes from a different source.
- A named scene 15 to 30 minutes old no longer hides a fresh room scene. The age check would have refused it, and the Room line would have been empty.
- When the newest scene is too old to show, Hub now logs `situation_room_percept_stale age_sec=... max_age_sec=...`. Before, that looked the same as a failed read.
- The placeholder used when no room camera is configured no longer contains a NUL byte, which Postgres refuses.
- New tests run this read against a real Postgres, and CI fails if they do not all run.

## Outcome moved

Failure mode removed, in tests and in a read-only run of the fixed query against the live database. Live turns are UNVERIFIED until Hub is rebuilt.

## Current architecture

`fetch_latest_percept` asks for a recent named scene first, then for the newest room scene, on one connection. The tests ran only on SQLite, which accepts both queries.

## Architecture touched

One shared reader, `orion/situational/perception_reader.py`, and one CI workflow.

## Files changed

- `orion/situational/perception_reader.py`: the query fixes
- `orion/situational/context.py`: passes the age limit to the reader, and logs a scene refused for its age
- `orion/situational/tests/test_hub_situation_perception.py`: checks that log line
- `orion/situational/tests/test_perception_reader_pg.py`: Postgres tests on the 11-column live table shape
- `orion/situational/tests/test_room_percept_stream_filter.py`: the SQLite table gains `event_type`
- `.github/workflows/session-scope-tests.yml`: runs the Postgres tests on a disposable Postgres
- `docs/superpowers/pr-reports/2026-12-15-named-scene-jsonb-pr.md`: this report

## Schema / bus / API changes

None.

## Env/config changes

None. No `.env_example` change, so no env sync was needed.

## Tests run

```text
test_perception_reader_pg.py on a disposable postgres:15: 16 passed
Without the original fix: the first 6 of these failed. Without the room query's filter: 3 failed. Without the preference for a fresh scene: 1 failed.
orion/situational/tests without a database: 308 passed, 17 skipped (they need a database)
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
- Finding (Orion, round 1): the same scene will appear on two lines.
  - Not changed: a first try compared the text and dropped the repeat. A second subagent review showed it could match another camera's caption and lose the fact that someone was in the room, so it was removed. See Risks.
- Finding (from Orion's round 1 question on row types): an ungrounded named scene, a single-frame caption or a walkway grade could reach the Room line unlabelled.
  - Fix: the room query skips them.
  - Evidence: `test_a_newer_row_that_is_not_a_room_percept_never_reaches_the_room_line`
- Finding (Orion, round 1): the test table had 6 columns, the live one has 11; the CI skip check could misread the output.
  - Fix: the table comes from the repo's copy of live column types; CI requires an all-passed summary.
- Finding (Orion, round 2): a scene refused for its age left no log line.
  - Fix: one warning with the age and the limit.
  - Evidence: `test_stale_or_absent_camera_never_carries_scene_text`
- Finding (Orion, round 2): a bare person detection hid the room description.
  - Fix: a fresh scene wins.
  - Evidence: `test_a_bare_person_detection_never_hides_a_fresh_scene`
- Finding (subagent review, round 2): a named scene 15 to 30 minutes old hid a fresh room scene.
  - Fix: the named-scene query uses the shorter of the two age limits.
  - Evidence: `test_named_scene_that_does_not_count_is_passed_over[older_than_the_callers_gate]`

- Finding (Orion, round 3): the live check could pass with a dead camera.
  - Fix: a 24 hour ratio, measured against the camera table.
  - Evidence: the query under "Restart required"

## Restart required

Only `orion-hub` builds this line for chat turns today. Three other services carry the file (`orion-cortex-exec`, `orion-durable-runs`, `orion-vision-council`) and can pick it up at their next rebuild. After merge, from the primary `main` checkout, with Juniper's yes first:

```bash
ORION_DEPLOY_ASK="rebuild orion-hub for the room scene fix; Hub is down about 3 to 4 minutes" scripts/safe_docker_build.sh orion-hub up -d --build
```

The last Hub restart took 3 min 24 s from container start to ready (2026-12-15 16:56:51Z to 17:00:15Z). This fix can wait and share a restart with other Hub work.

Done when all of these are true:

1. The running `orion-athena-hub` container has a new image id. Before: `sha256:aec099c6d391`.
2. 24 hours after the new container is ready, the query below gives both: `had_scene` is at least 90% of `prompts`, and `room_seen` is at least 95% of `had_scene`.
3. In those 24 hours Hub's log has no `situation_named_scene_read_failed` and no `situation_perception_read_failed`.

`had_scene` comes from the camera table and not from Hub. It counts prompts that had a described room scene stored 5 to 15 minutes before them. Hub reuses a brief for up to 5 minutes and shows scenes up to 15 minutes old, so each of those prompts should have the Room line. A dead camera makes `had_scene` fall, so it fails the check and cannot pass it.

Before the rebuild, the 24 hours to 2026-12-15 19:17Z gave 254 prompts, 240 had_scene, 0 room_seen, 240 room_unseen:

```sql
WITH p AS (SELECT raw::text AS t, created_at AS at
FROM cockpit_turn_sighting WHERE stage = 'motor_boot' AND created_at > now() - interval '24 hours'), m AS (SELECT t, EXISTS (SELECT 1 FROM vision_events v WHERE v.stream_id IN ('cam0', 'carbon') AND v.event_type = 'visual_observation' AND v.narrative <> '' AND v.created_at > p.at - interval '15 minutes' AND v.created_at <= p.at - interval '5 minutes') AS had_scene
FROM p)
SELECT count(*) AS prompts,
count(*) FILTER (WHERE had_scene) AS had_scene,
count(*) FILTER (WHERE had_scene AND t ~ '[^\\]\\n- Room \(seen ') AS room_seen,
count(*) FILTER (WHERE had_scene AND t ~ '[^\\]\\n- Room: haven''t seen anything recently') AS room_unseen
FROM m
```

The pattern refuses a match after a backslash. Without that, a review prompt that quotes this query counts as a seen room. That happened once, at 18:54Z.

This proves the room scene path only. The rule that a named scene comes first has test proof only, because no named scene has ever been stored. Its live proof belongs to issue #5119.

## Risks / concerns

- Severity: low
- Concern: the newest office scene will appear twice in a turn, on the Room line and on the office camera line. It costs about 60 to 100 characters.
- Mitigation: both are true and recent, and the prompt has room (about 4,100 of 7,200 characters are used before the office caption).
- Concern: nothing checks that the test copy of the live table types stays equal to live. Filed as issue #5187.
- Issues opened: issue #5187, issue #5197. Issues closed: issue #4901 on merge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5160
