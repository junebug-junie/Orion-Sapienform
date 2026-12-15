## Why this exists

Orion starts each Hub turn without knowing what the room cameras last saw. Hub looks this up at the start of a turn, and the lookup has failed every time since at least 2026-12-09. On 2026-12-15 it failed 174 times by 17:06Z.

## The broader arc

Room-arrival attention: noticing someone come in, looking closer, and telling Orion what was seen. Design: `docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md`.

## What came before

- PR #4627 added the "named scene" lookup that fails here.

## Related tickets

- Hub's room lookup fails on every turn: issue #4901. This fixes it.
- A room arrival never starts the closer camera look, so no named scenes exist yet: issue #5119. Not fixed here.

## What this changes

Orion's turns start with the latest room scene again, for example "a door, a chair, a table, and a desk". If the named-scene lookup ever fails again, the ordinary room scene still arrives.

## What this does not do

- It does not make named scenes appear. None have ever been stored (issue #5119).
- It is not live until the services below are rebuilt.

## Summary

- The named-scene query now reads the `entities` column as text. The column is `jsonb`, and Postgres has no `LIKE` for that type.
- A failed named-scene query is now rolled back. Before, Postgres refused the room query that came next on the same connection.
- The placeholder used when no room camera is configured no longer contains a NUL byte, which Postgres refuses.
- New tests run this read against a real Postgres, and CI fails if they are skipped.

## Outcome moved

Failure mode removed, in tests and in a read-only run against the live database: the room lookup returns a scene instead of nothing.

## Current architecture

`fetch_latest_percept` asks for a recent named scene first, then for the newest room scene, on one connection. The tests ran only on SQLite, which accepts both queries.

## Architecture touched

One shared reader, `orion/situational/perception_reader.py`, and one CI workflow.

## Files changed

- `orion/situational/perception_reader.py`: the three fixes
- `orion/situational/tests/test_perception_reader_pg.py`: Postgres tests
- `.github/workflows/session-scope-tests.yml`: runs them on a disposable Postgres
- `docs/superpowers/pr-reports/2026-12-15-named-scene-jsonb-pr.md`: this report

## Schema / bus / API changes

None.

## Env/config changes

None. No `.env_example` change, so no env sync was needed.

## Tests run

```text
test_perception_reader_pg.py on a disposable postgres:16: 7 passed
The first 6 of those without the fix: 6 failed
orion/situational/tests without a database: 308 passed, 8 skipped (they need a database)
```

## Evals run

None. This is a broken read, and no eval harness covers it.

## Docker/build/smoke checks

The fixed reader was run against the live database in a read-only session at 17:17Z on 2026-12-15. It returned the cam0 scene from 17:11:53Z. The first call took 68 ms, later ones 2-3 ms. The running services are UNVERIFIED until rebuilt.

## Review findings fixed

- Finding (subagent review): with no room camera configured, the placeholder id held a NUL byte, so Postgres refused both reads.
  - Fix: a plain-text placeholder.
  - Evidence: `test_no_room_cameras_configured_still_reads_legacy_rows`

## Restart required

Four services carry this file: `orion-hub`, `orion-cortex-exec`, `orion-durable-runs`, `orion-vision-council`. Only Hub logged this failure in the last 24 hours. After merge, from the primary `main` checkout, with Juniper's yes first:

```bash
ORION_DEPLOY_ASK="rebuild orion-hub for the room scene fix; Hub is down while it restarts" scripts/safe_docker_build.sh orion-hub up -d --build
```

Done when 10 minutes of Hub logs that include new turns show no `situation_named_scene_read_failed`.

## Risks / concerns

- Severity: low
- Concern: Orion's turns will include room-scene text again, which they have lacked.
- Mitigation: the existing age limit on that text still applies.
- Issues opened: none. Issues closed: issue #4901 on merge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5160
