## Why this exists

The Inner Sky page lost its services on 2026-12-24. The service that draws the bus graph (`orion-bus-mirror`) was running an 8-day-old channel list, so every press of the new laptop camera switch made its own entry in the graph. One of those entries was damaged, and one damaged entry fails the whole read.

## The broader arc

No broader arc found for the deploy rule. I searched `docs/superpowers/specs/` for the bus synaptic graph and the merged pull requests for the rebuild planner. The graph itself comes from `2026-07-24-bus-synaptic-graph-wider-net-brainstorm.md`, whose Idea F is the cleanup script changed here.

## What came before

- PR #1337 made the graph fold one-time reply channels into one entry. This keeps the list it folds by current.
- PR #1987 stopped a pull from rebuilding 60+ services when the channel list changes. This keeps that, with one exception.
- PR #2689 taught the planner which services read which shared files. This uses its reader list.

## Related tickets

- FalkorDB also crashed by itself later the same day, while answering a large read, and that is not fixed here: issue #5896.

## What this changes

- A pull that changes the channel list now rebuilds and restarts the graph writer. New reply channels are folded from their first message after that.
- The cleanup script refuses to run when an entry it would delete is damaged. Before, it crashed FalkorDB.
- Mesh-guardian now raises an alert when the graph holds a damaged entry. An ordinary entry without properties does not alert. On 2026-12-24 nothing did, and Juniper found the blank page herself.

## What this does not do

- It does not explain why FalkorDB stored an entry with no properties. That could happen again, and the Inner Sky would fail the same way.
- It does not repair a damaged graph. That was done by hand on 2026-12-24, by rebuilding the graph without the entry and swapping the names.
- Other services still keep their old channel list until something else rebuilds them.

## Summary

- `orion/bus/channels.yaml` moves from `fleet_wide_paths` (never rebuilt) to `orion_data_readers`, naming `orion-bus-mirror`.
- `fleet_wide_paths` and its code are removed. The channel list was its only entry.
- `stale_channel_node_cleanup.py` checks the edges it would delete and refuses if one has no properties.
- Its usage text now names the mirror's own container. The old text named a container without the script.
- `orion-mesh-guardian` counts edges with no properties on each stability check, alerts on any, and names their kind. If the count itself fails three times in a row, that alerts too.

## Outcome moved

A channel list change reaches the graph writer on the next pull, instead of whenever something else rebuilds it.

## Current architecture

The writer reads `channels.yaml` once at start, from its own image. The post-pull planner skipped that file for every service.

## Architecture touched

The post-pull rebuild planner, one hand-run bus-mirror script, and one new check in `orion-mesh-guardian`.

## Files changed

- `scripts/service_rebuild_paths.yaml`: names the reader, drops the old rule
- `scripts/rebuild_affected_services.py`: drops the unused rule
- `services/orion-bus-mirror/scripts/stale_channel_node_cleanup.py`: the refusal and the usage text
- `services/orion-bus-mirror/README.md`: both facts
- `services/orion-mesh-guardian/app/stability.py`, `app/service.py`: the damaged-edge alert
- the three test files
- `orion/sentience_striving_program/instruments.yaml`: the re-review note for `novelty_for_target`, byte for byte the same as in PR #5898, PR #5909 and PR #5915, so any merge order works. The old note passed 90 days and failed CI on every pull request.

## Schema / bus / API changes

None.

## Env/config changes

No env keys.

## Tests run

```text
tests/scripts/test_rebuild_affected_services.py            115 passed
tests/scripts/test_rebuild_services_from_git_diff.py       101 passed
services/orion-bus-mirror/tests                            112 passed, 32 skipped (async plugin missing here; run before the review fixes)
services/.../test_stale_channel_node_cleanup.py              9 passed (after the review fixes)
services/orion-mesh-guardian tests + evals  166 passed (async tests included)
With the old service_rebuild_paths.yaml: the 2 catalog tests fail.
```

## Evals run

The mesh-guardian incident replay ran with its tests (137 passed together). The deploy rule and the script have no eval.

## Docker/build/smoke checks

```text
Planner, channels.yaml only, on athena: orion-bus-mirror
Cleanup dry run, damaged graph: DAMAGED edge 118016 ... REFUSED -- nothing deleted
Cleanup dry run, live graph: stale candidates: 0
Damaged-edge query: damaged graph 1, live graph 0
The guardian's check on a copy of the live data, on 4.18.11 and on 4.24.1:
  damaged graph: alert. orion_recall (32,999 ordinary empty edges): no alert. live bus graph: no alert
Damaged edge, DETACH DELETE of its node: crashes 4.18.11 and 4.24.1
Ordinary empty edge, SET and DELETE: fine on both
Every other graph in the copy: no damaged edge
```

The rebuild after a real pull is UNVERIFIED until a pull changes the channel list.

## Review findings fixed

- Finding: the usage text named a container that has no copy of the script and can hold an old list.
  - Fix: it names the mirror's container.
  - Evidence: the documented dry run command ran there.
- Finding: the damage check scanned every edge at once and could pass FalkorDB's 1 second limit on a large graph.
  - Fix: it checks only the nodes to be deleted, in batches, in both directions.
  - Evidence: it still finds edge 118016 on the damaged graph. Not timed on a very large graph.
- Finding: the README still called the cleanup a future follow-up.
  - Fix: it names the script and the refusal.
  - Evidence: `services/orion-bus-mirror/README.md`.
- Finding: the test's fake client accepted any query.
  - Fix: it checks the query's shape, and the damaged node sits in the second batch.
  - Evidence: 8 passed.

- Finding (Orion, round 3): an edge without properties is ordinary in other graphs, so "empty" is not "damaged".
  - Fix: the alert fires only when reading the edge's properties fails, which is what broke the Inner Sky.
  - Evidence: the copy runs above, and a test.
- Finding (Orion, round 3): the alert named only FalkorDB 4.18, and PR #5915 moves to 4.24.1.
  - Fix: both texts name both versions. The refusal stays, because the script's delete still crashes 4.24.1.

## Restart required

The pull after the merge rebuilds `orion-bus-mirror` and `orion-mesh-guardian`, because this changes files in their folders. It needs Juniper's yes.

## Risks / concerns

- Severity: low
- Concern: each channel list change now restarts the graph writer. The bus graph misses messages for a few seconds. On 2026-12-24 it was connected 6 seconds after start.
- Mitigation: none needed. The counts are running totals.
- Severity: low
- Concern: `orion-bus-observer` runs an image from 2026-10-07 with the channel list of that day, so its count of undeclared channels can be too high. It belongs to the bus core stack, which a pull must not restart, so it is not listed as a reader.
- Mitigation: none here. It catches up at its next planned rebuild.
- Severity: low
- Concern: no guardian card closes by itself after a repair. A lasting problem makes a new card every 6 hours.
- Mitigation: none here. The hourly log line says `damaged_edges: 0` after a repair.
- Severity: low
- Concern: a guardian restart sets the failed-scan count back to 0, which delays that alert by up to 3 minutes.
- Mitigation: none needed. The guardian does not restart itself, and a FalkorDB that keeps restarting has its own alert.
- Issues opened: issue #5896. Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
