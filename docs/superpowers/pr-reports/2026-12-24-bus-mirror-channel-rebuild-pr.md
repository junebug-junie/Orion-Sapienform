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

## What this does not do

- It does not explain why FalkorDB stored an entry with no properties. That could happen again, and the Inner Sky would fail the same way.
- It does not repair a damaged graph. That was done by hand on 2026-12-24, by rebuilding the graph without the entry and swapping the names.
- Other services still keep their old channel list until something else rebuilds them.

## Summary

- `orion/bus/channels.yaml` moves from `fleet_wide_paths` (never rebuilt) to `orion_data_readers`, naming `orion-bus-mirror`.
- `fleet_wide_paths` and its code are removed. The channel list was its only entry.
- `stale_channel_node_cleanup.py` checks the edges it would delete and refuses if one has no properties.
- Its usage text now names the mirror's own container. The old text named a container without the script.

## Outcome moved

A channel list change reaches the graph writer on the next pull, instead of whenever something else rebuilds it.

## Current architecture

The writer reads `channels.yaml` once at start, from its own image. The post-pull planner skipped that file for every service.

## Architecture touched

The post-pull rebuild planner and one hand-run bus-mirror script. No runtime service code.

## Files changed

- `scripts/service_rebuild_paths.yaml`: names the reader, drops the old rule
- `scripts/rebuild_affected_services.py`: drops the unused rule
- `services/orion-bus-mirror/scripts/stale_channel_node_cleanup.py`: the refusal and the usage text
- `services/orion-bus-mirror/README.md`: both facts
- the two test files

## Schema / bus / API changes

None.

## Env/config changes

No env keys.

## Tests run

```text
tests/scripts/test_rebuild_affected_services.py            115 passed
tests/scripts/test_rebuild_services_from_git_diff.py       101 passed
services/orion-bus-mirror/tests                            112 passed, 32 skipped (async plugin missing here; run before the review fixes)
services/.../test_stale_channel_node_cleanup.py              8 passed (after the review fixes)
With the old service_rebuild_paths.yaml: the 2 catalog tests fail.
```

## Evals run

None. This is a deploy rule and a hand-run script.

## Docker/build/smoke checks

```text
Planner, channels.yaml only, on athena: orion-bus-mirror
Cleanup dry run, damaged graph: DAMAGED edge 118016 ... REFUSED -- nothing deleted
Cleanup dry run, live graph: stale candidates: 0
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

## Restart required

The pull after the merge rebuilds `orion-bus-mirror`, because this changes files in its folder. It needs Juniper's yes.

## Risks / concerns

- Severity: low
- Concern: each channel list change now restarts the graph writer. The bus graph misses messages for a few seconds. On 2026-12-24 it was connected 6 seconds after start.
- Mitigation: none needed. The counts are running totals.
- Issues opened: issue #5896. Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
