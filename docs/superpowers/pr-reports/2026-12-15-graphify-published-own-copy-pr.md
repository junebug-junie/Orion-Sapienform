## Why this exists

New worktrees failed to set up, and code-graph queries in them failed, because the shared "published" code graph had vanished. The published graph was only a shortcut into one old worktree's storage folder. When that folder was deleted, the shortcut led nowhere. Who or what deleted the folder is not known.

## The broader arc

Keeping the code graph on local storage instead of in Git, described in `docs/graphify-local-storage.md`. No open epic found; I searched the issue list and that doc.

## What came before

PR #2200 moved the graphs out of Git and added the publish step. This fixes how that publish step stores its result. PR #2986 removed the self-study readers of the graph; this removes the leftover mentions of them in the doc.

## Related tickets

The published code graph link points at nothing, so queries and new worktrees fail: issue #5101.

Fixes #5101

## What this changes

Publishing the graph now makes its own full copy. Deleting any worktree's storage folder can no longer break the published graph. This mostly affects coding tools. One live service, `orion-cocreation-signals`, also reads the published graph.

## What this does not do

- It does not refresh the graph by itself. The graph was refreshed and published by hand on 2026-12-15 (181,543 nodes).
- It does not repair worktrees that have no graph today. Running `python3 scripts/graphify_storage.py init` in one does that.
- It does not clean up old published copies. Each is about 240 MB.
- It does not repair a dead published link by itself. `init` stops and names the command that does.
- It does not find out what deleted the folder.

## Summary

- `publish` copies the accepted graph into `published/snapshots/<id>`, checks the copy, then moves the link to it.
- Publishing an unchanged graph does nothing, so readers do not see a false new graph.
- A failed publish keeps the old graph live and removes its own partial copy.
- The copy and its folder name are flushed to disk before the link moves.
- New worktrees no longer wait for a whole publish. They wait only while the link moves.
- The next publish removes any copy that a killed or failed publish left behind, partial or complete. So every other folder in `published/snapshots` was really published.
- The doc matches the new layout and no longer names removed readers or a removed test file.

## Outcome moved

Deleting the publishing worktree's storage no longer breaks readers or new worktrees.

## Current architecture

`published/graphify-out` was a symlink into `worktrees/<id>/checkpoints/<id>`. `initialize()` seeds new worktrees from it, and `orion-cocreation-signals` reads it at `/graphify`.

No reader needs any other file from the published copy. `publish` copies six named files when they exist: `graph.json`, `manifest.json`, `GRAPH_REPORT.md`, `graph.html`, `.graphify_labels.json` and `.graphify_learning.json`. `orion-cocreation-signals` opens only `graph.json` and `GRAPH_REPORT.md`. `initialize()` copies whatever is there and requires the first three.

Only the host athena has this storage. circe, hecate, carbon-x1, hermes and pan-1 were checked on 2026-12-15 and do not have it. atlas, janus, prometheous and raspi01 were offline and not checked.

## Architecture touched

Only the publish step in `scripts/graphify_storage.py`. The link path that readers use is unchanged.

## Files changed

- `scripts/graphify_storage.py`: publish makes its own verified copy
- `tests/scripts/test_graphify_storage.py`: ten new tests
- `docs/graphify-local-storage.md`: new layout, stale mentions removed
- `docs/superpowers/pr-reports/2026-12-15-graphify-published-own-copy-pr.md`: this report

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
python3 -m unittest discover -s tests/scripts -p 'test_graphify_storage.py'
Ran 22 tests - OK
The deleted-folder test fails on the old code.
```

## Evals run

```text
Real graph in a temporary storage root (154,684 nodes, 204 MB):
publish -> snapshots/<id>; publish again -> same path;
publisher's storage moved away -> a fresh worktree still initialized with the full graph.
Timing on the real disk (/mnt/storage-warm, ext4), temporary root, 181,543 nodes, 242 MB:
  before: publish 7.08 s, lock that new worktrees wait on held 4.68 s
  after:  publish 7.06 s, that lock held 0.04 s
kill -9 in the middle of a real publish: left one .partial- folder and no link; the next publish removed it.
scripts/evals/graphify_local_storage_smoke.py was not run; it does not exercise this change.
```

## Docker/build/smoke checks

```text
No image change. The live graph was republished on 2026-12-15 with the existing code, from the main checkout.
orion-cocreation-signals can see the 213,595,268-byte graph.json again.
orion-cocreation-signals logged a graph event for each of that day's two publishes (04:20:06Z and 05:00:13Z), so it follows a moved link without a restart.
The new publish code is UNVERIFIED on the live storage until it is run after merge.
```

## Review findings fixed

Reviewed by hand in a subagent, not with the code-review skill.

- Finding: publishing the same graph twice looked like a new graph to readers.
  - Fix: an unchanged publish is a no-op.
  - Evidence: `test_republishing_an_unchanged_graph_keeps_the_same_path`
- Finding: a power loss could leave the live link on incomplete files.
  - Fix: files, then the folder name, are flushed before the link moves; the link move is flushed after.
  - Evidence: `test_publish_flushes_the_copy_and_its_name_before_the_link_moves` checks the order. No power-loss test was run.
- Finding (Orion): a killed publish left a partial copy that nothing removed.
  - Fix: the next publish removes it.
  - Evidence: `test_publish_sweeps_what_a_killed_publish_left` and a real kill -9
- Finding (Orion): a new worktree could wait behind a whole publish.
  - Fix: the slow copy has its own lock.
  - Evidence: `test_publish_copy_does_not_hold_the_lock_that_seeding_needs` and the timing above
- Finding: a publish killed while waiting for that lock left a full copy that was never published.
  - Fix: the copy gets its final name only after the wait.
  - Evidence: `test_publish_killed_while_waiting_for_seeders_leaves_only_a_sweepable_copy`
- Finding: the cleanup could remove a link that an older branch's publish was still making.
  - Fix: the cleanup takes the lock that older publishers use.
  - Evidence: code only.
- Finding (Orion): a new worktree failed with an unhelpful error if the published copy was deleted.
  - Fix: the error now names the repair command.
  - Evidence: `test_dead_published_link_names_the_repair_and_publish_repairs_it`
- Finding (Orion): a publish that failed just before the link moved left a full copy that looked published.
  - Fix: the temporary link is made first, so it marks the copy as unfinished, and the next publish removes both.
  - Evidence: `test_copy_that_failed_before_the_link_moved_is_removed_by_the_next_publish`
- Finding: a failed publish left its partial copy behind.
  - Fix: it removes its own partial copy.
  - Evidence: `test_failed_publish_keeps_the_previous_publication`
- Finding: the doc named a test file that no longer exists.
  - Fix: reference removed.
  - Evidence: `docs/graphify-local-storage.md`

## Restart required

```text
No restart required.
```

After merge, run once from the primary checkout:

```bash
python3 scripts/graphify_storage.py publish
```

Then, within about 5 minutes (the service's poll interval), check all three:

```bash
readlink /mnt/storage-warm/orion-graphify/published/graphify-out   # snapshots/<id>
docker exec orion-athena-cocreation-signals readlink -f /graphify/published/graphify-out   # /graphify/published/snapshots/<same id>
docker logs --since 10m orion-athena-cocreation-signals 2>&1 | grep cocreation_graph_delta   # one cocreation_graph_delta_published line, no graph_json_missing or tick_failed
```

If the graph itself has not changed since the last publish, that line reads `node_delta=+0 edge_delta=+0`.

## Risks / concerns

- Severity: low
- Concern: published copies accumulate at about 240 MB each. The first publish after merge also sends one no-change graph event.
- Mitigation: publishing is manual and rare, and the disk has 456 GB free.
- Issues opened: issue #5115 (the live check after merge). Issues closed: issue #5101 on merge.

## PR link

(this pull request)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
