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
- It does not clean up old published copies. Each is about 253 MB. `status` now lists the ones that are not live.
- It does not stop an older worktree's `publish` from using the old layout. On 2026-12-15, 90 of 91 worktrees that have the script still had the old code. `status` shows when that has happened.
- It does not repair a dead published link by itself. `init` stops and names the command that does.
- It does not find out what deleted the folder.

## Summary

- `publish` copies the accepted graph into `published/snapshots/<id>`, checks the copy, then moves the link to it.
- Publishing an unchanged graph does nothing, so readers do not see a false new graph.
- A failed publish keeps the old graph live and removes its own partial copy.
- The copy and its folder name are flushed to disk before the link moves.
- New worktrees no longer wait for a whole publish. They wait only while the link moves.
- The next publish removes any copy that a killed or failed publish left behind, partial or complete. So every other folder in `published/snapshots` was really published.
- The same graph at a new path no longer sends Orion a false "nothing changed" event.
- `status` shows the live copy and lists the others.
- `init` names the right repair for a bad `--seed` folder.
- The doc matches the new layout and no longer names removed readers or a removed test file.

## Outcome moved

Deleting the publishing worktree's storage no longer breaks readers or new worktrees.

## Current architecture

`published/graphify-out` was a symlink into `worktrees/<id>/checkpoints/<id>`. `initialize()` seeds new worktrees from it, and `orion-cocreation-signals` reads it at `/graphify`.

No reader needs any other file from the published copy. `publish` copies six named files when they exist: `graph.json`, `manifest.json`, `GRAPH_REPORT.md`, `graph.html`, `.graphify_labels.json` and `.graphify_learning.json`. `orion-cocreation-signals` opens only `graph.json` and `GRAPH_REPORT.md`. `initialize()` copies whatever is there and requires the first three.

Only the host athena has this storage. circe, hecate, carbon-x1, hermes and pan-1 were checked on 2026-12-15 and do not have it. atlas, janus, prometheous and raspi01 were offline and not checked.

## Architecture touched

The publish, init and status steps in `scripts/graphify_storage.py`, and the graph reader in `orion-cocreation-signals`. The link path that readers use is unchanged.

## Files changed

- `scripts/graphify_storage.py`: publish makes its own verified copy
- `tests/scripts/test_graphify_storage.py`: thirteen new tests
- `services/orion-cocreation-signals/app/producers/graph_delta.py`: the same graph at a new path is logged, not sent
- `services/orion-cocreation-signals/tests/test_graph_delta_producer.py`: one new test
- `services/orion-cocreation-signals/README.md`: says so
- `.github/workflows/orion-cocreation-signals-tests.yml`: runs that service's tests, which no CI job ran before
- `docs/graphify-local-storage.md`: new layout, stale mentions removed
- `docs/superpowers/pr-reports/2026-12-15-graphify-published-own-copy-pr.md`: this report

## Schema / bus / API changes

- Behavior changed: no `orion:substrate:codebase_delta` event when the published graph moves but its commit, counts and main nodes are the same. A rebuild at a new commit still sends an event, even if the counts did not change.
- The event shape is unchanged.

## Env/config changes

None.

## Tests run

```text
python3 -m unittest discover -s tests/scripts -p 'test_graphify_storage.py'
Ran 25 tests - OK
The deleted-folder test fails on the old code.

pytest services/orion-cocreation-signals/tests
112 passed
test_same_graph_at_a_new_path_publishes_nothing fails on the old code.
```

## Evals run

```text
Real graph in a temporary storage root (154,684 nodes; graph.json is 213,595,268 bytes):
publish -> snapshots/<id>; publish again -> same path;
publisher's storage moved away -> a fresh worktree still initialized with the full graph.
Timing on the real disk (/mnt/storage-warm, ext4), temporary root, 181,543 nodes,
253 MB for the whole copy (252,697,149 bytes). Measured with the publish code of commit ac9ed50d47, unchanged since except one comment.
An earlier run, on commit 1dea197d5d, gave 6.61 s and 0.02 s:
  before: publish 7.08 s, lock that new worktrees wait on held 4.68 s
  after:  publish 7.06 s, that lock held 0.04 s
kill -9 in the middle of a real publish: left one .partial- folder and no link; the next publish removed it.
scripts/evals/graphify_local_storage_smoke.py was not run; it does not exercise this change.
```

## Docker/build/smoke checks

```text
orion-cocreation-signals needs a rebuild. Not built in this run: docker is not allowed in it. No dependency or Dockerfile change.
The live graph was republished on 2026-12-15 with the existing code, from the main checkout.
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
  - Evidence: `test_sweep_holds_the_lock_that_older_worktrees_publish_under`. The old code is real: 90 worktrees have it. No cron or script runs it; a person or agent would.
- Finding (Orion): the first publish after merge would send Orion a false zero-change reading. Their graph baseline had only 2 samples, so it would have dropped the average from 214,735 to 171,788.
  - Fix: the same graph at a new path sends no event.
  - Evidence: `test_same_graph_at_a_new_path_publishes_nothing`
- Finding (Orion): nothing showed which copies are safe to delete.
  - Fix: `status` lists the copies that are not live.
  - Evidence: `test_status_separates_the_live_copy_from_the_rest`
- Finding: that list could name a copy that a running publish was still making.
  - Fix: unfinished copies are left out, and the doc says not to delete during a publish.
  - Evidence: `test_status_separates_the_live_copy_from_the_rest`
- Finding: the new CI job did not run when a schema it uses changed.
  - Fix: it now watches `orion/schemas/` and `requirements-dev.txt`.
  - Evidence: code only.
- Finding (Orion): a bad `--seed` folder got the repair for a dead published link.
  - Fix: each case names its own repair.
  - Evidence: `test_bad_seed_names_the_seed_repair_not_publish`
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

`orion-cocreation-signals` must run the new code **before** the publish. The primary checkout rebuilds changed services after a pull. If it did not:

```bash
scripts/safe_docker_build.sh orion-cocreation-signals up -d --build
```

Then run once from the primary checkout:

```bash
python3 scripts/graphify_storage.py publish
```

The before and after checks are the steps in issue #5115. They include what Orion's baseline did.

## Risks / concerns

- Severity: low
- Concern: published copies accumulate at about 253 MB each. If the publish runs before the service is rebuilt, the old reader sends one false no-change event.
- Mitigation: publishing is manual and rare, and the disk had 484 GB (451 GiB) free on 2026-12-15 at 08:01Z. Issue #5115 checks the running code before the publish.
- Issues opened: issue #5115 (the live check after merge) and issue #5124 (the first graph change after a fresh baseline is stored as a calm 0.0). Issues closed: issue #5101 on merge.

## PR link

(this pull request)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
