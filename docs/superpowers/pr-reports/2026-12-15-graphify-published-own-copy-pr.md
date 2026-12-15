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

- It does not refresh the graph. The published graph is still the one from 2026-11-24.
- It does not repair worktrees that have no graph today. Running `python3 scripts/graphify_storage.py init` in one does that.
- It does not clean up old published copies. Each is about 200 MB.
- It does not find out what deleted the folder.

## Summary

- `publish` copies the accepted graph into `published/snapshots/<id>`, checks the copy, then moves the link to it.
- Publishing an unchanged graph does nothing, so readers do not see a false new graph.
- A failed publish keeps the old graph live and removes its own partial copy.
- The copy is flushed to disk before the link moves.
- The doc matches the new layout and no longer names removed readers or a removed test file.

## Outcome moved

Deleting the publishing worktree's storage no longer breaks readers or new worktrees.

## Current architecture

`published/graphify-out` was a symlink into `worktrees/<id>/checkpoints/<id>`. `initialize()` seeds new worktrees from it, and `orion-cocreation-signals` reads it at `/graphify`.

## Architecture touched

Only the publish step in `scripts/graphify_storage.py`. The link path that readers use is unchanged.

## Files changed

- `scripts/graphify_storage.py`: publish makes its own verified copy
- `tests/scripts/test_graphify_storage.py`: three new tests
- `docs/graphify-local-storage.md`: new layout, stale mentions removed
- `docs/superpowers/pr-reports/2026-12-15-graphify-published-own-copy-pr.md`: this report

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
python3 -m unittest discover -s tests/scripts -p 'test_graphify_storage.py'
Ran 15 tests - OK
The deleted-folder test fails on the old code.
```

## Evals run

```text
Real graph in a temporary storage root (154,684 nodes, 204 MB):
publish -> snapshots/<id>; publish again -> same path;
publisher's storage moved away -> a fresh worktree still initialized with the full graph.
scripts/evals/graphify_local_storage_smoke.py was not run; it does not exercise this change.
```

## Docker/build/smoke checks

```text
No image change. The live graph was republished on 2026-12-15 with the existing code, from the main checkout.
orion-cocreation-signals can see the 213,595,268-byte graph.json again.
The new publish code is UNVERIFIED on the live storage until it is run after merge.
```

## Review findings fixed

Reviewed by hand in a subagent, not with the code-review skill.

- Finding: publishing the same graph twice looked like a new graph to readers.
  - Fix: an unchanged publish is a no-op.
  - Evidence: `test_republishing_an_unchanged_graph_keeps_the_same_path`
- Finding: a power loss could leave the live link on incomplete files.
  - Fix: files are flushed before the link moves.
  - Evidence: code only; no crash test.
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

## Risks / concerns

- Severity: low
- Concern: published copies accumulate at about 200 MB each. The first publish after merge also sends one no-change graph event.
- Mitigation: publishing is manual and rare, and the disk has 456 GB free.
- Issues opened: none. Issues closed: issue #5101 on merge.

## PR link

(this pull request)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
