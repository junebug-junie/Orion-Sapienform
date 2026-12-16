# graphify

This project has a knowledge graph at `graphify-out/`, an ignored directory symlink into `/mnt/storage-warm/orion-graphify`. Generated graphs, manifests, reports, archives and notes are local data, never Git/LFS artifacts. Run `scripts/install_graphify_local.sh` once per host (again after a Graphify upgrade). New worktrees bootstrap with `python3 scripts/graphify_storage.py init`; the CLI and `scripts/new_worktree.sh` also initialize it. See `docs/graphify-local-storage.md` for recovery and explicit publication to service readers. Graph byte/node ceilings are removed; accidental-loss checks remain.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.

- Use `scripts/safe_graphify_update.sh`, never bare `graphify update .`. Before any semantic pass, in every fresh worktree, run `python3 scripts/graphify_seed_semantic_cache.py`.

- Before starting new work or opening a PR, run `graphify prs --worktrees` to see the live worktree → branch → PR mapping, and `graphify prs --conflicts` to check whether an open PR shares graph communities with what you're about to touch (merge-order risk, not just file-level collision). This is read-only reporting, safe to run any time.

- Record useful or wrong query results with `graphify save-result`.

## Where graphs live, and why one cannot overwrite another

- **Each worktree has its own folder** in `/mnt/storage-warm/orion-graphify`. Updating one does not change another.
- **The published graph is its own full copy** (PR #5105). New worktrees start from it, and `orion-cocreation-signals` reads it. Before that change it was a link into one worktree's folder, and it broke when that folder was deleted (issue #5101).
- **Updating does not publish.** `python3 scripts/graphify_storage.py publish` does. Run it from the primary checkout: an older worktree still has the old code and would bring the old link back.
- **Check it:** `python3 scripts/graphify_storage.py status`. `own_copy` must be `true`.
- **Old copies stay** until someone deletes them, about 253 MB each. Never delete the one that `status` calls `live`, and never delete during a publish.
- **An update that loses more than 10% of the nodes is undone.** The wrapper puts the last good copy back.

Details and recovery: `docs/graphify-local-storage.md`.

## Update safety

- On historical branches still tracking graphs, a `pre-commit` gate (`scripts/check_graph_node_loss.py`, installed by `scripts/install_git_safety_hooks.sh`) refuses a commit when `graphify-out/graph.json` is staged and its node count dropped more than 10% versus HEAD. It guards the artifact however the damage happened: a bare `graphify update`, another tool, a human's terminal, or a bypassed wrapper. Threshold override: `GRAPHIFY_COMMIT_MAX_NODE_LOSS_PCT`. Escape hatch for a genuine full re-extraction, per command only: `ORION_ALLOW_GRAPH_SHRINK=1 git commit ...`. Why it exists: on 2026-07-14 a bare `graphify update .` shrank the graph about 95% (28,306 to 2,475 nodes) while its own log said it "kept" the old nodes, and the result was committed and merged to main before anyone noticed. The gate refuses that commit (91.26% loss) and costs about 0.4 s per commit.
- After modifying code, run `scripts/safe_graphify_update.sh`, not `graphify update .` directly. The wrapper compares node count before and after and restores the previous local bundle if the drop exceeds 10% (override: `GRAPHIFY_UPDATE_MAX_NODE_LOSS_PCT`). Before every refresh it runs `scripts/check_graphify_scan_scope.py`, which refuses a hollow scan. Cause of the old wipe: graphify 0.9.15 applies a nested `.gitignore`'s unanchored patterns to the rest of the directory walk, so a bare `*` in `services/orion-hub/tests/e2e/artifacts/.gitignore` made the scanner see 0 code files and evict every code node. That ignore is now the anchored `/*`, and `tests/test_gitignore_no_bare_catchall.py` refuses any tracked bare catch-all. Root-caused 2026-09-06 (branch `fix/graphify-scan-scope`); the first clean refresh went from 28,306 to 74,860 nodes. If the wrapper still refuses, read its message: it names which layer tripped.
- Before any semantic (LLM) extraction at repo scope (`/graphify` Part B on docs, papers, images), run `python3 scripts/graphify_seed_semantic_cache.py` from the repo root, in every fresh worktree. graphify skips a file only if the local, unversioned cache at `graphify-out/cache/semantic/` has an entry for its content hash. A fresh worktree has no cache, so without seeding, a full-repo run re-extracts every document already in `graph.json`. The seed script rebuilds the entries from `graph.json` with no LLM and no network, in under a second. Never commit `graphify-out/cache/` (no local cache files, see [git.md](git.md)). PR #1076 committed it once and had to revert it.

## Saving results, and why there is no MCP server

- When a `graphify query`/`path`/`explain` result turns out useful, wrong, or needed correction, record it: `graphify save-result --question "Q" --answer "A" --nodes Foo Bar --outcome useful|dead_end|corrected`. Run `graphify reflect --if-stale` occasionally to aggregate recorded outcomes into `graphify-out/reflections/LESSONS.md` (cheap no-op if nothing changed). This only builds real value if actually used consistently — an unused save-result is just as inert as an unread report.
- Not installed: MCP server mode. Considered and deliberately skipped — persistent tool-schema context cost for every session outweighed the benefit over the PreToolUse nudge approach already in place.
