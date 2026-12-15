# Git, worktrees and the agent board

Start with:

```bash
git status --short
git branch --show-current
```

If the tree is dirty, stop and classify the dirt:

- task-related and intended
- unrelated local work
- generated junk
- local-only config

Do not mix unrelated local changes into the task branch.

Start every task in its own worktree, from fresh `origin/main`:

```bash
git fetch origin main
scripts/new_worktree.sh <type> <short-task-name>
cd ../Orion-Sapienform-<short-task-name>
```

For work that sits on another open branch, name it as the base: `scripts/new_worktree.sh <type> <name> <base-branch>`.

Do not run `git pull` in the primary checkout to get up to date. That is a deploy. See [deployments.md](deployments.md).

Hooks enforce this: the `pre-commit` hook refuses commits in the shared checkout, and destructive-git guards cover `clean`/`reset --hard`/force checkout there. Escape hatch, per command and conscious only: `ORION_ALLOW_SHARED_CHECKOUT_WRITE=1`. New clone or silent hook: `scripts/install_git_safety_hooks.sh .`. `git stash` is shared across all worktrees: use it only to move uncommitted work from the shared checkout into a new worktree, never to park work.
Create worktrees with `scripts/new_worktree.sh <type> <name>`. Clean up with `make worktree-status`, `make prune-merged-worktrees`. Commit real work yourself; a Stop hook snapshots dirty worktrees to `refs/orion-wip/*` only as a safety net.
Concurrent agents keep the board current: `python3 scripts/agent_board.py checkin | heartbeat | add | checkout`. Board is `~/.orion/agent-board.jsonl`, host-local, never committed.

Branch type examples:

```text
feat/<thing>
fix/<thing>
chore/<thing>
docs/<thing>
test/<thing>
```

Commit as you go at logical checkpoints.

Never commit:

- `.env`
- secrets
- model weights
- compiled artifacts
- local cache files
- unrelated branch bleed

Before every commit:

```bash
git diff --check
git status --short
git diff --cached --stat
```

## Sharing this repo with other sessions

- Other sessions use the primary checkout right now. Check `git status` and the log again before you delete or move a file there.
- Never use `git stash` as a scratch pad, and never let a subagent use it. The list is shared by every worktree.
- A dirty or unpushed worktree is usually someone's live work. Ask the other sessions before you touch it.
- Do not trust `cd` to last between tool calls. Use `git -C <path>`, or put the `cd` in the same command.

## How the guards work

The guards cover `git clean`, `git reset --hard` and forced checkouts, and only in the primary checkout. Nothing here blocks `git push --force`, or any of these in a linked worktree. The rule still applies there: get Juniper's yes first.

This is enforced, not just advised. A `pre-commit` hook refuses commits made from the shared/primary checkout — plain git, not tied to any specific tool or subscription, so it fires the same way for this session, a different agent, or a human's own terminal. If a commit gets blocked here, that is the hook working as intended, not a bug: redo the work in a worktree instead of reaching for a workaround. Escape hatch for a genuinely intentional exception, set consciously per command, never as a habit:

```bash
ORION_ALLOW_SHARED_CHECKOUT_WRITE=1 git commit ...
```

Already have uncommitted work sitting in the shared checkout when you realize this? `git stash` is shared across every worktree of a repo, not per-worktree — `git stash -u` here, create the worktree, `git stash pop` there.

New clone, or a worktree where the hook doesn't seem to be firing? Run `scripts/install_git_safety_hooks.sh .` once — hooks live in the shared common git dir, so this protects every worktree of the repo, not just the one it's run from. Full rationale and the incident that prompted this: `docs/superpowers/pr-reports/2026-07-14-agent-git-safety-hooks-pr.md`.

The `pre-commit` hook only gates `git commit` — it can't stop `git clean -fd`/`git reset --hard`/`git checkout|switch --force` in the shared checkout, since those destroy uncommitted files *before* any commit happens. Two more layers cover that: `scripts/hooks/destructive_git_guard.py` (a Claude Code PreToolUse hook, live for any session using this repo's `.claude/settings.json`) and `scripts/git_hooks/orion-git-shim` (vendor-neutral — a system-wide `git` replacement installed earlier in PATH than the real binary, catches any caller doing a normal PATH lookup, not just Claude Code). The shim is opt-in per repo (a marker file, not a blanket policy) — run `scripts/install_orion_git_shim.sh .` once to both install the shim on PATH and opt this repo in. Same `ORION_ALLOW_SHARED_CHECKOUT_WRITE=1` escape hatch as the commit hook. Neither layer implements the blanket approval rule for these commands in `.agents/rules.md` (Safety) — see it for what's actually covered versus not.

This repo actually has three worktree location conventions in live use, not one — worth knowing when you're trying to figure out where a piece of work already lives, or why `git worktree list` shows paths that don't look like `../Orion-Sapienform-<name>`:

- **`../Orion-Sapienform-<name>`** (sibling directory) — the pattern to use. Use `scripts/new_worktree.sh <type> <name>` to create one; it also warns if a worktree mentioning the same name already exists under either convention below.
- **`.worktrees/<name>`** (nested inside the main checkout, gitignored) — driven by other tooling in this environment, not by anything in `scripts/`. Left alone; not something a manual `git worktree add` should imitate.
- **`.claude/worktrees/agent-<id>`** — Claude Code's own `isolation: "worktree"` Agent-tool feature, auto-created per dispatched agent when that option is used. Also left alone.

Regardless of which convention created it, `git worktree list` sees all of them, and so does this repo's cleanup tooling — `make worktree-status` (add `BASE=<branch>` to compare against something other than `origin/main`), `make worktree-status-stale` (merged worktrees with no open PR — the actual prune candidates), and `make prune-merged-worktrees` (dry-run by default; `YES=1` to actually remove — never force-removes a worktree with uncommitted changes, and never touches the branch itself, only the worktree directory). A `post-merge` hook (installed by the same `scripts/install_git_safety_hooks.sh` above) prints a one-line reminder of how many worktrees are now prunable after every merge, and a `SessionStart` hook does the same at the top of every session.

**Uncommitted worktree work is snapshotted, not committed. Commit real work yourself.** A `Stop` hook (`scripts/hooks/stop_worktree_wip_snapshot.py`, throttled to once per 5 minutes across all sessions, scan handed to a detached background process) saves every dirty worktree's content, tracked and untracked, respecting `.gitignore`, into a hidden `refs/orion-wip/<branch>/latest` ref using `write-tree`/`commit-tree`. It never touches the index, working tree, HEAD, or the branch, so it cannot appear in `git log` or a PR diff. Recover one file: `git -C <worktree> show refs/orion-wip/<branch>/latest:<path>`. Recover everything: `git -C <worktree> checkout refs/orion-wip/<branch>/latest -- .` (it is a plain commit, so `git stash apply` fails on it). It is a last-resort safety net, not a substitute for committing and pushing as you go. It exists because on 2026-08-18 about 1,000 lines of real work sat uncommitted in an already-merged-branch worktree and were found only right before a main pull and deploy.

### Agent workspace board

Concurrent agents should keep the host-local board current:

```bash
python3 scripts/agent_board.py checkin
python3 scripts/agent_board.py heartbeat --summary "Working on the agent board implementation; current risk is hook wiring." --task "Wire Claude and Cursor hooks"
python3 scripts/agent_board.py add --kind finding --severity should --summary "Review found a collision risk in hook ordering." --files scripts/hooks/session_start_agent_board.py
python3 scripts/agent_board.py checkout
```

The live board is `~/.orion/agent-board.jsonl`, protected by a lock, created with owner-only permissions, and intentionally not committed. `checkin` shows this-worktree items, global blockers/Juniper escalations, other active/stale worktrees, and disclosure-only collision warnings from explicit `--files`, dirty git paths, and shared `services/<name>` paths. Track current-worktree items by default; if the item belongs elsewhere, set an explicit scope note.

Manual `checkin`/`heartbeat`/`add`/`checkout` calls above are still the right tool for anything with real content (a finding, a blocker, an explicit task handoff). But a passive reminder to run them by hand does not reliably work: a live session read a stop-hook banner saying "no open board items are recorded for this worktree" across roughly 20 consecutive turns and never acted on it until asked directly, because there was no cost to ignoring it. Two automatic, best-effort heartbeats now ride on habits that are already universal instead of depending on an agent noticing a banner:

- **`scripts/git_hooks/post-commit`** (installed by `scripts/install_git_safety_hooks.sh`) heartbeats the board with the commit's own subject line after every commit, in every worktree. Because `post-commit` is a hook name real tooling in this repo already uses (`graphify hook install`'s knowledge-graph rebuild hook), the installer appends its block to any existing foreign `post-commit` hook rather than overwriting it the way `pre-commit`/`post-merge` do — confirmed live: a naive overwrite silently disabled graphify's rebuild-on-commit the first time this shipped. Each fragment is wrapped in its own subshell (`( ... ) || true`), since a plain `exit` in either script would otherwise terminate the whole concatenated file — also confirmed live, since graphify's own hook calls `exit 0` for any commit made from a linked worktree. `install_git_safety_hooks.sh` is safe to re-run: its own block is bounded by explicit BEGIN/END markers, so a refresh finds both ends of it and preserves whatever content sits on either side — including content another tool's installer appended after ours on a later run.
- **`scripts/safe_docker_build.sh`** heartbeats before every docker compose invocation it wraps (build, up, config, logs — the wrapper has no reliable way to distinguish read-only from mutating compose args, and announcing a read-only check is cheap), naming the service and task as `deploy:<service>`. This is the collision surface with the most direct incident history (the shared-checkout deploy story) and the most direct match to a live report of concurrent agents hitting real collisions on similar topics.

Both heartbeats are best-effort and never fail the commit or the build they ride on — a board write error is swallowed, not surfaced as a failure of the underlying git/docker operation.

**Claude Code session hooks do not follow `cd`.** `scripts/hooks/session_start_agent_board.py` and `session_stop_agent_board.py` run with a process `cwd` fixed to where the session started, so `git rev-parse --show-toplevel` there names the wrong worktree once work moves to a linked one. `agent_board_lib.resolve_current_identity()` therefore reads `session_id` from the hook's stdin payload and finds the most recently heartbeated presence row tagged with that `session_id`. `scripts/git_hooks/post-commit` and `scripts/safe_docker_build.sh` tag their heartbeats with `$CLAUDE_CODE_SESSION_ID`, so the lookup has rows to find. With no matching row yet (the first hook fire in a session), it falls back to cwd-based resolution.