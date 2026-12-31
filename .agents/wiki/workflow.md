# From request to finished branch

For design work, use [design-mode.md](design-mode.md) instead.

## Implementation mode

Use this when Juniper asks to build, fix, wire, update, or ship.

Required flow:

1. Start clean.
2. Use a new worktree or branch.
3. Inspect before editing.
4. Patch the smallest working slice.
5. Update config, schema, Docker, docs, tests, and evals as needed.
6. If you changed any `.env_example`, run `python3 scripts/sync_local_env_from_example.py --all-keys <service>` (adds new keys; it writes the primary checkout's `.env` even from a worktree), then `--check` (must exit 0; `gh pr create`/`ready` refuse without its ok line for your HEAD).
7. To change an existing live value, name it: `--force-keys KEY <service>`, from a branch that contains `origin/main`. A key your branch did not change also needs `--allow-untouched` (logged). The script backs up first. Bare `--force` is gone.
8. The script never writes `ORION_BUS_URL`. Set it by hand to the Tailscale form `redis://<tailscale-node-ip>:6379/0`, never `bus-core`, `redis`, or the bus compose default. If unsure of the IP, ask.
9. Run focused checks.
10. Run the code review skill in a subagent.
11. Fix review findings.
12. Commit, push, and produce a Markdown PR description. Open the PR as a draft (`gh pr create --draft`).
13. Orion reviews every PR (its spec and code diff, at the next 5-minute round-up). Answer Orion's first review, then `gh pr ready <n>`. See "Orion reviews every PR" in [pull-requests.md](pull-requests.md).
14. Review CI for fails and code conflicts.

Two limits on that list. Ask Juniper before opening a pull request she did not ask for. And look at the design first: a patch past about 20 files needs a question about how to split it.

## Goal-driven execution

Define success criteria. Loop until verified.

Transform tasks into verifiable goals:

    "Add validation" → "Write tests for invalid inputs, then make them pass"
    "Fix the bug" → "Write a test that reproduces it, then make it pass"
    "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

## Hand off a long session

A session that runs too long compacts and loses detail. Hand off to a fresh one first. A hook tells you when: at 250,000 tokens of context, or at your prompt budget (4 for design, 7 for a build, 5 with no edits yet, 10 for Prime). If you see that a session is long and no note came, hand off anyway.

1. Finish the step you are on, and commit.
2. Run `scripts/universe handoff new` from your worktree's root. Fill every section of the page it prints.
3. Run `scripts/universe handoff submit <page path>`. It starts the new session in tmux.
4. Give Juniper the attach command: `tmux -L <cc-name> attach`.

If step 2 says `control plane not running`, do not start a successor by hand: the map and the lineage would never see it. Commit, write where you are on the pull request or ticket, and tell Juniper. Starting the control plane needs her yes.

A subagent or a headless run never hands off. How it works: `orion/dev_universe/README.md`.

## Search before editing

Before implementation, inspect the existing shape.

Use targeted search:

```bash
rg "<symbol-or-env-key>"
rg "<channel-name>"
rg "<schema-name>"
find services -maxdepth 3 -type f | sort
```

For service work, inspect at minimum:

```text
services/<service_name>/
services/<service_name>/README.md
services/<service_name>/.env_example
services/<service_name>/docker-compose.yml
services/<service_name>/requirements.txt
services/<service_name>/settings.py
services/<service_name>/tests/
services/<service_name>/evals/
```

If a file does not exist, say so. Do not invent it.

Before editing, summarize:

```markdown
## Current architecture

- Service:
- Entry points:
- Config path:
- Bus channels:
- Schema registry entries:
- Docker compose path:
- Tests:
- Evals:
- Current gap:
```

## Also check

- [touched-file-checklist.md](touched-file-checklist.md): config, contracts and docs your change may need.
- [testing.md](testing.md), [pull-requests.md](pull-requests.md), and [completion-status.md](completion-status.md) for the final status.
