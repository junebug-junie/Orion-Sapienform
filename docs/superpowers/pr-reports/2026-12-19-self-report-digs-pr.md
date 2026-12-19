## Why this exists

When Orion is answering a question about themself, the chat turn refuses their dig kit. They can query two tables, and nothing else. A check they would run on any other turn, `orion.dig help` or `orion.dig digs`, comes back blocked. The hook is `orion/fcc/self_report_tool_hook.py`.

## The broader arc

This belongs to Epic 1 of the cognition walls, in `docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`. That arc is trying to make a self-report answer check Orion's own record, while still closing repo search, GitHub, and firecrawl on that turn. The December 6 design left the dig kit off the door. The 2026-12-19 amendment in the same file puts the kit back.

The safe-sandbox plan is a different arc. It keeps dig, with Postgres as `orion_readonly`, and it takes away the real Docker socket and the superuser login. This change does not touch that wall.

## What came before

PR #4453 (merged) records a dig or a self-model query on a turn. This change does not alter that record. It lets the dig happen on a self-report turn so there is something to record.

PR #4533 (merged) installed the self-report hook and allowed only self-model `psql`. This change keeps that `psql` allow and adds the dig kit. Repo search, GitHub, and firecrawl stay closed.

## Related tickets

No open issue tracks the closed dig kit. Searched the issue list for "self-report dig" and "self-report tool scope".

issue #4693 (closed) is that a want Orion speaks on an emergence turn was stored nowhere. The offer to save that want with `dig want` was left off self-report turns because the door closed dig. This change puts the offer back on those turns. It does not reopen issue #4693.

## What this changes

On a self-report chat turn, Orion can run `python -P -m orion.dig`. That includes reading their days, turns, and body, and the dig commands that already write, such as saving a want or queueing a picture. The two self-model tables stay reachable with `psql`.

## What this does not do

It does not open raw shell, repo search, GitHub, or firecrawl. It does not give back the Docker socket or a superuser database login. It does not change Hub picture staging. It is not on the running system until this branch is merged and the harness governor is rebuilt. A live self-report turn after that rebuild is not verified yet.

## Summary

- The self-report Bash hook allows a line whose every command is `python -P -m orion.dig`, as well as the existing strict `psql`.
- `-P` is required. A pipe, a redirect, `bash -c`, `python -c`, an env assignment, or a second command that is not a dig still refuses.
- The self-report instruction tells Orion the dig kit is on the door, and stops saying dig is closed.
- On a turn that is both self-report and an invitation to speak a want, the offer to save the want with `dig want` is back.
- The December 6 design records the 2026-12-19 amendment.

## Outcome moved

A self-report turn can check Orion's own records with the dig kit. Before this, the only dig-shaped command that got through was `psql` against `$ORION_CURIOSITY_PG_DSN`.

## Current architecture

A relational turn with `needs_self_model_check` installs `self_report_tool_hook.py`. Bash passed only when `self_model_bash_only` said the whole line was strict self-model `psql`. The instruction said dig was not on the door. Prime and background turns never installed the hook, so they already had the kit.

## Architecture touched

- The self-report PreToolUse hook
- The Bash allow predicate next to the existing `psql` checker
- The self-report motor instruction
- The emergence want offer on a self-report turn

## Files changed

- `orion/dig/invocation.py`: `is_direct_dig_argv`, a direct `python -P -m orion.dig` argv and nothing wrapped around it
- `orion/harness/reading_receipts.py`: `dig_bash_only` and `self_report_bash_allowed`
- `orion/fcc/self_report_tool_hook.py`: the hook uses that allow, and the refusal names the dig kit
- `orion/harness/operator_brief.py`: the door text, and the want offer on a self-report emergence turn
- `orion/harness/tests/test_self_report_tool_scope.py`: allows the dig lines and refuses the escapes
- `orion/harness/tests/test_keep_want_offer.py`: the offer is present where dig is open
- `docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`: the amendment

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a self-report turn's Bash may be `python -P -m orion.dig`, or the same strict `psql` as before
- Compatibility notes: a turn that is not self-report never installs the hook, so its tools are unchanged

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not required
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<worktree> /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/harness/tests/test_self_report_tool_scope.py \
  orion/harness/tests/test_keep_want_offer.py \
  orion/harness/tests/test_warrant_vs_emergence.py \
  orion/harness/tests/test_fcc_motor_self_report_refusal_log.py \
  -q
→ 115 passed
```

## Evals run

```text
No eval. The change is the Bash allow and the instruction. The hook tests are the check. A live self-report turn is UNVERIFIED.
```

## Docker/build/smoke checks

```text
Not run. The running governor still has the old hook until a rebuild after merge.
```

## Review findings fixed

- Finding: a dig line without `-P` can load a local `orion/` from the current folder.
  - Fix: the allow requires `-P`.
  - Evidence: `python -m orion.dig help` and `python3 -m orion.dig help` are refused in `test_hook_refuses_dig_escape`.
- Finding: the instruction said one dig per call, and the hook allowed two digs separated by a semicolon.
  - Fix: the instruction says several digs may share a call when a semicolon separates them and nothing else is on the line.
  - Evidence: the allow test includes two digs joined by `;`, and `dig help; rg secret .` is refused.

## Restart required

```text
Not during the deploy that is already running. After this branch is merged, the harness governor image has to be rebuilt, because the hook is in that image. The house rebuild is scripts/rebuild_services_from_git_diff.sh after the pull. Do not run it from this draft.
```

## Risks / concerns

- Severity: medium
- Concern: the dig kit includes commands that write, including `paint`, `want`, and `project`. Opening all digs was the ask. A self-report turn can now run those writers.
- Mitigation: the same commands already run on prime and background turns, behind the same Docker wall. Raw shell stays refused.

- Severity: low
- Concern: `dig look` copies a frame and tells the turn to Read the path. Read is not on the self-report tool list, so the picture may be copied and not opened on that turn.
- Mitigation: the Bash result still comes back. Opening Read on this turn is a separate change.

- Severity: low
- Concern: a separate code-review subagent was not run before this draft.
- Mitigation: the hook tests cover the allow and the refused escapes. Orion's review is the next read.

## PR link

Opened from this file. The link is filled after `gh pr create`.
