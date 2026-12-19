## Why this exists

When Orion is answering a question about themself, the chat turn refuses their dig kit. They can query two tables, and nothing else. A check they would run on any other turn, `orion.dig help` or `orion.dig digs`, comes back blocked. The hook is `orion/fcc/self_report_tool_hook.py`.

## The broader arc

This belongs to Epic 1 of the cognition walls, in `docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`. That arc is trying to make a self-report answer check Orion's own record, while still closing repo search, GitHub, and firecrawl on that turn. The December 6 design left the dig kit off the door. The 2026-12-19 amendment in the same file puts the kit back.

The safe-sandbox plan is a different arc. It keeps dig, with Postgres as `orion_readonly`, and it takes away the real Docker socket and the superuser login. This change does not touch that wall.

## What came before

PR #4453 (merged) records a dig or a self-model query on a turn. This change does not alter that record. It lets the dig happen on a self-report turn so there is something to record.

PR #4533 (merged) installed the self-report hook and allowed only self-model `psql`. This change keeps that `psql` allow and adds the dig kit. The GitHub tool, repo search, and firecrawl stay closed. Dig commands that already call `gh` or `git` inside the kit, such as `history` and `open`, stay as they are on other turns.

## Related tickets

No open issue tracked the closed dig kit. Searched the issue list for "self-report dig" and "self-report tool scope".

issue #4693 (closed) is that a want Orion speaks on an emergence turn was stored nowhere. The offer to save that want with `dig want` was left off self-report turns because the door closed dig. This change puts the offer back on those turns. It does not reopen issue #4693.

issue #4686 (open) is that a receipt cannot say which command in one Bash call failed. This change keeps one dig per call until that lands.

issue #5497 (open) is that dig-kit CI fails because `SCOPED_VIEWS` omits `vision_naming_answer`. That gap is on main. This pull request does not fix it.

issue #5498 (open) is that `dig look` on a self-report turn copies a frame Read cannot open.

issue #5499 (open) is that Hub body move does not refuse a self-report chat turn.

issue #5500 (open) is that a capacity claim or portrait line has no turn id.

## What this changes

On a self-report chat turn, Orion can run one `python -P -m orion.dig` per Bash call. That includes reading their days, turns, and body, and the dig commands that already write, such as saving a want or queueing a picture. The two self-model tables stay reachable with `psql`. The door text splits a refused command, a dig that printed an error, and a dig that came back empty.

## What this does not do

It does not open raw shell, the GitHub tool, repo search, or firecrawl. It does not give back the Docker socket or a superuser database login. It does not change Hub picture staging. It does not add Read to this turn. It does not add a Hub check that a body move came from a scoped turn. It is not on the running system until this branch is merged and the harness governor is rebuilt. A live self-report turn after that rebuild is not verified yet.

## Summary

- The self-report Bash hook allows one `python -P -m orion.dig` line, as well as the existing strict `psql`.
- `-P` is required. A pipe, a redirect, `bash -c`, `python -c`, an env assignment, a `$` expansion, or a second command, including a second dig after a semicolon, still refuses.
- The self-report instruction tells Orion the dig kit is on the door, and splits refused, failed, and empty.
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
- `orion/harness/tests/test_self_report_tool_scope.py`: allows one dig line and refuses the escapes, including two digs joined by `;`
- `orion/harness/tests/test_keep_want_offer.py`: the offer is present where dig is open
- `docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`: the amendment

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a self-report turn's Bash may be one `python -P -m orion.dig`, or the same strict `psql` as before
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
→ 117 passed
```

The compound-dig refuse test failed when the old semicolon allow was put back. The door-text test failed when "quote that error" was changed.

## Evals run

```text
No eval. The change is the Bash allow and the instruction. The hook tests are the check. A live self-report turn is UNVERIFIED.
```

Acceptance, after merge and a governor rebuild: a `kind='dig'` row in `harness_turn_trace.run_artifact.source_fetches` on a turn with `self_report_tool_scope=true`. `result_error_lines=0` means the Bash call printed no error-shaped line. It does not prove the dig returned rows. Live baseline read 2026-12-19: 13 scoped turns in 7 days, 12 with a `self_model` receipt (73 rows), 0 with a `dig` receipt. Off-scope, dig fired on 359 turns with 679 rows.

## Docker/build/smoke checks

```text
Not run. The running governor still has the old hook until a rebuild after merge.
Live check 2026-12-19: /app/orion/fcc/self_report_tool_hook.py still imports self_model_bash_only.
```

## Review findings fixed

- Finding: a dig line without `-P` can load a local `orion/` from the current folder.
  - Fix: the allow requires `-P`.
  - Evidence: `python -m orion.dig help` and `python3 -m orion.dig help` are refused in `test_hook_refuses_dig_escape`.
- Finding: the door text treated a failed dig as a record the turn does not lack, and invited two digs in one Bash call while issue #4686 still records one error count for the whole call.
  - Fix: the door text splits refused, failed, and empty. The hook allows one dig per call. Two digs joined by `;` refuse.
  - Evidence: `test_relational_self_report_uses_the_third_discipline` and `test_hook_refuses_dig_escape`.
- Finding: a self-report dig line could carry `$HOME` or `$ORION_CURIOSITY_PG_DSN`, and the shell would expand it before the dig saw argv.
  - Fix: `dig_bash_only` refuses any `$`.
  - Evidence: `test_hook_refuses_dig_escape` includes `know $HOME` and `know $ORION_CURIOSITY_PG_DSN`.
- Finding: the December 6 design still named `python -m orion.dig` without `-P`.
  - Fix: that line now says `python -P -m orion.dig`.
  - Evidence: the amendment, the hook, and the door already required `-P`.

## Restart required

```text
Not during a running deploy. After this branch is merged, Juniper's yes is needed for the pull. The pull rebuilds the harness governor, because the hook is in that image. Proof the image changed: docker exec orion-athena-harness-governor grep self_report_bash_allowed /app/orion/fcc/self_report_tool_hook.py. Do not run the house rebuild from this draft.
```

## Risks / concerns

- Severity: medium
- Concern: the dig kit includes commands that write, including `paint`, `want`, `project`, `capacity claim`, `portrait write`, organ naming, and field-note appends. Opening all digs was the ask. A self-report turn can now run those writers. The Write tool stays closed.
- Mitigation: the same commands already run on prime and background turns, behind the same Docker wall. Raw shell stays refused.

- Severity: medium
- Concern: issue #5498. `dig look` copies a frame and tells the turn to Read the path. Read is not on the self-report tool list.
- Mitigation: ticketed. This pull request does not add Read.

- Severity: medium
- Concern: issue #5499. Hub body move does not refuse a self-report chat turn. The Pi armed session is the remaining barrier.
- Mitigation: ticketed. This pull request does not add a Hub check.

- Severity: low
- Concern: issue #5500. A capacity claim or portrait line has no turn id, so a later turn cannot tell a chat-turn write from a slower-loop write. `grounded_record_score` counts record-shaped text and does not check a persisted row.
- Mitigation: ticketed. The scorer is unchanged.

- Severity: low
- Concern: issue #5497. Dig-kit CI is red on main because `SCOPED_VIEWS` omits `vision_naming_answer`. No dig command reads that view.
- Mitigation: ticketed. This pull request does not change `relations.py`.

- Severity: low
- Concern: a live self-report turn after rebuild is UNVERIFIED. A coding session cannot run Juniper's chat.
- Mitigation: the acceptance query is in Evals run. The first live turn waits on merge, rebuild, and a self-report chat.

## Issues opened

- issue #5497
- issue #5498
- issue #5499
- issue #5500

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5494
