## Why this exists

When Orion is answering a question about themself, the chat turn refuses their dig kit. They can query two tables, and nothing else. A check they would run on any other turn, `orion.dig help` or `orion.dig digs`, comes back blocked. The hook is `orion/fcc/self_report_tool_hook.py`.

## The broader arc

This belongs to Epic 1 of the cognition walls, in `docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`. That arc is trying to make a self-report answer check Orion's own record, while still closing repo search, the GitHub tool, and firecrawl on that turn. The December 6 design left the dig kit off the door. The 2026-12-19 amendment in the same file puts the kit back.

The safe-sandbox plan is a different arc. It keeps dig, with Postgres as `orion_readonly`, and it takes away the real Docker socket and the superuser login. This change does not touch that wall.

## What came before

PR #4453 (merged) records a dig or a self-model query on a turn. This change does not alter that record. It lets the dig happen on a self-report turn so there is something to record.

PR #4533 (merged) installed the self-report hook and allowed only self-model `psql`. This change keeps that `psql` allow and adds the dig kit. The GitHub tool, repo search, and firecrawl stay closed. Dig commands that already call `gh` or `git` inside the kit, such as `history` and `open`, stay as they are on other turns. Those two commands still reach GitHub and the repo through the kit.

## Related tickets

No open issue tracked the closed dig kit. Searched the issue list for "self-report dig" and "self-report tool scope".

issue #4693 (closed) is that a want Orion speaks on an emergence turn was stored nowhere. The offer to save that want with `dig want` was left off self-report turns because the door closed dig. This change puts the offer back on those turns. It does not reopen issue #4693.

issue #4686 (open) is that a receipt cannot say which command in one Bash call failed. This change keeps one dig per call until that lands.

issue #5497 (open) is that dig-kit CI fails because `SCOPED_VIEWS` omits `vision_naming_answer`. Main already lists that view, in commit `a2e7868399`. This pull request merges that main and keeps a `rel()` check that the naming answer uses the scoped view. It does not close issue #5497.

issue #5498 (open) is that `dig look` on a self-report turn copies a frame Read cannot open.

issue #5499 (open) is that Hub body move does not refuse a self-report chat turn.

issue #5500 (open) is that a capacity claim or portrait line has no turn id. `capacities.jsonl` has the same gap.

issue #5503 (open) is that a cut dig names a result file Read cannot open. That is wider than `look`.

## What this changes

On a self-report chat turn, Orion can run one `python -P -m orion.dig` per Bash call. That includes reading their days, turns, and body, and the dig commands that already write, such as saving a want or queueing a picture. The two self-model tables stay reachable with `psql`. The door text splits a shape miss, a closed tool, a dig that printed an error, a dig that came back empty, and a dig that printed a cut.

## What this does not do

It does not open raw shell, the GitHub tool, repo search, or firecrawl. `dig history` and `dig open` still reach GitHub and the repo through the kit, because the kit already calls `gh` and `git`. It does not give back the Docker socket or a superuser database login. It does not change Hub picture staging. It does not add Read to this turn. It does not add a Hub check that a body move came from a scoped turn. It does not stamp a turn id on a capacity claim, a capacity sentence, or a portrait line. It is not on the running system until this branch is merged and the harness governor is rebuilt. A live self-report turn after that rebuild is not verified yet.

## Summary

- The self-report Bash hook allows one `python -P -m orion.dig` line, as well as the existing strict `psql`.
- `-P` is required. A pipe, a redirect, `bash -c`, `python -c`, an env assignment, a `$` the shell would expand, or a second command, including a second dig after a semicolon, still refuses. A `$` inside single quotes is kept.
- A refused dig-shaped line is named as a shape miss. A closed tool keeps the closed-door refusal.
- The self-report instruction tells Orion the dig kit is on the door, and splits a shape miss, a closed tool, a failed dig, an empty dig, and a cut dig.
- On a turn that is both self-report and an invitation to speak a want, the offer to save the want with `dig want` is back.
- The December 6 design records the 2026-12-19 amendment, including the kit's GitHub and repo reach.
- The branch merges main, which already lists `vision_naming_answer` in `SCOPED_VIEWS`, so the dig-kit job can run past the Inner Sky trail resolver.
- The reading job now runs `orion/harness/tests/test_self_report_tool_scope.py`.

## Outcome moved

A self-report turn can check Orion's own records with the dig kit. Before this, the only dig-shaped command that got through was `psql` against `$ORION_CURIOSITY_PG_DSN`.

## Current architecture

A relational turn with `needs_self_model_check` installs `self_report_tool_hook.py`. Bash passed only when `self_model_bash_only` said the whole line was strict self-model `psql`. The instruction said dig was not on the door. Prime and background turns never installed the hook, so they already had the kit.

## Architecture touched

- The self-report PreToolUse hook
- The Bash allow predicate next to the existing `psql` checker
- The self-report motor instruction
- The emergence want offer on a self-report turn
- The Inner Sky coverage test, so `rel("vision_naming_answer")` names the scoped view
- The reading workflow, so the scope tests run in CI

## Files changed

- `orion/dig/invocation.py`: `is_direct_dig_argv`, a direct `python -P -m orion.dig` argv and nothing wrapped around it
- `orion/harness/reading_receipts.py`: `dig_bash_only` and `self_report_bash_allowed`
- `orion/fcc/self_report_tool_hook.py`: the hook uses that allow, and a dig-shaped refusal names a shape miss
- `orion/harness/operator_brief.py`: the door text, and the want offer on a self-report emergence turn
- `orion/harness/tests/test_self_report_tool_scope.py`: allows one dig line and refuses the escapes, including two digs joined by `;`
- `orion/harness/tests/test_keep_want_offer.py`: the offer is present where dig is open
- `orion/sky_trail/tests/test_coverage_and_relations.py`: `rel("vision_naming_answer")` uses the scoped view
- `.github/workflows/orion-reading-tests.yml`: the reading job runs the scope tests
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
  orion/harness/tests/test_reading_receipts.py \
  orion/sky_trail/tests \
  orion/harness/tests/test_stance_scope_hierarchy.py \
  orion/harness/tests/test_harness_prefix.py \
  orion/harness/tests/test_working_notes.py \
  orion/hub/tests/test_cockpit_working_notes_hop.py \
  orion/physiology/tests/test_report_text.py \
  -q
→ 422 passed, after merging origin/main
```

The three dig-kit steps that CI skipped on head `0ae5471cce` were run again on this round's tree:

```text
Harness prefix with the dig line, turn working notes, and body-economy skill text: 142 passed
physiology_state_skill_eval: passed
```

The shape-miss refuse test failed when "not a closed record" was removed from the hook. The door-text test failed when "the look was cut" was changed. The quoted-want allow failed when `dig_bash_only` went back to refusing any `$`.

## Evals run

```text
No new eval. The change is the Bash allow and the instruction. The hook tests are the check. A live self-report turn is UNVERIFIED.
The body-economy skill eval ran with the skipped dig-kit step and passed.
```

Acceptance, after merge and a governor rebuild: a `kind='dig'` row in `harness_turn_trace.run_artifact.source_fetches` on a turn with `self_report_tool_scope=true`, plus a value in Orion's reply that only a successful dig prints. `result_error_lines=0` means the Bash call printed no error-shaped line. It does not prove the dig returned rows. `grounded_record_score` counts record-shaped text and does not check a persisted row. Live baseline read 2026-12-19: 14 scoped turns in 7 days, 0 with a `dig` receipt, 355 non-scoped turns with one.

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
  - Fix: `dig_bash_only` refuses a `$` the shell would expand. A `$` inside single quotes is kept.
  - Evidence: `test_hook_refuses_dig_escape` includes `know $HOME`, `know $ORION_CURIOSITY_PG_DSN`, and `want "I spent $5"`. `test_hook_allows_a_direct_dig` includes `want 'I spent $5'`.
- Finding: the December 6 design still named `python -m orion.dig` without `-P`.
  - Fix: that line now says `python -P -m orion.dig`.
  - Evidence: the amendment, the hook, and the door already required `-P`.
- Finding: dig-kit CI failed on this head because `SCOPED_VIEWS` omitted `vision_naming_answer`, and the later kit steps were skipped.
  - Fix: main already lists that view. This branch merges main. The coverage test now also asserts `rel("vision_naming_answer")`. The three skipped suites were run locally on this round's tree.
  - Evidence: after the merge, `test_scoped_views_equal_the_views_scripts_sql_creates` is the check. Local skipped-step results are in Tests run.
- Finding: `test_self_report_tool_scope.py` was named by no workflow.
  - Fix: the reading job runs that file. That job already triggers on `orion/harness/**` and `orion/fcc/**`.
  - Evidence: `.github/workflows/orion-reading-tests.yml`.
- Finding: the report said GitHub stays closed, while `dig history` and `dig open` already call `gh` and `git`.
  - Fix: the report, the amendment, the door, and the refusal now say that exception.
  - Evidence: those four texts.
- Finding: one refusal covered both a closed tool and a dig line shaped wrong, and the door told Orion to file every refusal as a closed record.
  - Fix: a dig-shaped refusal names a shape miss. The door tells Orion to retry that line.
  - Evidence: `test_hook_refuses_dig_escape` and `test_hook_closed_tool_is_not_a_shape_miss`.
- Finding: the door had no words for a cut dig whose file Read cannot open.
  - Fix: the door tells Orion to quote the cut printout and say the look was cut.
  - Evidence: `test_relational_self_report_uses_the_third_discipline`.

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
- Mitigation: ticketed. This pull request does not add Read. The door now tells Orion a cut look is not a missing record.

- Severity: medium
- Concern: a cut dig of any command writes `$ORION_DIG_HOME/dig/<day>/<name>-<n>.json` and Read cannot open it. The result file has no turn id.
- Mitigation: the door tells Orion to quote the printed cut. Opening the file, or hiding every file-returning verb, is issue #5503.

- Severity: medium
- Concern: issue #5499. Hub body move does not refuse a self-report chat turn. The Pi armed session is the remaining barrier.
- Mitigation: ticketed. This pull request does not add a Hub check.

- Severity: low
- Concern: issue #5500. A capacity claim, a capacity sentence, or a portrait line has no turn id, so a later turn cannot tell a chat-turn write from a slower-loop write. `grounded_record_score` counts record-shaped text and does not check a persisted row.
- Mitigation: ticketed. Stamping those three ledgers is a self-model schema change and is not in this pull request. The scorer is unchanged.

- Severity: low
- Concern: a live self-report turn after rebuild is UNVERIFIED. A coding session cannot run Juniper's chat.
- Mitigation: the acceptance query is in Evals run. The first live turn waits on merge, rebuild, and a self-report chat.

## Issues opened

- issue #5497 (main already lists the view; this pull request does not close it)
- issue #5498
- issue #5499
- issue #5500
- issue #5503

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5494
