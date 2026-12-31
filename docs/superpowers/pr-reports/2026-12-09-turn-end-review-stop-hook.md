# Turn-end review, Patch 2: the Stop hook (agent mode)

## Why this exists

Orion sometimes does most of a job and then ends the chat turn on a promise ("Now I'll make the charter edits"), so the last step never happens. This patch adds the fix the design chose: a Stop hook. When Orion tries to end a turn Juniper started, the hook pushes back once. Orion keeps working in the same session, with full context. Kev failed the replay gate in Patch 1, so the hook ships in agent mode: the push asks Orion to start one review agent that checks the work against what Juniper asked.

## The broader arc

The turn-end review canary, designed in `docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md` (PR #4781). Patch 1 (PR #4823) measured Kev. This is Patch 2, the hook. The arc ends with a 3-week readout and Juniper's decision on the judge.

## What came before

- PR #4781 merged the design after 3 Orion review rounds.
- PR #4823 (Patch 1, this PR's base) built the Kev question and the replay gate. Kev flipped 28% of pairs against a floor of 80%, so this patch defaults to `agent`.

## Related tickets

- A chat turn can end on "Now I'll do X" with no tool call, so X never happens. This patch is the fix; the issue closes only after the live checks pass (issue #4769).

## What this changes

- When Orion tries to end a Juniper chat turn, Orion is asked once to start a review agent, check each thing Juniper asked for, and finish what is missing. A plain chat answer can say "nothing to review" and finish.
- Every governor turn's trace gains `run_artifact.turn_end_review`: the arm, Kev's shadow verdict, whether it blocked, what Orion did after the block (tool calls, a review agent started), the added time, and the outcome.
- `ORION_TURN_END_REVIEW=off` turns it all off.

## What this does not do

- Not live until merged and deployed. Nothing here is verified on the running governor yet: UNVERIFIED.
- No Kev decisions. `kev` and `canary` modes exist but are not shipped, because Kev failed the gate.
- Only Juniper chat turns (`workflow = "chat"`) are reviewed. Round-ups, reading, curiosity, letters, dreams and outreach pass untouched.
- No word lists, and no reading of Orion's text by rules: the review agent judges the work.

## Summary

- `orion/fcc/turn_end_review_hook.py` (new): the hook, the per-turn record (`TurnRecordV1`), and `collect_turn_review` for the governor.
- `orion/harness/fcc_motor.py`: `hooks.Stop` beside the PreToolUse hooks in the one `--settings` JSON, so spawned turns and warm slots both carry it.
- `services/orion-harness-governor/app/bus_listener.py`: writes the record before the motor starts. `_reply_and_artifact`, which every path goes through, joins the decision lines into `HarnessRunV1.turn_end_review` and deletes the record.
- `orion/schemas/harness_finalize.py`: `HarnessRunV1.turn_end_review` (free JSON; sql-writer stores the payload as-is).
- 3 env keys in the governor `.env_example`, synced to the local `.env`.

## Outcome moved

Issue #4769's failure mode, a turn ending on an unkept in-run promise, now gets one forced check at the point of stopping. Each push and what followed it becomes countable per turn.

## Current architecture

Each Orion turn runs `claude -p` under the governor. Hooks come from one `--settings` JSON (PreToolUse only: the repeat-failure breaker, the mesh-edge check, the self-report scope). Warm chat slots fix that JSON at spawn and `/clear` before each turn. Nothing judged whether a turn was finished: `cut_short.py` covers only turns the motor cuts off.

## Architecture touched

- **Spec deviation: the record is keyed by correlation id, not Claude's session id.** The governor cannot know the session id before a chat turn: warm slots `/clear` before every turn (a new id), and spawned chat turns get a random one. The hook finds the correlation id in `ORION_TURN_CORRELATION_ID` (spawned turns) or reads it from the warm slot's per-turn env file named by `CLAUDE_ENV_FILE`, from disk. It does not rely on Claude Code sourcing that file for hooks. The intent holds: one record per turn, rewritten before each turn, missing or stale means skip. The spec has a dated note.
- **Probed live on 2026-12-09 with Claude Code 2.1.340, the governor's version:** a Stop hook inherits the claude process env, `{"decision":"block"}` makes the run continue in plain and stream-json `-p`, the second stop carries `stop_hook_active: true`, and the hook input carries `last_assistant_message` (used first; the transcript walk is the fallback).
- A block is remembered in the record, so a stop after a resume (a new process) still counts as the second stop. One push per turn.

## Files changed

- `orion/fcc/turn_end_review_hook.py`: the hook, the record, the collector.
- `orion/fcc/tests/test_turn_end_review_hook.py`: the spec's unit checks, plus the warm env file, the resume case, a by-file-path run, and the settings JSON.
- `orion/harness/fcc_motor.py`: the Stop entry; keep the pre-push answer; subagent text is never the draft.
- `orion/harness/tests/test_fcc_motor_turn_end_review.py`: stream-level tests of the kept answer.
- `orion/schemas/harness_finalize.py`: `turn_end_review` field.
- `services/orion-harness-governor/app/bus_listener.py`: record write and collect.
- `services/orion-harness-governor/tests/test_turn_end_review_record.py`, `tests/conftest.py`: governor-side tests; records go to a temp folder in tests.
- `services/orion-harness-governor/.env_example`, `README.md`: keys and a how-to-check section.
- `docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md`: implementation notes.
- `.github/workflows/orion-fcc-warm-pool-tests.yml`: runs the new tests.

## Schema / bus / API changes

- Added: `HarnessRunV1.turn_end_review: dict | None`.
- Removed: none.
- Renamed: none.
- Behavior changed: governor turns carry a Stop hook; Juniper chat turns get one push before ending.
- Compatibility notes: no consumer validates `HarnessRunV1` with `extra="forbid"`; sql-writer stores the raw payload, so no sql-writer deploy is needed. No new bus channel, no new table.

## Env/config changes

- Added keys: `ORION_TURN_END_REVIEW=agent`, `ORION_TURN_END_REVIEW_KEV_URL=http://100.112.254.99:8009`, `ORION_TURN_END_REVIEW_KEV_TIMEOUT_MS=2000` (orion-harness-governor).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (`--all-keys orion-harness-governor`, then `--check` ok for this HEAD).
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. .venv/bin/python -m pytest -q -p no:cacheprovider orion/fcc/tests/test_turn_end_review_hook.py orion/fcc/tests/test_turn_end_review_kev.py orion/harness/tests/test_fcc_motor_repeat_failure_breaker.py orion/harness/tests/test_fcc_warm_pool.py
-> 90 passed
cd services/orion-harness-governor && PYTHONPATH=../..:. python -m pytest -q -p no:cacheprovider tests
-> 149 passed, 1 failed: test_fcc_warm_pool_wiring::test_start_passes_settings_into_pool_config, which fails the same way on the base branch on this host (PermissionError on /home/athena/.fcc/.env)
orion/fcc/tests + warm pool + FCC motor suites -> 582 passed, 1 failed: test_claude_spawn::test_fcc_agents_json_is_orions_sandbox_variant_not_the_operator_file, also failing on the base branch on this host
Static gates: check_cortex_routing, check_env_key_single_source, check_integration_seam, check_host_reach, check_circe_worker_refs, check_service_hostname_refs, check_leased_lane_callers, check_definition_drift, check_async_routes_not_blocking, check_postgres_table_writers, check_metric_lineage -> all ok
```

## Evals run

```text
The Kev replay gate (Patch 1, PR #4823) decided this patch's mode. No new eval here: the canary's readout is live data (spec "How the canary is judged").
Live Claude Code probe (Haiku, temp folder, no repo hooks): Stop hook env inheritance, block-and-continue in plain and stream-json -p, stop_hook_active on the second stop -> all as assumed.
```

## Docker/build/smoke checks

```text
Not run: the governor deploys from the clean primary main checkout after merge (scripts/safe_docker_build.sh orion-harness-governor up -d --build). Container user is root and /mnt/orion-fcc is writable from inside it (checked), so the hook can create /mnt/orion-fcc/state.
```

## Review findings fixed

A code-review subagent read the first commit. It found one serious problem and four smaller ones. All are fixed.

- Finding: the push would replace Orion's answer. The CLI's final result is only the last assistant message (probed: after a block, `result` held only the post-block text). So "nothing to review", or a review summary, would have become the reply Juniper sees.
  - Fix: every push starts with "Turn-end review:". The motor sees that feedback in the stream and saves the answer written before it. After the push, an empty reply or the exact token `KEEP_ANSWER` keeps the saved answer; a real review is told to write the full answer again. A turn cut during the review keeps the saved answer. This is a protocol token, not a reading of Orion's prose. The governor log line `turn_end_review_answer` says which answer was kept.
  - Evidence: `orion/harness/tests/test_fcc_motor_turn_end_review.py` runs these streams through the real motor (keep, replace, cut, another hook's feedback, no push).
- Finding: self-report chat turns cannot call Task, so "start a review agent" would be refused.
  - Fix: the record carries `agent_tool_available` (false for self-report scope and reading-only turns), and those turns are asked to check the work themselves.
  - Evidence: `test_turns_without_task_are_told_to_check_themselves`.
- Finding: the motor took a subagent's message as Orion's draft. With a review agent on every chat turn, a cut during the review would save the reviewer's report as the answer.
  - Fix: assistant events with `parent_tool_use_id` no longer update the draft. This applies to every turn: a subagent's text was never meant to be Orion's answer.
  - Evidence: `test_the_review_agents_report_is_never_the_answer`; the full `orion/harness/tests` and `orion/fcc/tests` suites still pass (1,670).
- Finding: a retry with the same correlation id would mix the earlier attempt's decision lines into the artifact.
  - Fix: the collector keeps only lines written after this attempt's record.
  - Evidence: `test_a_retry_with_the_same_id_does_not_read_the_earlier_attempts_lines`.
- Finding: smaller issues. Records could leak after a cancel at shutdown, the decision file never rotated, and the hook read big transcripts of non-chat turns before skipping them.
  - Fix: records older than a day are pruned on every write. The decision file rotates at 8 MB (one old copy kept). The kind check runs before the transcript read.
  - Evidence: `test_old_records_are_pruned_and_the_decision_file_rotates`.
- Not changed: the dirty-file count uses `HARNESS_FCC_WORKSPACE`. Chat turns always run there (only project-step turns move), so it is right for every reviewed kind.

## Restart required

**Merging is the deploy.** The host has the post-merge rebuild on (`.orion/post-merge-rebuild-enabled`, run by `scripts/rebuild_services_from_git_diff.sh`). This PR changes `services/orion-harness-governor/`, so when main is pulled after the merge, the governor is rebuilt and restarted with `ORION_TURN_END_REVIEW=agent`. From then on every Juniper chat turn gets one push. To merge without arming it, set `ORION_TURN_END_REVIEW=off` in the governor `.env` first.

The manual command, if the auto-rebuild does not run:

```bash
# After merge, from the clean primary main checkout (Juniper is told first):
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: every Juniper chat turn now gets one push, which adds time. A plain chat answer should end with "nothing to review", but Orion's local model may run a review agent anyway, or ignore the push.
- Mitigation: `run_artifact.turn_end_review` records tool calls after the push, whether a review agent started, and the added seconds. `ORION_TURN_END_REVIEW=off` and a governor restart turn it off.
- Severity: medium
- Concern: the warm-slot path is verified by unit test and a local CLI probe, not on the live governor. Live checks 1-5 from the spec, and the warm-slot record check, are owed after deploy: UNVERIFIED.
- Mitigation: the first deploy step is one Juniper chat turn, checked in `run_artifact.turn_end_review` and in the governor log (`turn_end_review corr=...`).
- Severity: medium
- Concern: when Orion runs a real review, it is told to write the full answer again, which adds output time. `KEEP_ANSWER` depends on Orion's local model following the token instruction.
- Mitigation: if it does not, the answer after the push still stands (no worse than a reviewed answer). The `turn_end_review_answer` log line shows earlier versus after-push lengths per turn.
- Issues opened: none yet. Issues closed: none (issue #4769 closes with the live proof).

## Orion's first review (9 questions)

Answered on the PR. Fixed here: the answer floor, the turn clock, no Kev call in agent mode, the crashed hook's line carries the correlation id, the delta field split, and the subagent-text change scoped to after a push. Readout scope: see the spec's dated note.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4828

🤖 Generated with [Claude Code](https://claude.com/claude-code)
