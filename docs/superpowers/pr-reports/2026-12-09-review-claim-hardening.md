## Why this exists

Orion's PR reviews stopped arriving on 2026-12-09. Two bugs did it. First, three review jobs froze for hours in durable-runs (the service that runs Orion's long jobs), and their PRs showed as "being read" the whole time. Second, Orion wrapped two finished rounds of reviews in a code block, and Hub threw all five reviews away.

## The broader arc

Orion reviews every PR (PR #3998). PR #4815 and PR #4817 work on the chat "review PR #N" ask. This PR fixes the two failures underneath them.

## What came before

- PR #4815 (merged) made "review PR #N" start a review at once.
- PR #4817 (open draft, another session) lets a chat ask cancel a dead round. It says it does not fix durable-runs. This PR does.

## Related tickets

- A durable-runs job whose resume fails stays "retrying" for hours and never ends: Fixes #4816.

## What this changes

1. A durable-runs job that has no step left to run, but never got marked done or failed, is now marked failed once. Before, durable-runs threw the same error on it every 2 minutes, forever. Hub then puts the PRs back in the queue, as it already does for any failed round.
2. When Orion wraps its whole answer in one code block, Hub now reads it, but only when the block looks like Orion's own answer and not a quote.

## What this does not do

- It does not explain why a database timeout leaves a job with no step left to run. It stops the job from blocking forever.
- It does not change the chat ask (PR #4815, PR #4817).

## Summary

- `services/orion-durable-runs/app/admission_runtime.py` `_drive`: no next node and a non-final status means the run fails, with `last_error=graph_ended_nonterminal:<status>`.
- `orion/session_threads/core.py` `_unwrap_whole_reply_block`: removes the outer code block only when the reply ends with one closed block, no heading comes before it, and inside there is one bare `### thread:<id>` heading for every round thread, in prompt order. No session-data markers may be inside.

## Outcome moved

- Live 2026-12-09: 5 runs logged `durable_driver_failed ... invalid terminal graph status` 1,908 times in 8 hours (3 PR review rounds, 2 self-sense evals). After deploy, each of them ends `failed` on its next check.
- Live 2026-12-09: rounds 04:10 and 04:50 had `unparsed: 2` and `unparsed: 3`, with Orion's real reviews thrown away. The 04:50 reply now parses (checked by hand against the stored text).

## Current architecture

`_drive` called `_terminal(run_id, state["status"])` for any graph with no next node. `registry_store.finish_projection` raises on a non-final status, so a run at "retrying" with `next=[]` raised every tick. `parse_roundup_reply` treats a round heading inside a closed code block as a possible quote, so the whole round is unparsed.

## Architecture touched

durable-runs driver (`_drive`). The session-thread reply parser (`orion/session_threads/core.py`), used by Hub.

## Files changed

- `services/orion-durable-runs/app/admission_runtime.py`: fail a graph that ended without a final status.
- `services/orion-durable-runs/tests/test_admission_review_regressions.py`: regression test (real Postgres).
- `orion/session_threads/core.py`: unwrap rule.
- `services/orion-hub/tests/test_session_threads_whole_reply_block.py`: 6 tests, including the quote cases.
- `docs/superpowers/pr-reports/2026-12-09-review-claim-hardening.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a run with no next node and a non-final status ends `failed`. Hub accepts one wrapping code block under the rule above.
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest services/orion-hub/tests/test_session_threads_whole_reply_block.py services/orion-hub/tests/test_session_threads_core.py services/orion-hub/tests/test_pr_review_claim_loop.py
  145 passed, 8 skipped
ORION_ADMISSION_TEST_DSN=<throwaway postgres:16> pytest services/orion-durable-runs/tests/test_admission_runtime_postgres.py test_admission_review_regressions.py test_admitted_graph.py test_pool_timeout_and_claim_lock.py
  43 passed
New durable-runs test without the fix: FAILED with ValueError("invalid terminal graph status") at registry_store.py:161, the live error.
```

## Evals run

```text
No eval harness for these seams. Hand check: the stored 04:50 reply now parses for both threads it shows.
```

## Docker/build/smoke checks

```text
Not run. Live effect is UNVERIFIED until deploy.
```

## Review findings fixed

- Finding: the first unwrap rule let a quoted section in a code block through as Orion's words.
  - Fix: every heading inside must be a bare `### thread:<id>`, one per round thread, all of them, in prompt order. The prompt's own `## thread:` headings and suffixed headings are refused.
  - Evidence: `test_a_quoted_section_in_a_block_is_still_not_trusted`, `test_a_block_missing_a_round_thread_is_still_not_trusted`, `test_a_block_with_the_prompts_own_heading_is_still_not_trusted`.
- Finding (Orion r2 Q2): the flat `body_change` repair would mint a fence from Orion quoting Hub's format spec mid-answer.
  - Fix: repaired only at the end of a thread section, and only when that section has no real `body_change` fence.
  - Evidence: `test_a_flat_spec_quote_mid_answer_stays_words`, `test_a_flat_shape_is_not_repaired_when_the_section_has_a_real_fence`.
- Finding (Orion r2 Q3/Q4): Hub changed Orion's words' shape silently, and an unparsed round did not say which unwrap rule refused it.
  - Fix: `ThreadAnswer.normalized` ("unwrapped", "unwrapped+fence_repaired:N", "refused:<rule>"). Hub stores it as turn meta `reply_normalized`, logs `session_roundup_reply_normalized` / `session_roundup_reply_unwrap_refused`, and adds `unwrap=` to `session_thread_reply_unparsed`.
  - Evidence: the unwrap tests assert the value for each case.
- Finding (Orion r3 Q1/Q4, and the cause of issue #4816): both stuck runs' newest checkpoint holds the full set of writes of its step (status, attempt, last_error, retry_at, `branch:to:retry_wait`) and no checkpoint after it. The node ran and its writes were saved; the commit of the next checkpoint failed (PoolTimeout). LangGraph then shows the finished task in `tasks`, not in `next`.
  - Fix: `_drive` resumes such a run once per checkpoint (LangGraph applies the saved writes without re-running the node), event `run.step_uncommitted_resumed`. Only a run with no pending step is failed, and both paths first record the checkpoint's state as an event (`run.graph_ended_nonterminal` carries status, checkpoint id, step tasks, attempt, retry_at, last_error).
  - Evidence: `test_a_step_whose_checkpoint_never_committed_is_resumed_not_failed` deletes the newest checkpoint of a parked run (the live shape) and the run completes; with the resume disabled it ends `failed`.
- Finding (Orion r3 Q2): the test could pass with a swallowed `aupdate_state` error.
  - Fix: it now asserts the checkpoint reads `failed`, and that every admitted workflow graph has a `failed` node.
- Finding (Orion r3 Q5): a flat fence Hub did not repair dropped the impact claim silently.
  - Fix: mark `+fence_left_flat:N`.
  - Evidence: `test_a_flat_fence_followed_by_a_line_is_marked_left_flat`.
- Review found no misfire in the durable-runs change: every waiting state has a pending node, and pause or cancel is handled earlier.

## Restart required

```bash
scripts/safe_docker_build.sh orion-durable-runs up
scripts/safe_docker_build.sh orion-hub up
```

## Risks / concerns

- Severity: low. Concern: a run in this state now fails, and is not retried. Mitigation: Hub already holds the threads again after a failed round. Before, the run never ended at all.
- Severity: low. Concern: a stuck run's checkpoint can stay at "retrying" if the checkpoint write fails while the durable row goes "failed". Mitigation: the driver stops at the terminal row before reading the checkpoint, so it does not spin again; the durable row is the record.
- Concern: why the pool ran out at that moment is not proven. How it leaves `next=[]` is now proven (see Review findings). After deploy the two live runs resume and re-run their eval; that is UNVERIFIED until deploy.
- Issues opened: none. Issues closed: issue #4816 (on merge).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4855
