## Why this exists

Juniper typed "review PR #4797" in Hub chat twice, and both times Hub answered "Orion is already reviewing PR #4797". No review ran either time. The first time, the PR's review run had been dead for 4 hours. The second time, its new run was still waiting for a GPU at normal priority. Hub only checked that the PR was marked as being read. It never checked whether a review was actually running.

## The broader arc

PR #4815 made "review PR #N" in chat start the review right away. This PR closes the case where the PR already looks like it is being read.

## What came before

- PR #4815 (merged and live 2026-12-09) made the chat ask start the PR's review at once, with the answer opening in chat.

## Related tickets

- durable-runs leaves a run whose checkpoint resume fails at "retrying" for hours and never tries again: issue #4816. This PR does not fix durable-runs. It stops a run like that from blocking Juniper's ask.

## What this changes

When Juniper asks and the PR is marked as being read, Hub first checks the review run in durable-runs (the service that runs Orion's long jobs). Hub cancels the run and starts her urgent review now in two cases:
- the run is dead: it says "retrying", holds no GPU, and nothing has happened for 15 minutes;
- the run has not started yet: it is still waiting for a GPU, Orion's turn never began, and it is not her own earlier ask.

A run whose turn began is never cancelled. The cancelled round's other PRs go back to the queue with no failure counted. The next check reads them in the same 5-minute window, and their chat line says Hub stopped the round for her review.

## What this does not do

- It does not fix durable-runs (issue #4816).
- It does not check runs except when Juniper asks. The round-up still waits out a dead run until its 5-hour limit.

## Summary

- `core.stuck_run_reason`: a dead run, meaning "retrying", no lease or hold, and no event for 15 minutes.
- `core.run_not_started`: still waiting for a GPU, no `run.started` event, history not cut off, and no attempt counted.
- `SessionRoundupLoop._release_if_run_stuck`: cancels such a run and fails its round as an outage (no strike), then the ask starts her round.
- The cancelled round's other threads skip the once-a-bucket rule one time, and their Hub line says why.

## Outcome moved

"review PR #N" no longer answers "already reviewing" when nothing is running. Live: the PR #4797 asks at 07:21 and 07:29 UTC.

## Current architecture

`claim_pr_review` returned "already reviewing" for any thread with status `reading`, using the stored status only.

## Architecture touched

`orion/session_threads/core.py` and `services/orion-hub/scripts/session_roundup_loop.py` (claim path, tick bucket rule).

## Files changed

- `orion/session_threads/core.py`: `stuck_run_reason`, `run_not_started`, `STUCK_CANCEL_REASON`, and the Hub line for a round stopped for her ask.
- `services/orion-hub/scripts/session_roundup_loop.py`: `_release_if_run_stuck`, plus `_released_for_ask` in the tick.
- `services/orion-hub/tests/test_pr_review_claim_loop.py`, `test_session_threads_core.py`: new tests.
- `docs/superpowers/specs/2026-12-08-chat-pr-review-claim-design.md`: the new rule.

## Schema / bus / API changes

- Added: none. The round failure reason is `orion_run_cancelled:stuck:<why>`, an existing outage prefix.
- Behavior changed: `claim_pr_review` may cancel a dead or not-yet-started round-up run.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && ORION_MEMORY_EPISODE_TEST_DATABASE_URL=<throwaway postgres:16> .venv/bin/python -m pytest \
  tests/test_pr_review_claim_loop.py tests/test_session_threads_core.py tests/test_session_roundup_loop.py \
  tests/test_session_threads_js.py tests/test_session_thread_routes.py -q
357 passed (fake and Postgres lanes)
```

## Evals run

```text
None. The session-thread loop has no eval harness. The lifecycle tests run the real loop against Postgres.
```

## Docker/build/smoke checks

```text
No image build (Python only). Live: UNVERIFIED until Hub is deployed and Juniper asks about a PR whose round is queued.
```

## Review findings fixed

- Finding: the cancelled round's other threads waited a full bucket, and their line blamed durable-runs.
  - Fix: they skip the bucket rule once (`_released_for_ask`), and they get their own Hub line.
  - Evidence: `test_the_other_threads_of_a_round_cancelled_for_her_ask_are_read_in_the_same_bucket`.
- Finding: durable-runs returns only the newest 200 history events, so a `run.started` event could fall out and a started run could look unstarted.
  - Fix: `run_not_started` returns False when the history window is full or `attempt > 0`.
  - Evidence: `test_a_run_not_started_is_queued_for_a_gpu_with_no_turn_begun`.
- Note (no change): a GPU grant arriving between the read and the cancel loses at most a turn that just began. The threads are failed, so nothing posts twice. The overdue cancel path behaves the same way.

## Restart required

```bash
scripts/safe_docker_build.sh orion-hub up -d --build   # from the clean primary main checkout, after merge
```

## Risks / concerns

- Severity: low
  - Concern: Juniper's ask can cancel a queued round that holds other PRs. They lose their place in the GPU queue.
  - Mitigation: only a run that never started is cancelled. Those PRs go back with no strike and are read on the next check.
- Severity: low
  - Concern: `_released_for_ask` and `_open_in_chat` live in memory, so a Hub restart drops them.
  - Mitigation: the worst case is one 5-minute wait, or an answer that arrives as a collapsed line.
- Issues opened: issue #4816. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4817


## Added after Orion's reviews (PR #4815 r1, PR #4817 r1) and Juniper's asks

- A failed review Juniper asked for always writes its Hub line, which opens in her chat. Only her thread gets the mark (Orion, PR #4815 r1 Q4; PR #4817 r1 Q3).
- When an asked-for review's try ends with no answer and durable-runs retries it, Hub writes one line in her chat per try (`session_review_retry_noted`). Live trigger: on 2026-12-09 her PR #4797 review timed out after 67 min and nobody told her.
- The receipt now says a review takes about half an hour, sometimes more than an hour.
- The GPU marquee names the round's PRs (`RuntimeActivity.set_source_label`, JS `t.label`).
- `stuck_run_reason` never calls a run dead while `retry_at` is in the future (Q6). The first run read on an ask is bounded to 5 s (Q9). The released-for-ask exemption expires after two intervals (Q5). The cancel line names the PR (Q4).
- Code review (subagent) findings fixed: a retry is marked handled only after its line is written; listener and pool waits do not count as a try; `run.retrying` events are counted, because a live run stayed at `attempt: 0`; the label is refreshed every poll; the tag constant is imported; no "PR #0"; per-round sets are pruned when the round ends.
- Tests: 362 passed (in-memory store and Postgres), 15 JS tests passed.
- Issues opened: #4829, #4830, #4831. Still open: #4816.
- Live: UNVERIFIED until Hub is redeployed after merge.
