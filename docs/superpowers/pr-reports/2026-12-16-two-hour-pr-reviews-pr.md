## Why this exists

Some of Orion's pull request reviews run out of time before Orion has finished reading. Juniper asked for reviews to be able to run two hours. Today one attempt stops at 72 minutes. In the 7 days to 2026-12-16, 21 of 358 finished attempts failed at that limit. All 21 ran on circe's second GPU. They were slow there, not stuck: the model was still writing when the limit cut it (issue #5278).

## The broader arc

Orion reviews every pull request in this repo, in rounds that Hub starts every few minutes. The design is `docs/superpowers/specs/2026-11-15-session-threads-design.md`. This change only gives each review more time. It adds no new mechanism.

## What came before

- PR #4141 let every service accept an attempt of up to two hours. This change uses that full allowance.
- PR #4194 raised an attempt from 30 minutes to 72 minutes, which was one hour of working time. This is the same change again, one step further.

## Related tickets

- Juniper has not yet decided whether up to three reviews may each hold a model seat for 72 minutes per attempt: issue #4275. With this change that number becomes two hours.
- Someone still has to check that long reviews do not make Orion's other work wait too long: issue #4142. Longer attempts make that check more important.
- Every review that hit the limit ran on circe's second GPU, which is about five times slower than the other seats: issue #5278. Juniper still has to choose whether reviews stay on that seat.
- When the pool takes a seat back, the interrupted attempt's findings are lost: issue #5279.
- The GPU pool asked for a seat back during a review that Juniper had requested, and that review then timed out: issue #4863. The cause was not proven there. The same take-back can still cut a long review after this change.
- The check for overdue messages assumes a one-hour wait for the next round, though rounds start more often: issue #4287. Its time limit grows with this change, and that assumption stays as it is.
- Copying settings into the live file from an unmerged branch makes them go live at the next restart: issue #4739. That applies here, and Juniper agreed to it.

## What this changes

Orion can spend up to two hours on one review attempt, about 108 minutes of it working time. The prompt tells Orion that number. A review that fails usually still has time for three full-length tries, because the limit for the whole round goes from 5 hours to 7.5 hours. That is not a promise: the 90 spare minutes also cover the waits for a seat, and an attempt restarted after the pool takes its seat back uses them up too.

## What this does not do

- It does not make circe's second GPU faster. That seat runs a different, slower model and often serves two turns at once. A review there can still take over an hour, and about 10 to 20 minutes on another seat.
- It is not live yet. The live Hub settings file already has the new values, so the longer reviews start at the next Hub restart, even if that happens before this merges.
- It does not give two full hours of working time. Warm-up and the final write-up use about 12 minutes of the two hours.
- It does not stop an image job from taking circe's second GPU back after one hour. The attempt then starts over.
- It does not make reviews longer when Orion needs less time. Half of completed rounds finish within 12 minutes of getting a seat.

## Summary

- `HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC`: 4320 -> 7200. This is the most the brief accepts.
- `HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC`: 18000 -> 27000, so three 7200 s attempts fit, with 5400 s left for seat waits.
- The round-up act's horizon: 21600 -> 28800 s, to stay above the run deadline.
- The overdue-message check's defaults follow the new deadline.
- A new test fails if the shipped attempt and deadline stop fitting each other.

## Outcome moved

Review attempts cut off by the time limit. Baseline: 21 of 358 finished attempts failed between 66 and 74 minutes in the 7 days to 2026-12-16, all on `agent-gpu2` (0 of 263 on the other seats). The effect is UNVERIFIED until this runs live.

The 21 cut attempts were slow, not stuck (`llm_call_usage` and `orion_turn_step`, same 7 days). In each one the model worked for 56 to 62 of the 66 to 71 minutes, and the limit cut a call that was still running. 19 of the 21 never repeated a command. They wrote about 11 tokens a second. Completed reviews on `agent` and `chat` wrote about 53. Other work kept the same card busy for a median of 58 minutes of each cut attempt.

Two hours should be enough for most of them. At 11 tokens a second, 108 minutes is about 71,000 tokens. The largest of 296 completed reviews wrote 69,952. The models differ, so this is an estimate.

## Current architecture

Hub's round-up loop submits one durable run per round. The brief's `timeout_sec` sets the budget of each attempt, and orion-durable-runs retries a failed attempt until the run deadline. A failed attempt releases its GPU seat, and the retry asks for a new one.

## Architecture touched

orion-hub settings and round-up defaults, the orion-durable-runs act horizon, and the round-up recon script. No contract shape changes.

## Files changed

- `services/orion-hub/.env_example`, `app/settings.py`, `docker-compose.yml`, `README.md`: the two new values.
- `services/orion-hub/scripts/session_roundup_loop.py`: matching constructor defaults.
- `services/orion-durable-runs/app/run_acts.py`, `README.md`: act horizon and fresh measurements.
- `orion/session_threads/core.py`, `scripts/session_roundup_recon.py`: overdue-check defaults follow the deadline.
- `orion/schemas/session_roundup_run.py`: comment only; the 7200 s cap is unchanged.
- `services/orion-hub/tests/test_session_roundup_loop.py`, `tests/scripts/test_session_roundup_recon.py`: new numbers and the fit test.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: attempts may run up to 7200 s and rounds up to 27000 s.
- Compatibility notes: the brief already accepts 7200 s. A value above 7200 needs the cap raised and orion-durable-runs deployed before Hub.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes, 2026-12-16 17:26 UTC, with Juniper's yes: `sync_local_env_from_example.py --force-keys HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC,HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC orion-hub`. Backup: `~/.orion/env-backups/orion-hub.env.20261216T172643Z`. Hub was not restarted.
- skipped keys requiring operator action: none

## Tests run

```text
services/orion-hub: pytest -q tests/test_session_roundup_loop.py
  113 passed, 75 skipped (the skips are the Postgres variants)
services/orion-durable-runs: pytest -q tests/test_run_acts.py tests/test_session_roundup_graph.py
  61 passed, 8 skipped
repo root: pytest -q tests/scripts/test_session_roundup_recon.py
  9 passed
```

CI failed on the first push: the recon test used a message 7 hours old, and the new limits call a message overdue only after 9 hours. The test now takes its age from the shipped limit. It had passed locally because the recon tests were reading the live Hub container: the script stored its container reader as a default argument, so the fixture that replaces the reader had no effect. The script now looks the reader up at each call, and a new test fails with the old code.

Shortening the deadline makes `test_the_shipped_review_limits_fit_each_other` fail, as it should.

## Evals run

```text
None. Round-ups have no eval harness.
```

## Docker/build/smoke checks

```text
None run. Nothing was built or restarted.
```

## Review findings fixed

A subagent review found no timer that cuts a 7200 s attempt in normal running. Its three findings:

- Finding: an image job can take circe's second GPU back after 3600 s (`background_drain_grace_sec`, `orion/gpu_pool/config.py:66`), and the attempt replays.
  - Fix: none here. Raising it to 7200 s is a separate change, and images could then wait up to two hours.
  - Evidence: four round-ups lost that seat with `recall_grace_exceeded` in the 14 days to 2026-12-16. Why each seat was recalled was not checked.
- Finding: the live `.env` still held the old values.
  - Fix: both keys were changed on 2026-12-16.
  - Evidence: the file now has 7200 and 27000.
- Finding: a coding session that waits for Orion's answer stops waiting after 14400 s (`scripts/hooks/wait_for_orion_answer.py:133`).
  - Fix: accepted. The keep-up cron picks up answers that arrive later.

## Restart required

After merge, and only with Juniper's explicit yes: redeploy orion-hub, following `.agents/wiki/deployments.md`. The live settings are already in place. orion-durable-runs does not need a restart for this: its running code already extends the act horizon to the run's own deadline plus 600 s.

Proof afterwards: a new round's brief has `timeout_sec` 7200.

## Risks / concerns

- Severity: medium
- Concern: every limit hit was on `agent-gpu2`, which is slow. On the other seats p90 is under 19 minutes, so the longer limit changes nothing there. A review that still fails on gpu2 now holds that seat for two hours before its retry.
- Mitigation: Juniper decides with issue #5278. The pull request stays a draft until then. If she says no, the two live Hub settings must go back to 4320 and 18000 before the next Hub restart, because closing this pull request does not change them. That step is on issue #5278.

- Severity: medium
- Concern: three reviews at once can each hold a seat for two hours per attempt, so Orion's other work may wait longer.
- Mitigation: issue #4142 compares the waits, and issue #4275 is Juniper's decision. To roll back, set the two keys to 4320 and 18000 in the live file and restart Hub.

- Severity: low
- Concern: problems are noticed later. A stuck round is flagged after 8 hours instead of 5.5, and an unanswered message counts as overdue after 9 hours instead of 6.5.
- Mitigation: none needed for correctness; its messages are held and go into a later round.

Issues opened: issue #5278, issue #5279, issue #5280 (an unrelated gateway timing test that failed once in CI here). Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
