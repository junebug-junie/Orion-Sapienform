## Why this exists

Testing another model on Orion's graphics cards means changing the settings of shared services and restarting them, twice, while Orion is using them. Juniper asked on 2026-12-24 for a separate lane for tests that Orion can never use, locked with a key from the start so it cannot become a forgotten back door.

## The broader arc

Finding out whether Tinfield-1 does Orion's slow, deep work better than today's 27B model. The design is `docs/superpowers/specs/2026-12-23-lapilli-tinfield-hecate-2x-3x-v100-design.md`. The next step there is 30 paired tasks, and the Tinfield half needs hecate's two cards to itself for hours.

## What came before

- PR #3237 designed the rule that tests must ask the GPU pool for a seat. This adds the case where the test brings its own engine.
- PR #5854 added Lapilli, the engine Tinfield runs on, with a test window that recreates the pool and the gateway. This replaces that part of the window.
- PR #5863 (open) records the first such window. It edits the same runbook. A trial merge has no conflict.

## Related tickets

No ticket asks for this. Juniper asked for it directly on 2026-12-24.

## What this changes

- The key is a file outside the repo, mounted only into the GPU pool's container.
- Someone with the key can take circe's second card (up to 4 hours) or hecate's two cards (up to 12 hours) out of Orion's work and run a test engine there. No shared service is restarted.
- While a lane is open, Hub's GPU panel shows who opened it, why and until when, with a button that ends it. Juniper gets a notice when it opens, and an alarm if the normal model is not back 10 minutes after it ends.
- Orion's work waits or goes to other cards. Orion reads those models as closed by the operator, not as the test model.

## What this does not do

- It opens nothing by itself. There is no key file yet, and without one nothing opens.
- It does not start or stop a model. A person still stops the normal one and starts it again.
- It is not a wall against someone who goes looking for the key. Orion's own turns run in containers that do not mount it. Any program running as the owner of the file, coding sessions included, can read it. So can any container that holds the docker socket (Hub, cortex-exec, mesh-guardian, the docker door). A call sent straight to a model's port goes around the pool.
- **UNVERIFIED on the running system.** Nothing is deployed and no lane has been opened on real cards.

## Summary

- Four scheduler rules (G1 to G4, `orion/gpu_pool/scheduler.py`): a debug role takes only its own session's work, everything else leaves first, a closed role stays shut until the normal model is back, and a small test engine never makes Orion's prompts look too big.
- Sessions, proofs and limits in `orion/gpu_pool/debug_lane.py`. Every open, seat and call carries a proof made from the key. The key is never sent, stored or logged.
- `scripts/gpu_debug_lane.py`: make the key, open, status, run a test, close, accept another model.
- Tests get in through `orion/evals/leased_llm.py`. When the session is over they get no seat, never a normal one.
- Hub's panel can end a session and cannot open one.

Choices that are mine, for Juniper to overrule:

- Ending a test needs no key. Making another model the normal one there does, and Hub has no button for it.
- An unused session closes after 30 minutes. The longest sessions are 4 hours and 12 hours.
- Opening a lane again before the normal model is back does not start a new time limit.
- A lane does not open unless the pool sees its normal model running.

## Outcome moved

A model test on Orion's cards goes from two rounds of recreating shared services to none. Not measured live yet.

## Current architecture

The GPU pool decides which work runs on which card. It knew one engine per card, set in its config. A test with another engine needed a private config and a recreated pool and gateway.

## Architecture touched

GPU pool (scheduler, runtime, store, alerts), LLM gateway (reads the engine from the grant), Hub's GPU panel, the eval helper, the route view that Orion's self-state and harness read, and the start of hecate project sessions.

## Files changed

- `orion/gpu_pool/debug_lane.py`, `scheduler.py`, `discovery.py`, `client.py`, `config.py`: rules, sessions, proofs
- `orion/gpu_pool/route_view.py`: a debug lane reads `operator_closed`
- `orion/schemas/gpu_pool.py`: the new fields
- `services/orion-gpu-pool/`: runtime, store, alerts, settings, compose, README
- `services/orion-llm-gateway/app/pool_placement.py`: the engine named by the grant
- `services/orion-hub/`: panel and route
- `orion/evals/leased_llm.py`, `scripts/gpu_debug_lane.py`: the way in
- `services/orion-durable-runs/app/project_session_loop.py`: a hecate project session waits while a test has the lane, and goes ahead once the test is over and hecate is off
- `services/orion-sql-db/manual_migration_gpu_pool_v5_debug_lane.sql`: two nullable columns
- `docs/runbooks/hecate-deep-thinking.md`: the test window with a lane, marked not tried live
- `.github/workflows/`: the script's path, and the panel test in Firefox and WebKit

## Schema / bus / API changes

- Added: `debug_open`, `debug_close` and `debug_accept` control verbs; `debug_opened` and `debug_closed` events; `debug_session` and `debug_proof` on lease requests; `debug_proof` on lease references; `backend` on grants; `debug_sessions` in the pool state
- Removed: none
- Renamed: none
- Behavior changed: none while no lane is open
- Compatibility notes: unset fields are left out of messages, so older readers accept them. `orion-sql-writer`, `orion-llm-gateway` and `orion-durable-runs` must be deployed before the first lane opens.

## Env/config changes

- Added keys: `GPU_POOL_DEBUG_KEY_HOST_DIR`, `GPU_POOL_DEBUG_KEY_PATH`, `GPU_POOL_DEBUG_LANES`, `GPU_POOL_DEBUG_IDLE_SEC`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes; it holds no key
- skipped keys requiring operator action: none. The key file is made by `scripts/gpu_debug_lane.py init-key`, before or after the deploy

## Tests run

```text
services/orion-gpu-pool, with a throwaway Postgres 16: 299 passed, none skipped
orion/gpu_pool: 1012 passed
orion/evals/tests/test_leased_llm.py + orion/gpu_pool + env sync tool: 1128 passed, 3 failed; the 3 were in the tests, fixed and rerun
services/orion-llm-gateway: 783 passed
orion/self_state, schemas, situational, harness: 1777 passed, 21 skipped
gpu_pool.test.js: 20 passed
Hub's GPU, route and seat tests: 83 passed, 6 skipped (after the review fixes); Hub's full folder passed in CI
services/orion-durable-runs/tests/test_pool_fixture_parity.py: 5 passed
```

Each of 30 safety rules was removed in turn. For 29 a test failed. The last (a test seat waits for borrowed work to leave) did not, so it got its own test, which fails without the rule.

## Evals run

```text
None. No model behavior changes. The first real use is the Tinfield half of the paired tasks.
```

## Docker/build/smoke checks

```text
No image was built. The debug lane panel test passed in CI in Firefox and in WebKit (Safari's engine), on 929a6a8089.
```

## Review findings fixed

- Finding: a lane opened while its normal model was not running went back to Orion's work on the test engine.
  - Fix: it does not open then, and accepting another model is a separate, signed step.
  - Evidence: `test_a_lane_without_a_known_normal_model_does_not_open`
- Finding: the env sync tool printed the key in plain text.
  - Fix: the key is no longer in any `.env` (see Orion's review below).
  - Evidence: `test_the_script_writes_a_key_once_and_hands_it_only_to_the_command`
- Finding: a seat was granted on the normal engine and labelled as the test engine.
  - Fix: the seat waits until the named engine answers.
  - Evidence: `test_a_seat_waits_for_the_engine_the_session_named`
- Finding: a test whose session had ended went on with a normal seat.
  - Fix: it is refused.
  - Evidence: `test_a_debug_run_whose_session_is_over_gets_no_normal_seat`
- Finding: Orion's self-state would have read the test engine as Orion's model.
  - Fix: those routes read `operator_closed`.
  - Evidence: `test_a_debug_lane_is_never_shown_as_a_model_orion_can_reach`
- Finding: a session could be saved in memory only, or on one of two cards.
  - Fix: no lane opens while the pool's tables are incomplete, and both cards are saved together.
  - Evidence: `test_a_session_that_cannot_be_saved_does_not_open`, `test_a_debug_session_on_two_cards_is_saved_whole_or_not_at_all`
- Finding: false alarms while hecate rests, a migration the post-pull step would refuse, and a README that understated who can read the key.
  - Fix: all three corrected.
  - Evidence: tests for the first two; the README text

## Orion's review, round 1

- Finding: Orion's turns could read the key. The blank file laid over each `.env` in their containers comes off when that `.env` is replaced, and `init-key` replaced it.
  - Fix: the key is a file outside the repo, mounted only into the pool.
  - Evidence: `test_only_the_pool_mounts_the_key_and_it_is_not_in_the_checkout`
- Finding: one call without a key could give Orion's work another model.
  - Fix: it needs the key and names the model. The event keeps the old model, the new one and who said so.
  - Evidence: `test_another_model_takes_orions_work_only_when_someone_with_the_key_names_it`
- Finding: sessions opened one after another had no shared limit, and no alarm fired.
  - Fix: one limit, counted from the first of them until the normal model has run again.
  - Evidence: `test_sessions_opened_one_after_another_share_one_time_limit`
- Finding: a run cut short by a lane read as if it had been slow.
  - Fix: its record says `debug_session`.
  - Evidence: `test_a_run_cut_short_by_a_debug_lane_says_so_in_its_record`
- Finding: a hecate project session asked for during a lane would end as a failed wake, tell Juniper the machine did not answer, and close that concern for good.
  - Fix: it is put off with the reason, and Prime asks again.
  - Evidence: `test_a_debug_lane_defers_a_session_only_while_waiting_can_help`

## Second code review (of the changes after Orion's first round)

- Finding: a session put off that way could wait with no end. If hecate went off after the test, the session waited for the normal model, and only the session asks Juniper to power hecate on.
  - Fix: it waits while a test runs, or while hecate is up and its normal model is not back. Otherwise it goes ahead.
  - Evidence: `test_a_debug_lane_defers_a_session_only_while_waiting_can_help`
- Finding: when the pool did not answer, the session went ahead without knowing whether a test had the lane.
  - Fix: it is put off, and Prime asks again.
  - Evidence: the same test
- Finding: the short deploy list left out `orion-durable-runs`, so the old session code would have stayed live.
  - Fix: added here and in the README.
  - Evidence: the text
- Finding: a proof with a character outside ASCII raised an error, and the caller got no answer.
  - Fix: it is refused like any wrong proof.
  - Evidence: `test_a_proof_that_is_not_ascii_is_refused_and_does_not_raise`
- Finding: `init-key` ignored `GPU_POOL_DEBUG_KEY_HOST_DIR`, so with that changed the key went where the pool does not look.
  - Fix: it reads the setting from the pool's `.env`.
  - Evidence: `test_the_key_goes_where_the_pools_env_says_the_pool_looks`
- Not changed: a stored session without `first_opened_at` would stop the pool from starting. No such row can exist, because no version without that field was ever deployed.

## CI findings fixed

- Finding: the new browser step installed pytest after the pip cache was saved, which a repo gate forbids.
  - Fix: it installs with Playwright.
  - Evidence: `tests/test_ci_pip_cache_composite.py`
- Finding: the durable-runs test that keeps its stand-in pool equal to the real client had no case for a debug hold.
  - Fix: a case with the session and the proof.
  - Evidence: `test_every_builder_argument_is_exercised_by_a_parity_case`

## Restart required

A deploy, which needs Juniper's yes. Shared code changed, so the normal deploy script lists 31 services for it, Hub among them (`scripts/rebuild_services_from_git_diff.sh --list-only --base <merge-base>`). The lanes themselves need five, all before the first lane opens:

```bash
scripts/rebuild_services_from_git_diff.sh --services "orion-sql-writer orion-llm-gateway orion-durable-runs orion-gpu-pool orion-hub"
.venv/bin/python scripts/gpu_debug_lane.py init-key
```

## Risks / concerns

- Severity: medium
  - Concern: while circe's second card is held, distilling, judging and most agent work wait.
  - Mitigation: the 4 hour limit. Waiting work is kept for 24 hours.
- Severity: medium
  - Concern: a run of Orion's that is taken back more than 12 times, or whose deadline passes while a lane is open, still counts as a missed try. Other recalls do the same today.
  - Mitigation: rare (no act closed on its deadline in 14 days). Changing how acts are graded is Juniper's and Orion's call.
- Severity: low
  - Concern: while circe's lane is open Orion can read "agent operator closed" with no reason or end time. Hub's compute picker says "down".
  - Mitigation: the GPU panel shows both.
- Severity: medium
  - Concern: the key is readable by coding sessions on athena.
  - Mitigation: every opening is shown on Hub and sends a notice. Real separation would need a different user or host.
- Severity: low
  - Concern: someone reading the bus could reuse a call's proof while that one seat lasts.
  - Mitigation: it is good for that seat only.
- Severity: low
  - Concern: two engines of the same kind look alike to the pool, so a seat could start on the normal model.
  - Mitigation: the README says to check the model name in the results.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5894

🤖 Generated with [Claude Code](https://claude.com/claude-code)
