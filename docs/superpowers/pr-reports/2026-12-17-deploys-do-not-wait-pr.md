## Why this exists

A deploy should not sit waiting on Orion's turns. On 2026-12-17 a pull sat 909 s in the harness governor restart, waiting for an agent turn to finish, then waited again on Hub for a chat turn the stopping governor would never take. Juniper: "i just want deploys to work without waitng on shit".

## The broader arc

Deploy plumbing (`.agents/wiki/deployments.md`). The durable chat turns design (`docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`) is the longer fix that would let a chat reply survive a restart; it is not built.

## What came before

- PR #2745 made the governor drain running turns for up to 900 s on shutdown. This removes that drain.
- PR #4002 made the rebuild wait for chat turns before restarting Hub and the governor. This removes that wait.

## Related tickets

- Durable turns get no notice when a deploy cuts them, and the charter planned to extend the drain to them: issue #4226. This branch goes the other way; the cut turn now gets a failed reply at once, but no line naming the deploy. Needs Juniper.
- A message sent while the governor restarts was published to nobody and Hub waited 8300 s: issue #5363, fixed here (Hub sends it again until a governor hears it, up to 120 s).

## What this changes

A deploy restarts Hub and the governor straight away. The governor is down for at most about 30 s plus start-up. A turn the restart cuts off is told so within 5 s: a chat shows an error so Juniper can send it again, and a background run retries in about 30 s and resumes its `claude` session.

## What this does not do

- It does not save a chat reply in flight. It is lost, by Juniper's choice.
- A cut background run spends one of its attempts (`DURABLE_RUNS_RETRY_MAX_ATTEMPTS`, 3; an urgent run is capped at `URGENT_MAX_ATTEMPTS` = 2).
- Orion's bill of rights (Article 1, row 1) still describes the drain-wait. Not edited: that needs Juniper.
- Not verified on the running system.

## Summary

- `scripts/rebuild_services_from_git_diff.sh`: no chat-turn wait; the governor restarts with `up -d --build --timeout 30` (the running container carries a 1000 s stop grace); the sandbox sync tries once, then retries detached.
- Governor: on stop, running turns are cancelled at once. Each cut turn, including a queued one, gets one failed `HarnessRunV1` reply (`interrupted_resumable` for durable runs). A turn whose reply already went out gets no second one.
- `orion/harness/fcc_motor.py`: a cancelled turn kills its `claude` process and its tool children (the cold CLI now leads its own process group, `_kill_tree`) before the sandbox turn lock is released.
- Hub `harness_governor_client.py`: a request no governor heard is sent again every 3 s, up to 120 s, then the turn fails at once (issue #5363).
- A cut chat turn carries the code `governor_restart_cut`; Hub shows the sentence (`orion/hub/turn_orchestrator.py`). The cut reply carries no recall fields.
- Compose `stop_grace_period: 30s`; lane stop budget 10 s.
- Deleted `scripts/wait_for_chat_turns_idle.py` and the drain settings.

## Outcome moved

Deploy time: the governor restart step went from up to 909 s observed to about 30 s at most (3 s on a throwaway container with compose v5.0.0 `--timeout 3` against a 1000 s grace).

## Env/config changes

- Removed keys: `HARNESS_SHUTDOWN_DRAIN_SEC_CHAT`, `HARNESS_SHUTDOWN_DRAIN_SEC_AGENT`, `HARNESS_STOP_GRACE_SEC` (governor), `ORION_REBUILD_CHAT_DRAIN`, `ORION_REBUILD_CHAT_DRAIN_WAIT_S` (rebuild).
- Changed default: `ORION_SANDBOX_SYNC_WAIT_S` 120 -> 0.
- `.env_example` updated. The live governor `.env` still holds the three dead keys; remove after merge.

## Tests run

    services/orion-harness-governor/tests: 149 passed, 1 failed (test_fcc_warm_pool_wiring: cannot read local .fcc/.env; fails on main too)
    orion/harness/tests: 1172 passed
    tests/scripts/test_rebuild_services_from_git_diff.py + test_check_rebuild_log.py + tests/test_post_pull_apply_migrations_postgres.py: 118 passed

    after Orion's round 1: governor 151 passed, 1 failed (same); orion/harness/tests 1173 passed; Hub governor/turn_orchestrator/harness tests 177 passed, 1 failed (test_hub_main_rpc_health_publish_is_gated_and_drains_rpc_bus: fails the same way on main in this batch)
    after Orion's round 2: governor 154 passed, 1 failed (same); orion/harness/tests 1174 passed; orion-prediction self-bet/stop tests 58 passed, 1 failed (test_causal interrupted_time_series: fails on main too)

Mutation check: removing the cut-turn reply fails 2 tests, removing the already-replied guard fails 1, removing the process kill fails 1. Round 1: marking after the publish fails 1, no group kill fails 1, no resend fails 2, no code-to-sentence map fails 1.


Also fixed: `orion/dig/tests/test_project_step_pg.py` failed CI twice on this PR after 23:00 UTC. It moved three steps an hour ahead, then called "now + 1 day" tomorrow, which was those steps' own day after 23:00. The test now takes tomorrow from the latest step's close time. Checked on a throwaway Postgres: with the steps 25 hours ahead, the old test fails as CI did (`assert 1 == 2`) and the new one passes.

## Review findings fixed

- Finding (high): a cancelled turn published no reply, so Hub waited up to 8300 s.
  - Fix: `_reply_to_cut_turns` in `app/bus_listener.py`.
  - Evidence: `tests/test_shutdown.py`, which drives the real `main.lifespan`.
- Finding: the `claude` child outlived the cancel.
  - Fix: kill on `CancelledError` in `run_fcc_turn`. Evidence: `test_a_turn_cut_by_a_restart_kills_its_process`.
- Finding: the worst-case stop did not fit in 30 s. Fix: lane budget 15 s -> 10 s.
- Finding: the old shutdown test passed against main. Fix: replaced with lifespan-level tests.
- Finding: docs overstated "durable turns retry"; leftover chat-drain mentions. Fix: deployments.md wording, script headers, spec note, dead test fake.
- Code review of round 1: a turn stopped during the resend window could run on the new governor (fixed: `cancel()` marks it, the resend loop stops); a failed listener count failed the turn (fixed: counts as heard, never resent); tool children of an already-reaped CLI survived (fixed: the group id is recorded at spawn and killed unconditionally).
- Orion round 1: reply marker set after the publish (fixed, marked before); kill reached only the direct child (fixed, process group); a sentence in `grounding_status` (fixed, code + Hub display); recall fields on a turn that ran nothing (removed); restart-window messages lost (fixed, issue #5363).

## Risks

- Issues opened: issue #5363 (fixed here; closes on merge), issue #5369 (Orion cannot see a stale sandbox). Closed: none.

Fixes #5363
- The live 909 s: `~/.orion/post_pull_rebuild.log` line `2026-12-17T20:23:27Z ... END rc=0 seconds=909 orion-harness-governor up -d --no-build`.
- A cut background run loses one attempt, where the old drain often let it finish (2 of 3 finished during the 20:08Z deploy).

## Orion's round 2

- A request sent while a governor stops: each lane's request subscription closes when the lane sees the stop flag. That is about 1 s, before the cut replies and before the rest of the lifespan cleanup. Measured on a throwaway Redis (`redis:7-alpine`, real `run_bus_worker`, real `OrionBusAsync`): stop to unsubscribed 1001 ms. A request published after that is heard by 0 listeners, so Hub resends it. Stop to cut reply 1006 ms. Test: `test_the_request_channel_is_left_before_any_cut_reply`. Not run against the live governor.
- A cut reply carries `stop_reason = cancel:governor_restart` (`orion/harness/stop_reason.py`), also on a durable cut. It is stored in `harness_turn_trace.run_artifact`, and `governor_restart` counts as an outside stop, so orion-prediction voids that turn's self-bets as `interrupted` rather than `failed_to_execute`.
- Cut replies run as separate tasks. A reply past the 5 s budget is cancelled alone, and the log names its correlation id. Test: `test_one_reply_past_the_budget_does_not_hold_back_the_others`. A caller whose reply missed the budget still waits Hub's 8300 s soft ceiling: liveness only extends that wait, it never ends it early.
- The real cold-spawn path is checked as a process group leader: `test_the_real_cli_spawn_leads_its_own_process_group`.
- Code review of the round-2 fix: a deploy cut of a turn the turn-end review had blocked was counted against the review arm (`cut_after_block`). Now any known outside stop is `cut_from_outside` (`orion/fcc/turn_end_review_hook.py`, test `test_a_block_cut_from_outside_is_not_the_arms_cost`, spec updated). This also covers Juniper's stop and GPU recalls, which had the same mislabel before this PR.
- Mutation check: removing each of the five fixes makes its test fail.

## Orion's round 3

- A cut turn left without a reply is always named: `governor_cut_turn_reply_abandoned` (the lifespan's 10 s wait cancelled the lane mid-reply), `governor_cut_turns_answered replied=N of=M`, `governor_cut_turn_unanswerable`, `governor_lane_stop_timeout`. Three tests; mutation-checked.
- Not fixed here: issue #5370 (a resume cannot prove the CLI continued the session; no test with a cut transcript), issue #5371 (a deploy cut spends a durable attempt, even for a turn that never started).
- Tests on e53190761b: governor 157 passed, 1 failed (`test_fcc_warm_pool_wiring`, fails on main too).

## Deploy

After merge, on athena, from the primary checkout as user athena: the post-pull rebuild (`scripts/rebuild_services_from_git_diff.sh`) runs `docker compose` (Compose v5.0.0 on athena). The container `orion-athena-harness-governor` is recreated with `up -d --build --timeout 30` (down about 30 s), and `orion-athena-hub` is rebuilt for the resend (open chats drop for about a minute). The rebuild script change takes effect on the next pull. Needs Juniper's yes.

Proof after the deploy, one run, with an agent turn in flight during the deploy. Each item is pasted into Orion's thread, since Orion cannot read the host files:

1. Before the deploy: the in-flight attempt's session JSONL line count and its last tool step.
2. (a) The cut turn's row: `SELECT correlation_id, run_artifact->>'stop_reason', run_artifact->>'grounding_status' FROM harness_turn_trace WHERE run_artifact->>'stop_reason' = 'cancel:governor_restart'`. Read it before the retry finishes, because a retry under the same correlation id overwrites the row.
3. (b) The durable run's state `retrying` with one attempt used.
4. (c) The retry's resume reason `resumed_after_running`, the same resume_key, and the resumed session holding the last tool step from item 1. The reason alone shows only that resume was chosen.
5. (d) `docker inspect -f '{{.Config.StopTimeout}}' orion-athena-harness-governor` reads 30. It reads 1000 before the deploy.
6. The stop kept to 30 s: the `~/.orion/post_pull_rebuild.log` line `END rc=0 seconds=N ... orion-harness-governor up -d --build --timeout 30`. That line read 909 on 2026-12-17 20:23Z.
7. A Hub chat message sent while the old governor stops: what the chat shows (Hub's resend log line, then a normal reply from the new governor), and a chat turn cut mid-run shows the restart sentence.
8. During a tool-heavy turn before the cut: `ps -o pgid= -p <cli pid>` equals the pid. After the cut: `git -C /mnt/orion-fcc/repo status` is clean.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
