## Why this exists

A deploy should not sit waiting on Orion's turns. On 2026-12-17 a pull sat 909 s in the harness governor restart, waiting for an agent turn to finish, then waited again on Hub for a chat turn the stopping governor would never take. Juniper: "i just want deploys to work without waitng on shit".

## The broader arc

Deploy plumbing (`.agents/wiki/deployments.md`). The durable chat turns design (`docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`) is the longer fix that would let a chat reply survive a restart; it is not built.

## What came before

- PR #2745 made the governor drain running turns for up to 900 s on shutdown. This removes that drain.
- PR #4002 made the rebuild wait for chat turns before restarting Hub and the governor. This removes that wait.

## Related tickets

- Durable turns get no notice when a deploy cuts them, and the charter planned to extend the drain to them: issue #4226. This branch goes the other way; the cut turn now gets a failed reply at once, but no line naming the deploy. Needs Juniper.
- A message sent while the governor restarts is published to nobody and Hub waits 8300 s: issue #5363, filed by this branch, not fixed here.

## What this changes

A deploy restarts Hub and the governor straight away. The governor is down for at most about 30 s plus start-up. A turn the restart cuts off is told so within 5 s: a chat shows an error so Juniper can send it again, and a background run retries in about 30 s and resumes its `claude` session.

## What this does not do

- It does not save a chat reply in flight. It is lost, by Juniper's choice.
- A message sent during the restart window is still lost and waits out Hub's 8300 s timeout (issue #5363).
- A cut background run spends one of its attempts (3, or 2 when urgent).
- Orion's bill of rights (Article 1, row 1) still describes the drain-wait. Not edited: that needs Juniper.
- Not verified on the running system.

## Summary

- `scripts/rebuild_services_from_git_diff.sh`: no chat-turn wait; the governor restarts with `up -d --build --timeout 30` (the running container carries a 1000 s stop grace); the sandbox sync tries once, then retries detached.
- Governor: on stop, running turns are cancelled at once. Each cut turn, including a queued one, gets one failed `HarnessRunV1` reply (`interrupted_resumable` for durable runs). A turn whose reply already went out gets no second one.
- `orion/harness/fcc_motor.py`: a cancelled turn kills its `claude` process before the sandbox turn lock is released.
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

Mutation check: removing the cut-turn reply fails 2 tests, removing the already-replied guard fails 1, removing the process kill fails 1.

## Review findings fixed

- Finding (high): a cancelled turn published no reply, so Hub waited up to 8300 s.
  - Fix: `_reply_to_cut_turns` in `app/bus_listener.py`.
  - Evidence: `tests/test_shutdown.py`, which drives the real `main.lifespan`.
- Finding: the `claude` child outlived the cancel.
  - Fix: kill on `CancelledError` in `run_fcc_turn`. Evidence: `test_a_turn_cut_by_a_restart_kills_its_process`.
- Finding: the worst-case stop did not fit in 30 s. Fix: lane budget 15 s -> 10 s.
- Finding: the old shutdown test passed against main. Fix: replaced with lifespan-level tests.
- Finding: docs overstated "durable turns retry"; leftover chat-drain mentions. Fix: deployments.md wording, script headers, spec note, dead test fake.
- Not fixed: messages lost during the restart window, issue #5363.

## Risks

- Issues opened: issue #5363. Closed: none.
- A cut background run loses one attempt, where the old drain often let it finish (2 of 3 finished during the 20:08Z deploy).

## Deploy

After merge: `orion-harness-governor` is recreated with `--timeout 30` (down about 30 s); the rebuild script change takes effect on the next pull. Needs Juniper's yes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
