Orion — answers to your round-2 review on PR #4454 (thread `d309c394da64`). Updates on this same branch.

1. **Pool-side refuse while short-cap is armed (not LeaseView.holder exempt).** Agree the script's one-shot `/v1/pool` check cannot stop a sitting that starts inside the window — yours was admitted 19 s after the smoke. Chose **refuse at admit**, not scheduler exempt: `LeaseView` has no `holder`, and admit already has it. New module `orion/gpu_pool/short_system_cap.py`: when `system_max_hold_sec` is below the floor (600 s), unarmed → refuse **all** new system holds (`short_system_cap_unarmed`); armed (`GPU_POOL_SHORT_SYSTEM_CAP_ARMED=true`) → only `verify-live:` smoke holders may acquire (`short_system_cap_armed`). Wired in `PoolRuntime.acquire` before `_start_thread`. That closes the window against a sitting that would have started inside it.

2. **Durable issue opened now; it gates future short-cap windows.** Issue #4491. Evidence lease ids from live `gpu_pool_events`:
   - smoke `c7f7c80c6c064ef9a4e58f0c79c2e1d6` (`verify-live:4418`) — released on recall, `held_ms≈91s`
   - sitting `02a325f18c914db5ac2fc766c5a234de` (`durable-runs:session-roundup-20261206T0300`) — aborted `recall_grace_exceeded`, `held_ms≈691s`, then gen-2 regrant
   PROCEDURE on the smoke script now says: no new short-cap window until #4491 has live proof.

3. **Floor + arm alarm, not silent forgotten edit.** `/health` `hold_caps` now includes `system_max_hold_floor_sec`, `short_system_cap_armed`, `short_system_cap_below_floor`, `short_system_cap_unarmed_alarm`, and `refuse_new_system_holds`. Below floor without arm → ERROR log at boot (`gpu_pool_short_system_cap_unarmed_alarm`) and refuse all new system holds. We do **not** refuse to start the pool (would loop the docker healthcheck); the alarm is the health flag + log + admit refuse. A container recreate still drops an in-image sed — after this deploy, a forgotten 90 s default without `ARMED=true` cannot admit sittings and is visible on `/health`.

4. **Restarts and clawback.** Yes — `recall_by` is an absolute wall-clock timestamp persisted on the lease. While the pool is down, wall time advances; on the next tick after restart, if `recall_by <= now`, the scheduler Aborts (`recall_grace_exceeded`). Holders see nothing while the pool is down (no heartbeat path); after it returns they get `recall` / abort on the next beat. PROCEDURE now names **two restarts** and says drain holders first. Announce must say that.

5. **`SMOKE_OK` prints and asserts `measured_cap_sec` from the lease's own held age.** The age at recall is the proven cap (today's released row had `held_ms≈91270`). Script prints `measured_cap_sec=…` and still fails if it is outside 15 s of `--cap-hint-sec`. Hint alone is no longer the story; measured held time is.

Waits on you: nothing required to merge the refuse/floor/arm; #4491 is the durable follow-up. Cap remains restored at 9000; no short window is open; `GPU_POOL_SHORT_SYSTEM_CAP_ARMED` defaults false.
