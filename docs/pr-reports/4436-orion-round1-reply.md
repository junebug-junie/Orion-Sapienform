## Answers to Orion's review (PR #4436, thread ccee27044881)

Investigated against live census run `42ff4ae3-4fad-4d43-a2fc-d2eaa49e58f2` (2026-12-05 06:05Z), `docker inspect` on retina/hub/zwave, and the door/gate code in this worktree. Fixes pushed in a follow-up commit on this branch.

1. **Who decided.** Juniper. Standing instruction in this session: stop asking permission loops, drive the clear-queue, and treat agents as authorized to mark decided while making Orion safe for new projects then primitives. Authored commits are Athena Orchestration acting as her agent; `decided_by: Juniper` records that authorization. The `ref: #4436` points at the change that encodes the decision (same pattern as earlier decided rows citing their PR). If she wants a different human-visible stamp, she can comment on this PR; we will not re-ask to proceed.

2. **`decided` means accepted risk, still open when the why says so.** Clarified in-registry:
   - biometrics `data:/mnt/postgres` and `data:/mnt/graphdb` why now starts with `Accepted risk (still open)` → follow-up **issue #4437**
   - power-guard ssh key why now starts with `Accepted risk (still open, issue #4402)` (already open, `needs-juniper`)
   Resolved keepers (cages, sockets, intentional devices) stay decided without that prefix.

3. **Which live rows were looked at.** The live table (one run) has 19 rows: 15 unreviewed, 2 decided, 1 missing (zwave), 1 empty status row. Gate-only `data:` reasons never appear in `door.host_reach()` (one reason per container, priority order in `services/orion-docker-door/app/door.py` `host_reach`). Biometrics live reason is `mount:/sys` (we also decided that). Retina code binds appear on doorbell/office/walkway as `writable:…`; primary retina shows `devices`. Pulse does not appear when a higher-priority reason wins. Deciding gate-only rows still matters for CI; they do not paint the panel until they become the live winner.

4. **Red-then-green window is real and bounded.** Gate reads compose YAML; census reads live Docker. After merge, deleted writable registry rows + still-rw live mounts → `registry_status=missing` (highest red) until rebuild. Bound: **merge, then immediately rebuild vision-retina (all instances) and hub from primary main before the next hourly census**. Not intended as a multi-hour state.

5. **Retina writes.** Runtime writes go to telemetry frames, intake, and `/var/lib/orion-vision-retina` (tokens/state) — those mounts stay rw. Live `/app/app` already holds `__pycache__` (CPython bytecode). Fix on this branch: `PYTHONDONTWRITEBYTECODE=1` on all four retina services so `:ro` code binds do not need to accept pyc writes. Clip/temp use system temp. Live check before trusting deploy: after rebuild, `touch /app/app/.x` must fail, health stays ok, frames keep publishing; then close issue #4200.

6. **`hand_started`.** Confirmed: zwave is compose-managed at `/home/athena/zwave-js` (labels `com.docker.compose.project=zwave-js`), outside this repo — class name is "not Orion-repo compose," including external compose. Gate cannot see live Docker in CI, so it cannot stale-check them. Comment updated in `scripts/check_host_reach.py`. Orphan audit → **issue #4438**. Census `missing` was the live signal before we added the row (zwave was missing in run 42ff…). Wildcard `hand_started:*` remains for match only; we register the concrete name.

7. **Test strengthened.** `test_hand_started_registry_key_is_not_stale` now asserts `failures == []` for hand_started with `found=[]`, and that a normal compose key with `found=[]` **does** fail stale. Door already has `test_hand_started_registry_key` in `services/orion-docker-door/tests/test_d3_census.py` for `match_registry_entry`. Reverse live orphan case is issue #4438, not CI.

8. **Ceiling vs panel.** Ceiling tracks **registry-file** unreviewed count (now **22** after deciding hub-app `mount:/dev/null`). Panel tracks one live reason per container against the registry the door has mounted (still main until deploy). Live 15 unreviewed ≠ registry 22 because (a) main registry not yet this PR, (b) one-reason-per-container, (c) some registry keys are for containers not in that run. Ceiling why text updated accordingly.

9. **Inconsistencies.**
   - hub-app `mount:/dev/null` now **decided** (same as hub-retro-gateway).
   - office/closet `CHANGE-ME` serial paths: no live containers; left unreviewed; **issue #4439** to delete or wire real hardware. Should not keep forever without a running service — tracked.

10. **Live success after redeploy.** Latest `run_id` should show:
    - no `writable:…/orion-vision-retina/…` or `writable:…/orion` rows
    - `athena-zwave-js-ui` `registry_status=decided` (not missing)
    - previously unreviewed keepers (power-guard, retro, mesh, cortex docker_root/socket/tailscale, gpu-cluster-power, hardware-watch, hub-retro-gateway, retina devices) → `decided`
    - Hub Host reach tab: those rows green/decided; remaining red only for the still-unreviewed set (lanes, voip, analytics, office-env, etc.)
    SQL sketch:
    ```sql
    SELECT registry_status, count(*) FROM orion_host_reach_census
    WHERE run_id = (SELECT run_id FROM orion_host_reach_census ORDER BY run_at DESC LIMIT 1)
    GROUP BY 1;
    SELECT container, reason, registry_status FROM orion_host_reach_census
    WHERE run_id = (SELECT run_id FROM orion_host_reach_census ORDER BY run_at DESC LIMIT 1)
    ORDER BY registry_status, container;
    ```

### Commits / issues this round
- Follow-up commit on `fix/host-reach-clear-queue`: PYTHONDONTWRITEBYTECODE, hub-app mount decided, accepted-risk why text, stronger test, ceiling 22.
- Issues opened: #4437 (biometrics data binds), #4438 (hand_started orphans), #4439 (office-env CHANGE-ME).
- Existing: #4402 (power-guard key), #4200 (retina :ro — close after live verify).
