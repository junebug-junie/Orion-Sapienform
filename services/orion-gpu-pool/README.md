# orion-gpu-pool

The one lease queue for every GPU on circe. Every GPU user asks it for a **lease** and gets a
grant, a place in line, a durable backlog entry, or a typed "unavailable" with a reason. It is the
only thing that knows what is loaded on each card and the only thing that decides who goes first.

Design: `docs/superpowers/specs/2026-09-24-gpu-pool-design.md`.

## Where things live

| what | where |
| --- | --- |
| rules: cards, roles, who may borrow what, priorities, grace, retry | `config/gpu_pool.yaml` (no model names) |
| model catalog | `config/llm_profiles.yaml` |
| which model is in each role *right now* | discovered live (below) |
| scheduling decisions | `orion/gpu_pool/scheduler.py` (pure function, one test per rule) |
| lease lifecycle | `orion/gpu_pool/lease_graph.py` (LangGraph, checkpointed in Postgres) |
| the only client | `orion/gpu_pool/client.py` (`async with gpu_lease(...)`) |
| live projection | `gpu_pool_leases`, `gpu_pool_cards` (`services/orion-sql-db/manual_migration_gpu_pool_v1.sql`, then `_v2_holds.sql`, then `_v3_actuation_pause.sql`) |
| swap actuation engine + guards | `app/runtime.py` (`_begin_actuation`, `on_actuate_result`, `_check_actuation`), `app/guards.py` |
| lease history | `gpu_pool_events`, written by orion-sql-writer from the durable stream `orion:stream:gpu_pool:event` (#3920) |

**Adding a card:** add it under `cards:` in the YAML, then add or extend the roles on it. **Adding
a service:** add a role (`kind: service` needs `slots` and `vram_gb`) and a class that uses it.
`python scripts/check_gpu_pool_config.py` checks the YAML against the llama.cpp compose files.

## More than one GPU node

`host` is the pool's home node; `hosts:` lists the others by name and address. A card on another
node says `host: <name>`. The pool reaches a role at its card's node address, labels grants
`<node>-worker-<role>`, and sends each card's `host` in `gpu_pool.state` (Hub labels biometrics
cards per node, since `index` repeats across nodes). A role's cards must all sit on one node; an
actuator may live on any listed node but only launches cards on its own. First use: hecate's
`agent-deep` (see `services/orion-llamacpp-host/README.md`).

## Discovery: what is actually loaded

Each llama.cpp worker announces `{role, llm_profiles profile, host port}` on
`orion:llm:worker:announce` every 30s (`LLM_ROLE` / `LLM_ANNOUNCE_PORT` in
`services/orion-llamacpp-host/docker-compose.atlas-workers.yml`). Every 15s the pool compares that
with the server's own `GET /props`: the loaded file must equal the profile's `hf_filename`.

| status | meaning | grants |
| --- | --- | --- |
| confirmed | announcement, profile and loaded file agree | yes |
| mismatch | announced profile's file ≠ what the server loaded, wrong port, or unknown profile | no |
| silent | port answers but no fresh announcement | no |
| down | no answer | no |
| unloaded / evicted | a swap seat not loaded / a resident pushed off by a swap | no |

A `kind: service` role is probed on its `health` path (up = answers below 500), except a
launch-managed one: that is probed on its `launch.ready` path and must answer 2xx with
`{"ready": true}` or `{"status": "ok"}` -- the lane controller's own readiness contract
(`orion.gpu_pool.config.ready_body_ok`, `RoleSpec.discovery_path`). Today that is diffusion only
(`/ready`, which also says no when the card has no room). Incident 2026-10-16 -> 10-20: diffusion's
`/health` said 200 for 4 days beside the agent-gpu2 seat, so a faulted gpu2 looked "both sides up"
and `fault_cleared:discovery` never fired.

## Bus (everything except the llama.cpp edge)

| channel | what |
| --- | --- |
| `orion:gpu_pool:lease:request` | acquire / heartbeat / release / cancel / attach / status (RPC; answers at once). See "Durable-run holds" below. |
| `orion:gpu_pool:actuate:request` / `:actuate:result` | pool ↔ host actuator (`GpuActuateV1` / `GpuActuateResultV1`). The pool sends only for swap seats with a `launch:` block in `config/gpu_pool.yaml`, and nothing while actuation is paused (stage 5.7). |
| `orion:gpu_pool:event` | lease facts; callers wake on `granted` |
| `orion:stream:gpu_pool:event` | the same envelope, XADDed to a Redis Stream (MAXLEN ~`GPU_POOL_EVENT_STREAM_MAXLEN`, default 40000, about one peak day). sql-writer reads it through consumer group `cg:sql-writer`, so events published while sql-writer restarts are written when it returns (#3920: pub/sub lost ~20 s of events on every sql-writer rebuild). Best-effort: a stream error is logged as `gpu_pool_event_stream_failed`, never raised into scheduling. Each XADD is bounded by `GPU_POOL_EVENT_STREAM_TIMEOUT_SEC` (2 s; it runs inside the runtime lock). Coupled with sql-writer, which reads only this stream: turn `SQL_WRITER_GPU_POOL_EVENT_STREAM_ENABLED` off first, then `GPU_POOL_EVENT_STREAM_ENABLED`. |
| `orion:gpu_pool:state` (+ `:state:request`) | whole-pool snapshot |
| `orion:gpu_pool:control:request` | operator: lend, unlend, hold, release, replay, cancel, backfill, clear_fault, pause_actuation, resume_actuation. No token (the pool trusts the bus like every Orion service); each verb is logged with its actor and published as a pool event. |
| `orion:llm:worker:announce` | worker → pool discovery |

HTTP is only `/health`, the read-only `GET /v1/pool` debug mirror, and
`GET /v1/leases/{id}/history` (the lease's path through the graph).

Transport rule: the lease RPC travels on a fresh correlation id (the turn's id rides in
`turn_correlation_id`), and the pool records queue wait under the `gpu_pool_wait` rpc_health
label, which orion-equilibrium-service excludes from its transport baseline. Waiting in line is
not transport.

## Mode and the emergency stop (stage 5.7: enforce is the end state)

Runbook: `docs/runbooks/2026-09-30-gpu-pool-stage5-7-enforce.md`.

**Which seats the pool loads is config, not a switch.** A swap seat is actuated if and only if it has
a `launch:` block in `config/gpu_pool.yaml` (`PoolConfig.actuated_seats()`); today that is
`agent-gpu2`. `GPU_POOL_ACTUATE_ROLES` is deleted, with no fallback.

`GPU_POOL_MODE` (default `enforce`; any other value than `enforce`/`observe` fails the boot). Both modes
actuate the same seats. They differ in exactly three ways:

| | enforce (default) | observe (the rollback) |
| --- | --- | --- |
| a seat loaded or unloaded outside the pool | at boot and on resume, one read-only `status` per idle seat asks circe's actuator what its cards hold; the pool adopts the answer (`swapped reason=adopted:boot`), never reloads. A half-done card faults (`reconcile_ambiguous:*`); an action the pool never sent faults (`reconcile_foreign_action:*`); an actuator that cannot say whether something runs, or no answer in 90 s, keeps the stored state. Until the answer, that seat neither swaps nor drains | no `status` asked. Only a seat the pool has **never** acted on is marked loaded when its worker answers; `agent-gpu2` has been actuated (generation 79), so for gpu2 observe adopts nothing changed by hand |
| operator `hold` | allowed for a seat that can load | refused `hold_refused_observe_mode` |
| everything else | identical | identical |

**Operator holds on a seat nothing can load are refused in every mode**, with
`not_actuatable:<role>`: today `experiment` (deferred, no launch block). The scheduler never drains a
seat's residents for a seat without a launch, so even a lease that got past the refusal could not
empty the cards (stage 5 spec, "Corrections from building 5.1" item 5). The Hub greys the button out
with that reason.

**Emergency stop -- the one way to stop every model load and unload at once:** Hub GPU pool panel,
"Emergency stop: pause all model loading/unloading" (or control verb `pause_actuation`; from a shell,
`scripts/gpu_pool_pause.py pause|resume`). While paused:

- nothing is sent to the actuator; every swap decision is published as
  `swap_requested {actuated: false, paused: true}` with `reason=actuation_paused`;
- no seat is drained or recalled for a swap (the loaded 27B keeps serving; diffusion waits for gpu2);
- an action already in flight is NOT stopped (the actuator owns it) -- the pool keeps following its
  result. To stop that too, stop `orion-circe-gpu-lane-controller` on circe;
- operator holds are refused `actuation_paused`;
- it is persisted on every `gpu_pool_cards` row (`actuation_paused_at/_by`,
  `manual_migration_gpu_pool_v3_actuation_pause.sql`), so a restart stays paused; state carries
  `actuation_paused {paused, since, by}` and `/health` carries `actuation`;
- events `actuation_paused` / `actuation_resumed` record who and when.

"Resume" (`resume_actuation`) first asks the actuator what each card holds (enforce), then acts on
queued demand.

## Debug lanes

A debug lane takes one GPU role out of Orion's work so a test engine can run there. Nothing shared is restarted.
Orion's own work never lands on it while it is open. Rules and proofs: `orion/gpu_pool/debug_lane.py`. Placement:
rules G1 to G4 in `orion/gpu_pool/scheduler.py`.

| lane | cards | longest session |
| --- | --- | --- |
| `agent` | circe gpu1 | 4 h. Distilling, judging and most agent work wait while it is held |
| `agent-deep` | hecate, both cards | 12 h. Deep Thinker chat waits |

Run these on athena, in the primary checkout. `P` is `.venv/bin/python scripts/gpu_debug_lane.py`:

| step | command |
| --- | --- |
| once: make the key | `P init-key` |
| open | `P open agent-deep --minutes 240 --backend lapilli --purpose "Tinfield tasks"` |
| see what is open | `P status` |
| run a test on it | `P run agent-deep -- <command>` |
| end it | `P close agent-deep`, or the button on Hub's GPU panel |
| only when the usual model was changed on purpose | `P accept agent-deep <profile>` |

- **Open it before you stop the normal model.** The pool notes which model Orion uses there, and gives the lane back only
  to that one. When it sees no confirmed model it refuses: `normal_model_not_confirmed`.
- **It opens only with the key.** The key is the file `~/.orion/secrets/gpu-debug/key` on athena, mounted into the
  pool's container only (`GPU_POOL_DEBUG_KEY_HOST_DIR`). No file means no lane can open. The pool reads it at each use, so
  deleting it takes effect at once. Every open, every accept, every seat and every call carries a proof made from it. The key itself is never sent, stored or logged.
  Hub can end a session but cannot open one.
- **Work already there gets up to 10 minutes to finish.** Change the engine only after `P status` shows the lane open and
  the panel shows no other holder on it. `--backend` names the test engine's kind when it differs from the lane's own, and
  a seat then waits until that kind answers. Two engines of one kind look alike here: check the model name in the results.
- **Tests get in through `orion/evals/leased_llm.py`.** Under `run` it asks for a seat in the open session, and calls go
  through the gateway as always. The command must use that helper; it takes the key out of its own environment first.
  When the session ends, the next seat is refused. It never falls back to a normal one. Other lanes (a judge on chat, say)
  still give normal seats.
- **It ends by itself** at its time limit, or after 30 minutes with no seat held (`GPU_POOL_DEBUG_IDLE_SEC`). Time spent
  loading a test model counts as unused. Your own `open` again extends it, up to the longest session.
- **Ending it does not bring the normal model back.** You stop the test engine and start the normal one. Until the pool
  sees the normal model confirmed, the lane takes nobody's work, and after 10 minutes Hub shows a card about it.
- **If the model was changed on purpose,** someone with the key names it: `P accept agent-deep <profile>`. The pool checks
  that this model is loaded, and the `debug_closed` event keeps the old model, the new one and who said so. Hub has no
  button for this, because it decides which model does Orion's work.
- **Opening again does not reset the time limit** until the normal model has run in between. After that the answer is
  `debug_time_used_up`. Every event carries `first_opened_at`, so sessions in one stretch can be found together.
- **What this does not stop.** Orion's own turns run in containers that do not mount the key. But anything that runs as the
  owner of the key file, a coding session included, or as root on athena can read it. That includes every container that
  holds the docker socket: Hub, cortex-exec, mesh-guardian and the docker door. While `run` works, the key is also in
  that process's `/proc/<pid>/environ`.
  A call sent straight to a model server's port goes around the pool. The lane keeps Orion's normal work out and makes
  every opening visible. It is not a wall against someone who goes looking for the key.

First deploy: `orion-sql-writer`, `orion-llm-gateway` and `orion-durable-runs` with the pool, before the first lane
opens. The writer must know the `debug_opened` and `debug_closed` events, the gateway must read the grant's engine, and
durable-runs must put off a hecate project session while a test has the lane.

### History: stage 1 observe mode

Stage 1 deployed the pool with nothing depending on it; swap decisions were only published. The
modes have since changed meaning (above).

## Stage 5.1: config + contracts

Spec: `docs/superpowers/specs/2026-09-29-gpu-pool-stage5-world-diffusion-generic-actuation.md`.

- **`serialize_with`** (role key): nothing is placed on a role while a lease is active on a role it
  serializes with, in either direction. `world: serialize_with: [diffusion]` keeps the old
  `/capacity` permit's world/diffusion mutex on gpu2. No recall or preemption across the pair; the
  waiting lease keeps its place in queue order (it reserves the blocking partner, so younger work
  cannot keep taking it) and its deadline, and the pool emits one `queued` event with
  `reason=serialized:<role>`, `detail.serialized=true` (edge-triggered per lease). Removing the
  YAML line removes the rule. Nothing takes world leases until 5.4, so this is dormant.
- **Class `world`** is `on_unavailable: wait` (was backlog): a world prediction replayed hours later
  is useless.
- **`launch.cuda_env` now names the compose interpolation variable** the actuator sets from the
  card's `index`. `scripts/check_gpu_pool_config.py` refuses any launch service whose
  `CUDA_VISIBLE_DEVICES[_OVERRIDE]`/`NVIDIA_VISIBLE_DEVICES` is not exactly `${cuda_env}` or
  `${cuda_env:-<index>}`, and any literal `device_ids` pin.
- **`launch.profile_var` / `launch.profiles`**: the variable the actuator sets to the chosen
  `llm_profiles.yaml` profile (the service's `LLM_PROFILE_NAME` must interpolate it) and the
  allow-list, first = default. Since 5.3 the pool sends `launch.profiles[0]` with every `load`
  (`PoolConfig.load_profile`; `None` for unloads and for roles without `profiles`). Choosing a
  different entry by `needs_vision` / `min_ctx_tokens` / VRAM is **not built** (future). The profile
  is recorded on the card's `actuation` and on `swap_started`/`swapped`/`swap_failed`
  `detail.profile`. A seat that still has bridge verbs may not list `profiles` (the bridge refuses
  any profile, so every load would fail); the validator refuses that shape.
- **Stage 5.3 cutover:** `agent-gpu2` has no `swap.load/unload` bridge verbs; circe's controller
  runs its `launch` block and diffusion's through `launch_exec`. Visible differences: the seat's
  ready wait is 900 s (was the bridge's 600 s), so the first actuation deadline is 900 + 600 =
  1500 s and the stuck ceiling 3000 s; controller failure reasons carry the role
  (`upstream_not_idle:agent-gpu2`, `model_readiness_timeout:agent-gpu2`, ...). The pool never
  parses a reason -- it acts on `status`, `restored` and `observed` -- so it only records them.
  Runbook: `docs/runbooks/2026-09-29-gpu-pool-stage5-3-cutover.md`. End-to-end test:
  `tests/test_stage5_3_cutover_e2e.py` (real runtime -> real controller, fake docker).
- **`experiment`** lost its dead bridge verbs; the validator exempts an operator-only seat with no
  launch and no bridge (deferred; nothing can load it). Since 5.7 its operator hold is refused
  `not_actuatable:experiment` in every mode.
- **Seat limit**: `agent-gpu2 max_hold_sec: 9000` (Juniper 2026-09-29).


## Stage 5.4: world-model and image generation on pool leases

- **world-model** (circe, gpu2) takes a `world` request lease around every CUDA forward pass
  (`priority=system`, deadline `WM_GPU_LEASE_DEADLINE_SEC`=2 s). Still queued at the deadline ->
  its task returns `error_code=gpu_contended`; this pool's event for it reads
  `queued reason=serialized:diffusion` when a diffusion lease/hold is why. Unreachable pool ->
  `gpu_pool_unreachable`. Class `world` is `on_unavailable: wait` (5.1).
- **Image generation**: a reverie-visual durable run's `diffusion` hold (`hold_routes.diffusion`)
  is the grant; orion-thought's generate step validates it and attaches a child lease for the
  diffusion call itself (no second wait). The child outlives a hold the run gives back mid-render,
  so world stays off the card until the render ends. A generate outside a durable run (run-once
  route, legacy worker) takes a `diffusion` request lease. world-model likewise keeps its lease for
  up to one more `WM_TIMEOUT_S` when a forward pass times out but is still running.
- **Rollback is image-only, never a YAML-only revert**: `SwapGuard` no longer accepts
  `visual_baseline`, so a pre-5.4 `gpu_pool.yaml` fails to load under 5.4 code.
- **Nothing calls durable-runs `/capacity` any more** (gate:
  `orion/gpu_pool/tests/test_stage5_4_no_capacity_callers.py`). Deleted in 5.6.
- **`visual_baseline` swap guard deleted**, with `GPU_POOL_VISUAL_ACTIVITY_URL` and the image's
  copy of `config/reverie/visual_baseline.v1.yaml`. The 27B load is guarded by `thermal` only; an
  overdue image baseline reclaims gpu2 through the queue (a diffusion hold, owner reclaim).
- Eval: `run_pool_day_eval.py` now fails on any second where a world and a diffusion lease are
  granted together (`world_diffusion_grant_overlap_sec`), or if `serialize_with` never came up.

## Durable-run holds (stage 4.3)

Spec: `docs/superpowers/specs/2026-09-25-gpu-pool-stage4-durable-runs-and-actuation.md`. Built in
4.3, **used by nobody until durable-runs moves onto them (4.5)**.

- **A hold** (`acquire kind=hold`, `orion.gpu_pool.client.acquire_hold`) keeps one run on one
  role for the whole run. It is placed like any lease, **at most one per role**, and reserves one
  slot. Heartbeat window `hold_lease_ttl_sec` (90 s); a hold nobody heartbeats expires, retries and
  re-queues with the **same lease_id** (new generation).
- **Each call under it attaches** (`verb=attach`, `client.gpu_lease(..., hold=ref)`) with the hold's
  `lease_id` + `generation`. The child is a request lease (`hold_lease_id` column; never
  `parent_lease_id`, which is backfill lineage) that runs **in the hold's slot**: only on the hold's
  role, ahead of that role's queue. A hold plus its running call is one slot, never two -- a call
  whose run holds the only slot would otherwise queue behind itself forever.
- **Gaps are shared** (Juniper, 2026-09-25): while no call of the run is in flight, a lease of
  **strictly higher** priority may use the slot. Equal/lower priority and other holds may not.
- **Holds per role** (stage 7.3, `docs/superpowers/specs/2026-09-30-gpu-pool-stage7-concurrency.md`):
  `roles.<r>.max_holds` (default 1) holds at once, one slot each (urgent holds count toward it and may
  stack past it, bounded by slots). The scheduler clamps it
  to the slots discovery reads from `/props`, and `reserve_one_off_slots` (default 0) keeps that many
  slots for one-off calls (never the first hold). `GET /health` → `holds` shows configured, slots,
  the limit in force and why it is lower; a clamp is also logged once (`gpu_pool_max_holds_clamped`).
  Live: `agent-gpu2: max_holds: 2` (Bonsai, 2 × 131072). Rollback: delete that line.
- **Gap pinning** (7.3): a one-off call in a gap is charged to ONE idle hold, rebuilt every tick
  (the lowest-priority idle run, then one with no call waiting, then the most recently granted). Only that run waits
  one call; another idle run's next call gets its own slot at once. With two runs on two slots,
  one-off calls have no free slot: they wait for a run's gap (the shortest of the running calls).
- **Two holds on a swap seat**: an owner reclaim or `max_hold_sec` drain recalls both holds in the
  same tick (two take-backs, each with the 600 s grace); the seat unloads once both have left.
- **Background hold cap** (H6, #3391): a background-priority hold that has been granted for
  `defaults.background_max_hold_sec` (code default 9000 s, 2.5 h) without a break is recalled with
  reason `background_max_hold`, on any role and for any work class, then gets the normal 600 s grace.
  A hold nobody retries is released. A retryable hold (every durable run) is re-queued in its old
  place, so it may be granted again at once when nothing of higher priority waits. Operator holds
  are exempt. If a drain recalls the hold in the same tick, the drain's reason and grace apply
  (up to 3600 s for `draining_background`). Check after deploy, expect no row:
  `select holder, role, held_ms/1000, reason from gpu_pool_events where event in ('released','aborted')
  and priority = 'background' and held_ms > 12700000 and generated_at > '<deploy time>'`.
- **Recall**: a hold borrowing another class's role is recalled as soon as that owner has demand
  there; a swap seat with `max_hold_sec` (agent-gpu2: 9000 s, ~2.5 h since stage 5.1) drains after being loaded that long.
  A recalled hold gets `hold_clawback_grace_sec` (600 s) to finish its current node, then is
  aborted and re-queued **in its original place, without spending an attempt** (2026-09-29; the
  same path as an urgent pause. Before, each abort spent one of `retry.max_attempts` and the third
  recall dead-lettered the hold -- `unavailable:recall_grace_exceeded`). A request lease's abort
  and a hold's lost heartbeat still spend one. No cap on a hold on its home role in stage 4.
- **`status`** is a read with no side effect: resume after restart, Door-A validation
  (`client.validate_hold_ref`).
- Client for durable-runs (4.5): `acquire_hold`, `heartbeat_lease`, `lease_status`, `release_lease`,
  `hold_ref`, `durable_run_holder`. A child is never retryable, and an attach whose request_id
  names a different lease is refused `request_id_conflict`.
- Attach refusals (`hold_unknown`, `not_a_hold`, `hold_not_granted:<status>`,
  `stale_hold_generation:<n>`) name the hold only in `reason`, never in `lease_id` -- the client
  cancels a failed reply's `lease_id`.

### Priority ceiling: a hold's work never outranks the hold (#4217, 2026-12-02)

A durable run's hold carries the run's admission priority (reading, curiosity, consult, field notes:
`background`). Its calls name routes, and a route has its own priority (`agent` is `system`). The pool
now admits:

- a call attached to a hold (a child) at the lower of its route's priority and the hold's;
- a one-shot `system` call whose `turn_correlation_id` is a turn running under a hold that is not
  finished (granted, recalling, or re-queued; one of the hold's children carried the id, or it is the
  hold's own id) at the lower of the two. This is the finalize judge that leaves a gpu2-seat hold on
  route `judge` -- EXCEPT that class `judge` is exempt (`TURN_CAP_EXEMPT_CLASSES`): gpu1's agent role
  has one slot, so a background judge starved behind any hold there (#4266). Interactive, perception,
  urgent and starved calls are never lowered on this path.

It only lowers. Juniper's turns, Prime and the senses take no hold and are untouched; system holds
(session round-ups, the day letter, retro commentary) keep `system`. A capped call logs
`gpu_pool_priority_capped ... why=child|turn`. The turn index is in memory; boot rebuilds it from live leases
and a hold replay re-teaches it.
Code: `orion/gpu_pool/priority_ceiling.py`, `app/runtime.py` (`attach`, `_turn_ceiling`). Gate:
`tests/test_priority_ceiling_runtime.py` (every route x every hold priority).

## Urgent priority

Spec: `docs/superpowers/specs/2026-09-28-urgent-curiosity-and-hardware-watch-design.md` Part 1.
Rules U1–U3 in the `schedule()` docstring.

An `urgent` lease goes ahead of every queue. If no slot is free, the pool **pauses** one running
background (then system) durable-run hold on a role urgent could use, most recently granted first:
recall with reason `urgent_preempt`, then abort after the grace. The paused hold goes back in line
in its **original place** (same `lease_id`, same `created_at`, no retry attempt spent), and
durable-runs replays the interrupted node when it is granted again.

- Never paused: chat/interactive, other urgent, operator, one-shot request and child leases.
  Urgent reaches the `chat` role only while gpu0 is lent, and chat's own requests may still use an
  urgent hold's gaps there.
- An urgent owner taking back its own role pauses the hold borrowing it whatever that hold's
  priority -- system as well as background, even when a background hold elsewhere could be paused
  instead. Same pause (5 s grace, re-queued in place); it counts as the one pause.
- A paused run's last call may still be running on the slot after the abort. That call is still
  the pause: urgent waits for it instead of pausing a second run. While urgent is enabled,
  durable-runs heartbeats a held run at least every `urgent_preempt_grace_sec`, so it sees the
  recall before the abort and cancels the call about a second after it.
- Urgent only pauses holds on roles its own class may use, and only urgent leases the cap has room
  for are owed a pause or count as a waiting owner.
- Urgent holds may stack past a role's `max_holds` (bounded by slots and the cap below).
- `queued` and `recall` replies carry `reason`, so a caller can tell a pause from any other recall.

Defaults (`config/gpu_pool.yaml`):

- `urgent_preempt_grace_sec: 5` -- how long a paused hold gets before it is aborted and re-queued.
- `urgent_max_concurrent: 3` -- urgent leases active at once; a 4th waits and pauses nothing.

**Rollback:** set `urgent_max_concurrent: 0` and redeploy **both** `orion-gpu-pool` and
`orion-durable-runs`. Each bakes its own copy of the yaml into its image; durable-runs reads
`urgent_max_concurrent` to decide whether urgent runs skip its driver cap. Urgent then behaves
exactly like background: no pauses, no stacking. The eval's urgent scenario checks this too.

**Known limitation:** a finished run's hold kept for Hub outreach compose (Door-A) is an ordinary
background hold, so urgent work can pause it. Durable-runs then ends that hold at its next
outreach heartbeat (the pool may briefly re-grant it first), so an outreach compose still in progress loses its GPU
hold.

**Deploy order:** `orion-gpu-pool` and the circe `orion-gpu-lane-controller` change together. The
lane-controller re-reads `config/gpu_pool.yaml` live from circe's checkout (mounted at `/repo`), but
parses it with the `orion` code baked into its image, whose config models refuse unknown keys. Pull
circe's checkout without rebuilding the lane-controller and every actuation fails
`config_unloadable`. So pulling circe's checkout and rebuilding the lane-controller is one step.
`orion-llamacpp-host` needs nothing. `orion-sql-writer` must be redeployed before Plan 3 sends
urgent work: it validates pool events against the priority list.

Nothing sends urgent work yet (Plan 3 adds the trigger). A live pause smoke is **UNVERIFIED**: it
would pause a real background run, so it waits for Juniper's approval.

## Car session yield

Spec: `docs/superpowers/specs/2026-12-18-body-session-gpu-yield.md`.

While a car session is live, background, system and starved holds let go of the GPU. The pool
recalls them with reason `body_session`, the same short grace as an urgent pause, and re-queues
them in place. They do not miss their deadline during the session. When the session ends, that
wait is added back onto the deadline. A credit that does not land is tried again, and a lease
already extended is not extended twice. Until it lands, those jobs still do not miss the deadline.
Chat, urgent, perception and operator leases stay, so
explore-and-talk can speak. The pool reads `orion:physical_body:state`. It does not command the car.

A state older than 12 seconds, a session that is not `live`, or a session past `expires_at` stops
the yield on that tick. The pool does not keep yielding for the attention hold's 60 second blip.

**Rollback:** `GPU_POOL_BODY_SESSION_YIELD=false` and restart `orion-gpu-pool`. Long jobs keep the
GPU during a live session. The default is true.

## The background queue by value (attention patch 3b)

When two of Orion's own discretionary jobs wait for the same kind of seat, the pool serves the one the
body-economy market valued higher, not the one that came first. Spec:
`docs/superpowers/specs/2026-11-07-attention-patch3-market-decides-design.md`, section 1 (decided
2026-11-10).

- Durable runs put their market decision on the hold request: `want_id`, `want_net`, `want_family`
  (`GpuLeaseRequestV1`, stored on `gpu_pool_leases`). Reading's stage 1 gets a value-only bid; stage 2
  carries stage 1's net.
- Only the `background` class is reordered. Urgent, interactive, perception, starved and system work
  keep arrival order, and a granted lease is never taken back.
- The rule (`orion/gpu_pool/value_order.py`): a waiting lease scores `net + aging x hours waited`. A
  later lease goes first only when it scores at least `GPU_POOL_VALUE_MARGIN` (0.10) higher. Two leases
  of the same family keep arrival order. A lease with no net (upkeep, one-shot callers) keeps its place:
  nothing that came after it may jump it. Aging (`GPU_POOL_VALUE_AGING_PER_H`, 0.10/h) closes a 0.3 gap
  in 3 h, so nothing waits forever.
- The grant pass and the queue position a caller sees use the same order.
- Each grant the value order decided emits one `pool_queue_reordered` event (`gpu_pool_events`): both
  lease ids, both nets and families, the margin and aging.
- Off switch: `GPU_POOL_VALUE_ORDER_ENABLED=false` restores arrival order exactly.
- Version skew: the client omits the new fields when unset, and re-asks without them if a pool older
  than 3b refuses them, so no hold is ever refused for carrying a net.
- Replay D (`evals/value_queue_replay.py`) replays the same `pick` over 14 days of real holds.

## Orion's learned shed (`orion_self_shed`, attend-to-act loop A1)

One more named reason on the U4 shed lever, below the reflex: `orion_self_shed`, precedence 1,
blocks NEW `background` grants only (never system, interactive, urgent; running work finishes;
nothing recalled). Set by the cooling world act (`shed_background_gpu`; orion-durable-runs
`app/cooling_act.py`, decided by the want market since 2026-11-05; execution dispatch before) over
`orion:gpu_pool:shed:request` (`GpuPoolShedReasonRequestV1`, set/clear/status; the schema refuses
`cooling_incident`). Code: `orion/gpu_pool/orion_shed.py`; ledger `public.gpu_pool_orion_shed`
(`app/orion_shed_store.py`, migration `services/orion-sql-db/manual_migration_gpu_pool_orion_shed_v1.sql`).

- Caps, enforced here: `GPU_POOL_ORION_SHED_MAX_TTL_SEC` (900), `..._MAX_SEC_PER_DAY` (3600, rolling
  24 h, survives a restart), `..._MIN_GAP_SEC` (900, end of one to start of the next), one at a time.
- Refused: `disabled` (`GPU_POOL_ORION_SHED_ENABLED=false`, the default), `lever_disabled`
  (`GPU_POOL_SHED_ENABLED=false`), `reflex_active`, `already_active`, `min_gap`, `daily_cap`,
  `ledger_unavailable` (fail closed).
- Terminal: `expired` (TTL), `cancelled` (clear verb, or the kill switch at boot),
  `preempted_by_reflex` (a cooling incident OPENED -- the AC is no longer healthy).
- Manipulation check on the record: `drained_at`, `grants_withheld`, `delayed_grant_sec`.
- `/health` and the pool state carry `shed.orion_self_shed` (caps, 24 h use, the active record).

## Swap actuation (stage 4.3; config-armed since 5.7)

Every swap seat with a `launch:` block is actuated (see "Mode and the emergency stop"). For such a
seat the pool:

1. persists the action on `gpu_pool_cards` (`swap_state`, `swap_role`, `swap_generation`,
   `swap_action`), **then** sends `GpuActuateV1 {action_id, generation, launch_digest, deadline_at}`
   and emits `swap_started`;
2. `accepted` must arrive within `actuate_ack_sec` (10 s), else `swap_failed reason=actuator_unreachable`
   and a cooldown;
3. `succeeded` -> `swapped` (the seat is grantable once discovery confirms its worker); a failed
   load with the residents restored (or `restored=None` and the containers show them up) -> idle +
   `swap_cooldown_sec`; anything else -> **`fault`**: no grants on any role of that card, no
   auto-retry, until discovery sees the card consistent again (then a cooldown);
4. no terminal result by `deadline_at` (sum of the launch timeouts it touches) -> `status`. A reply
   with `in_flight=true` (or, from an actuator that predates that field, a `phase`) keeps polling
   every 30 s, never faulting; otherwise the pool adopts the observed containers (a half-done card
   is a fault). A status gets 90 s to answer (the circe actuator asks docker first). A reply that
   cannot say whether the action runs is re-asked 4 times before the pool believes the containers,
   and any action still unfinished after 2x its timeout faults the card (`actuator_stuck`).
   `GpuPoolControlV1 verb=clear_fault card=<card>` (Hub button on a faulted card) reconciles with
   `status` and adopts the answer, then cools down; a fault discovery cannot clear needs this.
5. On a pool restart, a card left `loading`/`unloading` is reconciled with `status`, never a
   second transition. An idle seat is **adopted** from the actuator's `status` answer in enforce
   (from its worker's liveness in observe); its idle and max-hold clocks start then. Never reloaded.

Loads are blocked -- reported as `swap_requested {actuated: false, reason}` -- by `min_residency`
(after an unload, `swap_min_residency_sec`), `cooldown`, and the seat's `swap.guards`:
`guard:thermal` (cabinet sensor; a degraded or missing reading blocks). The stage-4
`guard:visual_baseline` was deleted in stage 5.4: a reverie-visual run's diffusion hold reclaims gpu2
through the queue (owner reclaim) instead. Guards are read every
`GPU_POOL_GUARD_REFRESH_SEC` outside the lease lock; a guard never read blocks.
A blocked swap (load or unload, including an unload held back by `cooldown` after a refused or
failed action) is reported **once per episode** -- same seat, action and reason -- not once per
tick. A new reason, or the block clearing and recurring, is a new episode and is reported again.
`swap_started`/`swapped`/`swap_failed` are never deduplicated (stage 6.1).

The Hub GPU-pool panel shows each card's `swap_state` (fault in red), the action in flight or last
finished, cooldown/residency, which guard blocks, and every hold with the calls running in it.

### Warm standby (`swap.standby: warm`, 2026-10-14)

Juniper: "gpu2 should not sit idle while agent work exists". `agent-gpu2` ships `standby: warm`
in `config/gpu_pool.yaml`. The pool then keeps the 27B loaded on gpu2 whenever diffusion is not
using it:

- **Loads with no demand** (`swap_started reason=standby`). This happens once diffusion has had no
  lease, none waiting, and none held for `standby_after_idle_sec` (900 s). That wait is the
  hysteresis: a burst of paintings does not flap the seat. The diffusion clock is in memory and
  starts at pool boot, so a restart waits the full 900 s first.
- **Is never unloaded for idleness, and never drained on the `max_hold_sec` clock.** A diffusion
  lease still drains it and unloads it (`owner_reclaim`), exactly as before. After that unload,
  `min_residency` (600 s) still applies, and the 900 s quiet wait starts again.
- **Can be blocked.** The thermal guard, `cooldown` and `min_residency` block a warm load. So does
  any active shed (`swap_requested reason=shed:<name>`). The pool waits
  `standby_retry_after_fail_sec` (3600 s, `reason=standby_backoff`) after any failed load of the seat,
  instead of the 600 s swap cooldown.
- **Costs paintings a drain.** A diffusion lease now always waits for the warm seat to drain
  (its holds are recalled with the hold grace; a running agent turn finishes first) and unload,
  where before an idle seat was usually already gone. Paintings more often than every ~15 min
  will cycle the 27B each time; the 900 s quiet window is the only bound.
- **Spreads reading over two cards.** With the seat warm, durable-run holds land on gpu1 (one) and
  gpu2 (two, `max_holds: 2`) with no `after_wait_sec` wait.

Rollback: set `standby: off` and redeploy the pool. `standby` is not in the launch digest, so the
pool and the controller need no lockstep. But the circe controller re-reads this YAML with its own
parser on every request. Rebuild circe's `gpu-lane-controller` from this code when circe pulls it:
an older parser refuses the new keys.

### When the controller can't act (controller health)

The lane controller on circe reads `config/gpu_pool.yaml` from its bind-mounted checkout but runs the
code baked into its image. When the checkout moves ahead of the image (2026-10-09: stage 7.3's
`max_holds`), the controller refuses every request `config_unloadable:ValidationError` and the seat
loads nothing -- 136 refusals over 26 h went unnoticed. Now (`orion/gpu_pool/controller_health.py`):

- Two refusals in a row whose reason a retry cannot fix (`config_unloadable`, `fence_state_unreadable`,
  `launch_digest_mismatch` and the other config disagreements, `invalid_request`) mark the seat
  **degraded**. Retryable refusals (`busy`, `deadline_passed`, `upstream_not_idle:*`,
  `stale_generation`) neither trip nor clear it. The two must be >= 60 s apart (a boot reconcile and
  the first load can both hit one mid-`git pull` read). At the 600 s cooldown that is ~10 min.
- A succeeded `status` clears only "can't read config"/"rejects requests" (the controller's status path
  skips the digest/profile/launch checks); a config mismatch clears only when a load/unload is admitted.
- Memory only: a pool restart forgets it (a still-broken controller re-alerts ~10 min later).
- `/health` -> `degraded: [seat]` and `actuation.controller.<seat>` (reason, refusals, first/last seen,
  plain advice: "rebuild the controller on circe"). The state payload carries the same on the seat's
  card under `actuation.controller_degraded` (not persisted); the Hub GPU pool panel shows it as
  **CONTROLLER BROKEN** on the card.
- One Hub Pending Attention card (orion-notify `/attention/request`, severity error; unacked 60 min ->
  email) when the seat turns degraded, one ack-free info card when it recovers.
  `GPU_POOL_CONTROLLER_ALERT_ENABLED=false` drops the cards only.

### When a card is stuck in fault (card-fault alert)

A faulted card gets no grants on any of its roles (on gpu2: no paintings, no agent-gpu2 seat).
Incident 2026-10-16 -> 10-20: gpu2 sat faulted 4 days with a healthy controller, so the controller
alert above never fired, and the mesh guardian (which probes controllers) said "ok" every hour.
Now the pool itself raises a **critical** card (orion-notify emails critical at once) when a card
has been in fault for `GPU_POOL_FAULT_ALERT_AFTER_SEC` (1800), again every
`GPU_POOL_FAULT_REALERT_SEC` (21600) while it stays faulted, and an info card when it clears. An
undelivered card is retried ~10 min later. Memory only: a pool restart restarts the clock.
`GPU_POOL_FAULT_ALERT_ENABLED=false` drops the cards. Log: `gpu_pool_card_fault_alert card=...`.

**Perception priority and its load alert (2026-10-23, body-economy design Patch A0).** Priority
order is `urgent > interactive > perception > system > background`. `perception` is Orion's sight
(vision-council on route `metacog_perception`): below Juniper's turn, above Orion's own work, and
never shed by heat (`orion/gpu_pool/shed.py` can only block system/background). On
`metacog_background` the 34 C reflex refused vision-council 25,430 times in the 7 days to 10-23.
Because it is exempt, its own load is watched: a warning card when the last hour's held GPU
slot-seconds pass `GPU_POOL_PERCEPTION_ALERT_HELD_SEC_PER_HOUR` (3360 = 2x the 14-day p90), again
every `GPU_POOL_PERCEPTION_REALERT_SEC` while high, info when back under. Memory only. Log:
`gpu_pool_perception_load state=...`. A config without `perception` in `priorities:` still loads
(the validator inserts it below `interactive`), which is how the code shipped ahead of the YAML.

**Starved priority (2026-11-03, Orion Prime reliability).** Order is now
`urgent > interactive > perception > starved > system > background`. `starved` is Orion's own work whose previous
try lost its whole seat wait to the queue; today only Orion Prime's `prime_starved` route uses it (Prime's normal
route `prime` is `system`). It goes ahead of other system work by priority instead of by arrival, never ahead of
Juniper's turn or Orion's senses, and every shed reason that blocks `system` blocks `starved` too (the 34 C reflex
`cabinet_hot` included; pinned in `orion/gpu_pool/tests/test_starved_priority.py`). A config without `starved` in
`priorities:` still loads (the validator inserts it just above `system`). An OLD image reading a NEW YAML does
not load it (the `prime_starved` route names an unknown priority): rebuild the pool, the gateway, the lane
controller (circe) and mesh-guardian together with this change.
- The pool keeps retrying at the cooldown: the first retry the rebuilt controller accepts clears it.
- Fix: rebuild the controller on circe (`services/orion-gpu-lane-controller`); confirm with
  `python3 scripts/gpu_pool_actuator_probe.py`.
- Replay: `python services/orion-gpu-pool/evals/run_controller_stale_eval.py`.

**Judge class (2026-11-12, finalize 5b judge off the gpu2 seat).** A hold's calls run on the hold's role, so
the 5b judge (`harness_finalize_reflect`) of a durable run held on `agent-gpu2` ran on that seat's model
(22 of 90 judge calls 11-11..12). `orion/harness/finalize.py` (`resolve_finalize_judge_placement`) now sends
the judge of a hold on any role outside `classes.judge.roles` (`agent`, `chat`) off the hold for that one
call, on route `judge` (class `judge`, priority `system`): gpu1, then chat's card only while lent. `judge`
co-owns `agent` (like `memory_distill`), so queued agent holds do not block it (rule 5). The gateway's lane
routing keeps it (`orion.llm.routes.AGENT_LANE_ROUTES`; it rewrites every other agent-lane call without a hold to
`agent`). Every other call of the run stays on the hold. Rebuild the pool and the gateway (both bake this YAML) before cortex-exec and
the harness governor. Rollback: revert the commit (class, route, owner entry and the finalize rule).

## Deploy (athena)

```bash
# 1. once: the projection tables. The LangGraph checkpoint tables create themselves, in their
#    own `gpu_pool` schema (the pool connects with search_path=gpu_pool,public). They must not
#    share public.checkpoints with durable-runs: its resume sweep lists every row there. On boot
#    the pool moves any lease threads it finds in public into its schema. A lease that ended
#    (released/unavailable) is forgotten -- checkpoint history and gpu_pool_leases row -- after
#    GPU_POOL_LEASE_RETENTION_HOURS (default 7 days, the reach of backfill replay and the Hub
#    walker). Dead letters are kept. Historical traffic lives in gpu_pool_events (sql-writer).
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_gpu_pool_v1.sql
# 1b/1c. stage 4.3 and 5.7 (additive). Still the recommended order -- but no longer a boot
#     precondition: the pool adds these columns itself (see "Boot schema self-heal" below). Run
#     1b anyway for its index (gpu_pool_leases_hold_idx, CONCURRENTLY), which boot never builds.
#     If the index build fails it leaves an INVALID index: DROP INDEX gpu_pool_leases_hold_idx;
#     and re-run.
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_gpu_pool_v2_holds.sql
psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_gpu_pool_v3_actuation_pause.sql
# 2. equilibrium must exclude the queue-wait hop BEFORE the pool publishes rpc_health:
#    EQUILIBRIUM_TRANSPORT_EXCLUDE_LABELS=log_orion_metacognition,gpu_pool_wait
# 3. the pool
scripts/safe_docker_build.sh orion-gpu-pool up -d --build
curl -s localhost:8127/health && curl -s localhost:8127/v1/pool | jq '.roles[] | {role, status, profile_name}'
```

### Boot schema self-heal (since 2026-09-30)

Every LLM call leases through this pool, so a pool that will not boot is a total LLM outage. That
happened twice (2026-09-26 v2 `hold_lease_id`, 2026-09-30 v3 `actuation_paused_at`): the image was
deployed before its additive migration and `check_schema` refused to start. Now, after taking the
leader lock (single writer), the pool runs the missing `ALTER TABLE .. ADD COLUMN IF NOT EXISTS`
statements itself -- `BOOT_ADDITIVE_COLUMNS` in `app/store.py`, one `ALTER TABLE` per table (atomic),
stopping at the first lock failure, under `SET LOCAL lock_timeout` (3 s at boot, 300 ms on retries:
a waiting ALTER queues the pool's own writes behind it) and `statement_timeout` 15 s.

- **Lock not granted in time** (a `pg_dump`, a long transaction): the pool does **not** exit. It
  serves **degraded**: the missing columns are held in memory for this process (holds, attach
  idempotency, swap state and the emergency stop all still work), it logs
  `gpu_pool_schema_degraded` at CRITICAL, retries in the background (5 s, 10 s, 30 s, 60 s, then
  every 120 s), and on success writes the held values through (`gpu_pool_schema_recovered`). Until
  then those values would not survive a restart. `/health` carries it:
  `curl -s localhost:8127/health | jq .schema` -> `state` (`ok`/`degraded`), `missing`,
  `in_memory`, `last_error`, `attempts`, `degraded_since`. Operator fix: run the migration named in
  the log (the pool's own retry then finds nothing to do).
- **Never applied at boot:** tables (v1), indexes, type changes, drops, or a missing column not in
  the boot list. Those raise `SchemaNotHealable` and the pool refuses to boot, loudly, as before.
- **Drift gate:** `tests/test_schema_drift_gate.py` fails if the boot list and the
  `manual_migration_gpu_pool_v*.sql` `ADD COLUMN`s differ in either direction or in type/default,
  if a column the store writes is created by neither v1 nor the boot list, or if a boot entry is not
  additive (NOT NULL without a constant default, etc.). A new additive migration therefore needs
  its boot entry in the same patch.

circe's llama.cpp workers start announcing after they are recreated with the new compose
(`LLM_ROLE`, `LLM_ANNOUNCE_PORT`); until then their roles read `silent`, which is correct.

## Tests and eval

```bash
python scripts/check_gpu_pool_config.py
python -m pytest orion/gpu_pool/tests -q
cd services/orion-gpu-pool && python -m pytest tests -q        # + GPU_POOL_TEST_POSTGRES_URI for the Postgres tests
python services/orion-gpu-pool/evals/run_pool_day_eval.py      # exits 1 on owner starvation, lost leases, spill-down, or an urgent pause/resume miss
```

## When lease RPCs are slow

Every lease verb and the 1 s tick share one lock. `GET /v1/lock-stats` returns, per op, how many
times it took the lock and its worst wait / hold since the previous call (then resets). A wait or
hold over 250 ms is also logged as `gpu_pool_slow_lock op=... phases={...}`, with time per phase
(live_leases, schedule, resume, start_thread, bus_publish, publish_state). On 2026-09-25 the
phases were all database commits, stalled behind Postgres I/O from the substrate reconcile sweeps.

The tick asks every role's port at once and before it takes the lock, so a host that is off delays the
tick by one probe timeout and delays no lease call. Until 2026-12-15 it asked one role after another
with the lock held, and every call waited 3 s while hecate was off (issue #4267).

Heartbeats update `gpu_pool_leases.expires_at` directly (`store.touch_lease`) instead of resuming the
LangGraph checkpoint thread. Until 2026-12-28 every heartbeat read and appended a checkpoint under
the runtime lock, growing `gpu_pool.checkpoint_*` past 7 GB and stalling acquires behind Postgres I/O
(up to 16 s during the bi-hourly blind-gate scan) until callers timed out with `pool_unreachable`.

### vLLM discovery (staged Hecate integration)

An LLM role can set `backend: vllm`. Discovery checks `/health`, `/v1/models`
and the Orion host middleware's `/orion/server-info`; all must succeed.
It confirms the profile's served alias and loaded path, announcement host,
public port and CUDA indices, and the engine's tensor-parallel size against
all role cards. Pipeline/data parallelism beyond one is refused. Slot count
and context size come from the initialized engine, never the desired profile.
Vision remains unknown. A stale or mismatched declaration receives no grants.

The existing `LlmWorkerAnnounceV1`, `DiscoveredRoleV1` and `GpuLeaseGrantV1`
wire shapes remain unchanged. For vLLM only, `model_file` means the exact
served-model ID; `model_path` remains the actual loaded engine path. Registry
entries and bus kinds are unchanged; the announcement channel now also names
the vLLM host as a producer. Default llama.cpp role serialization omits
`backend`, preserving existing config snapshots and actuator digests.

Existing readers reject unknown role fields: rebuild readers of pool config
before **activating** a vLLM role. See the [Hecate runbook](../../docs/runbooks/hecate-glm53-vllm.md).

## Rest mode

A role on a resting machine reads `resting`. Work that only a resting machine could do is refused with `shed:host_resting`; held and retryable work keeps its place. A resting machine that still answers keeps serving. The rest record is the Redis key `orion:mesh:rest_mode`; an unreadable one reads as awake. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`.
