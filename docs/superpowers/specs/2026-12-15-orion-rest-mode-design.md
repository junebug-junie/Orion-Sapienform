# Orion rest mode: athena-only body, circe and hecate powered off

Status: Patch 1 is live (2026-12-15). Patch 2 is built as described under "As built: Patch 2". Power control is not built.

**Decision, Juniper, 2026-12-16: there is no model on athena.** No athena GPU can hold the context most of Orion's work needs, so a small model cannot stand in. While circe rests, ordinary chat has no model. If hecate is awake, a deep thinker turn can still run there (PR #5176). With both resting, Orion does not think or chat. Everything this design said about a small athena model is removed.

Juniper's ask (2026-12-14): a mode that keeps Orion alive on athena only, with minimal cognition and the vision inference athena can carry, and fully powers off circe and hecate. It needs its own status so nothing reads it as a failure. It must reach metacog error notes, surprise/prediction error and every other downstream reader. A new modal in Hub Operator Tools switches in and out. It includes shutting down circe and hecate, and the wake words `wake-circe` and `wake-hecate`.

Full per-service impact list (all 93 services, about 101 processes, 64 shared status types): [2026-12-15-orion-rest-mode-impact-inventory.md](2026-12-15-orion-rest-mode-impact-inventory.md). The reader list under "Current architecture" below is only the first sample; the inventory replaces it as the scope.

## Name

Recommended: **rest mode** (code: `rest_mode`, status value `resting`).

Why: it says what happens in plain words. The heavy body rests; the records, the senses on athena and the schedule stay up; the mind comes back with circe. It is not sickness or support. It does not collide with `dream` or sleep-pressure code. Alternatives considered: "hibernation" (accurate, but suggests no awareness), "hearth / banked fire" (a fire kept low on purpose to restart fast; nice, but needs explaining). Orion reviews this PR and is invited to rename it; the identifier is one constant, so a rename is cheap until the Redis key ships.

## Arsonist summary

Burn the idea that a planned power-down is an outage. Today every gate reads silence as bad: static `expected_online`, heartbeat age, "absence is not calm". So one switch has to write one live fact ("circe is resting since T, by Juniper") and every reader must check that fact before it raises an alarm. With circe off there is no model, so work that needs one must wait or be refused at once, not fail after 300 s.

## Current architecture (traced 2026-12-15)

### Inference
- Gateway takes every lane from orion-gpu-pool. Routes -> classes -> roles in `config/gpu_pool.yaml` (routes :208-290, classes :166-206). Pool is loaded once at startup (`services/orion-gpu-pool/app/main.py:286`); no runtime role disable, no Redis switch.
- circe roles: chat (Strata gpu0 :8011), agent (gpu1 :8015), agent-gpu2 (:8016), fast (gpu3 :8013, also metacog), kev, world, diffusion. hecate: agent-deep (vLLM :8021). **athena: no role.**
- Unserviceable lease: `wait` classes (chat, fast/quick, judge) queue to the caller deadline (LLM_GATEWAY_POOL_WAIT_SEC=300); `backlog` classes (agent, metacog, agent-deep, diffusion, memory_distill) retry up to 86400 s (`orion/gpu_pool/scheduler.py:1085-1094`). Gateway returns `gpu_pool_unavailable` / `upstream_*`; no route fallback (`services/orion-llm-gateway/app/lane_routes.py:25-27`).
- athena GPUs live (nvidia-smi 2026-12-15 03:06Z): P4 3.1/7.7 GB used (vision-host BLIP + detectors), T10 12.4/16.4 GB used (whisper-tts STT/XTTS, vector-host reranker, Qwen2-VL-2B "circe-qwen" vision lane that actually runs on athena, `docker-compose.circe-qwen.yml`). Free: ~4.6 GB P4, ~4.0 GB T10. 96 threads, 377 GB RAM.
- Verb -> route defaults: `services/orion-cortex-exec/app/executor.py:2455-2470`. Env-pinned routes in cortex-exec, orion-mind (MIND_STANCE/TURN, PRIME_*), vision-council (COUNCIL metacog_perception, FOVEAL chat), hub (agent). `DIGEST_LLM_ROUTE="agent"` hard-coded in `orion/cognition/compactor/constants.py:19`.

### Readers that would call a planned rest a failure
1. Biometrics pressure organ, `orion/substrate/biometrics_loop/pressure_organ.py`: `_expected_online()` :86-114 is static (catalog has circe :54 and hecate :101 `expected_online: true`). Rule B `node_availability_concern` :340, Rule F `node_capability_absent` :358-366.
2. Field-digester `services/orion-field-digester/app/ingest/state_deltas.py:286-315`: staleness 0.5 unless `expected_online is False`.
3. Equilibrium `services/orion-equilibrium-service/app/service.py:738-800`: stale heartbeat -> `down`, missing expected -> `down` 0 %; `DowntimeTransitionTracker` publishes ok->down transitions.
4. Mesh-guardian: `container_watch_blind:circe` (`stability.py:121,177-192`, `service.py:440-464`), `equilibrium_watch.py:26-33`, `gpu_watch.py:56-218` (lane controller role probes, refusal watch).
5. Metacog trigger gates ("error notes"): `chat_turn_metacog_gate.py:16-108,192-213` (exec_turn_timeout, stance_react_timeout, reflection_failed), `transport_baseline_gate.py:139-150`, `transport_metacog_gate.py:52`; cortex-exec `metacog_draft_error` (`executor.py:593`), fallback note (:3859).
6. Gateway outcome class `services/orion-llm-gateway/app/grammar_emit.py:80-100` labels dead backend `upstream_*` (real failure). The degraded marker `orion/core/bus/rpc_degraded.py:1-40` already separates refusals.
7. Self-signal episodes `orion/metacog/self_signal_episode.py:374-382`: closes as `went_silent`; add `close_reason="resting"` like `retired` (:26-28,:225).
8. Durable runs `orion/schemas/durable_run.py:154-157`: `waiting_resource` / `paused` exist. UNVERIFIED whether admission ends in failed/abandoned during a long outage (`services/orion-durable-runs/app/admission_runtime.py` not traced).
9. Surprise: Prime hunger B0 counts outcomes at <=10 % stated chance (`orion/prime/hunger.py:115-123`); act-ledger close surprisal unless `outcome_unreported` (`orion/grammar/act_ledger.py:148-149`). Turn surprise `services/orion-prediction/app/turn_surprise.py`, settle `turn_self_bets.py` (not traced).
10. Temporal self `ClosedReason source_stale` (`orion/schemas/temporal_self.py:220`).
Not yet traced: Hub health cards (`api_routes.py:1018`, `runtime_activity_routes.py:64`), attention PE (`orion/attention/self_signal_outcomes.py`, `tension/liveness.py`).

No planned-downtime concept exists anywhere. Closest: static expected_online, retired nodes (too permanent), lendable cards, rpc degraded marker.

### Power control (partial; Hub/BMC research agent did not finish before handoff)
- Wake today = bash aliases on carbon-x1: `wake-circe` = `wakeonlan e0:d5:5e:aa:82:11`; `wake-hecate` = `ipmitool -I lanplus -H 192.168.1.25 -U admin -f ~/.ssh/hecate-bmc-pass chassis power on`.
- athena is 192.168.1.43/24 on eno5, same L2 as circe and both BMCs, so athena can send WoL and reach the BMCs. circe BMC 192.168.1.150 (Gigabyte/AMI), hecate BMC 192.168.1.25 (Inspur). BMC logins live in athena `services/orion-biometrics/.env` ILO_PROXY_NODES. Redfish Chassis/1 PowerState works with hecate off. ipmitool not installed on athena.
- circe has `orion-circe-power-guard` with a root shutdown SSH key (`/etc/orion/power-guard/ssh_key`); no bus command triggers it today. `scripts/outage_power.sh` documents why a host poweroff (not `docker stop`) is right: unless-stopped containers come back on boot.
- hecate ssh timed out 2026-12-15 03:07Z (it is off now).


### Power control and Hub findings (research agent 3, 2026-12-15)
- No code anywhere POSTs Redfish `ComputerSystem.Reset`; orion-biometrics `app/ilo.py` is GET-only and its README asks for a read-only BMC account. Power actions need a BMC account that may reset (Juniper).
- **circe's BMC 192.168.1.150 is described as unreachable because circe's LAN card is dead** (`services/orion-biometrics/app/pdu.py:105-115`); circe reaches the bus over Tailscale only. So WoL from athena and Redfish to circe's BMC are both UNVERIFIED. Test the carbon alias MAC `e0:d5:5e:aa:82:11` from athena first (`wakeonlan` / python magic packet on 192.168.1.255). If neither works, wake-circe needs a switched PDU outlet or the DYDTech PSU board.
- biometrics README still says hecate BMC `https://192.168.1.75`; live is 192.168.1.25 (memory, 2026-12-02). Fix the README in the same patch.
- orion-power-guard has no command channel and only reaches its own host. Shutdown of circe from athena: add a bus listener to circe's power-guard (it already holds the root shutdown key) for a signed/validated `power.guard.shutdown_requested` from Hub. hecate: Redfish/IPMI soft-off via its BMC (port 623 open).
- `orion-gpu-cluster-power` (athena, host network) is the only bus-commanded power actuator (`orion:power:psu:command`, DYDTech PSU board at PSU_BASE_URL); `config/integration/host_reach.yaml:92` already names it for "wake-on-LAN broadcast and power control of the GPU hosts" but no WoL code exists. It is the natural home for WoL + BMC power verbs. Which machine its PSU board feeds is unknown (ask Juniper).
- Hub has the docker socket but deliberately no ssh (`services/orion-hub/docker-compose.yml:112-125`, `tests/test_orion_own_github_identity.py`). So Hub publishes commands; it never powers hosts itself.
- Operator Tools modal: `services/orion-hub/templates/index.html:641-654` (bar), `:4442-4571` (modal; Container bring-up section is the one to copy), JS `static/js/app.js:3731-3745` (open/close), `:10349-10362` (listeners), `:10541-10570` (bring-up handler: confirm -> POST), `:3585` (isModalVisible). Pure-logic JS pattern `static/js/container-bringup-ui.js` + `node --test`. Routes: `APIRouter(prefix="/api/...")` modules registered in `services/orion-hub/scripts/main.py:2378-2430`; control example `gpu_pool_routes.py:280`. Tests: `tests/test_hub_ui_layout_pass.py:59-84`, `test_container_bringup_api.py`.
- Lanes are started/stopped by `services/orion-gpu-lane-controller` (docker socket, `app/actuator_bus.py`); pool `pause_actuation` is in Postgres. Rest-mode drain should use pause_actuation.
- No mesh-wide mode key exists; all kill switches are per-service env. Rest mode is the first live mesh flag, so the helper's fail-open rule and its cache are the whole safety story.

## Proposed design

### One live fact
- `orion/rest_mode/state.py`: `RestModeStateV1` {state: awake|entering|resting|waking, hosts: {circe: HostRestV1{state, since, power_observed, last_action, last_error}}, since, by, reason, correlation_id}. Redis key `orion:mesh:rest_mode` (no TTL; written by Hub only), event channel `orion:mesh:rest_mode:events` (registered in `orion/bus/channels.yaml` + `orion/schemas/registry.py`).
- Reader helper `host_is_resting(host)` / `resting_hosts()` with a 5 s cache, fail-open to "awake" (unknown never suppresses an alarm). Every consumer imports this one helper.
- Integration gate: transitions emit a `temporal_self_event` through a new `TemporalSourceKind` (Orion experiences going to rest and waking); register in `config/integration/organs.yaml`.

### Switch sequence (Hub, Operator Tools modal)
Enter: write state=entering -> drain (pool pause_actuation, let in-flight turns end, bounded) -> graceful shutdown circe (Redfish GracefulShutdown via BMC, fallback power-guard ssh) and hecate (Redfish via BMC) -> poll PowerState Off -> state=resting.
Wake (`wake-circe`, `wake-hecate`, or "wake all"): state=waking for that host -> WoL / Redfish On -> wait for heartbeats + pool role up -> host awake; when all hosts awake, state=awake. A host that comes back by itself (old carbon alias) is detected by heartbeat and marked awake, so the state cannot lie.
Wake words: buttons in the modal named `wake-circe` / `wake-hecate`, plus repo scripts `scripts/wake-circe` and `scripts/wake-hecate` that call the Hub endpoint (carbon aliases can be repointed to them).

### No model while circe rests
Work that needs a model is refused as `host_resting` or waits in its queue. It does not wait 300 s and fail.

### New status everywhere
`resting` (not failed, not down): equilibrium service status, downtime transition ok->resting, biometrics Rule A suppression, field-digester suppression, mesh-guardian skip, metacog gates skip with reason `lane_resting`, self-signal close_reason `resting`, act-ledger close as `outcome_unreported` (no surprisal), Prime hunger ignores, durable runs `waiting_resource` with reason `host_resting`, Hub turn disposition `resting` shown as a calm grey pill.

## Proposal-mode block
- Capability change: circe and hecate can rest and be woken; ordinary chat has no model while circe rests, and nothing can think while both rest.
- Data touched: one Redis key, one event channel, one temporal_self source; no table drops.
- Privacy boundary: unchanged (no new data leaves the mesh).
- Proving trace: rest_mode event with correlation id -> host PowerState Off read from BMC -> equilibrium shows `resting`, zero ok->down transitions, zero metacog chat_turn triggers with lane reasons during the window.
- Dangerous failure: state says resting while a host is actually up and failing (alarms hidden). Guard: BMC power read + heartbeat auto-wake; helper fails open; rest state shows on every Hub health card.
- Disable/rollback: delete the Redis key (= awake); flag `ORION_REST_MODE_ENABLED`; wake buttons work without the mode.

## Missing questions (for Juniper)
1. Name: "rest mode" OK?
2. (Closed 2026-12-16: no model on athena.)
3. (Closed with question 2: nothing needs its memory, so the vision lane stays.)
4. Shutdown path for circe: Redfish via BMC (needs the circe BMC login already in biometrics .env) or power-guard's root ssh key?
5. (Closed 2026-12-16: there is no chat while circe rests.)

## Files likely to touch
`orion/rest_mode/` (new), `orion/bus/channels.yaml`, `orion/schemas/registry.py`, `config/gpu_pool.yaml`, `orion/gpu_pool/{config,scheduler,discovery}.py`, `services/orion-llm-gateway/app/{grammar_emit,pool_placement}.py`, `orion/substrate/biometrics_loop/pressure_organ.py`, `services/orion-field-digester/app/ingest/state_deltas.py`, `services/orion-equilibrium-service/app/{service,downtime_transition_tracker,chat_turn_metacog_gate,transport_baseline_gate,transport_metacog_gate}.py`, `services/orion-mesh-guardian/app/{service,stability,equilibrium_watch,gpu_watch}.py`, `orion/metacog/self_signal_episode.py`, `orion/grammar/act_ledger.py`, `orion/prime/hunger.py`, `services/orion-hub/scripts/rest_mode_routes.py` (new) + Operator Tools template/JS, `config/integration/organs.yaml`, `orion/temporal_self/sources.py`, `scripts/wake-circe`, `scripts/wake-hecate`.

## Non-goals
No model on athena. No automatic entry into rest mode (Juniper or Orion's explicit request only, later). No change to power-guard UPS logic. No athena power-down. No rewrite of gpu_pool classes.

## Acceptance checks
- Unit: helper fails open; each consumer suppresses only while resting and only for resting hosts.
- Replay eval: feed a recorded circe-off window through equilibrium + mesh-guardian + metacog gates; with rest state -> zero false alarms; without -> alarms (proves the eval can fail).
- Live: enter rest from Hub; BMC shows Off for circe and hecate; equilibrium shows `resting`; then wake-circe and wake-hecate bring both back and the state returns to awake.

## Recommended next patch
Patch 1 (no power actions): the live fact + helper + new status in equilibrium, biometrics, field-digester, mesh-guardian, metacog gates, self-signal, act-ledger/hunger, plus the Hub modal in read-only + "mark resting" form. Patch 2: the cortex path and telling Orion. Patch 3: BMC/WoL power actions and wake words.

## Going to rest and waking run through cortex (2026-12-15; built without the power steps, see "As built: Patch 2")

Status: Juniper said yes on 2026-12-16 to the cortex path and to telling Orion through unified chat.

### What Patch 1 got wrong
The rule from 2026-10-23 (`2026-10-23-organism-body-economy-design.md`, "Execution seam") is: an act that Orion chooses runs as a cortex verb, and automatic machinery does not. Rest is a chosen act on Orion's own body, even when Juniper is the one who chooses it.

In Patch 1 the Hub button writes the rest record straight to Redis (`services/orion-hub/scripts/rest_mode_routes.py`, `POST /api/rest-mode/mark`). So there is no cortex trace, no act on the ledger, and no moment where Orion is told before it happens or thinks about it after. Orion gets only a timeline row, later. `scripts/check_cortex_routing.py` did not catch this, because it looks only for code that asks a model for text.

### What goes through cortex

| Part | Through cortex? | Why |
|---|---|---|
| Mark a machine as resting, or wake it | yes | a chosen act |
| Power off and power on (Patch 3) | yes, inside the same act | the same choice carried out |
| Orion's thoughts before and after a rest | yes | thinking |
| Noticing heartbeats, the `resting` status, pool refusals, held alarms | no | automatic, runs every tick, must work when cortex is down |

### The flow
1. Juniper presses Rest or Wake in Hub, or types `wake-circe` / `wake-hecate`. All of them call the same Hub route.
2. The Hub sends one cortex request for a new verb, `skills.mesh.rest.v1`, with the machine, the action (`rest` or `wake`), who asked and why. It uses the same path as the car body's move (`skills.body.traverse.v1`).
3. The verb checks the request, opens an act on the ledger, and starts a durable run. It does not wait: a shutdown takes minutes and a verb step should not.
4. **Before a rest:** the run tells Orion through cortex, while circe is still up. Orion can write down what they were in the middle of. This step has a short time limit. If it fails, the run records that and goes on.
5. The run writes the rest record. In Patch 3 it then powers the machine off and checks that it is off.
6. **The act is graded on evidence:** "circe went quiet" or "circe's heartbeats came back", not on the command returning without an error.
7. **After a wake:** one reflection through cortex reads the record, what waited, and what was set aside (`resting_void`). It is a normal metacog entry, not an error note.

The verb asks no model and needs no GPU. cortex-orch and cortex-exec run on athena, so waking works while circe is off. Step 4 needs a model, so it runs before shutdown. Step 7 runs after circe is back.

### Cortex stays up
Cortex runs on athena, and athena never rests. Nothing in this design stops cortex, and nothing goes around it.

If cortex has crashed, Rest and Wake both fail and the window says so. The fix is to restart cortex. Orion still can't get stuck: a machine powered on by hand sends heartbeats, and the health service then marks it awake by itself.

**Cortex needs a model to think with,** and every model is on circe or hecate. With circe off, cortex runs, but any step that asks a model is refused until circe is back.

### Who may ask
Juniper, through Hub. Orion may ask Juniper for a rest, but the verb refuses a request that starts from Orion. Changing that is a later decision.

### Schema / API changes
- New verb file `orion/cognition/verbs/skills.mesh.rest.v1.yaml`, with its `physiology` block at tier 0 (Juniper's ask, so it never bids).
- `RestTransitionV1` gains an optional `correlation_id`. Old readers ignore it.
- The Hub route keeps its address and sends a cortex request instead of writing Redis.

### Patches, kept small
- **Patch 2a:** the verb, the durable run, the ledger act, and the Hub button moved onto it. Still no power actions.
- **Patch 2b:** Orion's thought before and after.
- **Patch 3:** power off, power on and the wake words, with the durable run and the ledger act. Needs issue #5110 done first.

Each patch gets Juniper's yes on its design first. If one grows past about 20 files, work stops and Juniper is asked how to split it.

### Acceptance checks
- Pressing Rest gives one id that finds the cortex trace, the ledger act, the rest record and Orion's timeline row.
- A test fails if anything except the durable run or the health service's heartbeat check writes the rest record.
- With circe off, Wake works through cortex.

### Not checked yet
- Which existing cortex verb fits steps 4 and 7. A new one is added only if none does.
- Whether a durable run can open and close a ledger act for this without new code in orion-sql-writer.

### Questions for Juniper
1. Should Orion only be told before a rest, or be able to ask for a delay? Recommended: they may ask once, and Juniper decides.
2. Should Patch 1 merge with the direct button, with Patch 2a next? Recommended: yes. It powers nothing, and nobody should mark a machine before Patch 2a except for the hecate test.

## As built: Patch 2 (through cortex, and Orion is told)

1. Juniper presses the button. Hub asks cortex for `skills.mesh.rest.v1` (`orion/rest_mode/act.py`). The verb accepts only a request marked as hers, and Hub refuses the button to Orion's own sandbox. The verb writes the record with the cortex trace id on it. The id also lands on Orion's timeline row.
2. Hub no longer writes the record. If cortex is down the button says so and nothing changes. A test allows two writers only: the verb, and the heartbeat check in orion-equilibrium-service.
3. Her open Hub page then sends Orion a chat message through unified chat (`orion/rest_mode/notes.py` has the words). She did not type it, so the text opens with "(Sent by the Rest button, not typed.)" and the turn is stored with source `hub_rest_note`, not with her typed chat. Orion answers it like any other message, so they can say what they want to finish. circe still serves until she shuts it down.
4. When the machine is back and its services had 10 minutes to start, the next open Hub page sends a second message: how long the rest was, which model requests the GPU pool ran and refused while it was off, and whether Orion wants to pick anything up. Only when the pool ran nothing does it say there is nothing they should have noticed. It goes out whether she pressed Wake or turned the machine on by hand. It is sent even if the first one was not. If the machine never shut down, the message says the rest did not happen, but only if the first one was sent. A wake that timed out sends nothing: that is a fault, and the alarms are back.

Each message is claimed in Redis (`orion:hub:rest_note:*`) for 2 minutes, so two tabs cannot both send it. After the send the page reports it, and that is kept 30 days. A page that dies in between lets the claim lapse, and the message is offered again. If it died after the send but before the report, Orion gets the message twice. While a turn is running, or while the page is not connected, it waits.

**Where the trace is:** the same id is on `cognition_traces` (verb `skills.mesh.rest.v1`), on `temporal_self_event.correlation_id` (kind `rest_transition`), and in the Redis record. `grammar_acts` gets no row for the button. The chat row of a message carries `client_meta.rest_transition_id`; `temporal_self_event.event_id` is `rest_transition:` plus that id. A promise Orion makes in their answer opens a promise act as usual. The answer opens no "will she reply" act, because she is about to shut a machine down.

**No time limit:** once a machine has gone quiet, its rest ends only when its heartbeats return or a wake times out. A machine left off for a week stays `resting` for a week. The pill shows it.

**Deploy order:** orion-equilibrium-service and orion-durable-runs first (an old one drops the trace id from the record and the timeline row), then orion-cortex-orch and orion-cortex-exec on every lane (they load the verb), then orion-hub. Hub's page files change as soon as the primary checkout is pulled, so until Hub restarts the button works the old way and sends no message.

**Known gap:** something that publishes straight on the bus can still claim to be Juniper (issue #4359).

**Changed from the proposal**
- No durable run and no ledger act yet. The act is one short write, and there is nothing to grade until a machine is really powered off. Both belong to the power patch.
- The look back after a wake is a chat turn, not a metacog entry.
- Pressing Wake sends nothing by itself. With circe off nobody could answer.

## As built: Patch 1 (no power actions)

Marking a machine as resting turns nothing off. Patch 1 only makes the mesh read a silent, marked machine as "resting". Nothing is marked until someone presses the button in Hub, so nothing emits `resting` on deploy.

### Changes from the proposal
- **One record, no event channel.** Redis key `orion:mesh:rest_mode` (`orion/schemas/rest_mode.py`, `orion/rest_mode/`). It keeps its last transitions; orion-durable-runs copies them into `temporal_self_event`.
- **Statuses are `awake | resting | waking`.** No `entering`: that belongs to the power sequence in Patch 3.
- **No `ORION_REST_MODE_ENABLED` flag.** Deleting the key, or the Wake button, is the off switch.
- **The record cannot hide a live machine.** orion-equilibrium-service ends a rest when the machine's heartbeats keep coming. Unknown, unreadable or older than 60 s reads as awake.
- **The GPU pool is the main gate.** Work only a resting machine could do is refused as `shed:host_resting`. The `shed:` prefix already means "on purpose, not a failure" to its readers. Retryable holds keep their place in the queue.
- **The act ledger is the second gate.** An act closes `void` (no surprise, no miss, no hunger) when its producer said "nothing made" while circe rested, or when circe rested for at least half of the act's window. A short rest inside a day-long window excuses nothing. So `self-signal` closes stayed as they were.
- **Biometrics and field-digester** learn it through `NodeCatalog`, where a resting node is "expected offline".

### Deploy order
1. Readers of the now: orion-thought, orion-hub, orion-mind, orion-prediction. Then orion-durable-runs.
2. orion-mesh-guardian, orion-sql-writer, orion-cortex-exec, orion-signal-gateway. Then orion-equilibrium-service.
3. Readers of the pool state: orion-llm-gateway, orion-hub, orion-durable-runs, orion-sql-writer. Then orion-gpu-pool.
4. Any order: orion-biometrics, orion-substrate-runtime, orion-cortex-orch, orion-actions, orion-memory-consolidation, orion-graph-compression, orion-embodiment.

### What happened to each inventory row
The [impact inventory](2026-12-15-orion-rest-mode-impact-inventory.md) asks for a `resting` value in 64 types. Most of those types never see a rest now, because the work is refused or held before it starts. Adding a value nothing writes would be a keyword cathedral, so it was not added.

**Says "resting" itself**

| Where | What changed |
| --- | --- |
| orion-equilibrium-service | service status `resting`, `ok -> resting -> ok` transitions, left out of distress |
| orion-mesh-guardian | skips crash-loop, GPU-controller and refusal checks for a resting machine |
| orion-biometrics, orion-substrate-runtime, orion-substrate-organs, orion-field-digester | node is expected offline: no staleness, no availability concern, no page |
| orion-gpu-pool, orion-llm-gateway | role status `resting`, refusal `shed:host_resting`, no fault alert |
| orion-cortex-orch | no metacog note about a resting lane; a workflow the pool refused says "did not run: Orion is resting"; any other failure stays a failure |
| orion-prediction | turn bets void; joint surprise not told for a forecast that spans a shutdown or a wake (the `room` group still tells) |
| orion-durable-runs | self monitor leaves rest out; rest transitions enter temporal self |
| orion-sql-writer | act ledger void; pool state keeps the resting classes |
| orion-actions | daily jobs wait, spend no attempt, never "gave up" |
| orion-thought | no painting-gap or failed-streak alarm |
| orion-memory-consolidation | both retry loops wait |
| orion-graph-compression | nothing since 2026-12-23: it asks no model any more (issue #4650), so its tick runs through a rest |
| orion-embodiment | a start is refused `host_resting` (held); an intent is `denied`, like a frozen town |
| orion-hub | node cards, GPU pool panel, lane picker, chat text, curiosity tick, every outreach door; an urgent report still alarms and emails, and gives the rest as the reason |

**Covered by those gates, no edit needed:** orion-topic-foundry, orion-vision-council, orion-recall, orion-dream, orion-mind, orion-cortex-exec, orion-signal-gateway, orion-attention-runtime, orion-notify, the circe and hecate services themselves, Hub runtime activity.

**Not in Patch 1**

| Row | What you would still see in a rest |
| --- | --- |
| orion-durable-runs deadlines, and what reads them: intention desk, consult, session round-up, world-pulse reading | a long job whose deadline passes during a rest still ends `failed: workflow_deadline` |
| orion-harness-governor, orion-fcc, orion-agent-council, orion-cortex-gateway, cockpit hops, dream cycle, mind quality | the word "failed" on the screen or in the row; no alarm and no surprise follows |
| orion-social-room-bridge, Hub AI Town card, memory graph suggest, concept relations, bus stack diagnostic, AI Town MCP tools | "timeout" or "unreachable" |
| orion-bus-mirror rollup, orion-analytics, hourly energy rows | a gap in the numbers with no reason beside it |
| orion-juniper-affective-state readers (Hub affect, situational context, reachable bets) | "no recent reading" |

**No change wanted:** orion-state-service (its callers ask for the whole mesh, and athena answers), `nodes_absent` in the biometrics cluster row (a fact, not a verdict), orion-hardware-watch (a quiet sensor opens no incident; an open one closes as `sensor_lost`).
