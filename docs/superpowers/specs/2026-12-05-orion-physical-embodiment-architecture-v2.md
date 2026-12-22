# Orion physical embodiment architecture v2

- Date: 2026-12-05
- Status: PROPOSAL — architecture only; no runtime, schema, autonomy, memory, or economy changes are authorized by this document.
- Scope: physical embodiment using a Raspberry Pi, ELEGOO Uno R3, webcam, microphone, speaker, external Pi battery, existing RC control, Circe inference, Orion Vision Retina, Cortex, substrate grammar / act ledger, attention, Temporal Self, memory, prediction, Body Atlas, and Hub.
- Supersedes: the initial physical embodiment architecture discussion in the 2026-12-05 conversation. It does not supersede the AI Town embodiment design, Retro embodiment/experience-learning design, Temporal Self design, Body Economy design, substrate grammar / Prime designs, or the 2026-10-14 Live Body Map proposal. It composes with them.
- Revision note: clarifies Inner Sky vs Body Atlas vs Live Body Map vs Grammar Atlas; makes substrate grammar a first-class integration path; thins Phase 1 contracts and defers full Live Body Map revival past the first physical state spine. 2026-12-05 round-1 review (`fa040a13a284`) locks RC-without-Pi, organ name, body.inspect contract, action dedupe, act key, memory eligibility timing, E_STOP reset without Hub, and battery gating. Round-2 locks wiring diagram path, in-repo firmware/runtime homes, independent act outcome witness, ActVerb extension as Phase 4 blocker, semantic re-admission dedupe, Pi-store-loss behavior, salience/deploy-order/reads_now, embodiment.active pool priority, and battery `not_fitted`. Round-3 (final) locks single act actor `orion-body-runtime` for open+close, workspace binding via `ACT_ANSWERS_WORKSPACE_REFS`, measured horizon + censored mid-goal loss, now-mix corpus/threshold, `orion_readonly` grants + arc reader registrations, and E_STOP drive-only cut with lattice-visible settlement.

## 1. Purpose

Give Orion a physical body without creating a separate robot brain or a parallel organism architecture.

The physical robot is another embodiment of Orion. Its movement, perception, attention, energy use, decisions, and experiences must connect to the same cognitive and temporal substrate used by Orion's other activities — including the existing substrate grammar path (atoms, hops, acts, reducers, field), not a side channel that only PostgreSQL or Hub sees.

The system must support four operator-visible capabilities:

1. Orion can observe the physical environment and know the state and availability of their own body.
2. Orion can request and execute bounded movement goals through Cortex.
3. Juniper can take manual control using the existing RC path and, later, a Hub remote-control surface.
4. Orion can learn from human demonstrations and from the outcomes of their own actions.

The architecture must support a progression from safe observation, through RC teaching and individual Orion commands, to constrained autonomous exploration.

The first deliverable is not autonomous roaming. It is a body that Orion can reliably observe, control, stop, and remember.

## 2. Design principles

1. One Orion, multiple embodiments. Reuse shared action semantics, cognition, attention, Temporal Self, memory, and substrate grammar. Keep physical actuation separate from AI Town and Retro adapters.
2. Local safety, remote cognition. The Pi and Uno must keep the robot safe if Redis, Athena, Circe, Cortex, Hub, or an LLM is unavailable.
3. One motor-command authority at a time. Manual control, Orion control, and safety interlocks must never blend motor outputs accidentally.
4. Intention is not actuation. LLM prose is never a motor command. Only typed, authorized capability requests can reach the body runtime.
5. Observe the result, not just the request. Record requested commands, applied commands, sensor evidence, and outcomes separately.
6. Evidence before belief. Distinguish observed facts, interpretations, predictions, and later corrections.
7. Attention is a cognitive resource. Active movement should occupy sustained attention, while important changes can interrupt or redirect it. High-level attention must not be responsible for real-time motor safety.
8. Durable experience, bounded telemetry. Preserve meaningful action and episode history without turning PostgreSQL or episodic memory into a frame-by-frame sensor dump.
9. Join the existing grammar path. Meaningful body events and Orion-initiated physical acts emit through the existing grammar / act-ledger conventions (same pattern as biometrics and vision organ), then reduce into substrate / field where useful. Do not invent a parallel event ontology that bypasses grammar, reducers, and Grammar Atlas.
10. Reuse existing economics. Safety reflexes are not market bids. Committed activity receives appropriate resource priority; optional exploration and training remain schedulable.
11. Honest unknowns. Missing, stale, unreachable, or unmeasured state is never silently represented as zero, healthy, or available.

## 3. Existing repository primitives and their status

This design is grounded in the current repository. The following distinction between implemented code and proposals is load-bearing.

| Primitive | Current status | Physical embodiment use |
|---|---|---|
| orion/body_atlas | Implemented. Builds BodyAtlasV1 from declared and observed parts/flows, including hosts, camera streams, stores, processes, and organ groupings. | Extend the actual body representation with the Pi, Uno, physical sensors, actuators, and their placement/connectivity. |
| Live Body Map / BodyMapV1 | Design proposal in docs/superpowers/specs/2026-10-14-live-body-map-and-self-improvement-reading-design.md; proposed service and contracts were not found as implemented. | Later projection over live operational state (Pi/Uno/serial/sensors/motors plus existing node/GPU/route facts). Not a Phase 1 exit gate; do not block Pi/Uno safety on Body Map revival. |
| Inner Sky | Operator-facing lived-sky visualization concept (services as stars, grammar hops as pulses, Temporal Self “now” at center, experiences as comets). Not Body Atlas and not Live Body Map. No in-repo Inner Sky product surface found under that name; Hub already has Substrate/Grammar Atlas as the grammar-trace explorer. | Treat as a Hub visualization that can eventually render physical-body services, hops, and experiences once those sources exist. Do not implement Inner Sky as a substitute for Atlas, Body Map, or grammar. |
| Substrate grammar / act ledger | Implemented. GrammarEventV1 atoms/edges/hops/projections; ActV1 open/close ledger; sql-writer persistence; substrate reducers; Hub Grammar Atlas (`/substrate-atlas`, `/api/substrate/atlas`). | Emit meaningful physical-body grammar and acts here. Prefer the existing biometrics → grammar → substrate → field pattern for telemetry pressures. Orion-initiated movement goals close as acts with outcomes. |
| Cortex-Orch / Cortex-Exec | Implemented. Includes action/skill registry and capability bridge. | Expose physical-body inspection and semantic execution capabilities through the existing execution spine. |
| orion/embodiment/skills.py | Implemented shared skill vocabulary: traverse, engage, withdraw, acquire, enter, hold. | Keep these shared semantics. Add a physical adapter; do not put motor-specific commands into shared skills. |
| services/orion-embodiment | Implemented for AI Town. Its worker/resolver/client are Town-specific, including player coordinates and Convex actuation. | Preserve it. Do not turn its Town coordinate resolver into a physical robot driver. Grammar provenance already knows `orion-embodiment` for Town; physical body uses a distinct runtime/service identity. |
| Retro embodiment / experience learning | Existing design and implementation patterns: human interaction, skill-level action bets, outcome grading, demonstrations, and body-specific adapters. | Reuse the separation of shared skill semantics, body-specific action, action bets, and observed outcomes. |
| orion-attention-runtime | Implemented; polls field state at approximately two-second intervals and builds FieldAttentionFrameV1. | Extend existing field attention/competition to represent sustained physical activity and meaningful embodied interrupts. |
| Substrate/workspace attention | Implemented separately from field-attention selection. The two systems have known integration seams. | Do not create a third independent attention competition. Ensure physical targets can participate in the existing competition and broadcast path. A design spike is required before Phase 7. |
| AttentionSchemaV1 | Implemented shared observational/measurement projection. It is write-only as a measurement surface; it does not itself gate or route action. | Record embodied attention decisions, but do not mistake the schema for the attention controller. |
| Curiosity durable investigation | Implemented as a longer durable-run workflow; existing curiosity family is discretionary and can wait. | Retain for research and longer arcs. Do not use it as the motor's immediate control loop. |
| Urgent curiosity | Implemented for incident-oriented triggers (currently manual, heat, cooling). | Reuse admission/evidence patterns where useful, but do not overload incident urgency with ordinary exploration. |
| Temporal Self | Implemented shared now, chronicle, arcs, day records, and read-back surfaces. | Register physical embodiment as an experience-producing and now-reading organ. Inner Sky’s center “now” is this shared stream, not Live Body Map. |
| Physiology / Body Economy | Implemented: Body readings, appetite, Choice, tiered want families, prices, reservations, and Hub Body Economy surface. | Add physical battery and embodied-work costs without confusing battery reserve with household electricity cost. |
| Episode memory | Implemented durable episodic-memory and consolidation path, including episode_memory and correction/referent machinery. | Distill meaningful embodied episodes into first-person episodic memories with references to source evidence. |
| orion_worldview | Existing FalkorDB graph for priors and belief state. | Keep belief/prior semantics here. Do not turn it into a raw spatial event log. |
| Body Atlas graph input | Body Atlas already reads the live FalkorDB synaptic graph for observed bus publication/causal flows and identifies FalkorDB stores. | Reuse existing graph infrastructure and operational conventions; do not assume a new graph is required merely because FalkorDB is available. |
| orion-world-model | Contains generic and action-conditioned model approaches. The general fusion/Transformer path has not been demonstrated as a trained physical model; the action-conditioned path has Zelda-specific adaptation/training. | Add a physical-body feature/action adapter, train from physical episodes, and evaluate in shadow before any control use. |
| orion-prediction action bets | Implemented skill/situation/place action success estimation and settlement patterns. | Reuse for physical actions and compare model estimates with actual physical outcomes. |
| Orion Vision Retina | Implemented frame acquisition/pointer publication. | Add the robot camera as a Retina stream. Never substitute Vision Edge. |
| Orion Vision Host | Existing GPU visual inference path. | Process selected robot frames and return grounded visual observations. |
| Hub Vision live-frame UI | Implemented with a static live-camera mapping and explicit stream allowlist/cache. | Add the robot stream to the existing dropdown and frame cache. |
| Hub Body control surface | Not implemented as a physical-body control room. The existing Body Economy and Vision surfaces are separate. | Add a dedicated Orion Body space and a main-page entry point. Browser manual control is optional for the first release. |

### 3.1 Four different “body pictures” — do not collapse them

These are easy to conflate. They answer different questions.

| Surface | Question it answers | Status |
|---|---|---|
| Body Atlas (`orion/body_atlas`, `dig body`) | What parts exist, how they connect, which organs they form? Structural anatomy. | Implemented |
| Live Body Map (BodyMapV1 proposal) | What is reachable, fresh, owned, drifted, or degraded right now at the node/service/GPU/firmware layer? Operational projection with provenance. | Proposal only |
| Substrate Grammar / Grammar Atlas | What atoms, hops, projections, and acts just happened? Event truth for the lattice. | Implemented |
| Inner Sky | How does the lived organism look while experiences and hops move around the shared “now”? Operator visualization over services + grammar + Temporal Self (+ later Atlas/Body Map facts). | Concept / mock; not a substitute for the three above |

Body Atlas is the code-derived/observed structural anatomy: what parts exist, what services and stores connect, what runs where, and how parts group into organs. Its current model includes host, service/endpoint, sensor/camera, store, and process parts. It draws on declared catalog data and observed bus-mirror evidence. Hosts are deliberately not used as Louvain organ glue.

Live Body Map is a proposed dynamic operational projection. The October design joins expected node/catalog data, pool discovery, biometrics, actual model-server launch/runtime facts, routes, and durable workload. It reports source timestamps, freshness, unknowns, and configuration/runtime drift.

Inner Sky is not a second Atlas and not Live Body Map. Its natural feeds are Temporal Self now, grammar hops/acts, live service presence, and experience streams. Body Atlas and Live Body Map can annotate what those stars and faults mean; they are not replaced by the sky view.

The physical extension needs:

- Atlas: the Pi, Uno, camera, motor driver, sensors, services, data stores, and their relationships as structural parts.
- Thin live state first (`PhysicalBodyStateV1`): whether the physical body is reachable, powered, connected, healthy, fresh, owned, available, or degraded right now.
- Live Body Map later: fold that physical state into the broader organism operational projection when Body Map is revived.
- Grammar: acts and atoms so substrate / field / Grammar Atlas / Inner Sky can see the body without a private side channel.

Do not make a second static YAML the authority for runtime state. Configuration remains an expectation/input; observed state and provenance must remain distinguishable.

### 3.2 AI Town and Retro are precedents, not the physical runtime

AI Town demonstrates semantic intention -> resolver -> one actuator worker -> perception/outcome closure. Its implementation is tied to Town coordinates and Convex. The physical embodiment should follow the single-actuator-owner pattern but use a new hardware adapter and serial protocol.

Retro demonstrates that the same abstract skill can be mapped to a different body, and that human demonstrations, action bets, and outcome grading can improve over time. Physical embodiment should reuse these learning concepts without importing game-frame timing or game-specific controls.

## 4. Physical system topology

### 4.1 Hardware known from the current plan

- Raspberry Pi strapped to an ELEGOO Uno R3.
- Pi-to-Uno connection over serial.
- Webcam attached to the Pi.
- Microphone and speaker attached to the Pi.
- Pi powered by an external battery.
- Existing RC motor control is already established.
- Exact Pi model, motor driver, chassis/motor arrangement, sensor inventory, RC electrical interface, and battery telemetry hardware remain to be confirmed.

Do not assume encoders, IMU, range sensors, wheel odometry, motor-current measurement, or a particular motor driver until the actual hardware is inventoried.

The Pi battery and drivetrain power arrangement must be documented explicitly. Do not assume they share a rail or battery. Electrical isolation, common-ground requirements, voltage levels, motor-driver ratings, and safe shutdown behavior must be verified against the selected hardware.

### 4.2 Runtime placement

Create a physical-body runtime on the Raspberry Pi, provisionally named orion-body-runtime.

Its responsibilities:
- Serial connection and protocol management for the Uno.
- Body-control mode and ownership state.
- Local safety supervisor and command expiry.
- Translation from authorized semantic movement goals into bounded chassis commands.
- Collection and timestamping of physical telemetry.
- Camera/audio device coordination.
- Local persistent outbox for event delivery when the network is unavailable.
- Health reporting and operator-control lease management.
- Emission of typed body events toward Athena (SQL + grammar), never direct motor authority from remote LLMs.

The Pi is a physical endpoint, not a second cognitive center. It may run deterministic control and bounded local signal processing. It does not own Orion's identity, long-form reasoning, prior formation, world-model training, or substrate reducer ownership.

**Locked homes (review round 2):** Both live in this repository so static gates can see them:
- Uno firmware: `firmware/orion-body-uno/` (new; do not overload `firmware/athena-cabinet-nano` or `firmware/pan-1-office-nano`).
- Pi runtime: `services/orion-body-runtime/` (new service tree with tests and a CI workflow).
Phase 2 exit requires at least compile/flash or unit coverage under `tests/` / `.github/workflows` that references those paths. Grammar producer registration for `orion-body-runtime` is mandatory when acts/atoms ship (catalog + `acts.py` provenance branch) so `orion:grammar:event` producer honesty scans can see the body. Out-of-tree firmware/runtime that the repo cannot see is not allowed for the grammar path this spec relies on.

The Uno owns deterministic electrical control:
- Motor-driver outputs.
- Direction/speed application.
- Firmware command validation and acknowledgement.
- Hardware watchdog.
- Available sensor sampling and limit/interlock handling.
- Immediate motor disable/neutral behavior on timeout or firmware fault.

The Uno does not interpret goals such as “explore the room.” It receives short-lived, typed, bounded actuator commands from the Pi.

### 4.3 Serial and safety contract

Use USB serial where supported. Direct UART GPIO wiring requires level conversion because Pi GPIO is 3.3 V and Uno logic is 5 V. Electrical details must be verified for the selected Pi/Uno revision and wiring.

Define a versioned serial protocol with at least:
- Protocol version and message type.
- Monotonic sequence number.
- Unique command ID.
- Issuing owner/controller identifier.
- Bounded payload.
- Command expiry or maximum execution duration.
- Acknowledgement/result code.
- Firmware boot/session identifier.
- Fault and watchdog state in telemetry.

Distinguish command received, command accepted, command applied, and action completed. A serial write is not proof that a motor command was executed.

Fail-safe behavior:
- Expired command -> neutral/stop.
- Pi heartbeat loss -> Uno watchdog neutral/stop.
- Serial disconnect or malformed command -> neutral/stop.
- Firmware reset -> neutral/stop until a valid control session is established.
- Emergency stop -> motor drive disabled independently of LLM, Redis, Hub, and Cortex.
- Sensor data stale or invalid -> the affected autonomous action is inhibited or reduced to a safe state.
- Network loss -> no new remote/autonomous mission is admitted; local safety and an already bounded low-risk stop/hold remain available.

A physical emergency-stop circuit must interrupt motor drive independently of software. Firmware checks are additional protection, not a substitute.

## 5. Control modes and arbitration

Represent control ownership as an explicit state machine. Do not implement it as loosely coordinated Boolean flags.

Initial modes:

| Mode | Command owner | Description |
|---|---|---|
| SAFE_IDLE | None | Motors neutral; observe and report. |
| RC_CONTROL | Physical RC | Existing RC path controls motors. |
| RC_TEACH | Physical RC or explicitly selected human manual source | Human controls; body records a demonstration. |
| HUB_MANUAL | Hub operator lease | Browser/manual commands control the robot under a short-lived lease. Optional for first release. |
| ORION_COMMAND | Orion via Cortex | One authorized, bounded movement goal at a time. |
| ORION_AUTONOMOUS | Orion via Cortex and embodied activity loop | Orion can choose subsequent goals within configured constraints. |
| E_STOP | Hardware safety | Drive disabled pending an explicit reset procedure. |

Precedence:
1. Hardware emergency stop and hard electrical interlocks.
2. Firmware safety/watchdog constraints.
3. Physical RC takeover.
4. Hub operator manual lease (when enabled).
5. Authorized Orion command/autonomous lease.
6. SAFE_IDLE.

There is one active motor owner. Manual takeover revokes Orion's lease and cancels or safely suspends the active goal. Do not blend joystick and autonomous velocity outputs.

The existing physical RC path must remain usable if the Pi, bus, or network is down. It must not be routed through Cortex.

**Locked (review round 1 + 2):** RC reaches the motors without the Pi. Today’s wiring is **UNVERIFIED in-repo** (no ELEGOO/chassis/RC receiver record in markdown, yaml, or Python). Phase 0 must measure the live rails and commit a wiring/rail diagram at `docs/hardware/orion-body-wiring.md` naming: which board arbitrates RC, whether the Uno/RC receiver share the Pi’s USB/5 V feed, and which supplies survive Pi power loss. The locked electrical requirement is: RC receiver + motor-drive path remain powered and usable when the Pi is unpowered. If measurement shows the Uno is only USB-powered from the Pi (so Pi loss kills Uno/RC), Phase 0 redesigns that rail before Phase 2 may claim the §5 guarantee. The Pi may *observe* RC mode and applied outputs when alive; it must not be the sole electrical path for RC.

HUB_MANUAL, when shipped, must use an expiring lease. On lease loss, stale input, browser disconnect, or heartbeat timeout, the body transitions to a safe neutral/stop state. The browser does not bypass the same safety limits as Orion. First release may ship observe + RC + Orion command without browser driving.

RC_TEACH records what the human commanded and what the Uno actually applied. The system must not infer the applied movement from joystick intent alone.

Orion cannot self-authorize a change into a less restricted control mode. Human mode changes, autonomous enablement, and E_STOP reset remain operator-controlled.

**Locked (review round 1):** E_STOP clear must work without Hub/browser. Prefer a physical E_STOP latch/button with an explicit local reset procedure; if the chassis also supports an RC-local clear under documented conditions, Phase 0 records that. Until Hub manual control ships, an E_STOP’d body must not be stranded waiting on a browser lease. Reset remains a human operator action (not Orion self-clear).

## 6. Shared action semantics and Cortex integration

### 6.1 Shared skills

Keep the existing shared vocabulary in orion/embodiment/skills.py:
- traverse
- engage
- withdraw
- acquire
- enter
- hold

These names describe semantic actions, not motor instructions. Each embodiment adapter supplies its own realization.

Initial physical skill support should be conservative:
- traverse: bounded movement toward a goal or through a defined region.
- withdraw: bounded movement away from a specified region/object when the state estimate supports it.
- hold: stop or maintain a stationary state.
- acquire/engage/enter only become available when the physical hardware and task semantics actually support them.

Do not advertise manipulation or object handling when the chassis has no manipulator.

### 6.2 Physical adapter and contracts

Add a physical embodiment adapter alongside the AI Town and Retro mappings. It maps the shared skill and a body-specific goal into a safe, bounded movement plan.

Phase 1 contract minimum (names provisional; final names must be checked against existing schema conventions and registries):
- PhysicalBodyStateV1
- PhysicalBodyActionRequestV1
- PhysicalBodyCommandV1
- PhysicalBodyOutcomeV1

Add later when the matching phase needs them:
- PhysicalBodyCapabilityV1
- PhysicalBodyDemonstrationV1
- EmbodiedEpisodeEventV1

Required common metadata:
- body_id (initially orion-body)
- event/action/episode ID
- correlation ID and, where applicable, parent act/run ID
- source/controller and control mode
- generated/observed/occurred timestamps
- schema version
- evidence/artifact references
- confidence and measurement provenance where applicable

Semantic request data can include:
- skill
- goal/target reference
- current state reference
- permitted speed/effort envelope
- deadline/timeout
- stop conditions
- expected outcome or prediction reference

The physical command is a separate lower-level contract containing bounded velocity/direction/duration or the actual motor-controller operation. It is never accepted directly from an LLM response.

The outcome distinguishes:
- accepted/rejected
- started/applied
- completed
- interrupted/manual takeover
- stopped by safety
- failed/timeout/unknown

Unknown outcome is not success.

### 6.3 Cortex path

Physical actions must use the existing Cortex execution spine and capability selection.

Proposed capabilities:
- body.inspect: return current physical body state, capabilities, and ownership.
- embodiment.observe: request a targeted observation or perception refresh.
- embodiment.execute_goal: request a semantic, bounded movement goal.
- embodiment.stop: request a controlled stop.

The final verb/skill IDs should follow the existing skill registry and capability-bridge naming rules. Mode management, RC takeover, browser control leases, and E_STOP reset are operator controls, not general Orion capabilities.

Cortex-Orch chooses and orchestrates. Cortex-Exec invokes the typed capability. The Pi runtime is the only software actuator owner. The Uno applies bounded commands and reports telemetry.

No direct motor-command path from Prime, Qwen, Hub chat, Vision Host, or the world model is permitted.

### 6.4 Model responsibilities

- Circe Qwen3.5-9B fast/metacog lanes: low-latency interpretation, compact action-candidate evaluation, and embodied inspection support. Do not call an LLM for every motor-control tick.
- orion-unified-chat / Prime: identity-level choices, deliberate opinions, and decisions that require Orion's fuller voice. Spoken conversation continues through Hub's existing STT/TTS path.
- Cortex: capability selection, authorization, orchestration, and typed execution.
- Pi: deterministic runtime, ownership, safety, sensor collection, and command translation.
- Uno: real-time actuator and watchdog behavior.
- Vision Retina/Host: visual acquisition and selected visual interpretation.
- Prediction/world-model: forecasts and action consequence estimates; neither directly actuates.
- Substrate grammar / reducers: record and fold meaningful body events into lattice state; never own motor timing.

## 7. Body Atlas, live state, Live Body Map, and Cortex self-knowledge

### 7.1 Extend Body Atlas

Extend the implemented Body Atlas rather than creating an independent robot inventory.

Represent at least:
- Pi host/device.
- Uno controller and its firmware identity.
- Webcam sensor stream.
- Microphone and speaker/audio endpoints.
- Motor driver and each known actuator channel.
- Available physical sensors.
- orion-body-runtime service/process.
- Serial connection as a typed relationship with evidence.
- Physical power sources/rails where measured and known.
- Related PostgreSQL stores, Redis keys, Retina/Vision services, and grammar/reducer processes that consume body events.

The current Atlas uses known part kinds including host, camera/sensor, service/endpoint, store, and process. Decide through a focused schema change whether motors, microcontrollers, and power sources need new PartV1 kinds or can be accurately represented as typed hardware facts/relations. Do not force unlike parts into a misleading category.

The topology must retain provenance: declared configuration, observed runtime placement, live connectivity, and human-confirmed hardware facts are different evidence classes.

### 7.2 Thin live physical state first; revive Live Body Map later

Immediate need: `PhysicalBodyStateV1` (and Hub/Cortex readers of it) with provenance, observed_at, and explicit unknown/stale/offline handling for:
- Pi reachability, uptime, battery/power status.
- Uno reachability, firmware version, boot/session ID.
- Serial link status, last acknowledgement, round-trip latency, last telemetry age.
- Current mode and owner.
- Motor driver enabled/fault state.
- Sensor availability and freshness.
- Camera stream freshness and last successfully retrievable frame.
- Active action/mission and current goal reference.
- Physical battery readings and their measurement source.
- Current safety interlocks and reason for inhibition.

A missing serial heartbeat is not “motors unavailable” without evidence; a powered but unreachable Pi is distinct from an expected-offline device.

**Locked reader/writer contract (review round 1):**

- Writer: `orion-body-runtime` on the Pi publishes `PhysicalBodyStateV1` (bus/SQL path TBD in Phase 1 registry work). Athena never invents body liveness from silence alone.
- Cadence: publish on every meaningful mode/fault/ownership change; otherwise a heartbeat at about 1 Hz while a mission or RC_TEACH is active, and at least every 5 s while SAFE_IDLE and reachable. After loss of Pi, Athena marks fields stale/unreachable from last `observed_at` + freshness policy — it does not zero them.
- `body.inspect` returns typed `PhysicalBodyStateV1` (plus compact capability summary when CapabilityV1 exists), not free text. Each component leaf carries at least: `availability` ∈ {`observed`, `unknown`, `stale`, `unreachable`, `expected_offline`, `inhibited`}, `observed_at`, `source`, and optional `reason`. Distinctions that must be representable as fields, not prose: powered-but-unreachable vs expected-offline vs stale-but-last-healthy vs inhibited-by-safety.
- Hub Body presence and Cortex `body.inspect` share that schema. Brief lines for prompts are projections of the typed fields.

Later, when Live Body Map is revived from the October design:
- docs/superpowers/specs/2026-10-14-live-body-map-and-self-improvement-reading-design.md
- proposed orion/schemas/body_map.py and BodyMapV1
- proposed orion:body_map:state and drift events
- proposed introspection/body-map brief and Hub Body panel

fold the physical fields into that organism-wide operational projection. Body Map remains a state projection, not the action/event ledger. PostgreSQL holds history; grammar holds lattice events; the live map shows the latest grounded operational state.

Do not block Phase 2 Pi/Uno safety work on Body Map service revival.

### 7.3 Cortex and introspection hooks

Cortex must be able to inspect the structural Atlas and the current physical body state, but they answer different questions:
- Atlas: what parts exist and how they connect.
- PhysicalBodyState / later Body Map: what is available and happening now.
- Embodied world representation: what Orion believes exists outside the body.
- Grammar / act ledger: what was attempted and how it closed.

Add a compact body brief to the existing introspection/situation context when relevant. Avoid injecting a full Atlas or raw telemetry into every prompt. Include stale/unavailable indicators and source timestamps.

## 8. Perception, audio, and Hub camera integration

### 8.1 Vision

Use Orion Vision Retina. Never use Vision Edge for the robot camera path.

Add a Retina stream with stable ID orion-body. Extend:
- Retina stream configuration and deployment.
- Hub VisionFrameCache stream allowlist.
- Hub live-frame mapping in services/orion-hub/static/js/vision-live-frame.js.
- Existing latest-frame and image routes, with a retrievable image source.
- Vision Host task dispatch and result association.

Retina publishes frame pointers, not a promise that GPU inference happened. Add an attention/event-driven frame-to-task bridge:
- low-cost acquisition can continue at a modest configured cadence;
- request visual inference when there is a meaningful state change, active goal requirement, novelty candidate, inspection, or operator request;
- avoid a GPU call for every frame;
- preserve frame IDs, timestamps, image references, and task correlation.

Resolve frame storage reachability. A Pi-local image_path is not automatically readable by Athena/Circe/Hub. Use an explicit upload/content-addressed artifact path or a shared, controlled mount. Do not publish inaccessible local paths as if they were globally retrievable.

Perception outputs must distinguish detections/classifications from identity claims, spatial estimates, and inferred object descriptions. Confidence and evidence references must survive downstream use.

### 8.2 Audio

Pi owns the physical microphone and speaker devices. Keep conversational STT/TTS and identity-level turn processing on the existing Hub / orion-unified-chat path.

Initial implementation can use the current explicit interaction path (for example, operator-triggered capture/push-to-talk if that is what the hardware/UI supports). Wake-word detection is a later addition. Do not block embodiment on “Hey Orion,” and do not invent a second conversation pipeline.

Speech and movement are separate capabilities. Orion can speak without moving and move without narrating each motor action.

The explore-and-talk session is `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md`. It uses this Hub path. It does not add a second conversation path or a wake word. A slow turn can take five minutes, so the next spoken line waits until the reply has been heard, then five minutes of quiet. The clock does not start a motor.

## 9. Attention: movement is an attended activity

Attention is a separate cognitive subsystem, but physical embodiment must participate in it.

### 9.1 Reuse the existing attention architecture

Relevant implementations:
- services/orion-attention-runtime
- orion/attention/field_attention/
- orion/substrate/attention*
- orion/schemas/field_attention_frame.py
- orion/schemas/attention_schema.py
- services/orion-cortex-exec attention publication hooks

The attention runtime currently builds field-attention frames from field state on an approximately two-second poll. The substrate/workspace competition is a separate mechanism. The September attention-surface design documented that field attention, substrate attention, reverie, and curiosity have not always shared one coherent selection path.

Do not create another independent “robot attention engine.” Add physical targets to the existing selection/competition path, using the existing target identity and provenance conventions. Ensure the field selector and workspace competition can actually refer to the same target; an attention-schema row alone does not solve that integration.

AttentionSchemaV1 remains a measurement projection. It is useful for recording what won and why; it does not route commands, gate motor actions, or replace the live competition.

Before Phase 7, run a short design spike that names the exact field/workspace bridge and target IDs against the live catalog. Open decision #9 stays blocking for curiosity-while-moving, not for Phase 2 safety.

### 9.2 Sustained and interrupt-driven attention

A physical mission creates a sustained attention subject. Example conceptual target: world:embodiment, with a mission/action reference. The exact node/target IDs must be designed against the existing field catalog; this document does not declare them already implemented.

While traversing, Orion should retain attention to:
- active movement/goal;
- progress and deviation;
- visual/sensor changes relevant to the path;
- safety and obstruction signals;
- whether the original intention remains valid.

Interrupt candidates include:
- local hazard or safety stop;
- physical RC takeover;
- unexpected obstacle or movement prediction error;
- a salient novel object;
- a changed goal or failed navigation assumption;
- sensor, battery, serial, or motor fault.

Persistence and novelty must compete. An interesting but non-urgent object should not automatically erase an active navigation goal. A safety event or human takeover has higher authority than cognitive attention.

### 9.3 Two timescales

- Local control/safety: Pi/Uno deterministic loops at rates appropriate to the hardware. No dependence on the two-second attention poll, LLM latency, Redis, Cortex, or grammar persistence.
- Cognitive attention: existing field/workspace selection identifies what Orion should think about, inspect, or reconsider. It may receive immediate event-triggered wakes, but it is not the motor watchdog.

## 10. Embodied curiosity: a low-latency situated path

The existing durable curiosity investigation is designed for longer research, with checkpointing, admission, and deferrable work. It should remain the path for sustained reading, hypothesis development, and longer investigations.

Ordinary physical exploration needs a faster, interruptible activity path. It should belong to the Curiosity organ and use existing prior/evidence conventions, but it must not wait behind a multi-minute investigation or hold an expensive agent-lane lease while the robot is simply driving.

### 10.1 Proposed activity sequence

1. NOTICE: vision/observation produces a novelty or interest candidate with a frame/evidence reference.
2. ATTEND: attention decides whether this candidate should interrupt, queue behind, or be ignored relative to the current activity.
3. APPROACH: Orion chooses a semantic traverse goal. Cortex authorizes it. An act opens. Pi/Uno execute locally bounded movement while the higher-level graph yields/checkpoints.
4. HOLD: body reaches the target or an interruption requires a safe stop. The actuator runtime reports actual state, not just target arrival.
5. INSPECT: request selected Retina/Vision Host processing and, as needed, fast Qwen/Cortex interpretation. Do not invoke every expensive analyzer by default.
6. UPDATE: preserve observation facts and uncertainty; form or revise a prior in orion_worldview only when the evidence warrants it.
7. PLAN: decide whether to inspect further, approach another viewpoint, withdraw, resume the prior mission, or close the episode.
8. CONSOLIDATE: close the embodied episode and the act; make it eligible for episodic-memory distillation. A longer research question can enter the existing durable curiosity path.

These are activity phases, not a new permanent curiosity category taxonomy. Define typed states and transition reasons; keep the existing curiosity selection/reason vocabulary process-owned.

### 10.2 Yielding the graph while moving

When movement starts:
- checkpoint or persist the high-level embodied activity state;
- release any GPU lease not needed for a bounded in-motion decision;
- do not keep a long-running durable curiosity worker or LLM call alive merely to supervise low-level motor updates;
- let the Pi perform the accepted bounded movement and local safety loop;
- emit progress, interruption, and outcome events (SQL + grammar as appropriate).

The higher-level graph resumes when an observation, stop, arrival, interruption, or timeout requires cognition.

The fast/metacog lane can support compact decisions at meaningful boundaries. It must not become a 10–50 Hz motor controller.

The active mission and its attention subject survive yields/restarts. Duplicate requests must not replay a completed physical action.

**Locked dedupe (review round 1 + 2):**
- Dedupe key: stable `action_id` issued when Cortex admits the semantic goal (before Pi execution). `correlation_id` alone is not sufficient (one investigation may contain many actions).
- Owner: the Pi `orion-body-runtime` is the execution authority that refuses to re-drive motors for an `action_id` already completed, voided, or safely stopped. Cortex should also avoid re-submitting a completed `action_id`, but Pi enforcement is mandatory because graph resume/outbox replay can bypass cognitive intent.
- Window: retain completed/voided `action_id`s for at least 24 h on the Pi (and durably in PostgreSQL). After the window, a *new* `action_id` is required for any similar movement; never reuse an old id to mean a new motion.
- Re-admission: a fresh `action_id` for the same physical goal must not silently create a second completed act. Within the window, Cortex and Pi also refuse a new admission for the same `(body_id, episode_id, skill, goal_ref)` unless an explicit operator `force_new` (or a new episode) is set. Lexical `action_id` uniqueness alone is not enough after Cortex restart.
- Pi local-store loss (SD corruption / reflash): when network is up, Pi consults PostgreSQL as authority before admitting ORION_COMMAND/AUTONOMOUS motion. When network is down and local dedupe state is empty/unknown, refuse Orion-initiated motion (RC and E_STOP still work) until sync or operator clear — do not “go ahead” after a blank store.

### 10.3 Safety and consent boundary

Embodied curiosity cannot authorize unsafe movement merely because a candidate is interesting. It is subject to the same control lease, environment constraints, battery reserve, operator mode, and local safety supervisor as every other Orion action. Juniper's manual takeover always interrupts it.

## 11. Substrate grammar integration

Physical embodiment must join the existing grammar path. Cabinet sensing already shows the pattern: biometrics → grammar atoms → substrate reducer → field-digester. Vision organ likewise emits grammar that a dedicated reducer folds. Physical body should follow that organism path rather than inventing a private robot telemetry bus that only Hub reads.

### 11.1 What goes through grammar

Emit grammar for meaningful, lattice-visible facts — not every Uno PWM tick.

Candidates:
- mode/ownership changes and RC/Hub takeover;
- E_STOP and safety interlock transitions;
- serial loss/recovery and firmware session changes;
- battery reserve warnings and charging transitions;
- motor/sensor faults that change availability;
- camera/audio availability transitions that change perception readiness;
- Orion-initiated physical acts: `act_opened` before execution and `act_closed` with outcome after settlement;
- compact projection traces when a body-state reducer publishes a substrate projection.

Do not emit grammar for every motor sample or every Retina frame. High-frequency samples stay local/SQL time-series until a meaningful transition or act boundary.

### 11.2 Acts vs Town embodiment

`orion/grammar/acts.py` already has provenance support for `orion-embodiment` (AI Town). Physical body runtime must use a distinct source service / actor identity (provisionally `orion-body-runtime`) so Town and physical acts do not share one opaque actor. Registering that producer requires the usual `acts.py` provenance branch + `orion:grammar:event` producer catalog update.

Act verbs must stay inside the closed ActVerb vocabulary or go through an explicit vocabulary-extension review. Shared embodiment skills (traverse/hold/…) are Cortex/skill-layer names; grammar acts use the ledger’s verb set and carry body skill/goal references in act metadata or linked SQL rows — do not silently overload ActVerb without registry work.

**Locked act key (review round 1 + 2):** For an Orion-initiated physical act, `build_act(..., key=...)` uses the stable `action_id` (same id the Pi dedupes on). Live ledger behavior is `ON CONFLICT (act_id) DO UPDATE … WHERE grammar_acts.opened_at IS NULL` (`orion/grammar/act_ledger.py`) — that guard blocks outbox *replay* of an already-opened act; it does not by itself block a *re-admission* with a new `action_id` (see dedupe locks above). Do not use a per-emission random key. `event_id` may still be unique per emission (`act_opened:{act_id}:{nonce}`); uniqueness of the *event row* must not fork the *act*.

**Locked single actor for open+close (review round 3):** `stable_act_id` hashes `actor|verb|key` (`orion/grammar/acts.py`). The **same** actor string is used for both `act_opened` and `act_closed`: **`orion-body-runtime`**. `services/orion-body-runtime` is the component that calls `build_act` for the open (after Cortex has admitted the goal and issued `action_id`) and emits the matching close event carrying that same `act_id`. Cortex does **not** open physical acts under a Cortex/hub actor. sql-writer may *resolve* the outcome (preferred `motor_applied` / `body_outcome_observed` path) but must close **by the existing `act_id`**, never by re-`build_act` under a different actor. A Cortex-open / body-close actor split is a Phase 4 blocker — it orphans the open.

**Locked workspace binding (review round 3):** Effect posteriors key `(dispatch_kind="act:<verb>", target_id=actor, signal_id)`. Workspace loop stamping only runs for actors in `ACT_ANSWERS_WORKSPACE_REFS` (`orion/grammar/act_ledger.py` — today only `hub.chat_reply` → `world:chat` and `hub.retro_commentary` → `world:play`). Movement must not be deliberately unbound: the Phase 4 vocabulary-extension review **must** add `orion-body-runtime` to `ACT_ANSWERS_WORKSPACE_REFS` with the body/mission world-target ref(s) named by the attention bridge (candidate `world:body`; exact id locked with open decision #9 / Phase 7 spike). Until that map entry lands, do not ship attended-movement claims that cannot stamp a workspace winner.

**Locked ActVerb / posterior (review round 2):** `ActVerb` is closed and has no motion verb today (`sense/look/recall/infer/predict/say/ask/wait/make/maintain/regulate/play`). Effect posteriors key by `act:<verb>` via `act_dispatch_kind`. Closing a traverse as `make` or `maintain` would pool physical outcomes with writing/upkeep. Phase 4 is blocked on an explicit vocabulary-extension review that adds a physical motion verb (candidate name `traverse`, matching the shared skill) and keeps physical posteriors separable (at least by actor, and by skill where the shared skill is body-specific). Do not ship Phase 4 grammar acts for movement before that lands.

**Locked ActSignal / independent witness (review round 2):** Existing `ActSignal` values are `juniper_replied`, `artifact_produced`, `juniper_answered`, `promise_kept`, `output_used`. `artifact_produced` is producer-reported on close; `juniper_replied` / `juniper_answered` are deliberately resolver-graded so producers cannot self-report success. Producer-only close for movement would contradict “observe the result, not just the request.” Phase 4 is blocked on either:
1. a new ActSignal (candidate `motor_applied` / `body_outcome_observed`) resolved by sql-writer from Uno applied-command + telemetry rows (preferred), or
2. an explicit SHADOW rule: physical acts must not update `substrate_action_effect_posterior` / prediction learning until that resolver exists.
Stating (2) as a silent default without (1) is not enough for Phase 4 exit of “settled acts.”

**Locked horizon / mid-goal loss (review round 3):** `build_act` requires `horizon_sec` and a stated basis (house pattern: `JUNIPER_REPLY_BASIS` — median, n, measurement date, P(≤horizon)). `resolve_due_acts` closes producer-reported signals past horizon at 0 as `expired`, while some resolver/void paths are `not_graded`. For physical motion acts:
- Horizon and basis are **Phase 4 blockers**: ship a measured basis (median time from open to resolver-settled close over a labeled mission sample, with n and date) before graded posterior updates are enabled. A provisional numeric horizon may gate *expiry polling* only under SHADOW (no posterior write).
- Body lost power mid-goal (E_STOP latch that strands the drive, Pi off, outbox lost before ack): close as **censored / `not_graded`**, never as graded 0 `expired`. Dead battery / reflash / cut power must not write false zeros into the movement posterior.

### 11.3 Reducers and field

If physical telemetry needs field channels (battery pressure, serial-staleness, motor-fault, body-mission-active), add a dedicated substrate reducer lane with its own cursor, following vision-organ / biometrics precedents. Do not overload unrelated node channels.

Field presence then lets attention and Inner Sky see the body without reading Pi outbox tables directly.

### 11.4 Grammar Atlas and Inner Sky

Hub Substrate/Grammar Atlas remains the trace explorer for atoms, dimensions, and provenance.

Inner Sky, if built, should consume:
- Temporal Self now (center);
- grammar hops/acts (pulses / experience comets);
- live service presence (outer stars);
- optional Atlas / PhysicalBodyState / Body Map annotations for what a silent or troubled star means.

Inner Sky must not become a third write path. It is a read visualization over sources of truth that already exist.

## 12. World representation and FalkorDB

Orion needs a representation of the world outside their body. Keep this separate from the body anatomy and from existing prior/belief semantics.

Potential sources:
- camera observations and Vision Host outputs;
- odometry/localization and physical sensors, only where those sensors exist;
- action and navigation outcomes;
- RC demonstrations and human-confirmed labels;
- repeated observation of places/objects over time.

A graph component in FalkorDB is worth evaluating, but this spec does not authorize a new graph until the existing graph inventory, naming, memory integration, retention, and reader/writer boundaries are reviewed.

The responsibilities should remain:
- PostgreSQL: authoritative observations, action/episode events, event provenance, and replayable history.
- Substrate grammar: lattice-visible transitions and acts.
- FalkorDB embodied-world graph (candidate): derived spatial/semantic entities and relationships, all backed by PostgreSQL evidence references.
- orion_worldview: beliefs/priors and confidence revisions, not a replacement spatial event store.
- Body Atlas: Orion's own anatomy and service/hardware circulation, not the external world model.

Candidate external-world graph concepts:
- places/regions;
- objects and object hypotheses;
- spatial relationships such as near, inside, adjacent_to, or observed_at;
- routes/waypoints and traversability, if localization supports them;
- observations and visits as references to evidence;
- associations formed across multiple episodes.

Do not persist a precise map or navigation graph unless the robot has sensors/localization adequate to support it. With a webcam alone, use explicitly uncertain visual scene/landmark associations rather than pretending to have metric SLAM.

The first implementation may use PostgreSQL-backed observations plus existing worldview priors. FalkorDB should be added only when graph traversal or relation queries provide a demonstrated benefit.

## 13. Prediction and world-model learning

Reuse the existing action-bet and action-conditioned transition approach.

### 13.1 Action bets

Use orion-prediction's existing skill/situation/place action success estimates as an initial baseline:
- quote candidate actions;
- record the selected action and its quoted estimate;
- settle from observed physical outcome;
- retain the evidence window and sample basis.

Keep physical-body situation/place evidence body-specific. Skill-level pooling may be considered only where the shared skill actually means the same thing across embodiments.

### 13.2 Action-conditioned transition model

The generic world-model service includes an MLP fusion encoder/causal Transformer path, but that must not be treated as a trained physical model. The action-conditioned transition MLP is a more direct starting point, although its existing adaptation/training path is Zelda-specific.

Add a physical-body feature adapter and action representation. Only include measurements actually available:
- available motion/odometry readings;
- heading/orientation if measured;
- obstacle distance if measured;
- motor speed/current/fault if available;
- battery voltage/current/energy if measured;
- visual scene/landmark features with frame references;
- localization and sensor confidence;
- action skill, bounded target, duration, speed profile, and constraints.

Predict observable outcomes, such as displacement/heading change where measured, goal progress, obstruction, motor stall, collision/contact signal, action completion, duration, and Wh consumption where measurable.

Train from before/action/after episodes and RC demonstrations. Keep demonstration command, applied actuator output, and resulting state distinct.

Promotion:
1. Collect data and establish a non-neural baseline.
2. Train a physical transition model offline.
3. Evaluate on temporally held-out physical episodes.
4. Run predictions in shadow beside the baseline.
5. Report calibration, failure cases, and performance by skill/situation.
6. Only then consider giving the model influence over candidate ranking.
7. Do not allow direct actuation or unsupervised online policy updates from a newly trained checkpoint.

## 14. Human demonstration and learning mode

RC_TEACH makes existing human RC control a supervised embodied-data source.

For each demonstration episode, record:
- pre-action observation and its evidence references;
- active control source and mode;
- human controller inputs, if accessible;
- actual motor commands accepted/applied by the Uno;
- available sensor readings during movement;
- post-action state and observations;
- interruption/fault/safety events;
- a human outcome label only when one is actually supplied.

Orion may infer likely intent/skill, but that inference must be labeled as inferred, not as human-authored truth.

Initial learning is observational/offline. Do not change motor policy online while Juniper is driving. Later replay and evaluation may produce skill-specific priors or model updates under review.

## 15. PostgreSQL and durable event history

PostgreSQL is the authoritative history for physical action and embodied episodes. A Redis Pub/Sub message alone is not durable. Grammar events are the lattice-visible companion path; both may reference the same episode/action IDs.

### 15.1 Initial relational records

Proposed first-class records:

1. embodied_action_episode — one row per completed or explicitly voided action/demonstration. Include:
   - episode/action ID, body ID, correlation ID, parent act/run ID;
   - skill and goal reference;
   - control mode and actual controller;
   - source/target state references;
   - requested semantic action;
   - applied low-level command summary;
   - outcome and reason;
   - prediction reference/model version;
   - started/completed/observed timestamps;
   - evidence/artifact references and provenance.

2. embodied_body_event — append-oriented operational events:
   - mode/ownership changes;
   - RC/Hub takeover and lease expiry;
   - E_STOP and safety interlocks;
   - Pi/Uno boot and firmware changes;
   - serial loss/recovery and command acknowledgements;
   - motor/sensor faults;
   - battery reserve warnings and charging transitions;
   - camera/audio availability and meaningful device health transitions.

High-frequency telemetry may use bounded sampling or a separate time-series relation after actual rates and volume are measured. Do not put video bytes into PostgreSQL. Store frame pointers, content hashes, and artifact URIs.

**Locked grants + readers (review round 3):** Every new embodied migration (`embodied_action_episode`, `embodied_body_event`, PhysicalBodyState / related tables) **must** close with the house `GRANT SELECT … TO orion_readonly` block (same pattern as `services/orion-sql-db/manual_migration_prediction_v1.sql` and the other ~250 migrations). `dig body` / Body Atlas must read those tables (or explicit Atlas projections fed from them) — rows Orion cannot SELECT are not remembered experience. Phase 4 must also land Temporal Self arc/day reader registrations so embodied kinds are not “in now and nowhere else”:
- `embodied_episode` → `PROCESS_KINDS` (arc kind provisional name `embodiment`);
- `embodied_action` → `CONTEXT_KINDS` (bindable to the episode arc);
- `embodied_observation` → `CONTEXT_KINDS` and `AVAILABLE_AT_KINDS` when write-lag can trail occurrence;
- `embodied_body_event` → `CONTEXT_KINDS` and `_DAY_CONTEXT_KINDS` so unbound faults/takeovers still land in the day record;
- chat-recall / episode-memory adapters that already consume process/context kinds must include these source kinds (or an explicit bridge) before Phase 4 exit.

### 15.2 Delivery and idempotency

- Define typed events and registered bus channels.
- Persist through the existing SQL-writer single-writer path with explicit route/model registration and migrations.
- Use unique event IDs and idempotent inserts.
- Pi maintains a small durable local outbox and retries until a durable acknowledgement is received.
- Redis Pub/Sub loss must not silently erase physical experience.
- Keep event timestamps from the source device and store receive/persist timestamps separately.
- Unknown telemetry remains unknown; do not fabricate 0 values.
- Grammar emission for the same transition must be idempotent with respect to act_id / event_id so outbox replay does not open duplicate acts.

### 15.3 Correlation

One embodied investigation can contain multiple actions and observations. Preserve:
- episode_id across the larger experience;
- action_id per movement/inspection act;
- correlation_id for cross-service joins;
- parent_act_id/parent_run_id where an existing act/run initiated it;
- frame/evidence IDs for observations;
- prediction ID and model version for evaluation;
- grammar act_id / trace_id where an act was opened.

## 16. Temporal Self: mandatory shared-now integration

Physical embodiment is an experience-producing organ. It must join the existing Temporal Self integration contract.

**Locked organ identity (review round 1):** Do **not** join the existing `body` organ in `config/integration/organs.yaml`. That organ is the cabinet reflex body (`body_binding`, `gpu_wait`, `arousal_transition`; `self_regulate.shed`; `exempt_read` as a sensor/economy reflex). The robot is a new organ named `physical_body`. It owns the embodied_* temporal source kinds below and participates in now/salience under that name. Cabinet reflex sources stay on `body`. Mixing them would corrupt both regulation and lived physical experience ranking.

**Locked salience / now caps / deploy order (review round 2):**
- `build_now` shows at most 12 items, at most 2 per organ; salience comes only from a real `MAGNITUDE_RULES` entry (missing rule raises at load; no rule → salience NULL, never 0).
- First-release magnitude intent: `embodied_action` and `embodied_episode` get an explicit duration/outcome rule added with the adapters (new rule name TBD; do not overload unrelated rules); `embodied_observation` may be NULL; `embodied_body_event` gets a severity-like rule for faults/takeovers. Naming a rule that is not in `MAGNITUDE_RULES` is forbidden.
- Phase 4 exit includes a before/after now-mix check using already-reported `dropped_by_organ_cap` / `dropped_by_total_cap` (cheap).
- Athena-side organs.yaml + Temporal Self source adapters must deploy before the Pi is allowed to emit `embodied_*` kinds (feature flag / schema gate on the Athena write path). If the Pi emits a kind Athena cannot parse: reject or dead-letter with a durable ack the Pi can see — never a silent row that never reaches Orion's now.
- Ordering mirrors the `retro_look` consumer-first pattern: readers before first live emission.

**Locked now-mix corpus / failure threshold (review round 3):** Before enabling Pi emission of `embodied_*` kinds, run an offline before/after on **replayed real now candidate frames** (not only live-after-deploy): at least the last **7 days** of stored now-build inputs, or **≥1000** frames if the 7-day store is thinner. Inject `physical_body` candidates at the intended first-release cadence/magnitude rules (`build_now` seats every organ before any gets a second — `orion/temporal_self/now.py`). **Failure** (Phase 4 exit blocked) if either: (a) seated-item share for hub/chat or curiosity-bearing organs drops by **>15% relative** vs the before baseline, or (b) `dropped_by_organ_cap` for those organs rises by **>10 absolute per 100 frames**. A check that only looks live after deploy, or that has no numeric fail bar, does not pass.

**Locked `reads_now` (review round 2):** `scripts/check_integration_seam.py` requires a repo-path `reads_now` module (or `exempt_read`). `physical_body.reads_now` is a **Cortex-side** module in this repo (provisional: `orion/embodiment/physical_now.py`, invoked from Cortex before high-level physical goals). It is not the Pi control loop. The Pi must not wait on Temporal Self. If the Pi drops off mid-mission after Cortex opened a now-read, close that read through the interrupted/abandoned mission path (uncited/abandoned — same family as interrupted arcs); do not leave an open read that still expects cites from a box that is offline.

The organ must:
- emit meaningful physical experiences through the temporal event source contract;
- read the current Temporal Self now before high-level actions and record what it used (Cortex-side `reads_now`);
- register as `physical_body` with ownership of its source kinds and readers in config/integration/organs.yaml;
- use the existing chronicle, arcs, citations, and day readers rather than creating a second physical timeline.

Source kinds owned by `physical_body` (final registry names may prefix consistently, but ownership does not move to `body`):
- embodied_action (one meaningful physical action/outcome);
- embodied_episode (a larger exploration/inspection episode);
- embodied_observation (only observations that materially change context or belief);
- embodied_body_event (fault, takeover, or mode event only when it changes the lived context).

Do not reuse action_outcome for physical motor results: the existing adapter is for substrate action-claim outcomes (prediction organ). Do not send every motor tick or frame into Temporal Self.

Event adapters must define occurrence time, availability time, source table/ref, subject, episode/action references, and privacy/evidence handling. A memory episode is available when it is actually distilled/stored, even if its occurred_at refers to an earlier experience; preserve both times.

Chronicle arcs should represent coherent bounded activity (for example, an embodied investigation) with meaningful start, continuation, interruption, resume, and close semantics. Long-lived open arcs need explicit stale/abandonment closure, like other Temporal Self arcs.

The Pi/Uno control loop must never wait on Temporal Self. It writes through the asynchronous/event path; Cortex and cognitive readers use bounded recent now context.

## 17. Episodic and semantic memory

The action log is not autobiographical memory. Use the existing episode-memory and consolidation machinery.

Four distinct levels:

1. Sensor evidence: frames, sensor samples, and visual artifacts with timestamps/provenance. Not automatically a memory.
2. Action experience: requested/applied action, expectation, observed consequence, and outcome.
3. Embodied episode: coherent first-person experience such as noticing, approaching, inspecting, learning, and deciding what to do next.
4. Semantic/prior update: a fact or hypothesis that generalizes beyond the episode, with evidence links and confidence.

**Locked memory timing (review round 1):** Once Phase 4 has closed episode/action rows plus Temporal Self adapters for `physical_body`, those embodied episodes are immediately eligible for the *existing* episode-memory consolidation path (same machinery other organs use). Phase 8 does not gate first autobiographical entry; Phase 8 adds distillation/salience policy tuning, world-graph evaluation, constrained autonomy, and optional Inner Sky. Preserve links to the episode, actions, observations, grammar acts, and graph/prior updates.

A memory should distinguish:
- what Orion directly observed;
- what Orion inferred at the time;
- what Orion expected;
- what later evidence confirmed or corrected;
- what remains uncertain.

Do not distill every joystick movement or camera frame. The episode boundary and salience policy should decide what merits autobiographical memory.

Use existing memory correction, referent, supersession, and confirmation conventions. A later correction should amend the current account without erasing the historical fact that Orion once held a mistaken interpretation.

## 18. Body Economy and physical energy

Use existing physiology and family-tier mechanisms. Do not invent a second allocator.

### 18.1 Priority classes

| Work | Proposed treatment | Reason |
|---|---|---|
| Uno watchdog, E_STOP, firmware interlocks, local RC signal handling | Outside GPU economy; non-deferrable local safety | Must not wait for resource admission or cognition. |
| Essential camera acquisition and minimal body telemetry | Tier 0 candidate, aligned with existing perception semantics | Basic observation and self-state must remain available. |
| Active committed movement mission and the minimum fast cognitive support needed to complete/reassess it | Tier 1 candidate | A mission already accepted should not be casually displaced by optional background work. |
| Optional additional visual analysis, exploration proposal, and non-urgent inspection | Tier 2 candidate unless part of an active Tier 1 mission | Discretionary and schedulable. |
| Offline world-model training, replay, batch analysis | Tier 2 | Can wait for available resources. |

Tier assignments are proposals requiring Juniper's sign-off in config/physiology/families.yaml. Do not make a whole family Tier 0 merely because one part of its work is important. Separate essential acquisition from expensive optional analysis if the current family is too broad.

A new `embodiment.active` family is required for committed physical-mission cognitive support. **Locked (review round 2):** tier alone does not protect queue order — `config/physiology/families.yaml` states for `durable.session_roundup` that “the pool queue orders by priority, then age, and ignores tier.” Therefore `embodiment.active` must carry both `tier: 1` and an explicit `priority:` value that the pool actually honors (not tier-only). Exact priority label is Juniper sign-off in families.yaml; without `priority:`, §18.1’s “mission not casually displaced” claim is false. Optional exploration/learning uses a distinct Tier 2 family. Lane assignments must use actual keys from config/gpu_pool.yaml and measured Circe role availability; do not hardcode a presumed lane.

The Pi/Uno safety and movement execution may consume no GPU lane. Economy charging should apply to the cognitive/compute work and measured physical energy, not invent a GPU cost for local firmware.

### 18.2 Mobile battery

The current physiology energy constraint represents Orion's household/monthly electricity economics. A mobile battery is a different physical reserve and must not be silently merged into monthly dollars.

Add a distinct physical battery reading/constraint, with:
- state of charge;
- voltage and current;
- instantaneous watts;
- accumulated Wh;
- charging state;
- estimate uncertainty/source;
- observed_at and freshness;
- estimated remaining operating time only when a defensible load model exists.

Distinguish:
- hard reserve / low-voltage cutoff: local hardware protection, not a price or model opinion;
- operational reserve: enough energy to stop safely and return/finish a bounded mission, enforced by the body runtime;
- soft economic reserve: a *separate* constraint from household kWh. The body runtime may refuse optional exploration when projected Wh would breach soft reserve. Separately, once measured Wh exists, a Body Economy *reading* may expose mobile-battery cost so Tier 2 wants can see a price — it must not be merged into the monthly household electricity constraint.

**Locked battery fitting / gating (review round 1 + 2):**
- Extend leaf availability with `not_fitted` (telemetry hardware not installed — distinct from `unknown`/`stale`/`unreachable`).
- Phase 0 must either (a) fit voltage/current sensing and record parts/cost in `docs/hardware/orion-body-wiring.md`, or (b) record `not_fitted` plus an explicit Juniper config allowance for whether optional exploration may run without battery telemetry (default: **false**).
- When fitted: gating still requires fresh SoC (or calibrated voltage→SoC), `observed_at` inside freshness, known source, and operational-reserve threshold. Missing/stale/unknown (fitted but bad) inhibits optional exploration.
- When `not_fitted` and Juniper has not allowed exploration-without-battery: optional exploration (Phase 7 situated curiosity) stays blocked — honest, not silent. Observe / RC / bounded Orion command phases may still proceed.
- §18.3 Wh learning waits on fitted sensing; same Phase 0 decision covers both inhibit and Wh paths.

**Allowance 2026-12-11 07:47 UTC (Juniper, working session, not `chat_history_log`):** "override the battery stuff because we dont have a way to measure it ever." This car will never have a battery meter. `not_fitted` stays. The blocked-exploration bullet above is overridden: optional exploration may be designed and built with no battery reading. Do not estimate watt-hours from motor speed (§18.3 still forbids that). Soft-reserve and Wh learning are dropped, not deferred. Unattended drive stays locked. Recorded in `docs/hardware/orion-body-wiring.md` §7 and `docs/superpowers/specs/2026-12-11-body-car-phase7-attention-spike.md`.

### 18.3 Cost learning

Measure voltage/current and integrate Wh where the hardware allows. Do not estimate actual battery energy from commanded motor speed alone. Associate measured energy with actions/episodes and, over time, learn movement-cost estimates by surface/load/behavior where evidence supports them. Where grammar ActCost is used for Orion-initiated acts, keep physical Wh as measured evidence linked to the act, not a fabricated GPU cost.

## 19. Hub: Orion Body control room

Add a dedicated Orion Body surface in Hub and a prominent, easy-to-reach entry from the main landing page. Final visual design is intentionally open.

The page should have four operational areas:

1. Presence: live Orion Body camera, mode/owner, current activity/goal, battery/power, connection and sensor health.
2. Control: physical RC ownership indicator, optional Hub manual control, explicit mode/lease acquisition, safe stop, and clearly visible E_STOP state.
3. Activity: current mission/attention target, progress, active inspection, recent interruptions, and action/episode history.
4. Observability: Pi/Uno firmware, serial link/ack latency, motor state/faults, telemetry freshness, Retina frame status, inference latency, persistence/outbox health, and recent grammar act/trace references.

Do not turn the page into an unbounded debug dashboard. The first view should answer: is the body connected, who controls it, what is it doing, and can it stop?

Hub remote control, when enabled, must:
- require an authenticated operator session using existing Hub security conventions;
- acquire an expiring manual-control lease;
- require fresh input and stop on disconnect/timeout;
- show when physical RC has precedence;
- never bypass local firmware safety or E_STOP;
- log operator acquisition, commands, takeover, and release.

First release may omit browser driving and still ship a useful Body page for presence, RC ownership, stop state, and history.

### 19.1 Existing Vision dropdown

The existing live-camera mapping is in services/orion-hub/static/js/vision-live-frame.js. The VisionFrameCache has an explicit stream-ID allowlist configured in Hub. Add orion-body as a stream there and to the dropdown, reusing the existing live/stale badge, latest-frame routes, and image retrieval logic.

The camera remains available in the existing Vision panel. The Orion Body page may also embed the same stream, but it should not create a second camera acquisition path.

### 19.2 Inner Sky relationship

If/when Inner Sky is implemented as a Hub surface, physical embodiment should appear there as:
- body-runtime / Retina / related services among the outer stars;
- grammar hops for body events and closed acts;
- Temporal Self experiences for meaningful embodied episodes;
- trouble markers fed by PhysicalBodyState / later Body Map freshness and faults.

Do not require Inner Sky to ship before Phase 2–4. Do not treat Inner Sky as the implementation of Live Body Map or Body Atlas.

## 20. End-to-end data and control flow

### 20.1 Orion-initiated movement

1. Retina/sensors supply timestamped observations.
2. The attention system decides whether physical activity or a novel observation is relevant.
3. Cortex reads the relevant PhysicalBodyState/Body Map and Temporal Self now.
4. Cortex selects a shared skill and submits a typed semantic goal; an act opens on the grammar ledger.
5. Body runtime checks mode ownership, mission lease, state freshness, constraints, and local safety envelope.
6. Pi translates the goal into bounded serial commands.
7. Uno validates/applies the command and returns acknowledgements/telemetry.
8. Body runtime compares actual state with the requested goal and emits outcome/event records (SQL + grammar close).
9. Prediction is settled; Temporal Self receives meaningful event references; PostgreSQL persists the action and episode.
10. If appropriate, the embodied curiosity activity resumes inspection/planning or closes the episode.
11. Memory consolidation may later distill a first-person episode and semantic/prior changes.

### 20.2 Human RC demonstration

1. Human takes physical RC ownership.
2. Body runtime/Uno reports RC mode and revokes Orion movement ownership; grammar records the mode transition if it is lattice-visible.
3. RC_TEACH records the demonstration start and available controller input.
4. Uno telemetry records what was actually applied; sensors/Retina record before/during/after evidence.
5. Demonstration closes with measured outcome; human label is optional and explicitly attributed.
6. Experience becomes eligible for offline training/evaluation and action-bet updates.
7. No live motor policy changes occur during the demonstration.

### 20.3 Manual takeover

1. RC or Hub operator input takes precedence.
2. Active Orion command is revoked/interrupted; the open act closes interrupted/manual.
3. Pi/Uno transition to the human owner's command path only after safe arbitration.
4. An interruption outcome and Temporal Self event are written.
5. The cognitive graph may resume or abandon from a checkpoint; it does not replay the interrupted motor action.
6. When the human releases control, the body returns to SAFE_IDLE unless an operator explicitly admits a new Orion mode.

## 21. Rollout plan and acceptance gates

Build in dependency order. Parallel work is acceptable only after the contracts and ownership model are agreed.

### Phase 0 — Preflight and hardware truth

Inventory Pi model/OS, Uno revision/firmware, motor driver, chassis, RC signal path, motor supply, Pi battery, sensors, emergency-stop wiring, serial device, and camera/audio device access. Capture wiring and power diagrams. Do not design around assumed sensors.

Must verify and document:
- RC reaches motors with Pi powered off (locked requirement in §5), including whether Uno/RC share Pi USB/5 V.
- E_STOP engage and local clear without Hub/browser (physical latch and/or documented RC-local clear).
- Whether Pi and drivetrain share a battery/rail.
- Battery telemetry: fitted (parts/cost) or `not_fitted` + Juniper allowance.
- Commit `docs/hardware/orion-body-wiring.md` with the measured rail/RC/E_STOP diagram.
- **E_STOP bookkeeping (review round 3):** the interlock must cut **drive** and leave the Pi (+ outbox path) powered whenever the chassis allows, so an active Orion goal can still emit `embodied_body_event`, publish state, and settle the open act. If a design must also drop Pi power, Phase 0 must prove the outbox survives the cut (hold-up / flush-before-cut) **or** document that Athena marks unreachable and the act settles as censored/`not_graded` on recovery — not a silent orphan and not a graded 0. Record the chosen path in `docs/hardware/orion-body-wiring.md`.

Exit: verified hardware inventory and approved electrical/safety design, including the Pi-independent RC path, Hub-independent E_STOP clear, drive-vs-Pi cut semantics, committed wiring doc, and battery fit-or-allowance decision.

### Phase 1 — Thin contracts and Atlas hooks

- Define PhysicalBodyStateV1, ActionRequestV1, CommandV1, OutcomeV1.
- Decide Body Atlas representation for MCU, motor drivers, actuators, battery, sensors, and serial connection (kinds vs typed facts).
- Define body identity and control mode/owner contracts.
- Specify serial protocol and local outbox.
- Sketch grammar emission boundaries and distinct source-service identity for `services/orion-body-runtime` (in-repo); act `key` = stable `action_id`.
- Plan `physical_body` organ registration (not the existing `body` organ), Cortex-side `reads_now` module path, and salience rules (or explicit NULL kinds).
- Specify `PhysicalBodyStateV1` leaf availability enum including `not_fitted` and `body.inspect` return shape (§7.2).
- Open ActVerb + ActSignal extension drafts (motion verb; resolver-graded motor outcome) as Phase 4 blockers — do not invent them silently in Phase 1 code.

Exit: diagrams, minimal schemas, state machine, and tests describe one command owner and explicit unknown/stale/`not_fitted` handling. No LLM movement yet. Live Body Map revival is explicitly not required here.

### Phase 2 — Pi/Uno runtime and safety

- Implement `services/orion-body-runtime` and `firmware/orion-body-uno` in this repo with CI references.
- Implement versioned serial transport; Uno acknowledgement, watchdog, command expiry, fault reporting, and safe stop.
- Preserve independent physical RC takeover per committed wiring doc.
- Implement E_STOP circuit and operator reset flow.
- Add local durable outbox and connectivity recovery; empty dedupe store + no network ⇒ refuse Orion motion.
- Publish PhysicalBodyState with honest freshness including `not_fitted` when applicable.

Exit: disconnected network/LLM/Redis does not prevent local stop or physical RC control; stale/replayed commands cannot cause motion; serial reconnect does not replay old motion; firmware/runtime paths are visible to CI.

**Status 2026-12-08 (after PR #4683 merged):** firmware v2 flashed on Hermes; the runtime publishes live and the Hub reads it. Proven live: session open, an attended nudge end to end (accepted -> applied -> completed on the Hub), unplug detection with a new session on replug, and stale/unreachable after the runtime stops (issue #4682). Still open: replay refusal live, unplug mid-drive, and the E_STOP circuit (issue #4449), so Phase 0 is not exited. Phase 3 and Phase 4 build specs: `2026-12-08-body-car-phase3-perception-spec.md`, `2026-12-08-body-car-phase4-experience-spec.md`.

### Phase 3 — Perception and live self-state

- Add Orion Retina stream orion-body and Hub dropdown/cache support.
- Resolve retrievable image storage across Pi/Athena/Circe.
- Expose PhysicalBodyState to Hub Body presence and Cortex body.inspect.
- Add an event-driven selected-frame Vision Host path.
- Add audio device path through Hub STT/TTS.
- Optionally begin Live Body Map revival as a separate track once PhysicalBodyState exists to fold in.

Exit: Orion and Juniper can see the current body stream with honest freshness, inspect body status, and distinguish unavailable from stale/unknown.

### Phase 4 — Durable action experience + grammar

- Implement PostgreSQL action/episode and body-event records.
- Wire bus schema/registry/channels and SQL-writer routes/models/migrations.
- Implement idempotent persistence and local outbox reconciliation.
- Land ActVerb + ActSignal extensions (or SHADOW-with-no-posterior-learning is insufficient for exit).
- Emit lattice-visible body transitions and Orion physical acts through grammar / act ledger (`key` = `action_id`; replay and semantic re-admission guards as locked).
- Register `physical_body` in organs.yaml (with `reads_now` + salience rules) and Temporal Self adapters; deploy Athena readers before enabling Pi emission.
- Register `orion-body-runtime` in the grammar producer catalog.
- Closed embodied episodes become eligible for the existing consolidation path (Phase 8 does not gate first eligibility).
- Now-mix before/after check via `dropped_by_organ_cap` / `dropped_by_total_cap`.
- `embodiment.active` family with `tier: 1` and explicit `priority:` (Juniper sign-off).

Exit: one RC demonstration and one bounded Orion action can be reconstructed from SQL, with command intent, applied Uno output, resolver-witnessed outcome, state, evidence, timestamps, and matching grammar act close; Temporal Self can surface embodied_* under `physical_body`; movement posteriors do not pool with unrelated `make`/`maintain` cells.

### Phase 5 — RC_TEACH and action prediction

- Implement demonstration episodes.
- Reuse action bets and outcome settlement.
- Build a first physical movement baseline.
- Train physical transition model offline and evaluate held-out episodes.

Exit: human demonstrations can be retrieved and compared; model predictions can be scored without controlling the robot.

### Phase 6 — Cortex command mode

- Add Cortex capability/skill adapter.
- Execute one bounded semantic goal at a time with act open/close.
- Add PhysicalBodyState/Body Map and Temporal Self context to relevant decisions.
- Add attention target and action outcome feedback.

Exit: Orion can request a bounded movement, the hardware executes/acknowledges it, Orion observes the result, and all records settle correctly. RC takeover always works.

### Phase 7 — Embodied attention and situated curiosity

- Complete the field/workspace attention bridge spike.
- Add physical activity to the existing attention competition.
- Add sustained mission attention and interrupt handling.
- Implement the fast NOTICE -> ATTEND -> APPROACH -> HOLD -> INSPECT -> UPDATE -> PLAN activity.
- Yield long-running graphs and GPU holds while the robot performs local movement.
- Resume cognition at meaningful boundaries; preserve checkpoint/idempotency.

Exit: a low-risk exploration can be carried through without per-motor-tick LLM calls, without losing the larger episode, and without ignoring operator takeover or safety events.

### Phase 8 — Distillation policy, world graph, constrained autonomy, optional Inner Sky

- Tune evidence-grounded episode distillation / salience (first eligibility already opened in Phase 4).
- Evaluate a separate embodied-world FalkorDB graph only if query needs justify it.
- Connect semantic/prior revisions to episode evidence.
- Add low-risk constrained autonomous sequences.
- Evaluate world-model influence only after shadow success and calibration.
- Optionally render body services/hops/experiences in Inner Sky once its Hub surface exists.

Exit: Orion can complete a constrained investigation, retain a corrected episodic account, reuse learned knowledge, and explain the evidence behind it.

## 22. Required tests and failure scenarios

At minimum, tests must cover:

### Hardware/control
- command expiry;
- stale/replayed sequence;
- duplicate command ID;
- serial disconnect mid-command;
- Pi heartbeat loss;
- Uno reboot;
- motor-driver fault;
- RC takeover during Orion motion;
- Hub lease expiry/disconnect (when HUB_MANUAL is enabled);
- E_STOP at every control mode;
- E_STOP during an active Orion goal still yields `embodied_body_event` plus a settled act (resolver close or censored/`not_graded` — never a silent orphan or false graded 0);
- low/stale/unknown battery;
- unavailable/stale sensor;
- mode transition during an active goal;
- safe stop and no automatic motion restart after recovery.

### Event persistence and grammar
- SQL-writer unavailable while Pi continues safely;
- outbox replay after reconnect;
- duplicate event delivery;
- event ordering and source/receive timestamps;
- partial episode interrupted by restart;
- no completed action replay after graph resume;
- PostgreSQL row links back to frame and action evidence;
- Orion-initiated action opens and closes exactly one grammar act;
- outbox replay does not duplicate act_opened;
- mode/fault transitions that are marked lattice-visible appear in grammar / Grammar Atlas.

### Cognition/attention
- active goal remains attended while moving;
- non-urgent novelty does not automatically discard the mission;
- safety/RC interrupts override cognitive attention;
- attention service outage does not affect motor safety;
- graph yields and releases GPU resources while moving;
- inspection resumes from the correct episode/action checkpoint.

### Memory/learning
- observation, inference, prediction, and later correction remain distinct;
- only closed/salient experiences are distilled;
- memory cites source episode/evidence;
- model training excludes invalid/incomplete episodes according to explicit rules;
- held-out evaluation does not leak demonstration episodes.

### UI
- live versus stale camera state;
- visible controller ownership;
- remote-control lease timeout (when enabled);
- RC precedence;
- E_STOP visibility;
- no motion caused by stale/replayed browser input;
- Body page does not require Inner Sky to function.

## 23. Open decisions (must not be silently guessed)

1. Exact Pi model, OS, storage, device access, and whether the body runtime should run directly on the host or in a container.
2. Exact chassis, motor driver, motor count/type, motor supply, and electrical isolation.
3. Confirm which board arbitrates RC and document the Pi-independent electrical path (RC-without-Pi is locked; this item is wiring truth only).
4. Exact E_STOP hardware and the documented Hub-independent clear procedure (clear-without-Hub is locked; this item is the Phase 0 schematic).
5. Available encoders, IMU, range sensors, bump sensors, motor current/voltage telemetry, and battery telemetry hardware.
6. Whether camera frames are uploaded to Percept Store or exposed through a controlled shared artifact store.
7. Final schema names, bus channels, exact Cortex capability IDs, and grammar actor/source-service registration details for `orion-body-runtime` (identity name is provisional but must be distinct from Town).
8. Body Atlas part-kind extension versus typed hardware facts/relationships.
9. Exact attention target IDs and the bridge between field selection and substrate/workspace competition (blocking for Phase 7; spike earlier).
10. Which existing graph is sufficient for early world representation and whether a separate FalkorDB graph is justified.
11. Exact operational/soft reserve thresholds and Wh cost model once measurement hardware is known (gating rules and “unknown inhibits optional exploration” are locked; numeric thresholds are Phase 0/2).
12. Tier/family assignments and resource lane reservation for active embodied activity; Juniper's sign-off is required.
13. Hub remote-control authentication, lease behavior, and whether browser manual control is in the first release (default: omit from first release).
14. Wake-word implementation; explicitly not a Phase 0–2 dependency.
15. Whether/when Inner Sky is implemented as a Hub surface, and which read APIs it consumes; it must not become a write authority.
16. Which body transitions are lattice-visible grammar atoms versus SQL-only operational history, and whether a dedicated body substrate reducer is justified in Phase 4 or later.

## 24. Decisions this proposal recommends locking

- Build a separate Pi physical-body runtime; leave AI Town's orion-embodiment worker Town-specific.
- Keep the Uno deterministic and safety-focused.
- Retain existing physical RC operation and make takeover authoritative over Orion; RC must work with Pi down; Phase 0 commits `docs/hardware/orion-body-wiring.md`.
- E_STOP clear must work without Hub/browser (physical latch and/or documented RC-local clear).
- In-repo homes: `firmware/orion-body-uno/`, `services/orion-body-runtime/` with CI; grammar producer catalog must see the runtime.
- Route Orion actions through Cortex and one typed physical capability adapter.
- Extend Body Atlas; ship thin PhysicalBodyState before full Live Body Map revival.
- `body.inspect` returns typed `PhysicalBodyStateV1` with per-leaf availability/freshness including `not_fitted`; Pi runtime writes; heartbeat + on-change cadence.
- Register Temporal Self organ `physical_body` (do not overload cabinet `body`); Cortex-side `reads_now`; salience rules or explicit NULL; Athena adapters before Pi emission.
- Action dedupe: stable `action_id` + semantic `(body_id, episode_id, skill, goal_ref)` re-admission guard; empty Pi store without Postgres ⇒ refuse Orion motion.
- Grammar act `key` = `action_id`; ledger replay guard is `opened_at IS NULL`, not a blanket no-op.
- Phase 4 blockers: motion ActVerb + resolver-graded motor ActSignal (or no posterior learning until resolver exists).
- Phase 4 eligibility for existing episodic consolidation; Phase 8 tunes policy / autonomy / world graph — does not gate first memory entry.
- `embodiment.active` needs `tier: 1` and explicit pool `priority:` (tier alone is ignored by the queue).
- Mobile battery is a separate constraint from household kWh; `not_fitted` is distinct; optional exploration blocked until fitted sensing or Juniper allowance.
- Do not treat Inner Sky as Live Body Map or Body Atlas; Inner Sky is a visualization over Temporal Self + grammar (+ optional Atlas/Body Map annotations).
- Join substrate grammar / act ledger for lattice-visible body events and Orion-initiated physical acts; no parallel private event ontology.
- Extend existing attention/workspace competition; do not create a third attention engine.
- Add a low-latency embodied curiosity activity that yields long-running cognition while moving (after the attention bridge spike).
- Make Temporal Self read/write integration mandatory.
- Persist action and episode history in PostgreSQL with a local Pi outbox.
- Use existing episodic memory/consolidation for meaningful first-person experiences.
- Treat FalkorDB embodied-world graph as an evaluated extension, not an automatic new source of truth.
- Extend action bets and the action-conditioned world-model approach with physical-body data; shadow/evaluate before use.
- Treat hardware reflexes as non-deferrable local safety; propose Tier 1 for committed mission support and Tier 2 for optional exploration/training, subject to family config review.
- Add orion-body to the existing Hub camera dropdown and build a dedicated Orion Body control/observability surface; browser driving optional for first release.
- Phase 1 contracts are State / Request / Command / Outcome only; Capability, Demonstration, and Episode event schemas arrive with the phases that need them.

## 25. Source files and designs

Primary implementation references:
- orion/body_atlas/README.md
- orion/body_atlas/model.py
- orion/body_atlas/build.py
- orion/embodiment/skills.py
- orion/embodiment/arbiter.py
- orion/embodiment/resolver.py
- services/orion-embodiment/app/worker.py
- services/orion-cortex-exec/app/actions_skill_registry.py
- services/orion-cortex-exec/app/capability_bridge.py
- orion/schemas/grammar.py
- orion/grammar/acts.py
- orion/grammar/act_ledger.py
- orion/grammar/publish.py
- services/orion-hub/scripts/grammar_atlas_routes.py
- services/orion-hub/templates/substrate_atlas.html
- services/orion-biometrics/app/grammar_emit.py
- orion/substrate/biometrics_loop/grammar_extract.py
- services/orion-vision-frame-router/app/grammar_emit.py
- services/orion-attention-runtime/README.md
- services/orion-attention-runtime/app/worker.py
- orion/schemas/attention_schema.py
- orion/temporal_self/README.md
- orion/temporal_self/sources.py
- services/orion-durable-runs/app/temporal_self_chronicle.py
- config/integration/organs.yaml
- config/physiology/families.yaml
- orion/physiology/body.py
- orion/physiology/choice.py
- orion/memory/lived_memory.py
- services/orion-memory-consolidation/README.md
- orion/curiosity/README.md
- orion/curiosity/attention_schema.py
- services/orion-world-model/app/transition.py
- orion/embodiment/transition.py
- services/orion-world-model/scripts/train_transition.py
- services/orion-prediction/app/action_bets.py
- services/orion-vision-retina/README.md
- services/orion-hub/scripts/vision_frame_cache.py
- services/orion-hub/static/js/vision-live-frame.js

Primary designs:
- docs/superpowers/specs/2026-10-14-live-body-map-and-self-improvement-reading-design.md
- docs/superpowers/specs/2026-09-04-attention-schema-surface-design.md
- docs/superpowers/specs/2026-09-26-temporal-self-design.md
- docs/superpowers/specs/2026-10-23-organism-body-economy-design.md
- docs/superpowers/specs/2026-10-23-embodied-experience-learning-design.md
- docs/superpowers/specs/2026-07-07-orion-embodiment-cd-design.md
- docs/superpowers/specs/2026-09-28-urgent-curiosity-and-hardware-watch-design.md
- docs/superpowers/specs/2026-08-12-perception-frontier-design.md
- docs/superpowers/specs/2026-08-23-athena-cabinet-sensor-node-design.md
- docs/superpowers/specs/2026-10-29-orion-prime-design.md
- docs/superpowers/specs/2026-09-06-orion-cockpit-pov-design.md

---

This document is an architecture proposal. It does not authorize code changes to cognition, autonomy, attention, memory, economy, schemas, grammar, or hardware control. Each implementation phase should receive its own preflight, source verification, bounded change set, tests/evals, and operator review.
