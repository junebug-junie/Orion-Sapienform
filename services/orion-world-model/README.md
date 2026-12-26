# Orion World Model

GPU-backed world-model service: a small MLP fusion encoder + a Transformer
dynamics model, intended to run on host `circe`, sharing circe's 4th V100
32GB card via MPS with a separately-designed, out-of-scope Infinity 2B
diffusion service. This document is the follow-up to
`docs/superpowers/specs/2026-08-20-reverie-visual-chain-design.md` §3/§8,
which explicitly deferred "whatever 'world model' turns out to mean" as "a
new, 4th physical V100 32GB on Circe... separate, later, undefined" — this
patch is that later, undefined thing: service scaffolding, schema/channel
contract, and GPU scheduling. It is not the reverie visual chain itself and
does not touch `orion-vision-host` or `orion-diffusion-host` internals.

## Status: PARKED (2026-09-24) -- do not deploy

Parked by the walkway camera design,
`docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md` idea 10.
Nothing requests a prediction and nothing consumes one; every response says
`model_untrained=true`. An untrained transformer is not a world model -- a
histogram that is right about when the dog walks by is.

**First real training set.** The walkway camera produces the first data this
service could ever learn from, all timestamped, per camera, and graded against
what actually happened:

- **Sightings** -- `vision_individual_sighting` (one row per appearance of a
  clustered individual: time, zone, dwell, box), fed by
  `orion:vision:crops:sql-write` (`VisionCropObservationV1`) from
  orion-vision-window.
- **Expectations** -- `vision_percept_expectation` (`PerceptExpectationV1`:
  "this subject, this window, this confidence"), written by the rhythm loop in
  orion-sql-writer.
- **Verdicts** -- each expectation scored `met` / `missed` / `unscorable`, and
  `vision_events` rows `arrived_as_expected` / `expected_absent`.

**Contract kept.** `WorldModelTrajectoryStepV1`'s `temporal` and
`vision_embedding` feature groups stay as the shape the rhythm loop should
eventually emit, so a future trainer can read sightings without a schema
change.

**Unpark condition.** Only when it can be graded against the counting
(rhythm) model on the same held-out days and beats it. Until then: no
deploy, no new requester, no new consumer.

## Transition model: trained offline, not served (2026-10-27)

The service's `WorldModel` has no action input, so it cannot say what an action will do. `app/transition.py::TransitionModel` can.

**What it is.** A small MLP. Its inputs are body-level facts in the `orion/embodiment/skills.py` vocabulary: skill, direction, open sides, health, threats, items, cave and dungeon. For each move it predicts:
- whether the place changes;
- whether health is lost;
- whether an item is gained;
- whether the body dies;
- the move's duration.

Each game needs its own adapter. Zelda's adapter is `zelda_features` and `zelda_targets`.

**Training.** `scripts/train_transition.py` trains it on dojo rows (`services/orion-retro/evals/zelda_dojo.py`) and gates each prediction against a count baseline:
- rows are deduplicated;
- whole dojo workers are held out, and test rows come only from states that training never saw;
- the baseline is a Beta backoff, the same shape as orion-prediction's `action_beta_backoff`;
- the significance test is a bootstrap over (worker, room) clusters.

Run it in the service image, on CPU:

```bash
docker run --rm --cpus 4 -v "$PWD":/repo:ro -v <dojo out>:/dojo -w /repo --entrypoint python3   orion-world-model-world-model services/orion-world-model/scripts/train_transition.py   --data /dojo/<run> --out /dojo/<model>
```

Weights stay in `--out` and are never committed. `--publish <dojo>/models/transition.npz` also writes the numpy export (atomic replace). orion-prediction scores that file in its world-model shadow (see its README, "World-model shadow"): it stores the chance on every Zelda action bet and grades it against the served counts. It never chooses a move. `--keep 0.15` samples rows deterministically, so a multi-million-row dojo run trains in minutes.

**Fast weights: tried offline, failed (2026-12-25).** `evals/fast_weight_replay.py` let the last layer keep learning after every move. In rooms it had never seen, the live counts (`action_beta_backoff`) still predicted better. Result and reasons: `docs/superpowers/specs/2026-12-25-zelda-fast-weights-design.md`.

**Body car.** `--body car` trains the same model on the roaming car's stored segments. The adapter is `car_features`, `car_targets` and `car_side_free` in `orion/embodiment/transition.py` (feature version `car-body-v1`). A row is one trace sample with the motors on, as `orion/embodiment/roam/trace.py` cuts it.
- Inputs: left and right motor speed, mean speed, sample length, free floor ahead, and free floor to the left and right. The side values come from the last decision of the same roam, at most 10 s old. A side that is not known is 0 with a "not known" flag set. It is never guessed.
- Predictions: `moved` (the camera shifted more than `CAR_MOVED_SHIFT_PER_S` pixels per second), `stuck_soon` (found stuck within 2 s) and the shift per second.
- Gate: whole roams are held out. The baseline is the rate of each prediction per speed bin (32 motor units) on the training roams. The bootstrap is over held-out segments. Both predictions must pass, or the script writes no weights, says which one failed and exits 1.
- Too little data (no rows, or under `CAR_MIN_ROAMS`, `CAR_MIN_SAMPLES` or `CAR_MIN_TEST_CLUSTERS`): it prints the counts and the minimums, writes nothing and exits 0.

```bash
python services/orion-world-model/scripts/train_transition.py --body car --dsn <read-only DSN> --out <dir>
```

The DSN can also come from `DATABASE_URL`. The session is read-only; use the `orion_readonly` role. It needs `psycopg2`, which the service image does not have, so run it on a host venv with torch, or pass `--segments-json <file>` with `{"segments": [...], "decisions": [...]}`. Weights go to `<out>/transition_car.npz`; `CarTransitionWeights` loads them. Nothing serves them yet. The thresholds and minimums are UNVERIFIED: no real segment existed when they were set (2026-12-25).

## Status: untrained inference-capable scaffolding

**This service does a real forward pass through real, randomly-initialized
PyTorch weights. It does not fake output, and it is not a stub that skips
the model. But there is no training pipeline yet, so a prediction from this
service carries no learned signal.** `WorldModelPredictionPayload
.model_untrained` is always `true` in this patch, `GET /health` reports
`model_untrained: true`, and every prediction round-trips that flag over the
bus. Do not read a prediction from this service as a working next-state
estimate — read it only as proof that the encoder/dynamics/GPU-
scheduling/bus seam works end to end with real shapes.

## Assumptions (flagged explicitly, not silently decided)

Two things were not nailed down before context was lost to compaction on the
originating task. Both are stated here as assumptions, not specs:

- **Dynamics model size**: target was "~100-350M params." Concrete default
  chosen: a 12-layer, `d_model=1024` Transformer encoder, which measures at
  **154,661,376 parameters (~154.7M)** with the encoder included (see
  `tests/test_model_shapes.py::test_world_model_param_count_within_assumed_range`,
  which asserts the real, computed count stays within the stated 100-350M
  range using the service's actual default hyperparameters -- not a
  hardcoded/hand-waved number).
- **Feature group input dims**: `WM_DIM_BIOMETRICS`, `WM_DIM_AFFECT`,
  `WM_DIM_EXECUTION_CONTEXT`, `WM_DIM_MEMORY_POINTERS`, `WM_DIM_TEMPORAL`,
  `WM_DIM_VISION_EMBEDDING` in `.env_example` are placeholder defaults, not a
  spec of what any real upstream producer emits. An operator wiring a real
  feature producer must set these to match that producer's actual vector
  lengths. A trajectory step whose vector length disagrees with its declared
  `dim`, or whose `dim` disagrees with the configured group dim, is rejected
  at forward-pass time with `error_code=bad_trajectory` (`app/main.py::
  trajectory_steps_to_tensors`) -- not silently truncated or padded.

## What this is for

- **Encoder** (`app/model.py::WorldModelEncoder`): fuses six already-computed
  feature groups per trajectory step -- biometrics, affect,
  execution-context signals, memory pointers, temporal features, and a
  vision embedding -- via small per-group `Linear -> LayerNorm -> GELU`
  branches plus a fusion layer. It is deliberately small (an MLP fusion
  layer, not a new backbone). It does **not** run any vision backbone
  itself: `vision_embedding` is expected to already be
  `orion-vision-host`'s `VisionArtifactPayload.outputs.embedding.vector`
  (`orion/schemas/vision.py::VisionEmbedding`), computed elsewhere and
  passed in as a plain float vector.
- **Dynamics model** (`app/model.py::WorldModelDynamics`): a causal
  (autoregressive-masked) Transformer encoder over a trajectory window of
  fused encoder states, predicting a next-state Gaussian (`mean`, `log_var`)
  from the final window step. Real `nn.TransformerEncoder` forward pass,
  real causal mask (`nn.Transformer.generate_square_subsequent_mask`) so a
  step only attends to history, not future steps within the same window.
- **GPU scheduling** (`app/gpu.py::GpuInspector`): VRAM-aware pick with a
  reserve + hard-floor pattern adapted from `services/orion-vision-host/app/
  gpu.py` (not cross-imported -- CLAUDE.md §5 service-boundary rule). Sized
  via `WM_VRAM_*` env keys so this service caps itself well under a 32GB
  card: a ~150M-param fp32 model is itself only ~600MB of weights, and the
  default reserve (`WM_VRAM_RESERVE_MB=4000`) is deliberately generous
  headroom for the separately-scheduled Infinity 2B diffusion process
  sharing the same physical card via MPS -- not because this model needs
  that much.

## Port: why `HOST_PORT=6613`, not 8014

Port 8014 on circe is already bound to `circe-worker-agent-1` (llama.cpp
Muse Glimmer 30B -- `services/orion-llm-gateway/.env_example`'s
`ATLAS_AGENT_HOST_PORT=8014` and `services/orion-llamacpp-host/README.md`).
This service follows `orion-vision-host`'s pattern instead: a fixed internal
container port (`6701`, see `Dockerfile`), with the **host** port assigned
via `HOST_PORT` so it's operator-set per node, not hardcoded. `6613` was
picked by grepping every `services/*/.env_example` and `docker-compose.yml`
in this repo for numeric port collisions (Tailscale makes every service port
reachable network-wide, so a same-node-only check isn't sufficient) --
it continues the existing `orion-mind` (`6611`) / `orion-diffusion-host`
(`6612`) sequence and was confirmed unclaimed. Note the internal container
port `6701` differs from `orion-diffusion-host`'s own internal `6700` even
though internal ports don't collide across separate bridge-network
containers -- picked to avoid any confusion if the two are ever run under
host networking.

## Node: why `NODE_NAME=athena` by default, not `circe`

The design doc (§3/§8) explicitly deferred "the 4th Circe GPU's physical
provisioning [and] `node_catalog.yaml` entry" as separate, later, undefined
work -- `circe` does not have an entry in `config/biometrics/node_catalog.yaml`
as of this patch. `.env_example` defaults `NODE_NAME=athena` so a fresh
operator `.env` still boots locally; whoever provisions circe's 4th GPU sets
`NODE_NAME=circe` at that point.

## Bus contract

| Channel (env) | Default | Kind | Direction |
| :--- | :--- | :--- | :--- |
| `CHANNEL_WORLDMODEL_INTAKE` | `orion:exec:request:WorldModelService` | `world_model.task.request` | In (request) |
| `CHANNEL_WORLDMODEL_REPLY_PREFIX` | `orion:worldmodel:reply` | `world_model.prediction` | Out (reply) |
| `CHANNEL_WORLDMODEL_PUB` | `orion:worldmodel:predictions` | `world_model.prediction` | Out (broadcast) |

Schemas: `orion/schemas/world_model.py` --
`WorldModelTaskRequestPayload` / `WorldModelPredictionPayload` (registered in
both `_REGISTRY` and `SCHEMA_REGISTRY`, `orion/schemas/registry.py`), plus
nested `WorldModelFeatureGroupV1` / `WorldModelTrajectoryStepV1` (registered
in `_REGISTRY` only, same split as `VisionObject`/`VisionArtifactOutputs` in
`orion/schemas/vision.py`). Channels registered in `orion/bus/channels.yaml`.

### No real downstream consumer yet

**Flagged honestly, not hidden** (known repo anti-pattern per CLAUDE.md).
This patch wires a real producer (this service publishing
`WorldModelPredictionPayload` after a genuine forward pass) and a real
consumer for its own intake channel (the service consumes its own
`orion:exec:request:WorldModelService`). But nothing in the rest of the repo
issues world-model requests yet, and nothing consumes
`orion:worldmodel:predictions` except `scripts/tap_predictions.py`, a
documented tap/smoke script (mirrors `orion-vision-host`'s
`scripts/tap_artifacts.py`). The only current end-to-end producer of a real
request is `scripts/publish_test_task.py`. Wiring a real upstream caller
(e.g. a reverie/attention consumer) is out of scope for this patch.

## GPU2: a pool lease, not a permit (GPU pool stage 5.4)

This service shares circe's gpu2 with orion-diffusion-host. Every forward pass
on a CUDA device first takes a short `world` lease from orion-gpu-pool
(`orion.gpu_pool.client.gpu_lease`, class `world`, priority `system`,
deadline `WM_GPU_LEASE_DEADLINE_SEC`, default 2 s). The pool never grants it
while a diffusion lease or durable-run hold is active on gpu2
(`config/gpu_pool.yaml`: `world.serialize_with: [diffusion]`), and says so
with a `queued` event, `reason=serialized:diffusion`.

| outcome | `error_code` |
| --- | --- |
| still queued at the deadline (usually behind diffusion) | `gpu_contended` (same code as the old permit) |
| lease RPC unanswered / bus down / no bus | `gpu_pool_unreachable` |
| CPU fallback | no lease taken |

There is no ungated GPU path and no fallback to the old durable-runs
`/capacity` permit (removed here; the broker itself is deleted in stage 5.6).

## Probes

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | Liveness: process up, device picked, `model_untrained: true`. |
| `GET /ready` | Readiness: HTTP **503** until model loaded + bus connected (if `ORION_BUS_ENABLED`) + at least one CUDA device clears the VRAM hard floor (skipped when no `cuda:*` device is configured, so a CPU-only dev box can still go ready). |
| `POST /v1/world-model/predict` | Optional HTTP entrypoint mirroring vision-host's `/v1/vision/task` -- local smoke without a bus. Real integration is expected to go over the bus intake channel. |

## Operator checklist

1. **GPU visibility**: `CUDA_VISIBLE_DEVICES` and `WM_DEVICES` must list
   indices the container can see. NVML (`nvidia-ml-py`) must work for
   VRAM-aware scheduling; without it (or without any `cuda:*` device
   configured), the service falls back to CPU -- untrained-scaffolding
   forward passes still work there, just slower.
   **Index parity is not automatic**: `app/gpu.py::GpuInspector` picks a
   candidate index via NVML (always PCI-bus-id order, same as `nvidia-smi`).
   Since 2026-09-24, `app/main.py::_select_device` no longer hands that
   integer straight to torch -- it passes it through
   `app/gpu.py::physical_to_visible_cuda_index` first, which translates the
   PHYSICAL index into whatever index torch's CUDA runtime actually sees
   for it under `CUDA_VISIBLE_DEVICES` scoping (NVML enumerates every
   physical GPU regardless of that variable; torch only sees the scoped
   subset). Before that translation existed, a `CUDA_VISIBLE_DEVICES`-locked
   container crashed with `CUDA error: invalid device ordinal`. The
   enumeration-order gap described below is a separate, still-real risk
   independent of that translation. On a heterogeneous multi-GPU host, CUDA's default
   enumeration is *not* PCI-bus-id order (a "fastest first" heuristic), so
   the two index spaces can silently disagree -- NVML's `cuda:2` and torch's
   `cuda:2` can be two different physical cards. Confirmed live on circe
   (2026-08-25): `WM_DEFAULT_DEVICE=cuda:2` intended for the empty
   PG500-216 (host index 2) instead loaded weights onto host index 3, a
   busy V100-32GB, while `/health`/`/ready` reported `device=cuda:2` and
   looked correct. The Dockerfile now sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` to
   force torch's enumeration to match NVML's -- the same fix
   `orion-llamacpp-host`/`orion-vllm-host` already apply for their spawned
   subprocesses. **`orion-vision-host` (this service's `GpuInspector`
   source pattern) has the same latent gap and has not been fixed** -- flagged,
   not fixed here, out of scope for this patch.
   To verify index parity after a deploy, don't trust the log line alone:
   `docker exec <container> python3 -c "import torch; print(torch.cuda.get_device_name(N), torch.cuda.mem_get_info(N))"`
   and cross-check the name/free-bytes against `nvidia-smi --query-gpu=index,name,memory.free --format=csv` for
   the same physical index.
2. **Bus**: when `ORION_BUS_ENABLED=true`, Redis must be reachable before
   `/ready` goes green.
3. **VRAM floors**: tune `WM_VRAM_RESERVE_MB` and `WM_VRAM_HARD_FLOOR_MB` to
   match whatever else is co-hosted on the same card (Infinity 2B via MPS on
   circe) -- these two are the ones `app/main.py::_select_device` actually
   reads. `WM_VRAM_SOFT_FLOOR_MB` is declared for parity with
   `orion-vision-host`'s floor pattern but is **not read** by this scaffold:
   there is no queue (unlike vision-host's async `VisionScheduler`) for a
   soft floor to gate a queue-vs-reject decision on yet.
4. **Feature dims**: `WM_DIM_*` must match whatever real upstream producer
   you wire in (see "Assumptions" above) -- there is no auto-detection.
5. **Device strategy / dtype / timeout**: `WM_DEVICE_STRATEGY`
   (`best_free_vram` default, or `fixed` to pin `WM_DEFAULT_DEVICE` and skip
   scanning other GPUs), `WM_DTYPE` (`auto` resolves to fp32, not a
   device-conditional guess -- set `fp16`/`bf16`/`fp32` explicitly to opt
   into lower precision), and `WM_TIMEOUT_S` (bounds how long a caller waits
   for a reply; cannot forcibly kill an already-dispatched worker thread,
   same limitation as vision-host's identical pattern) are all real, read
   knobs -- `app/main.py::_select_device` / `resolve_dtype` /
   `run_prediction_task`.
6. **`MODEL_CACHE_DIR`**: declared and volume-mounted for path-convention
   parity, but **not read** by any code in this patch -- weights are always
   randomly initialized in-process (see "Status" above). Reserved for a
   future patch that adds real checkpoint loading.

## Smoke scripts

- `scripts/publish_test_task.py` -- publish a real trajectory request over
  the bus and print the reply.
- `scripts/tap_predictions.py` -- subscribe to the prediction broadcast
  channel.

## Tests

```bash
cd services/orion-world-model
PYTHONPATH=.:../.. python3 -m pytest tests/ -q
```

Also see `orion/schemas/tests/test_world_model_registry.py` for the bus
contract (schema registration + round trip):

```bash
python3 -m pytest orion/schemas/tests/test_world_model_registry.py -q
```

No CUDA/GPU is required for either test suite -- the model tests run real
forward passes on CPU with small hyperparameters, and `app/gpu.py`'s tests
mock `pynvml`.
