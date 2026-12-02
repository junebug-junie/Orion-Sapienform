# orion-llamacpp-host

`orion-llamacpp-host` is Orion's **profile-driven llama.cpp wrapper**.

It exists to keep GGUF serving deterministic:

- one container boots **one active profile**
- `LLM_PROFILE_NAME` selects that profile
- `config/llm_profiles.yaml` is the source of truth for model path / download spec / llama.cpp runtime knobs / GPU hints
- `.env` should mostly contain **selection and safe overrides**, not model definitions

**"Atlas" here is a naming convention, not live hardware.** The compose services, env var prefixes (`ATLAS_CHAT_*`, `ATLAS_FAST_*`, etc.), and container names below all say "atlas" because that's the physical node this layout was originally built for. Atlas (an HP ProLiant DL380 Gen10) was decommissioned 2026-08-21 -- its disks were pulled and replaced with Athena's, and its GPUs moved into Circe (see `config/biometrics/node_catalog.yaml` and the root `README.md`'s Hardware Placement section). Every worker described below now runs on **Circe**, not a physical box named Atlas. For the current GPU3 layout, use the consolidation runbook below; the dated history in this file describes earlier layouts.

For the current `chat` / `agent` layout and shared `quick` / `metacog` GPU3 worker, start with the quickstart below.

---

## TL;DR for Circe operators (compose/env names still say "Atlas")

Circe runs one GPU3 llama.cpp worker for both `quick` and `metacog` routes. Chat and agent use their own Strata workers; a split-agent llama.cpp worker is optional.

| Route | Compose service | Worker `SERVICE_NAME` | Host port | Profile source | GPU binding env |
| --- | --- | --- | --- | --- | --- |
| `chat` | `atlas-chat` | `atlas-worker-1` | `8011` | `ATLAS_CHAT_PROFILE_NAME` | `ATLAS_CHAT_CUDA_VISIBLE_DEVICES` |
| `agent` (logical) | routes to `chat` backend by default | `atlas-worker-1` | `8011` | same as chat | same as chat |
| `quick` and `metacog` | `atlas-fast` | `atlas-worker-fast-1` | `8013` | `ATLAS_FAST_PROFILE_NAME` | `ATLAS_FAST_CUDA_VISIBLE_DEVICES` |
| `agent` (optional split mode) | `atlas-agent` | `atlas-worker-agent-1` | `8015` | `ATLAS_AGENT_PROFILE_NAME` | `ATLAS_AGENT_CUDA_VISIBLE_DEVICES` |

`quick` and `metacog` remain distinct gateway classes and priorities, sharing `atlas-fast`'s ten slots.

Use:

- `services/orion-llamacpp-host/docker-compose.atlas-workers.yml`
- `services/orion-llamacpp-host/.env_example`
- `config/llm_profiles.yaml`
- `../../docs/operations/qwen35-gpu3-consolidation.md`

Key rule: each worker must keep a unique **service identity**, **published port**, **`LLM_PROFILE_NAME`**, and **GPU visibility binding**.

The shared Circe worker profile is
`qwen35-9b-udq5kxl-v100-32gb-circe-shared-32k`. It provides ten 32k slots.
Fast and metacog requests default to thinking off; callers
can send `options.chat_template_kwargs.enable_thinking=true` or `false` through
the gateway. See [the consolidation runbook](../../docs/operations/qwen35-gpu3-consolidation.md)
for deployment and live acceptance checks. The [initial fast-lane trial](../../docs/operations/qwen35-fast-lane-trial.md)
records the earlier four-slot baseline.

---

## Atlas quickstart

### 1. Create the Atlas worker env file

```bash
cp services/orion-llamacpp-host/.env_example services/orion-llamacpp-host/.env.atlas
```

### 2. Edit the shared values

At minimum set:

```dotenv
ORION_BUS_URL=redis://100.92.216.81:6379/0
LLM_CACHE_DIR=/mnt/telemetry/llm-cache
HF_TOKEN=
hf_token=
```

### 3. Edit the per-worker unique values

```dotenv
ATLAS_CHAT_SERVICE_NAME=atlas-worker-1
ATLAS_CHAT_PROFILE_NAME=llama3-8b-instruct-q4km-athena-p4
ATLAS_CHAT_CUDA_VISIBLE_DEVICES=0
ATLAS_CHAT_HOST_PORT=8011

ATLAS_FAST_SERVICE_NAME=atlas-worker-fast-1
ATLAS_FAST_PROFILE_NAME=qwen35-9b-udq5kxl-v100-32gb-circe-shared-32k
ATLAS_FAST_CUDA_VISIBLE_DEVICES=3
ATLAS_FAST_HOST_PORT=8013

ATLAS_AGENT_SERVICE_NAME=atlas-worker-agent-1
ATLAS_AGENT_PROFILE_NAME=
ATLAS_AGENT_CUDA_VISIBLE_DEVICES=
# 8015, not 8014 -- 8014 collides with orion-circe-diffusion-host's own
# port mapping on circe (confirmed live 2026-09-02).
ATLAS_AGENT_HOST_PORT=8015
```

Notes:

- `ATLAS_CHAT_PROFILE_NAME` is intentionally operator-supplied; keep it pointed at the current Atlas chat profile.
- `ATLAS_AGENT_PROFILE_NAME` is intentionally operator-supplied. `ATLAS_FAST_PROFILE_NAME` selects the shared Qwen3.5 profile.
- FAST (`ATLAS_FAST_*`) is shared by full-chat first pass and user-facing quick mode.
- Do **not** let the default workers collide on host ports (`8011/8013`).
- Optional `atlas-agent` split mode is behind compose profile `agent-split`.

### 4. Ensure the Docker network exists

```bash
docker network create app-net >/dev/null 2>&1 || true
```

### 5. Launch the Atlas workers

```bash
scripts/safe_docker_build.sh orion-llamacpp-host \
  --compose-file docker-compose.atlas-workers.yml up -d --build atlas-chat atlas-fast
```

### 6. Verify each worker directly

```bash
curl http://localhost:${ATLAS_CHAT_HOST_PORT}/health
curl http://localhost:${ATLAS_FAST_HOST_PORT}/health
```

Optional split agent worker:

```bash
docker compose \
  --env-file services/orion-llamacpp-host/.env \
  --profile agent-split \
  -f services/orion-llamacpp-host/docker-compose.atlas-workers.yml \
  up -d --build atlas-agent
curl http://localhost:${ATLAS_AGENT_HOST_PORT}/health
```

Note: despite this quickstart's own step 1 naming `.env.atlas`, circe's real
deployed env file is plain `.env` (confirmed live 2026-09-02 -- `.env.atlas`
does not exist there at all). The command above uses the file that's
actually live.

### 7. Then validate through the gateway

Atlas worker validation is only half the story. The route map is gateway-centered, so once the workers are healthy, continue with:

- `services/orion-llm-gateway/.env_example`
- `services/orion-llm-gateway/README.md`
- `../../postflight.md`

Use the route smoke command documented in `postflight.md` / gateway README:

```bash
PYTHONPATH=/workspace/Orion-Sapienform python -m scripts.smoke_llm_gateway_routes \
  --redis "${ORION_BUS_URL}" \
  --request-channel "${CHANNEL_LLM_INTAKE}"
```

---

## What this service actually does

On boot, the wrapper:

1. loads `config/llm_profiles.yaml`
2. selects one profile via `LLM_PROFILE_NAME`
3. resolves the GGUF model path
4. downloads the GGUF from Hugging Face if the file is missing and the profile includes a download spec
5. launches `llama-server` with the profile's runtime values plus any explicitly-set overrides

This service is intentionally **not** an orchestrator. It runs **exactly one active profile per container**.

---

## Source-of-truth files

When working on this service, these are the main files that matter:

- `config/llm_profiles.yaml` — model/profile registry
- `services/orion-llamacpp-host/.env_example` — selection + override contract, plus Atlas `ATLAS_*` examples
- `services/orion-llamacpp-host/docker-compose.yml` — single-worker compose
- `services/orion-llamacpp-host/docker-compose.atlas-workers.yml` — Circe workers, including the shared `quick` / `metacog` GPU3 worker and optional `agent-split` profile
- `services/orion-llamacpp-host/app/settings.py` — env contract actually parsed by the wrapper
- `services/orion-llamacpp-host/app/main.py` — model resolution, GPU binding, and llama-server launch logic
- `../../postflight.md` — operator-facing Atlas runbook

---

## Configuration model

## 1. Profiles are the source of truth

The wrapper expects a top-level `profiles:` key in `config/llm_profiles.yaml`.

Minimal shape:

```yaml
profiles:
  llama3-8b-instruct-q4km-athena-p4:
    backend: llamacpp
    model_id: llama-3-8b-instruct-q4_k_m
    gpu:
      num_gpus: 1
      tensor_parallel_size: 1
      device_ids: [0]
    llamacpp:
      model_root: /models/gguf
      hf_repo_id: PawanKrd/Meta-Llama-3-8B-Instruct-GGUF
      hf_filename: llama-3-8b-instruct.Q4_K_M.gguf
      host: 0.0.0.0
      port: 8080
      ctx_size: 4096
      n_gpu_layers: 35
      threads: 8
      n_parallel: 1
      batch_size: 256
```

Rules:

- `backend` must be `llamacpp` for this service.
- Prefer keeping model/runtime definition in the profile, not in `.env`.
- For Atlas multi-worker use, the profile name is what differentiates chat/metacog/agent behavior.

## 2. `.env` is for selection + overrides

The wrapper directly cares about these envs:

### Required or practically required

```dotenv
SERVICE_NAME=llamacpp-host
SERVICE_VERSION=0.1.0
ORION_BUS_URL=redis://100.92.216.81:6379/0
LLM_PROFILES_CONFIG_PATH=/app/config/llm_profiles.yaml
LLM_PROFILE_NAME=llama3-8b-instruct-q4km-athena-p4
LLM_CACHE_DIR=/mnt/telemetry/llm-cache
```

### Optional

```dotenv
HF_TOKEN=
hf_token=
LLAMACPP_MODEL_PATH_OVERRIDE=
LLAMACPP_HOST_OVERRIDE=
LLAMACPP_PORT_OVERRIDE=
LLAMACPP_CTX_SIZE_OVERRIDE=
LLAMACPP_N_GPU_LAYERS_OVERRIDE=
LLAMACPP_THREADS_OVERRIDE=
LLAMACPP_N_PARALLEL_OVERRIDE=
LLAMACPP_BATCH_SIZE_OVERRIDE=
CUDA_VISIBLE_DEVICES_OVERRIDE=
```

### Compatibility / compose passthroughs

These still appear in `.env_example` because the compose wiring expects them or sibling services use them, but the current `orion-llamacpp-host` runtime does not read them directly:

```dotenv
MODELS_MOUNT_ROOT=/models
ENSURE_MODEL_DOWNLOAD=true
WAIT_FOR_MODEL_SECONDS=0
ORION_BUS_ENFORCE_CATALOG=true
```

Rule of thumb: if a value already exists in `config/llm_profiles.yaml`, do not duplicate it in `.env` unless you are deliberately overriding it.

### Per-profile template kwargs (e.g. Qwen3 `enable_thinking`)

Thinking on/off for Qwen3-style models is controlled **only** in the profile entry under `llamacpp.chat_template_kwargs` (for example `enable_thinking: false`). Each worker is independent: set `LLM_PROFILE_NAME` to that profile key for the container that should use it; other workers keep their own profile names.

**Verify after deploy or YAML edits:**

1. `LLM_PROFILE_NAME` matches the registry key exactly (case-sensitive).
2. Restart the worker so `llama-server` argv is rebuilt.
3. In logs, find `Effective llama-server argv:` and confirm `--chat-template-kwargs` includes your JSON (e.g. `enable_thinking:false`).
4. If you see `Skipping unsupported llama-server option for this binary: --chat-template-kwargs`, upgrade the pinned `llama-server` image so the binary advertises that flag in `llama-server --help`.
5. For Qwen3, profiles can also set `llamacpp.reasoning_budget: 0`, which maps to `--reasoning-budget 0` on newer llama.cpp (disables thinking when template kwargs are not applied). Check logs for `ERROR` lines if these flags fail to emit.

---

## Compose usage

## Single-worker compose

Use `services/orion-llamacpp-host/docker-compose.yml` when you want one standalone worker:

```bash
docker compose \
  --env-file .env \
  --env-file services/orion-llamacpp-host/.env \
  -f services/orion-llamacpp-host/docker-compose.yml \
  up -d --build
```

This is the simpler path for one worker / one profile.

## Atlas multi-worker compose

Use `services/orion-llamacpp-host/docker-compose.atlas-workers.yml` for the current Atlas topology.

Important characteristics of this compose file:

- one compose service per physical lane (`atlas-chat`, `atlas-fast`) plus optional `atlas-agent` split profile
- one active profile per container
- one published host port per container
- one explicit GPU binding per container
- all workers mount the same model cache root at `/models`
- it assumes `app-net` already exists

This is the repo's best current Atlas pattern, but it is still **operator-edited compose**, not a full deployment system.

## Hecate: dedicated `agent-deep` lane

Hecate now has two V100-SXM2-32GB GPUs. Its dedicated deep-thinking deployment
uses `services/orion-vllm-host/scripts/hecate-deep.sh`, with the existing Gateway
and GPU pool at port 8021. Both cards remain un-lent. See the
[current deployment, measurements and rollback runbook](../../docs/runbooks/hecate-deep-thinking.md).

This service supplies the isolated Strata challenger in
`docker-compose.hecate-strata-eval.yml`, using the cached Flash-Next IQ3_S model,
both GPUs and the existing announce-only wrapper. Its start script refuses to
run beside the vLLM worker. Reserve and drain the lane before switching engines;
all live deployments run from clean synchronized primary main through the safe
Docker wrapper. The older single-card `docker-compose.hecate.yml` remains a
historical configuration and must not replace the current deep lane implicitly.

## Chat lane on Strata (circe gpu0, 2026-10-30)

The `chat` role runs [Strata](https://github.com/Niko1221/Strata) serving Qwen3.8-Flash-Next IQ3_S on one V100,
not llama.cpp. Bench: `docs/bench/2026-10-30-strata-hecate/` (PR #3015; hard set 20/20, 94 tok/s average output
at 128K on hecate's single V100). 256K on circe is not benched yet.

- `atlas-chat` is the Strata engine (`ghcr.io/niko1221/strata:0.2.7-cuda12`, `strata launch --no-api-key`), port 8011,
  pinned to the CPUs of gpu0's socket. Model data: `ATLAS_CHAT_STRATA_DATA_DIR` (NVMe).
- `atlas-chat-announce` is this image with a `backend: strata` profile: it heartbeats and announces, and launches nothing.
- `config/gpu_pool.yaml` gives `chat` `backend: strata`. The pool confirms it through Strata's `/props` (same shape as
  llama.cpp's). The gateway sends OpenAI/Anthropic calls but never llama.cpp's `/apply-template` + `/completion`.
- One request at a time (`--parallel 1`) with a 262,144-token window, up from 65,536 on the llama.cpp lane.
  The FCC harness (`HARNESS_FCC_MAX_CONTEXT_TOKENS`) moves with it.

Env (`services/orion-llamacpp-host/.env` on circe): `ATLAS_CHAT_STRATA_PROFILE_NAME` names the strata profile the
announcer uses (it refuses any other backend, `LLM_REQUIRE_BACKEND=strata`). `ATLAS_CHAT_PROFILE_NAME` keeps naming
the llama.cpp profile, now used only by the rollback service.

First start, from the clean primary `main` checkout on circe. Copy the model files into
`$ATLAS_CHAT_STRATA_DATA_DIR` first, and merge the defaults into the run config before the server first answers, so no
request is served with Strata's own defaults (thinking on). If there is no run config yet, start once, merge, restart.

```bash
set -a; . services/orion-llamacpp-host/.env; set +a
docker run --rm --entrypoint /opt/strata/terminal/python/bin/python3 -v "$ATLAS_CHAT_STRATA_DATA_DIR:/data" \
  -v "$PWD/services/orion-llamacpp-host:/svc:ro" "$ATLAS_CHAT_STRATA_IMAGE" \
  /svc/scripts/strata_apply_defaults.py /data/install/strata-iq3_s.json /svc/strata/chat-defaults.json
docker stop orion-circe-atlas-llamacpp-chat
scripts/safe_docker_build.sh orion-llamacpp-host --compose-file docker-compose.atlas-workers.yml up -d atlas-chat atlas-chat-announce
```

The merge puts the old lane's defaults into Strata's run config: thinking off unless a request asks, temperature 0.48,
presence penalty 1.10. Setup keeps these keys on later starts. Check: `curl -s localhost:8011/props | jq .model_path`
and the pool's `chat` role `confirmed`. The engine's container stays up only while `strata launch --status` reads
ready (its compose wrapper); `docker stop` stops the server cleanly.

Structured output: Strata checks JSON after generating it (no grammar), and takes only `json_object` or OpenAI's named
`json_schema`. The gateway rewrites every schema shape to the named one for this lane (`response_format_for_backend`).

Rollback to llama.cpp (same port and role): stop `atlas-chat` and `atlas-chat-announce`, then
`scripts/safe_docker_build.sh orion-llamacpp-host --compose-file docker-compose.atlas-workers.yml --profile chat-llamacpp up -d atlas-chat-llamacpp`,
and set `chat` back to `backend: llamacpp` in `config/gpu_pool.yaml` for the pool and gateway.

### Agent lane on Strata (circe gpu1, 2026-10-31)

The `agent` role (gpu1; also `memory_distill`) runs the same engine and model as the chat lane, at **131,072**
tokens like `agent-gpu2`, so a curiosity run recalled on one lane can resume on the other. Thinking stays on at
high effort, with the 27B lane's sampling (`strata/agent-defaults.json`).

- Compose: `atlas-agent` (engine, profile `agent-split` as before) and `atlas-agent-announce`; both lanes share the
  `x-strata-engine` / `x-strata-announce` blocks and differ by preset, context, CPUs, data folder, port and card.
- CPUs: the other socket (`ATLAS_AGENT_STRATA_CPUS=18-35,54-71`), so the two engines do not compete.
- Data: its own `ATLAS_AGENT_STRATA_DATA_DIR` for config, state and run config, plus the chat lane's model files
  mounted at `/data/Strata-data`. Strata writes nothing there at run time, so the two engines share the ~28 GB of
  mapped model pages; each holds ~57 GB of its own (circe 2026-10-31: ~118 GB available before this lane).
- `ATLAS_AGENT_PROFILE_NAME` keeps naming the llama.cpp 27B profile (rollback, and the gpu2 burst worker's fallback).

First start (clean primary `main` on circe), seeding the run config from the chat lane's so it never serves with
Strata's defaults. `--context 131072` matters: Strata compares the config's `--max-context` with the launch's
`--context` and runs setup again when they differ, which downloads llama.cpp and touches the shared model folder.

```bash
set -a; . services/orion-llamacpp-host/.env; set +a
docker run --rm -v "$ATLAS_CHAT_STRATA_DATA_DIR:/src:ro" -v "$ATLAS_AGENT_STRATA_DATA_DIR:/dst" alpine \
  sh -c 'mkdir -p /dst/install && cp /src/install/strata-iq3_s.json /dst/install/'
docker run --rm --entrypoint /opt/strata/terminal/python/bin/python3 -v "$ATLAS_AGENT_STRATA_DATA_DIR:/data" \
  -v "$PWD/services/orion-llamacpp-host:/svc:ro" "$ATLAS_CHAT_STRATA_IMAGE" \
  /svc/scripts/strata_apply_defaults.py /data/install/strata-iq3_s.json /svc/strata/agent-defaults.json --context 131072
# the announcer image bakes in config/llm_profiles.yaml: rebuild it when a profile was added
scripts/safe_docker_build.sh orion-llamacpp-host --compose-file docker-compose.atlas-workers.yml --profile agent-split build atlas-agent-announce
docker stop orion-circe-atlas-llamacpp-agent
scripts/safe_docker_build.sh orion-llamacpp-host --compose-file docker-compose.atlas-workers.yml --profile agent-split up -d atlas-agent atlas-agent-announce
```

Rollback: stop `atlas-agent` and `atlas-agent-announce`, then
`scripts/safe_docker_build.sh orion-llamacpp-host --compose-file docker-compose.atlas-workers.yml --profile agent-llamacpp up -d atlas-agent-llamacpp`,
and drop `backend: strata` from `agent` in `config/gpu_pool.yaml`.

### VRAM reserve (both Strata lanes, 2026-10-31)

Strata's setup writes `--vram-reserve-mib 700` into the run config. On circe that left only 300-500 MiB of VRAM free
on each V100, and the engine warned at each such request (under 512 MiB the driver can page VRAM to system RAM and
decode falls to a few tok/s). Each launch now passes `--set vram-reserve-mib=$STRATA_VRAM_RESERVE_MIB`
(`ATLAS_CHAT_STRATA_VRAM_RESERVE_MIB` / `ATLAS_AGENT_STRATA_VRAM_RESERVE_MIB`, default 1200). `strata launch` puts
it over the run config's args for that launch only, so the installed run config and setup are not touched.
Editing `--vram-reserve-mib` in the run config therefore has no effect; change the env key and recreate.

The reserve comes out of the expert cache (`expert cache auto: ... MiB reserved` in the engine log): 500 MiB more
is about 2% of the ~23 GiB cache. Context does not change: the KV cells kept in VRAM are fixed by `--kv-resident`, and
Strata's setup-rerun check (`desc_matches`) compares only context, KV format and pictures. A changed reserve needs a
container recreate (`up -d`), not a plain restart. Check: `strata serve: N MiB of VRAM free with everything loaded`
in `state/strata/launch/<preset>.engine.log` should read about 1000.

## agent-gpu2 on Ternary-Bonsai (GPU pool stage 7.2)

`atlas-agent-burst` (pool role `agent-gpu2`, gpu2, port 8016) runs its own image,
`orion-llamacpp-host-prism:0.1.0`, built from `Dockerfile.prism`: the stock image plus PrismML's
llama.cpp fork (b10750, sm_70) at `/app/prism/`. Every other worker stays on `orion-llamacpp-host:0.1.0`.

- **The profile picks the binary.** `llamacpp.server_build: prism` runs `/app/prism/llama-server` with
  `/app/prism` first on `LD_LIBRARY_PATH`; unset runs the stock `/app/llama-server` with an untouched env.
  A `prism` profile on an image without the fork refuses to boot (no fallback: stock llama.cpp garbles PQ2_0).
  `scripts/check_gpu_pool_config.py` refuses a `prism` launch profile on a service not built from `Dockerfile.prism`.
- **The pool picks the profile.** `config/gpu_pool.yaml` `agent-gpu2.launch.profiles` is
  `[ternary-bonsai2-27b-pq2-v100-32gb-circe-agent, qwen3.8-27b-udq4kxl-v100-32gb-circe-agent-flex]`; the pool
  sends the first. Bonsai runs 2 slots x 131072 (`ctx_size 262144`, `--parallel 2`), flash attention on.
  The pool discovers the slots from `/props`. One durable-run hold per role is unchanged, so the second
  slot serves one-off agent calls.
- **Rollback** = swap the two `profiles` entries (same image; the Q4 profile runs the stock binary). The
  edit moves agent-gpu2's launch digest, so athena's pool and circe's checkout must be on the same commit.
  It takes effect on the seat's **next load**: a seat already running Bonsai keeps it until the pool
  unloads it (300 s idle, or `max_hold_sec` 9000 s after load). There is no pool verb that forces an
  unload today. If the prism image itself is missing or broken, reordering does not help (both profiles
  use it): the second tier is pointing `atlas-agent-burst` back at `Dockerfile`/`orion-llamacpp-host:0.1.0`
  in `docker-compose.atlas-workers.yml` with Q4 first (circe checkout + athena pool, same commit).
- **Build first.** The lane controller starts the seat with `up --no-build`. On circe, from a worktree at
  the deployed commit: `services/orion-llamacpp-host/scripts/build-prism-volta.sh` (reads
  `LLAMACPP_IMAGE_TAG` from the `.env`, so the stock half matches the other workers).
- **Rebuild it on every wrapper or profile change for this seat.** The image bakes `app/`, `config/` and
  `orion/` like the stock one, but a stock `build` without `--profile agent-burst` skips it. Re-run
  `build-prism-volta.sh` (the fork compile is layer-cached; only the copy layers rebuild).
- **Chat template override** (`llamacpp.chat_template_file` -> `--jinja --chat-template-file`). Bonsai's
  embedded GGUF template raises `No user query found in messages.` (HTTP 500) on any request with no plain
  user turn, which is every cortex-exec verb step sent as a lone system message. It also raises on a second
  leading system message. The Bonsai agent profile points at `config/chat_templates/ternary-bonsai-2-27b.jinja`:
  the embedded template plus two hunks copied from the Q4 (Unsloth) template, which drop that raise and merge
  leading system/developer messages. It is generated by `tests/bonsai_template_patch.py`, and
  `tests/test_bonsai_chat_template.py` pins it and shows a byte-identical render to Q4 on each shape in
  `SHAPES`. Q4's tool-call argument checks and its `high`->`xhigh` mapping are not ported. Relative paths
  resolve next to `llm_profiles.yaml` (`/app/config`, baked into the image). Fails closed: a missing file or
  a binary without `--chat-template-file`/`--jinja` refuses to boot. The retired bake-off profile
  `ternary-bonsai2-27b-pq2-v100-32gb-circe-np4` (orion-llamacpp-bonsai-host) still uses the embedded template.
  The live Qwen3.5-9B profile (`qwen35-9b-udq5kxl-v100-32gb-circe-shared-32k`: quick, metacog, operator_fast)
  had the same two raises. It keeps the "No user query" 500 only for a request with no instruction at all
  (only empty leading system/developer messages). It points at `config/chat_templates/qwen3.5-9b.jinja`, generated by
  `tests/qwen35_9b_template_patch.py` from the live `/props` template. `tests/test_qwen35_9b_chat_template.py`
  checks that each accepted request shape in its test matrix still renders byte-identical, and that every
  profile on that GGUF uses the template (and only those). The override hides the GGUF's own template, so a
  changed GGUF would go unnoticed: when `hf_filename` changes or the GGUF is re-downloaded, refresh the
  fixture from `/props` of a server started without `--chat-template-file` and regenerate the shipped file.
- **Prompt-cache knobs** (`cache_ram_mib`, `cache_idle_slots` -> `--cache-ram`, `--no-cache-idle-slots`):
  supported, unset. They fail closed if a profile sets one and the binary lacks the flag. After deploy,
  `ORION_BUS_URL=redis://100.92.216.81:6379/0 python3 scripts/probe_slot_bleed.py` runs the llama.cpp
  #27148 bleed canary against the live seat. It takes two GPU pool operator holds on agent-gpu2 (one per
  slot, background priority) and sends every model call through orion-llm-gateway under them (synthetic
  prompts; refuses unless the seat is Bonsai and multi-slot, every slot is idle, and the pool shows no
  active lease on agent-gpu2 but its own; checks cache reuse against the true token-level common prefix
  via `/apply-template` + `/tokenize` on the granted URL; a recall stops it INCONCLUSIVE; evidence is
  owner-only).
  If it reports LEAK, set `cache_idle_slots: false` on every multi-slot profile (Juniper, 2026-10-01).

---

## Runtime endpoints

Each worker exposes:

- `GET /health`
- `POST /v1/chat/completions`

Typical internal container URL:

```text
http://orion-llamacpp-host:8080
```

Typical host-facing URL:

```text
http://<host-ip>:<host-port>
```

For Atlas multi-worker bring-up, the relevant host ports are normally `8011`, `8013`, and `8015`.

---

## Model loading behavior

## Automatic download

If the resolved GGUF file does not exist and the selected profile includes:

- `llamacpp.hf_repo_id`
- `llamacpp.hf_filename`

then the wrapper will download the file into the configured model root.

## Manual population

You can also stage the GGUF manually under:

```text
${LLM_CACHE_DIR}/gguf/
```

The compose files mount that cache into the container at `/models`.

## Speculative decoding (draft model)

Optional profile fields under `llamacpp:`:

- `hf_draft_filename` / `draft_filename` — draft GGUF under `model_root` (enables speculative decoding)
- `hf_draft_repo_id` / `draft_repo_id` — HF repo for download; defaults to main `hf_repo_id` when omitted
- `n_gpu_layers_draft` — draft GPU offload (`--n-gpu-layers-draft`)
- `draft_min` / `draft_max` — `--draft-min` / `--draft-max`

Behavior:

- Unset `draft_filename` → launch argv matches today’s non-draft behavior.
- Set `draft_filename` → wrapper ensures the GGUF (mmproj-style HF download) and emits long-form flags supported by the pinned `server-cuda-b8740` image (`--model-draft`, `--draft-min`, `--draft-max`, `--n-gpu-layers-draft`).
- If the binary’s `--help` lacks `--model-draft`, the host logs an error, omits draft flags, and still launches the main model.

Operator caveats:

- Draft and target should share a tokenizer family; poor family match tanks acceptance rate.
- On Volta / tight multi-GPU layouts (e.g. deep-cognition 131k + `tensor_split: "3,1"`), draft VRAM competes with KV — enable only after a live VRAM + tg/s check.
- Do not change `HARNESS_FCC_MAX_CONTEXT_TOKENS` / Hub agent-claude budgets just to free VRAM for draft without an explicit follow-up.
- MTP / `--spec-type draft-mtp` is out of scope for this profile contract.

## PLE / n-gram table (Qwen3.8-Flash-Next and similar hybrid architectures)

Optional profile fields under `llamacpp:`, added for `ggml-org/llama.cpp#27742`
(the "qwen4exp" architecture, merged 2026-08-27, ~build b10666):

- `hf_ngram_filename` / `ngram_filename` — the architecture's separate PLE/n-gram
  table GGUF, under `model_root` (`--model-ngram`)
- `hf_ngram_repo_id` / `ngram_repo_id` — HF repo for download; defaults to main
  `hf_repo_id` when omitted
- `ngram_load_mode` — `"resident"` (keep the table in RAM) or `"read"` (read rows
  on demand, e.g. via mmap; lower RAM, slower) (`--ngram-load-mode`)

Behavior:

- Unset `ngram_filename` → no `--model-ngram`/`--ngram-load-mode` emitted, same as
  today.
- Set `ngram_filename` → wrapper ensures the GGUF (same HF-download path as
  `draft_filename`/`mmproj_filename`) and emits `--model-ngram` (plus
  `--ngram-load-mode` if set), gated on the binary actually advertising
  `--model-ngram` in `--help`. This check fails **closed**, unlike most flags in
  this file: guessing wrong here risks the host trying to load an
  incompatible-architecture GGUF, not just silently dropping an optional flag.
- If the binary's `--help` lacks `--model-ngram`, the host logs an error, omits
  it, and still launches the main model (the ngram table simply never loads —
  see `config/llm_profiles.yaml`'s `qwen3.8-flash-next-*` card for why that is
  not a safe silent fallback for this architecture specifically).

Independent of the speculative-decoding fields above — this is a second required
model file for one architecture family, not a drafter, so it is not gated by
`spec_type`.

---

## GPU pinning model

There are two layers:

1. **Profile hint** in `config/llm_profiles.yaml`
   - example: `gpu.device_ids: [2]`
2. **Actual container runtime binding**
   - `CUDA_VISIBLE_DEVICES_OVERRIDE`
   - or fallback to the profile's `gpu.device_ids`

Recommended practice:

- keep `gpu.device_ids` correct in the profile
- use `CUDA_VISIBLE_DEVICES_OVERRIDE` only when the operator needs to rebalance GPU placement
- for Atlas multi-worker setups, make the binding explicit for all 3 workers

---

## Common failures

### `llm_profiles.yaml not found`

- confirm the image contains `/app/config/llm_profiles.yaml`
- confirm `LLM_PROFILES_CONFIG_PATH=/app/config/llm_profiles.yaml`

### `LLM profile 'X' not found in registry`

- confirm the profile exists under the top-level `profiles:` key
- confirm `LLM_PROFILE_NAME` exactly matches the registry key

### `Model not found and no download spec available`

- the selected profile resolved to a GGUF path that does not exist
- and the profile does not provide a usable `hf_repo_id` / `hf_filename`

### `missing tensor ...`

Usually one of:

- incompatible llama.cpp build vs GGUF version
- incomplete or corrupted GGUF
- wrong quant/file selected

### CLI flag errors such as `--n-parallel`

The wrapper currently launches llama.cpp using `--parallel`. If your engine build changes behavior, confirm the exact CLI supported by that image.

---

## Debug commands

### Confirm the profile exists inside the image

```bash
docker run --rm --entrypoint sh orion-llamacpp-host:0.1.0 -lc \
  "grep -n 'llama3-8b-instruct-q4km-athena-p4' /app/config/llm_profiles.yaml && echo OK"
```

### Confirm the GGUF exists on the host

```bash
ls -lah ${LLM_CACHE_DIR}/gguf | head
```

### Watch VRAM while loading

```bash
watch -n 1 nvidia-smi
```

---

## Recommended operating pattern

- treat `config/llm_profiles.yaml` as the authoritative model registry
- switch workers by changing `LLM_PROFILE_NAME`, not by rewriting runtime flags
- keep Atlas isolation explicit with route -> URL mapping, unique worker identity, unique host port, and unique GPU binding
- use `../../docs/operations/qwen35-gpu3-consolidation.md` for the current GPU3 worker

---

## Pinned llama.cpp CUDA base image

`services/orion-llamacpp-host/Dockerfile` pins the base to:

- `ghcr.io/ggml-org/llama.cpp:server-cuda-b8740` as the Dockerfile fallback; the current `.env_example` selects `server-cuda-b10398` for Qwen3.5

Why this pin:

- Qwen3-related flags such as `--reasoning-budget` and `--chat-template-kwargs` follow upstream llama.cpp PRs and release notes; treat the design doc as the narrative source of truth instead of stale single “build number” claims.
- `server-cuda-b8740` is a fixed non-HEAD CUDA server image tag aligned with the Dockerfile default (newer than `b8660` on GHCR for Qwen3 thinking / `--reasoning-budget` / `--chat-template-kwargs` fixes).
- Existing Qwen2/Qwen2.5 GGUF workflows remain in the same llama.cpp runtime family and OpenAI-compatible `llama-server` surface.

After `docker build`, record the exact server binary in ops notes (output varies by image tag):

```bash
docker run --rm <image> /app/llama-server --version
```

Replace `<image>` with the tag you built (for example `orion-llamacpp-host:0.1.0`). Paste the printed version into your runbook; do not copy a version string from this README unless you have just run the command and captured real output.

### DeepSeek-V4.1-Flash / Volta fork image (Circe soak only)

Stock `server-cuda-b10398` cannot load V4.1-Flash. The soak image is a
separate tag, not a bump of `LLAMACPP_IMAGE_TAG`:

- Dockerfile: `services/orion-llamacpp-host/Dockerfile.dsv41-porte`
- Linux compile fix: `patches/dsv41-porte-cmath.patch` (`#include <cmath>`)
- Pin: JigSawPT `dsv41-porte` @ `3b6fcfe`, `CMAKE_CUDA_ARCHITECTURES=70`, CUDA 12.8
- Compose: `docker-compose.dsv41.yml` (port `8099`, GPUs `0,1,2,3`)

```bash
services/orion-llamacpp-host/scripts/build-dsv41-volta.sh
# then, from a worktree:
scripts/safe_docker_build.sh orion-llamacpp-host \
  -f services/orion-llamacpp-host/docker-compose.dsv41.yml \
  --env-file services/orion-llamacpp-host/.env \
  up -d
```

### Build with the pinned target

```bash
docker compose \
  --env-file services/orion-llamacpp-host/.env_example \
  -f services/orion-llamacpp-host/docker-compose.yml \
  build orion-llamacpp-host
```

### Optional explicit build tag override

```bash
LLAMACPP_IMAGE_TAG=server-cuda-b8740 docker compose \
  --env-file services/orion-llamacpp-host/.env_example \
  -f services/orion-llamacpp-host/docker-compose.yml \
  build orion-llamacpp-host
```

### Rollback

If regression appears, rollback to your organization’s last known-good base tag. Legacy example (older pin only—replace with the tag you actually used):

```bash
LLAMACPP_IMAGE_TAG=server-cuda-b4719 docker compose \
  --env-file services/orion-llamacpp-host/.env_example \
  -f services/orion-llamacpp-host/docker-compose.yml \
  build --no-cache orion-llamacpp-host
```

### Validation harness

Run the repo-local validator:

```bash
MODEL_QWEN25_PATH=/mnt/telemetry/llm-cache/gguf/Qwen2.5-32B-Instruct-abliterated.Q6_K.gguf \
MODEL_QWEN3_PATH=/mnt/telemetry/llm-cache/gguf/Qwen3-30B-A3B-Q4_K_M.gguf \
IMAGE=orion-llamacpp-host:0.1.0 \
services/orion-llamacpp-host/scripts/validate_llamacpp_upgrade.sh
```

### Verifying thinking off after upgrade

Design background: [docs/2026-05-09-orion-llamacpp-host-rebuild-design.md](../../docs/2026-05-09-orion-llamacpp-host-rebuild-design.md).

Fast checks (no live GPU endpoint required beyond what the tests already expect):

```bash
./scripts/test_service.sh orion-llamacpp-host services/orion-llamacpp-host/tests/ -q --tb=short
```

Live verification against a **local Docker** build and GGUF on disk:

```bash
IMAGE=orion-llamacpp-host:0.1.0 \
MODEL_QWEN3_PATH=/path/to/your/Qwen3.gguf \
CUDA_VISIBLE_DEVICES=0 \
bash services/orion-llamacpp-host/scripts/verify_qwen3_thinking_off_live.sh
```

- `IMAGE` defaults to `orion-llamacpp-host:0.1.0` if unset.
- `MODEL_QWEN3_PATH` must point at the Qwen3 GGUF you are validating.
- `CUDA_VISIBLE_DEVICES` selects the GPU visible inside the check (adjust per host).
- The container runs under a GPU pool operator hold on the lane that owns that card (`HOLD_LANE`,
  default from the card: 0 chat, 1 agent, 2 agent-gpu2, 3 fast). It waits behind Orion's own work, and
  a recall stops the container (exit 3). Needs `ORION_BUS_URL`.

**Fast lane (live, no Docker):** one call to the **running** fast seat, through orion-llm-gateway under a
GPU pool operator hold (`python -m orion.evals.leased_llm chat`). Per-request `chat_template_kwargs` is
sent in the JSON body so thinking can be forced off **without** restarting the worker. There is no direct
worker URL: the lane door refuses model calls with no lease id (leased-evals design,
`docs/superpowers/specs/2026-11-12-leased-evals-and-server-refusal-design.md`).

```bash
export ORION_BUS_URL=redis://100.92.216.81:6379/0
bash services/orion-llamacpp-host/scripts/verify_atlas_quick_llamacpp_thinking_off.sh   # LANE=fast
```

`scripts/probe_structured_output.py --lane fast` and `evals/run_qwen35_fast_eval.py` take an operator hold
the same way. The Qwen3.5 eval's parallel-isolation step sends ten calls as ten separate gateway leases
(`leased_llm.gateway_call`) and exits 3 (inconclusive) when the pool never let them overlap.

**Via `orion-llm-gateway` (bus):** callers may pass `options.chat_template_kwargs` (e.g. `{"enable_thinking": false}`) on `ChatRequestPayload`; the gateway forwards that field to `llamacpp` / `llama-cola` OpenAI-compatible backends on each request.


## Optional GPU2 elastic admission

GPU2 diffusion/agent-burst borrowing is additive and defaults off. See the
[ownership ADR](../../docs/architecture/gpu2-elastic-admission.md),
[pre-edit repository/live evidence](../../docs/architecture/gpu2-elastic-evidence.md),
and [consumer-first rollout and rollback](../../docs/runbooks/gpu2-elastic-admission.md)
for this service's exact flags, HTTP contracts and operator commands.
No production env sync, migration, GPU transition or deployment was performed.
