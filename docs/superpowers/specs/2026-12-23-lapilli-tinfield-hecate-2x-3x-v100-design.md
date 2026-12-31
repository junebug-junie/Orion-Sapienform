# Tinfield-1 on Lapilli, on hecate: two V100s now, three soon

Status: Patch 1 written, image and model pack built on hecate and verified 2026-12-23. First test window 2026-12-24: `docs/bench/2026-12-24-lapilli-tinfield-hecate/README.md`. vLLM is still the default. Asked for by Juniper, 2026-12-23.
Sources: Lapilli `255981e` (v0.16), read in full source; hecate, read live 2026-12-23.
Every speed below is someone else's measurement unless it says "ours". Lapilli has never run on hecate.

## Arsonist summary

- **Build the two-card version now, as a challenger.** It takes the `agent-deep` lane only during a test window. The vLLM deep thinker stays the default until Tinfield beats it.
- **The third card is one changed line in Lapilli** (`"gpu": "0,1,2"`) and a real change in Orion's code.
- **Promoting Tinfield needs a gateway change even on two cards.** The gateway refuses `deep.thinker.v1` unless the engine is the 27B on exactly two cards. The tests do not need it: they use the operator lane.
- **Do not copy the README command to three cards.** `--peer-exclusive` is refused with more than one helper card.
- **Do not promise a speed-up from card three.** It should move the last quarter of the experts from RAM to GPU. It also turns off a two-card optimisation. Measure it, and give the card its own job if it does not pay.
- **The case for Tinfield is quality, not writing speed.** The current model already writes at 104-190 tokens/s on hecate (ours). Tinfield's published figure is 103-147.

## Current architecture

| Thing | Today |
|---|---|
| Cards | 2 x V100-SXM2-32GB, joined by NVLink, both PCIe 3.0 x16, both on CPU socket 1 (CPUs 20-39, 60-79) |
| RAM | 183 GB, about 90 GB per socket |
| Lane | `agent-deep`, port 8021, both cards, one request at a time |
| Engine | vLLM, Qwen3.8 27B plus a DFlash2 drafter, 262,144 context, about 29.5 GB used on each card |
| Path | gateway -> lane door on 8021 -> engine on `127.0.0.1:18021` |
| Free disk | `/mnt/models` (NVMe) 231 GiB, `/mnt/docker` (SSD) 653 GiB |

The Strata challenger already has the pattern this needs: its own compose file, a wrapper that refuses to start beside vLLM, a private pool config, and an announcer. This design copies that pattern. It does not add a new kind of service.

### How Lapilli uses the cards

In `peer` mode the first card runs every layer. The others hold experts (the parts of the model picked per token) and compute them. It allows up to four cards for this model. Experts that fit on no card stay in RAM.

| | Two cards | Three cards |
|---|---|---|
| All experts (Q4_K_XL) | 71.7 GiB | 71.7 GiB |
| On GPU | 54.5 GiB (measured by a user at 262K context) | about 84.8 GiB of room, so all of them (estimate) |
| Left in RAM | 17.1 GiB | 0 (estimate) |
| With the context completely full | about 24 GiB in RAM (estimate) | about 6 GiB of room to spare (estimate) |
| Two-card hot-expert sharing | on | **off** (`src/models/qwen4exp/load/model.cpp:142`) |

The estimates use 24.2 GiB of experts on the main card, 30.3 GiB on each helper, and 32 KiB of context memory per token.

## Missing questions

None of these block the two-card build.

1. **Which slot does the third card go in?** It is also an SXM2 32 GB V100 (Juniper, 2026-12-24). If it lands on CPU socket 0, its traffic crosses between the CPUs, and the CPU pinning below needs a second look.
2. **If three cards do not beat two, what does card three do?** My recommendation: give it its own lane, decided after the test.
3. **How much heat can the closet take?** Three cards can draw 900 W at the default 300 W each. `config/projects/hecate_sessions.yaml` still has no closet limit. My recommendation: start all three at 200 W, then raise only if the closet stays cool.

## Proposed schema / API changes

No bus channel, database or message schema changes.

### 1. A `lapilli` backend

Add `lapilli` to the engine kinds the pool, gateway and announcer know. Lapilli's `/props` already reports what discovery reads: model file, slots, context, vision.

Do not label it `strata`. For Strata the gateway takes the JSON schema off and repairs the answer afterwards. Lapilli holds output to the schema while it writes. The Strata label would throw that away.

### 2. One config file per card count

`services/orion-lapilli-host/config/hecate-2x.json`:

```json
{
  "version": 2,
  "models": [{
    "alias": "tinfield-1-q4kxl",
    "model": "/models/lapilli/Tinfield-1-Q4_K_XL.basalt",
    "gpu": "0,1",
    "gpu-mode": "peer",
    "kv": "int8",
    "max-context": 262144,
    "max-running": 1,
    "mmap-experts": true,
    "resident-experts": true,
    "pool-workers": 19,
    "vram-reserve-mib": 700,
    "ram-reserve-mib": 16384,
    "vision": "off"
  }],
  "server": { "port": 8080, "allowed-host": ["*"], "update-check": false }
}
```

`hecate-3x.json` is the same file with `"gpu": "0,1,2"`. A test compares the two and fails on any other difference.

Why these values:

- **No `peer-exclusive` in either.** It saves RAM that hecate has spare, and three cards refuse it. Leaving it out of both keeps the comparison fair. Run A below tests it once, on two cards.
- **`max-context`** is set because the engine's own default is 8,192.
- **`pool-workers` 19** is one socket's 20 cores minus one, matching the CPU pin. I did not find whether Lapilli's automatic count respects a container's pin.
- **No idle sleep.** Lapilli lists a fault where it can lose the second card's experts until a restart.
- **`allowed-host`** is open because only the lane door can reach the loopback port. **`update-check`** is off because it calls out once a day.

### 3. Three cards in the pool (second patch, when the card is in)

- Add `hecate-gpu2` to `config/gpu_pool.yaml` as a card with no role. Leave `agent-deep` on two cards, because vLLM's setup must match its card count exactly.
- Teach `stage_pool.py` to render a private three-card candidate for `lapilli`. It allows only 1, 2 or 4 cards today.
- The gateway check below must also accept three cards.

### 4. The gateway check (promotion patch, for two cards or three)

`deep_grant_ready` in `services/orion-llm-gateway/app/pool_placement.py:98` accepts a grant only when its model and profile are both named `deep.thinker.v1` and it holds exactly two cards. Lapilli reports its pack's file name, so it fails on the name at any card count.

- **During the test window this is what we want,** as a second lock. The first is the private pool config: with both cards un-lent, only `operator_agent_deep` gets a seat, so a named deep thinker call waits (60 s over HTTP, 300 s on the bus) and fails without reaching the unproven model. **Both cards were lent on 2026-12-24.** While they are lent the private config does not hold: borrowed work would run on Tinfield. The runbook un-lends them first.
- **At promotion it must change first.** It should compare the grant with the role's configured cards and the promoted profile. Without this, promoting Tinfield makes every deep thinker turn fail.

## The build

### Files on disk

| File | Size | Where |
|---|---:|---|
| Tinfield Q4_K_XL GGUF, revision `ea53c4c6` | 111 GB | `/mnt/docker/lapilli-build` |
| Flash-Next Q4_K_XL pack (source of the drafter) | 115 GB | `/mnt/docker/lapilli-build` |
| Finished Tinfield pack | 115 GB | `/mnt/models/lapilli` (NVMe: it is read for every token) |

All three do not fit on the NVMe drive. Only the finished pack needs to be there. After it verifies, ask Juniper before deleting the other two.

```bash
python3 tools/convert/convert.py --gguf /build/tinfield/tinfield-1-Q4_K_XL-00001-of-00006.gguf --sections-from /build/Qwen3.8-FN-UD-Q4_K_XL.basalt --compat-bf16 --name "Tinfield-1 Q4_K_XL" --out /models/lapilli/Tinfield-1-Q4_K_XL.basalt
```

The result must be 115,250,943,691 bytes and pass `convert.py --verify`.

### Image

Build Lapilli's own Dockerfile from commit `255981e`, with `BASALT_MODELS=qwen4exp` (the only family needed) and `SPEECH_CPP=` empty (no voice). It carries CUDA 12.6, so hecate needs nothing installed. Build time is unknown here: the author reports 14 minutes for all families, and one user about two hours for part of it.

The build, downloads and conversion do not need a GPU, so vLLM can stay up. They do use hecate's CPU and disk, so run them pinned to socket 0.

### Container

- Same shape as the Strata challenger: `runtime: nvidia`, `cpuset: 20-39,60-79`, unlimited locked memory, a 120 s stop.
- Publishes on `127.0.0.1:18021`, behind the existing lane door. The old Strata challenger took 8021 itself; do not copy that part. `hecate-deep.sh stop` stops that door along with vLLM, so `hecate-lapilli.sh up` must start it again before the engine.
- **Leave direct card-to-card copying off,** which is the default. It returned wrong data on the author's V100s. A later run may turn it on, but only after a byte-exact copy test passes on every pair of our cards.

## Test plan

All calls go through the gateway under an operator lease, like the November runs. Reuse `deep_context.py`, `deep_quality.py` and `deep_operations.py`.

| Run | Cards | What changes | Question |
|---|---|---|---|
| A | 2 | README flags, with `peer-exclusive` | Do we match the published speed? |
| B | 2 | `hecate-2x.json` | The two-card baseline |
| C | 3 | `hecate-3x.json` | Does card three pay? |
| D | 3 | C with `gpu-mode: split` | Only if C reads prompts slower than B |

C has a known risk. On an older version, one user's prompt reading fell from 882 to 307 tokens/s when a fourth card put every expert on GPU. It was one run each, on 16 GB cards. Three of our cards would also put every expert on GPU.

For each run record: writing speed, time to first word at 8K, 32K, 132K and 245K, the start log's `experts live in` line, memory on each card, RAM per CPU socket, watts, and closet temperature.

**Task quality needs a harder set.** Both models would likely score full marks on the current one. Use 30 repo tasks with hidden tests, the same tasks for both models, scored by the tests and by no outside model. Nobody has published Terminal-Bench or DeepSWE scores for this Q4 build; the model card's scores are for the full-size weights.

## Files likely to touch

**Patch 1, two cards**

- `services/orion-lapilli-host/`: README, `.env_example`, `docker-compose.hecate.yml`, `config/hecate-2x.json` and its run A variant, `scripts/hecate-lapilli.sh`, `build_image.sh`, `build_pack.py`, tests
- `config/llm_profiles.yaml`: one challenger profile, marked UNVERIFIED
- `orion/gpu_pool/config.py`, `orion/gpu_pool/discovery.py`: the new backend
- `services/orion-llm-gateway/app/`: `llm_backend.py`, `profiles.py`, `structured_output.py`, `passthrough_proxy.py`
- `services/orion-llamacpp-host/app/`: `settings.py`, `profiles.py`, `main.py` (announcer only)
- `services/orion-vllm-host/scripts/stage_pool.py` and `hecate-deep.sh` (each engine's wrapper refuses to start beside the others)
- `docs/runbooks/hecate-deep-thinking.md`

**Patch 2, three cards**

- `config/hecate-3x.json`, `config/gpu_pool.yaml`, `stage_pool.py`
- `config/biometrics/node_catalog.yaml` (hardware line), and a check that `gpu2_*` readings arrive from hecate

**Promotion patch, only if Tinfield wins**

- `services/orion-llm-gateway/app/pool_placement.py` and its tests, `config/gpu_pool.yaml` (the `agent-deep` backend and cards)

## Non-goals

- Replacing vLLM as the default in either patch. Promotion is a separate decision and a separate change.
- circe's lanes, Lapilli's voice and image features, and more than one request at a time.
- Automatic switching between engines.
- Lower-quality Tinfield builds. The 72 GB one is smaller, but I have not checked that Lapilli can convert it.

## Acceptance checks

**Before vLLM stops**

1. The pack has the exact size above and verifies. **Passed 2026-12-23.**
2. `--gpu-plan` accepts the config. **Passed 2026-12-23 for both configs.** This checks card selection only; it does not catch a bad `peer-exclusive`.
3. **vLLM can come back as it is now. Today it would not.** The live container gets its DFlash2 drafter from a file mounted by hand (`.orion/hecate-dflash-profiles.yaml` on hecate). The image `deep-1cat-1.5.3` has no drafter in its built-in profile (checked 2026-12-23), and the compose file that mounted it is no longer on main. Recreating the container the documented way would return the slow version (38-48 tokens/s). Fix first: rebuild the image from current main, keep the old one under another tag, and check that the new image's profile has `method: dflash` under `deep.thinker.v1`. **Built 2026-12-23** as `deep-1cat-1.5.3-dflash`: same packages and same vLLM command line as the live container. The name swap (runbook) is still to do.
4. Juniper has said yes to that window, knowing its length: about 3 hours for runs A and B with rollback (estimate, hard stop at 3 hours). It takes the deep thinker lane down until rollback. The 30 paired tasks need their own window.

**Two cards work**

5. The pool shows the role `confirmed`: Tinfield pack, one slot, 262,144 context.
6. The start log shows experts on both cards. Run B is within 15% of the published 103 and 147 tokens/s.
7. Context 36/36, quality 12/12, the operations checks, and one JSON-schema request all pass. A real Claude Code turn with tools finishes on the operator lane, and its record shows the effort Lapilli applied, not only that the turn ended. Checked offline on 2026-12-24 with Lapilli's own code and this pack's template: `high`, `xhigh` and `max` all become `xhigh`, the same as the gateway's map for the 27B; `low` and `medium` are kept; an unknown word is a 400. `check_deep_protocol.py` tests vLLM's own request checks, so it says nothing about Lapilli. The whole request was checked offline too: the body Claude Code 2.1.358 sends (21 tools, adaptive thinking, `context_management`, `effort: high`, streaming), a second turn with a tool result, and its token count all return 200 from Lapilli's own HTTP server with this pack's template and a stand-in engine. Claude Code sends no `output_config.format`. Lapilli refuses `format: {type: text}` with a 400 and takes only `json_schema`. Also one check that must fail: send a schema request with a `max_tokens` too small for the answer, so the JSON is cut. The record must show `length`, and `parse_finalize_reflection_payload` must raise on that text.
8. Rollback works: vLLM confirmed again, with one real deep thinker turn.

**Three cards work**

9. `nvidia-smi topo -m` is recorded and the main card is one with a full x16 link.
10. The start log shows experts on three cards and 0 GiB in RAM.
11. Only if three cards are promoted: a gateway test proves `deep.thinker.v1` accepts the promoted model and card count, and refuses any other.

**Decisions** (my proposed lines; change them before the runs, not after)

| Decision | Rule |
|---|---|
| Three cards over two | Writing speed or time to first word at 132K improves by 15% or more, and neither gets more than 5% worse. Five repeats |
| Tinfield over the 27B | It wins the 30 paired tasks with p < 0.05 (exact McNemar test), and every check in 7 passes |
| Anything else | Keep the 27B as default. A tie on 30 tasks does not prove the models are equal |

## Rollback

Stop Lapilli, then start the stopped vLLM container again: it is the one proven today. The rebuilt image is the second way and the old image with the drafter file mounted is the third. All three are written out in the runbook, "Lapilli challenger", step 4. Then restart the pool and gateway from their base config, and release the hold only after the pool confirms the 27B.

## Recommended next patch

Patch 1. The code, image, downloads and conversion can all be finished with vLLM running. Then one approved window covers runs A and B. Patch 2 waits for the card.
