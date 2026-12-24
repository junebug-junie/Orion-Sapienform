## Why this exists

Hecate's two graphics cards can only run the 27B deep thinker today, and nobody can test whether a stronger model would do the work better. Tinfield-1 is tuned for terminal work and long software tasks. It needs an engine, Lapilli, that Orion's pool and gateway do not know. This adds the engine as a challenger that can be tried in a test window.

## The broader arc

Hecate's deep reasoning lane (`docs/runbooks/hecate-deep-thinking.md`): the best slow, long-context model that two (soon three) V100s can hold. The design for this part is `docs/superpowers/specs/2026-12-23-lapilli-tinfield-hecate-2x-3x-v100-design.md`. This is its Patch 1, two cards.

## What came before

- PR #3359 added the last challenger, Strata, with its own compose file, start script and private pool config. This copies that pattern.
- PR #3361 made the 27B with its DFlash2 drafter the live deep thinker. That is the model Tinfield has to beat.
- PR #5176 made a deep thinker turn run entirely on hecate, so that lane now carries whole turns.

## Related tickets

No ticket asks for this. Juniper asked for it directly on 2026-12-23.

## What this changes

Juniper, or a coding session she approves, can start Tinfield-1 on hecate in place of the 27B for a test and go back afterwards. Until someone does, nothing about Orion's answers changes.

## What this does not do

- It does not make Tinfield the default. The gateway still refuses `deep.thinker.v1` for any engine but the 27B, on purpose. Promotion is a later patch.
- It does not stop vLLM or start Lapilli. Lapilli has not served one request on hecate: speed and quality there are **UNVERIFIED**.
- It does not cover the third card.

## Summary

- New engine kind `lapilli` in the GPU pool, the gateway and the announcer.
- New `services/orion-lapilli-host`: compose file, two engine configs, a start script that refuses to run beside vLLM or Strata, an image build script, and a model pack builder that checks every hash.
- vLLM's and Strata's start scripts refuse to run beside Lapilli.
- One challenger profile, marked UNVERIFIED.
- Bus calls send Lapilli the JSON schema in the only form it reads. It holds its output to the schema, so its answers are not repaired as Strata's are.
- Runbook steps for the test window, and for getting the current vLLM back.

## Outcome moved

A Tinfield test on hecate goes from impossible to one approved window. It also closes a rollback trap: recreating the live vLLM container the documented way would have returned the version without its drafter (38-48 tokens/s instead of 104-190).

## Current architecture

Gateway -> lane door on 8021 -> engine on `127.0.0.1:18021`. The pool learns what runs from an announcement and the engine's own `/props`. It knew `llamacpp`, `vllm` and `strata`.

## Architecture touched

GPU pool config and discovery, gateway request shaping, the announce-only mode of `orion-llamacpp-host`, hecate's start scripts, and a new compose service that starts only by hand.

## Files changed

- `services/orion-lapilli-host/`: the new service
- `orion/gpu_pool/config.py`, `orion/gpu_pool/discovery.py`: the engine kind
- `services/orion-llm-gateway/app/`: `llm_backend.py`, `profiles.py`, `structured_output.py`, `passthrough_proxy.py`
- `services/orion-llamacpp-host/`: announcer settings, and Strata's start script
- `services/orion-vllm-host/`: `hecate-deep.sh`, `stage_pool.py`, `sample_engine.py`
- `config/llm_profiles.yaml`: the challenger profile
- `docs/runbooks/hecate-deep-thinking.md`, the design spec, one CI step

## Schema / bus / API changes

- Added: `lapilli` as a backend value in the pool config, model profiles and announcer
- Removed: none
- Renamed: none
- Behavior changed: none for the existing engines
- Compatibility notes: no bus channel or message schema changed

## Env/config changes

- Added keys: `PROJECT` in `services/orion-lapilli-host/.env_example` (new service, nothing secret)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: created on the primary checkout from the template; `--check` exits 0
- skipped keys requiring operator action: none

## Tests run

```text
First commit, full suites: 866 pool + lapilli + compose, 772 gateway, 16 announcer, 57 vllm, 259 gpu-pool service (15 skipped): passed
After Orion's review: 33 passed (deep thinker + lapilli)
After the review fixes, touched suites only: 21 lapilli, 11 gateway image tests, 58 vllm, 48 lane door: passed
```

The three start-script fixes were broken on purpose, and the tests failed each time.

## Evals run

None yet. The evals are runs A and B of the spec. They need vLLM stopped, which needs Juniper's yes.

## Docker/build/smoke checks

- vLLM rollback image `orion-vllm-host:deep-1cat-1.5.3-dflash`, built on hecate from main `4957ff0dee`: its profile has `method: dflash`, `pip freeze` equals the live container's, and with the live container's settings it builds the same vLLM command byte for byte. It has not served a request.
- Image `orion-lapilli-host:255981e` built on hecate in about 30 minutes, pinned to CPU socket 0.
- Model pack built on hecate: 115,250,943,691 bytes, SHA-256 equal to Lapilli's published pack, 1,224 of 1,224 tensors checked, 0 differ.
- `--gpu-plan` in the built image, through Lapilli's own config loader: both configs accepted (peer mode, cards 0 and 1, 262,144 context). The same config changed to three cards was refused, as it should be with two cards in the machine. This loads no model.
- Thinking effort, checked with Lapilli's own code and this pack's chat template: `high`, `xhigh` and `max` become `xhigh`, `low` and `medium` are kept, an unknown word is a 400. No model was loaded.
- vLLM answered health checks throughout and its card memory did not move.

## Review findings fixed

- Finding: a missing `.env` broke every command of the new start script.
  - Fix: the script copies the template.
  - Evidence: test, red when undone.
- Finding: stopping vLLM's stack while Lapilli runs would close the lane door they share.
  - Fix: the door stays open while Lapilli is the live engine.
  - Evidence: test, red when undone.
- Finding: a full-size download with wrong bytes could never recover.
  - Fix: it is deleted and downloaded once more.
  - Evidence: test.
- Finding: the README convert step needed a folder it did not make.
  - Fix: `mkdir` added.
- Finding: the image build could tag source that is not the pinned commit.
  - Fix: it refuses unless the source is a clean checkout of that commit.
- Finding: docs and the engine sampler did not cover Lapilli.
  - Fix: both do now.
  - Evidence: sampler test.

From Orion's first review (3 questions):

- Finding: nobody had said what happens to a deep thinker turn during the window, or how long it is.
  - Fix: the runbook says both. A named turn waits, then ends as deferred; nothing catches it. About 3 hours (estimate), with a hard stop.
  - Evidence: pool simulation, and the gateway's wait settings.
- Finding, met while checking that: both hecate cards are lent today, and the private pool config does not un-lend them. Orion's ordinary work would have run on the untested model.
  - Fix: the runbook un-lends them first.
  - Evidence: new test in `test_deep_thinker.py` shows both cases.
- Finding: the way back relied on an image that never served, and the next step after it was written nowhere. The runbook even said to delete the file it needs.
  - Fix: three ways back, in order. The first is the stopped container that serves today.
  - Evidence: the third one's compose command was rendered, not run.
- Finding: "finishes" did not say how `effort: high` was handled.
  - Fix: the acceptance check now asks for the effort Lapilli applied.

From Orion's second review (3 questions):

- Finding: the runbook did not list who calls the deep lane by name, or say that Deep Thinker chat is down. It also said every lease was borrowed work, which a Deep Thinker turn on 2026-12-24 04:42Z made untrue.
  - Fix: a list of callers and what happens to each, including hecate project steps, which nobody had named.
  - Evidence: the callers in code, and the lane's 2,468 leases.
- Finding: only the effort words had been checked against Lapilli, not a whole Claude Code request.
  - Fix: none needed. The real request body works. Lapilli refuses `format: {type: text}`, which only our own gateway test sends.
  - Evidence: captured Claude Code 2.1.358 requests replayed through Lapilli's HTTP server in the built image, with a stand-in engine and no GPU.
- Finding: nothing told a slow load from a broken one, and the 20-minute unhealthy mark looked like a failure.
  - Fix: the runbook says what to look at, and when to stop.
  - Evidence: `/health` in the same setup answers 503 with a percent while loading, and 200 after.

From Orion's third review (5 questions):

- Finding: the first way back depends on the port the old container publishes, and nobody had shown it.
  - Fix: checked and recorded: `0.0.0.0:8021`, no door running. The runbook has the check and says what to do if it differs.
- Finding: runs holding a borrowed seat were missing, and nothing said to wait for them.
  - Fix: do not stop vLLM until the lane has no lease. Un-lending calls them back with 10 minutes to finish.
- Finding: only a passing JSON-schema request was planned.
  - Fix: acceptance check 7 now has one that must fail.
- Finding: nobody had shown that the sampler reads the right address, or that `totals-file: none` hides nothing.
  - Fix: none needed. `sample_engine.py` read `/metrics` from the built image's server with a stand-in engine: requests and totals were there. `experts` and the per-request writing speed come from the real engine, so they are UNVERIFIED.
- Finding: no memory limit for going back.
  - Fix: limits for free memory, swap and OOM kills in the runbook.

## Restart required

The new service starts only by hand. The usual pull rebuilds what shares the changed files (from `scripts/rebuild_affected_services.py --plan`):

```text
athena: orion-cortex-exec, orion-gpu-pool, orion-harness-governor, orion-llm-gateway, orion-mesh-guardian, orion-sql-writer, orion-durable-runs, orion-hub
circe:  orion-ai-town, orion-gpu-lane-controller (llamacpp hosts are not on its rebuild list)
hecate: pulled by hand only; do not run its generic rebuild
```

## Risks / concerns

- Severity: medium
- Concern: the first test window takes the deep thinker lane down, and the rollback image has not served a request.
- Mitigation: the container that serves today is kept stopped and is the first way back. The old image stays under its own tag. The window needs its own yes from Juniper.

- Severity: low
- Concern: Lapilli is young software from one author, and its published speeds are not ours.
- Mitigation: pinned commit, hash-checked model, challenger only.

## PR link

PR #5854: https://github.com/junebug-junie/Orion-Sapienform/pull/5854
