# orion-lapilli-host

Runs Tinfield-1 (a fine-tune of Qwen3.8-Flash-Next for terminal work and long software tasks) on
[Lapilli](https://github.com/chris83-dev/lapilli-v100), on hecate's two V100s. It is a **challenger** for the
`agent-deep` lane. The vLLM deep thinker stays the default, and only one of them can run at a time.

The image and the model pack are built and verified on hecate (2026-12-23). In a debug lane on 2026-12-25 it did 30
paired repo tasks (27 passed; the 27B passed 22; exact McNemar p = 0.125, so no winner). Design, test plan and decision rules:
[the spec](../../docs/superpowers/specs/2026-12-23-lapilli-tinfield-hecate-2x-3x-v100-design.md). How to run a test
window: [the runbook](../../docs/runbooks/hecate-deep-thinking.md), "Lapilli challenger".

| File | What it does |
|---|---|
| `docker-compose.hecate.yml` | the engine, and the announcer that tells the GPU pool about it (the announce-only mode of `orion-llamacpp-host`) |
| `config/hecate-2x.json` | engine settings for two cards |
| `config/hecate-2x-peer-exclusive.json` | the same plus `peer-exclusive`, for test run A |
| `scripts/hecate-lapilli.sh` | the way to start and stop it; refuses to start beside vLLM or Strata |
| `scripts/build_image.sh` | builds the image on hecate from Lapilli commit `255981e` |
| `scripts/build_pack.py` | downloads the sources, makes the model pack, checks every hash |

The compose file holds every value and nothing here is secret. The deploy wrapper insists on a `.env`, so
`hecate-lapilli.sh` copies `.env_example` to `.env` when it is missing.

The gateway sends it OpenAI and Anthropic calls. For calls that come over the bus, the gateway puts a JSON schema in
OpenAI's named form, the only one Lapilli reads. Lapilli holds the answer to the schema while it writes, so the gateway
does not repair its answers as it does Strata's. A direct HTTP caller's `response_format` is passed on unchanged:
`{"type": "json_object", "schema": …}` is accepted, but its schema is ignored.

## Swap it in

The pool gives Orion's work on `agent-deep` to vLLM's deep thinker, or to a model whose profile in
`config/llm_profiles.yaml` says `serves_role: agent-deep`. It follows the one that announces itself, so a swap changes
hecate only: nothing on athena restarts, in either direction. That needs a pool, a gateway and a Lapilli announcer built
from a version that has `serves_role`.

Every step is a live change: Juniper's yes first. Deep Thinker chat is down while the engines change.

1. On athena, take the lane out of Orion's work, and wait until its running work has left (at most 10 minutes):
   `.venv/bin/python scripts/gpu_debug_lane.py open agent-deep --minutes 120 --backend lapilli --purpose "swap to Tinfield"`
2. On hecate: `services/orion-lapilli-host/scripts/hecate-lapilli.sh build` (the announcer must know the profile), then
   `services/orion-vllm-host/scripts/hecate-deep.sh stop`, then
   `LAPILLI_PROFILE=tinfield-1-q4kxl-lapilli-2xv100-hecate services/orion-lapilli-host/scripts/hecate-lapilli.sh up -d`
3. When Hub's GPU panel shows the model as confirmed, on athena: `scripts/gpu_debug_lane.py close agent-deep`, then
   `scripts/gpu_debug_lane.py accept agent-deep tinfield-1-q4kxl-lapilli-2xv100-hecate`. From here it does Orion's work.

To go back, do the same with `--backend vllm`, `hecate-lapilli.sh stop`, vLLM started as in
[the runbook](../../docs/runbooks/hecate-deep-thinking.md), "4. Go back" (a plain `docker start` works only for a container
that publishes 8021 itself: check first), and `accept agent-deep deep.thinker.v1`. Always give `LAPILLI_PROFILE` on a later `up` too: without it the engine counts as
a test engine and the lane gets no work.

### Before a swap: does the model answer every step?

`evals/lane_requests.py` builds one request of every kind that can land on this lane, with each caller's own code. The
tests hold them to Lapilli's rules. `evals/claude_requests.py` does the same for Claude Code runs (curiosity, readings,
letters, Deep Thinker chat), against Lapilli's real server code with a scripted model. What the model itself writes only a
live run shows: `evals/run_lane_replay.py` sends every kind three times and counts the answers its caller could use. Run
it on both models and compare.

**Do not `accept` the new model before all of this was seen on it, live, and Juniper said yes:**

1. `run_lane_replay.py` on both models. Every kind is usable every time (exit 0), or the 27B fails that same kind too.
2. One real curiosity run, one reading, one letter and one Deep Thinker chat, each finished and read by a person.
3. One turn shaped like Orion's own: it calls one of Orion's MCP tools, gets the answer and uses it. Then that session is
   stopped and picked up again with `--resume`, and still knows what the tool said. No runner does this yet.
4. One turn that opens a picture. Neither this pack nor the 27B can see, so Orion must say they could not see it and
   must not describe it.
5. The replay's rows for thinking: no thought where a request said off, some where it said on, and the time of the slowest
   thinking judge.

Whoever does the swap runs them in the debug lane and posts the results, failures included, on the pull request or in
`docs/bench/`.

## Build it (hecate, no GPU needed, vLLM can stay up)

The sources (242 GB) go in the Docker volume `orion-lapilli-build`. The finished pack (115 GB) goes in
`/mnt/models/lapilli`, on the NVMe drive.

```bash
services/orion-lapilli-host/scripts/build_image.sh
mkdir -p /mnt/models/lapilli
docker run --rm --init --cpuset-cpus 0-19,40-59 -v orion-lapilli-build:/build -v "$PWD/services/orion-lapilli-host/scripts/build_pack.py:/build_pack.py:ro" python:3.12-slim python -I /build_pack.py fetch
docker run --rm --init --network none --user "$(id -u):$(id -g)" --cpuset-cpus 0-19,40-59 --entrypoint python3 -v orion-lapilli-build:/build:ro -v /mnt/models/lapilli:/models -v "$PWD/services/orion-lapilli-host/scripts/build_pack.py:/build_pack.py:ro" orion-lapilli-host:255981e -I /build_pack.py convert
```

`fetch` resumes if it stops. `convert` gives the pack its final name only after it matches Lapilli's published
size and SHA-256.

## Tests

```bash
python3 -m pytest services/orion-lapilli-host/tests -q
```
