# orion-lapilli-host

Runs Tinfield-1 (a fine-tune of Qwen3.8-Flash-Next for terminal work and long software tasks) on
[Lapilli](https://github.com/chris83-dev/lapilli-v100), on hecate's two V100s. It is a **challenger** for the
`agent-deep` lane. The vLLM deep thinker stays the default, and only one of them can run at a time.

The image and the model pack are built and verified on hecate (2026-12-23). It served its first requests in a test window on
2026-12-24: [results](../../docs/bench/2026-12-24-lapilli-tinfield-hecate/README.md). Design, test plan and decision rules:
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
