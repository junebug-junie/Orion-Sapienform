# orion-lapilli-host

Runs Tinfield-1 (a fine-tune of Qwen3.8-Flash-Next for terminal work and long software tasks) on
[Lapilli](https://github.com/chris83-dev/lapilli-v100), on hecate's two V100s. It is a **challenger** for the
`agent-deep` lane. The vLLM deep thinker stays the default, and only one of them can run at a time.

The image and the model pack are built and verified on hecate (2026-12-23). It served its first requests in a test window on
2026-12-24: [results](../../docs/bench/2026-12-24-lapilli-tinfield-hecate/README.md). Design, test plan and decision rules:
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

1. On athena, take the lane out of Orion's work, and wait until its running work has left (at most 10 minutes). A run that
   needs longer is cut, waits for another seat and goes on there. If its session does not fit the new seat it starts again
   with a digest of at most 24,000 characters of what it had done, so pick a time without a long run on the lane:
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

Only `accept` after a debug lane asks for this. Nothing checks it when someone starts an approved profile on hecate
without a debug lane: the pool gives that model Orion's work as soon as it is confirmed. So never swap without the lane.

Whoever does the swap runs them in the debug lane and posts the results, failures included, on the pull request or in
`docs/bench/`.

### After a swap: which model answered?

`llm_call_usage` does not name it, but the lease does. This names the model for each call of the last day. Calls without a
turn id (tests on the route `operator_agent_deep`) stay empty. Compare the same routes before and after the swap.

```sql
with calls as (
  select call_id, correlation_id::text as turn, route, outcome, recorded_at from llm_call_usage
  where pool_role = 'agent-deep' and recorded_at > now() - interval '1 day'),
grants as (
  select turn_correlation_id::text as turn, created_at, detail->'grant'->>'profile_name' as model from gpu_pool_events
  where event = 'granted' and role = 'agent-deep' and created_at > now() - interval '2 days'),
named as (
  select distinct on (c.call_id) c.call_id, c.route, c.outcome, g.model
  from calls c left join grants g on g.turn = c.turn and g.created_at <= c.recorded_at
  order by c.call_id, g.created_at desc)
select model, route, outcome, count(*) from named group by 1, 2, 3 order by 4 desc;
```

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
