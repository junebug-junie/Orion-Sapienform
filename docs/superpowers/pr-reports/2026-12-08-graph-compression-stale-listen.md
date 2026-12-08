# PR report: graph-compression stale listener attaches

## Summary

- `OrionBusAsync.subscribe` takes channel names and yields a pubsub. The stale listener passed its handler as a second argument, so the subscription never attached.
- The listener now uses `async with bus.subscribe(channel)` and reads messages, the same shape as the other bus listeners.
- A dropped socket resubscribes. A bad message is skipped. A mark is written to `stale_queue`.
- Nothing in the repo publishes `orion:graph:compression:stale` yet. This does not close issue #4623. A mark can be consumed after deploy. Artifacts stay at 0 until a producer exists.

## Outcome moved

A stale mark on `orion:graph:compression:stale` reaches `stale_queue`. Before this, the listener task died on subscribe and the queue stayed empty even if something published.

## Current architecture

The worker summarizes only rows in `stale_queue`. The only trigger left is `orion:graph:compression:stale`. The listener called `await bus.subscribe(channel, handler)`. That method is an async context manager of channel-name strings. The handler never ran.

## Architecture touched

`services/orion-graph-compression` listener, the channel note, the service README.

## Files changed

- `services/orion-graph-compression/app/stale_listener.py`: subscribe to the channel, decode the envelope, enqueue scope, region, and reason.
- `services/orion-graph-compression/tests/test_stale_listener.py`: a mark is enqueued, a bad message is skipped, a dropped socket resubscribes, a missing reason uses the default. The handler is not passed as a channel name.
- `services/orion-graph-compression/README.md`: the listener attaches; there is still no producer.
- `orion/bus/channels.yaml`: the comment matches that. `producer_services` stays empty.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: the existing consumer actually subscribes.
- Compatibility notes: payload fields stay `scope`, `region_id`, `reason`. A missing reason is `explicit_stale_mark`.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not required.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider \
  services/orion-graph-compression/tests/test_stale_listener.py \
  services/orion-graph-compression/tests/test_store_staleness.py
6 passed.
```

## Evals run

```text
No eval for the listener. The unit test is the gate. A live mark after deploy is still UNVERIFIED until this merges and the service is rebuilt.
```

## Docker/build/smoke checks

```text
No image built. Deploy only from clean primary main after merge:
scripts/safe_docker_build.sh orion-graph-compression up -d --build
```

## Review findings fixed

- Finding: none from a second reviewer. This session did not spawn a review subagent.
  - Fix: the test pins the subscribe contract (channel names only) and the enqueue.
  - Evidence: `test_stale_listener.py` passed.

## Restart required

```bash
# After merge, from the clean primary main checkout:
scripts/safe_docker_build.sh orion-graph-compression up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: issue #4623 also says nothing publishes the channel. Fixing the listener does not by itself write `compression_artifacts`.
- Mitigation: the channel comment and the README still say there is no producer. The issue stays open until a publisher exists and a row appears.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4690
