# PR report: graph-compression stale listener attaches

## Summary

- `OrionBusAsync.subscribe` takes channel names and yields a pubsub. The stale listener passed its handler as a second argument, so the subscription never attached.
- The listener now runs under the shared `run_subscription` loop (`orion/core/bus/resilience.py`): resubscribe with backoff from 1 s to 60 s, failure counters, and a ping watchdog.
- Each mark is checked against `CompressionStalenessMarkV1`. A mark without `reason`, `source_service` or `ts` is logged as `stale_mark_rejected` and dropped. A valid mark logs `stale_mark_received` with its sender and is written to `stale_queue`.
- Nothing in the repo publishes `orion:graph:compression:stale` yet. This does not close issue #4623. A mark can be consumed after deploy. Artifacts stay at 0 until a producer exists.

## Outcome moved

A stale mark on `orion:graph:compression:stale` reaches `stale_queue`. Before this, the listener task died on subscribe and the queue stayed empty even if something published.

## Current architecture

The worker summarizes only rows in `stale_queue`. The only trigger left is `orion:graph:compression:stale`. The listener called `await bus.subscribe(channel, handler)`. That method is an async context manager of channel-name strings. The handler never ran.

## Architecture touched

`services/orion-graph-compression` listener, the channel note, the service README.

## Files changed

- `services/orion-graph-compression/app/stale_listener.py`: `run_subscription`, schema check, provenance log line, enqueue scope, region, and reason.
- `services/orion-graph-compression/tests/test_stale_listener.py`: drives the real `run_subscription` and the real `OrionCodec` with a real `CompressionStalenessMarkV1` envelope. A mark is enqueued, bad JSON is skipped, a dropped socket resubscribes, a mark missing required fields is dropped. The handler is not passed as a channel name.
- `services/orion-graph-compression/app/store.py`: comment says a scope-less mark re-clusters both scopes and an empty scope writes no artifact.
- `services/orion-graph-compression/scripts/publish_stale_mark.py`: publish one mark by hand for the live smoke.
- `scripts/sql/2026-12-08_grant_orion_readonly_graph_compression_queue.sql`: hand-applied grant so `orion_readonly` can read `stale_queue` and `compression_jobs`.
- `services/orion-graph-compression/README.md`: the listener attaches; there is still no producer.
- `orion/bus/channels.yaml`: the comment matches that. `producer_services` stays empty.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: the existing consumer actually subscribes.
- Compatibility notes: the listener now requires the registered schema. There is no default reason. No producer exists, so no sender breaks.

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
  services/orion-graph-compression/tests
61 passed.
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

- Finding (Orion review 1): fixed 1 s reconnect with no backoff or counter.
  - Fix: `run_subscription`.
  - Evidence: `test_a_dropped_socket_resubscribes_and_the_next_mark_lands`.
- Finding (Orion review 1): a missing reason was stamped with a default; `source_service` and `ts` were dropped.
  - Fix: schema check, no default, provenance in `stale_mark_received`.
  - Evidence: `test_a_mark_missing_required_fields_is_dropped_not_defaulted`.
- Finding (Orion review 1): the test faked the codec.
  - Fix: tests use the real `OrionCodec` and a real envelope.
  - Evidence: 61 passed.
- Code review subagent on commit `00f3f14044`: no material findings.

## Restart required

```bash
# After merge, from the clean primary main checkout:
scripts/safe_docker_build.sh orion-graph-compression up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: issue #4623 also says nothing publishes the channel. Fixing the listener does not by itself write `compression_artifacts`.
- Mitigation: the channel comment and the README still say there is no producer. The issue stays open until a publisher exists and a row appears.
- Live consumption is UNVERIFIED. Issue #4698 (verify-live, needs-juniper) holds the grant, deploy and one hand-published mark.
- Issues opened: #4698. Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4690
