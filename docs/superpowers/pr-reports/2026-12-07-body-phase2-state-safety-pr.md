# PR report: honest physical body state, and no replayed motion

## Summary

- Listen on the Pi now builds a `PhysicalBodyStateV1` from Uno lines. Battery and the E_STOP latch stay `not_fitted`. A quiet port becomes `stale`, then `unreachable`. A dropped USB read writes that unreachable snapshot before the process exits.
- The same snapshot is written to a local mirror file and, when `ORION_BUS_URL` is set, published on `orion:physical_body:state`. A down bus keeps one pending row and does not stop listen.
- Orion motor commands are refused while the latch is not fitted. A repeated command id, an expired command, a stale or closed serial link, RC on the wire, a down bus, or autonomous exploration also produce no `m` line. Local `stop` still does. Attended `nudge` is unchanged and still needs `--i-am-present`.
- This is not a Phase 2 exit. The latch is not fitted (issue #4449). Hermes listen with the CH340 present is UNVERIFIED. Hub does not subscribe yet (issue #4569).

## Outcome moved

A dead serial link can no longer leave the last file saying the body was just seen. A repeated or expired command cannot become wheel bytes. Orion still cannot drive.

## Current architecture

`orion-body-runtime` only parsed `mode=` lines and printed them. The state channel existed with consumer `*`, and nothing published it. Firmware v1.2 already drops a Pi command when its timer ends, and RC sticks win on the Uno. The Pi did not remember command ids, and a USB unplug left the last journal line as the only record.

## Architecture touched

- Service: `services/orion-body-runtime` (listen, state build, outbox, mirror, Redis PUBLISH).
- Contract: `orion:physical_body:state` consumer is now `orion-body-runtime` (the mirror). Not sql-writer. Not Hub.
- Organ `physical_body` still does not emit Temporal Self events. The exemption stays, with the reason updated.
- Firmware sketch is unchanged. The wire format is still v1.2.
- No Cortex call. No new PartKind.

## Files changed

- `services/orion-body-runtime/app/session.py`: listen owner. Builds state, writes the mirror, queues one pending bus row.
- `services/orion-body-runtime/app/state_build.py`: honest leaves from telemetry plus Atlas.
- `services/orion-body-runtime/app/freshness.py`: 0.5 s observed, 3 s stale, then unreachable.
- `services/orion-body-runtime/app/safety.py`: the motion door. Atlas latch only. No fitted switch.
- `services/orion-body-runtime/app/outbox.py`: one unpublished state snapshot, plus local outcome lines.
- `services/orion-body-runtime/app/bus_publish.py`: tiny Redis PUBLISH. No new package.
- `services/orion-body-runtime/app/cli.py`: listen polls freshness; empty read or serial error marks the link dead and exits 1.
- `services/orion-body-runtime/tests/test_phase2_safety_publish.py`: the safety proofs.
- `services/orion-body-runtime/evals/replay_safety_eval.py`: replay, closed link, quiet port, not_fitted.
- `orion/bus/channels.yaml`: named consumer, Phase 2 description.
- `config/integration/organs.yaml`: publish is not Temporal Self.
- `services/orion-body-runtime/docker-compose.yml`: state volume and paths.
- `services/orion-body-runtime/Dockerfile`: copies the three Orion modules the state check imports.
- `.github/workflows/orion-body-runtime-tests.yml`: runs the new tests, the eval, and the channel catalog.

## Schema / bus / API changes

- Added: none. Schemas are the Phase 1 contracts.
- Removed: consumer `*` on `orion:physical_body:state`.
- Renamed: none.
- Behavior changed: the runtime may PUBLISH `PhysicalBodyStateV1`. Silence is still "never published," not calm.
- Compatibility notes: Hub and sql-writer are not subscribers. A Redis pub/sub message with nobody listening is dropped. The mirror file and the outbox on Hermes are the durable copy. Issue #4569 stays open for a Hub reader.

## Env/config changes

- Added keys: `ORION_BODY_OUTBOX`, `ORION_BODY_DEDUPE`, `ORION_BODY_STATE_MIRROR`, `ORION_BODY_PUBLISH` (default 1).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys orion-body-runtime` then `--check` (exit 0). The service had no `.env`; one was created from the example on the primary checkout (gitignored). Re-run `--check` after commit so the ok line is recorded for HEAD.
- skipped keys requiring operator action: `ORION_BUS_URL` is still empty in that new file. Set it on Hermes to the Tailscale Redis URL before expecting a bus publish. The script does not write that key.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -c "import pytest; raise SystemExit(pytest.main(['tests','-q','--tb=short']))"
# services/orion-body-runtime: 32 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -c "import pytest; raise SystemExit(pytest.main(['tests/test_physical_body_bus_catalog.py','-q']))"
# 2 passed

docker compose -f services/orion-body-runtime/docker-compose.yml config
# devices /dev/ttyUSB0, listen, state mirror path, named volume
```

## Evals run

```text
PYTHONPATH set by the script itself
python services/orion-body-runtime/evals/replay_safety_eval.py
# replay_safety_eval ok: not_fitted held, quiet port unreachable, replay/disconnect produced no motion
```

## Docker/build/smoke checks

```text
docker compose -f services/orion-body-runtime/docker-compose.yml config
# devices /dev/ttyUSB0, listen, state mirror path, named volume

scripts/safe_docker_build.sh orion-body-runtime build
# image orion-body-runtime-orion-body-runtime built
# sha256:4db26fa70e0e01bfef658a03a509cc5b74b1481976096d443b742d6131d4b4fa

docker run --rm --entrypoint python orion-body-runtime-orion-body-runtime -c "from app.session import BodySession; ..."
# import-ok PhysicalBodyStateV1

Live container up: not run. This machine is Athena. Body runtime stays off here.
Hermes CH340: UNVERIFIED.
```

## Review findings fixed

- Finding: a USB unplug (empty read or serial error) left the mirror saying `observed`, and the read loop could spin.
  - Fix: that read raises `SerialLinkDown`. Listen writes an unreachable snapshot, then exits 1 so Compose can retry the port.
  - Evidence: `test_empty_read_raises_link_down`, `test_closed_link_refuses_and_listen_marks_unreachable`.
- Finding: `latch_fitted=True` could build an `m` line while Atlas still says the latch is not fitted.
  - Fix: the argument is gone. The door calls `e_stop_latch_fitted()` only. Tests that need one accepted command monkeypatch that function inside the test process.
  - Evidence: `test_orion_motion_refused_while_latch_not_fitted` still expects `e_stop_not_fitted` and empty bytes. Replay uses the monkeypatch and then expects `replayed_command_id`.
- Finding: the replay test never closed the link, and the stale test did not go through `session.admit`.
  - Fix: stale and unreachable go through `session.admit` after the clock moves. `on_serial_closed` expects `serial_closed` and no bytes. The eval sends the same command id twice.
  - Evidence: those tests and `evals/replay_safety_eval.py` exit 0.

## Restart required

```text
No restart on Athena or Circe.
```

After merge, on Hermes only, and only if `/dev/ttyUSB0` is the CH340 again:

```bash
scripts/safe_docker_build.sh orion-body-runtime up -d --build
docker logs --tail 80 orion-orion-body-runtime
```

Expect `listen opened` and a mirror file. Do not treat that as E_STOP proof. Attended nudge still needs `--i-am-present`.

## Risks / concerns

- Severity: high if someone reads the mirror on Hermes before this is deployed and the cable is in. Today there is no live publish.
- Concern: Phase 2 is not exited. The latch is not fitted. RC-without-Pi and rail voltages stay as the wiring doc left them. The channel's only consumer is this same service until Hub (issue #4569). A pub/sub publish with no remote subscriber is dropped; the file is the copy.
- Concern: the accept path can still return motor bytes inside a test that monkeypatches the latch function. Nothing in listen or nudge calls `admit`. There is no environment switch.
- Mitigation: do not deploy this image on Athena. Do not claim Orion can see the body or that E_STOP works until Hermes logs and a fitted latch say so.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4628
