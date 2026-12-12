## Why this exists

A move at the car is supposed to answer a target called `world:body`, and nothing publishes that target, so the link never fires. Talk already uses the one attention slot. If the car session had to win that slot, talk would lose it.

## The broader arc

The body car arc: Orion has a car body and can ask for one small move while Juniper is there. The parent plan is `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Phase 7 keeps a live car session in mind while talk continues. PR #4986 is the design. This pull request is the first code from that design. The speech path is a different design, PR #5022, and this pull request only records that the speaker is really there.

## What came before

- PR #4763 named `world:body` as the loop a car act answers, and nothing published it.
- PR #4964 made the Hub read the car's real answer to a move.
- PR #4986 decided the session is a hold beside the turn-toward winner, not a rival for that slot, and recorded that this car will never have a battery meter.
- PR #5022 designed looking and talking in one session, and left the speaker unverified until `/proc/asound` was read.

## Related tickets

- Car acts bind to `world:body`, and nothing publishes it, so a move never stamps that loop (issue #4767). This pull request adds the hold the bind reads, and ships that hold turned on. It does not close the issue: no live move has stamped it yet, and the broadcast log may still be stopped.
- The attention broadcast log stopped on 2026-12-10, so nothing can stamp from a fresh row until that loop writes again on its own (issue #5004). Turning the hold on does not restart that loop. The hold is on the next row the loop writes.
- The stamp ceiling of 360 seconds is the setting that covers the slow gap clusters named in the broadcast-period ticket (issue #3456).
- The audio leaf could not report a speaker, and the declared mic fact said the speaker was absent (issue #5031). `/proc/asound` on hermes on 2026-12-12 shows a USB playback device on card 4. This pull request changes the probe, the declared fact, and the test together. Fixes #5031.
- A quiet tick on the explore-talk clock is not stored (issue #5034), and a car websocket can claim it is the car with no credential check (issue #5035). Both still block the speech bridge. This pull request does not build that bridge.
- Orion's chat turn still cannot call the move verb (issue #4932). This pull request does not add that surface.
- The old battery allowance is already closed (issue #4448). The state reason now cites Juniper's 2026-12-11 decision that this car will never have a meter.

## What this changes

A saved attention row can carry the car session beside the chat winner, and a car act can stamp that hold instead of the chat slot. The switch ships on, so a second pull request is not required to enable it. Hub drops those three fields on the message it sends to thought, so an older thought does not fail the turn. The declared body says the hermes speaker is fitted, from the card 4 playback section. None of this is on the running containers yet. UNVERIFIED as live behavior.

## What this does not do

- It does not put `world:body` in the turn-toward contest, and it does not add the hold onto the list of open loops. Set `ATTENTION_WORLD_BODY_ENABLED` to false to omit the three keys again.
- It does not start or stop a motor. The go-closer loop stays out. The car cannot measure a place.
- It does not turn on the traverse posterior, so a finished move still does not write "acted" on `world:body`.
- It does not build the speech bridge. Issues #5034 and #5035 still block that.
- It does not close issue #4767, issue #5004, or issue #4932.

## Summary

- Three optional fields on the attention broadcast: `held_open_loop_id`, `held_node_ids`, `held_since`. The switch ships on, so a written row includes them, including null when the hold is clear. False still omits them. A dump of an old row that never had the keys leaves them off.
- Substrate-runtime can read `orion:physical_body:state` and keep a hold for a fresh session whose status is live. A fresh ended or pending session clears it. A missed reading keeps the previous hold for at most 60 seconds.
- Sql-writer stamps a car act from the newest held row when that row is at most 360 seconds old. Chat still uses the 90 second contest window.
- The hermes speaker is card 4, a Jieli USB playback device. The audio leaf reports playback from a USB `Playback:` section. The headphone jack and HDMI stay out.
- The battery leaf reason cites the 2026-12-11 decision.

## Outcome moved

A car session can be remembered beside talk, in code, without taking the one attention slot. The switch that writes that session ships on. The speaker fact matches the device that was measured. Neither path is on a running container until deploy. The broadcast log may still be stopped (issue #5004), so the hold shows up on the next row that loop writes.

## Current architecture

The broadcast has one selected loop. Chat replies stamp `world:chat` only when chat won, the row is at most 90 seconds old, and it has been selected for at least 2 ticks. Car acts are bound to `world:body`, and nothing published that id. The audio leaf kept only USB cards with a `Capture:` line and wrote playback false. The declared mic fact said the speaker was absent.

## Architecture touched

- `orion-substrate-runtime` reads body state and writes the hold on the broadcast row. The switch ships on. It does not command the car.
- `orion-sql-writer` runs the act bind. The body actor uses a separate stamp branch.
- `orion-body-runtime` changes the audio leaf and the battery reason. Those show on the car only after a later deploy.
- Channel `orion:physical_body:state` gains consumer `orion-substrate-runtime`.
- `AttentionBroadcastProjectionV1` gains the three hold fields. Old rows without the keys still load.

## Files changed

- `orion/substrate/world_body_hold.py`: the hold rules, the flag-off JSON omit, and the stamp read.
- `orion/schemas/attention_frame.py`: the three fields. A dump leaves them off unless the row actually carried a hold.
- `services/orion-hub/scripts/thought_client.py`: the message to thought drops the three keys. The stored row keeps them.
- `orion/schemas/attention_candidate.py`: the `world:body` id, not added to the contest.
- `orion/grammar/act_ledger.py`: the body actor stamps the hold. Chat stays on the old window.
- `services/orion-substrate-runtime/app/worker.py`: cache the newest body state and apply the hold after the contest.
- `services/orion-substrate-runtime/app/store.py`: omit the three keys unless the flag is on.
- `services/orion-substrate-runtime/app/settings.py`, `.env_example`, `docker-compose.yml`: `ATTENTION_WORLD_BODY_ENABLED=true`.
- `services/orion-sql-writer/app/settings.py`, `app/main.py`, `.env_example`, `docker-compose.yml`: stamp ceiling 360 seconds.
- `orion/bus/channels.yaml`: substrate-runtime is a reader of body state.
- `services/orion-body-runtime/app/senses.py`: USB playback is observed.
- `services/orion-body-runtime/app/body_state.py`: battery reason cites 2026-12-11.
- `orion/body_atlas/physical_body_declared.py`: speaker fitted, part `sensor:speaker:hermes`.
- `docs/hardware/orion-body-wiring.md` and the two body specs: the speaker measurement, and the hold shipping turned on.
- Tests for the hold, the bind, the worker, the speaker leaf, and the spec wording.

## Schema / bus / API changes

- Added: `held_open_loop_id`, `held_node_ids`, `held_since` on `AttentionBroadcastProjectionV1`. Consumer `orion-substrate-runtime` on `orion:physical_body:state`.
- Removed: none
- Renamed: none
- Behavior changed: with the switch on, the saved broadcast row includes the three keys, including null when the hold is clear. A car act's bind reads those keys and stamps only when they are present and fresh. Chat bind does not read them. The message Hub sends to thought does not include the keys.
- Compatibility notes: an old row without the keys still loads, and a dump of that row does not invent nulls. An older Hub that reads a new row drops the broadcast for that turn and lets the turn continue. An older thought does not see the keys, because Hub removes them from the message. Rebuild Hub with substrate-runtime so the turn keeps the broadcast.

## Env/config changes

- Added keys: `ATTENTION_WORLD_BODY_ENABLED` (substrate-runtime, default true). `ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC` (sql-writer, default 360).
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes, both services
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys` for both services, then `--force-keys ATTENTION_WORLD_BODY_ENABLED orion-substrate-runtime` so the live file matches true. Pre-existing local divergence on `SQL_WRITER_SUBSCRIBE_CHANNELS` and a live-only route-map entry were left alone.
- skipped keys requiring operator action: none from this patch. `--check` must be run again after the commit so it records an ok line for this HEAD. `gh pr create` refuses without that line.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  orion/substrate/tests/test_world_body_hold.py \
  tests/test_world_body_hold_bind.py \
  tests/test_physical_body_bus_catalog.py \
  tests/test_body_explore_talk_spec.py \
  orion/body_atlas/tests/test_physical_body_declared.py
18 passed

pytest services/orion-body-runtime/tests/test_senses.py \
  services/orion-body-runtime/tests/test_runtime_safety.py \
  -k "audio or honest_leaves or mic"
6 passed, 47 deselected

pytest services/orion-substrate-runtime/tests/test_worker_world_first_broadcast.py
19 passed

pytest services/orion-hub/tests/test_thought_client.py
7 passed

pytest orion/substrate/tests/test_attention_broadcast_dwell.py \
  orion/substrate/tests/test_attention_broadcast_world_first.py \
  tests/test_act_ledger_contract.py
61 passed

pytest services/orion-substrate-runtime/tests/test_store_observability_writers.py \
  services/orion-substrate-runtime/tests/test_worker_attention_broadcast_tick.py
16 passed

git diff --check
clean

python3 scripts/check_env_template_parity.py
PASS (90 services)

.venv/bin/python scripts/check_integration_seam.py --base origin/main
OK

.venv/bin/python scripts/check_service_env_compose_parity.py orion-sql-writer
N/A (env_file reaches every key)

.venv/bin/python scripts/check_service_env_compose_parity.py orion-substrate-runtime
fails on 24 keys that were already missing from compose. ATTENTION_WORLD_BODY_ENABLED is in the compose environment list. Those 24 keys are not this patch.
```

## Evals run

```text
No eval harness for this seam. The acceptance checks are the gate tests above.
A live session that sets the hold and clears it is UNVERIFIED. The broadcast
log may still be stopped (issue #5004). The hold is on the next row that loop writes.
```

## Docker/build/smoke checks

```text
No Docker build. No live deploy from this worktree. The switch is on in the
commit. It reaches the running substrate only after a later deploy from clean main.
```

## Review findings fixed

- Finding: Hub reloaded an old broadcast row and sent the three new keys as nulls to thought. An older thought rejects those keys and fails the chat turn.
  - Fix: a dump of a row that never carried the hold leaves the keys off. The message Hub sends to thought also drops the keys when the row did carry them. The stored row still has them for the act bind.
  - Evidence: `test_flag_off_omits_hold_keys_and_old_rows_still_load` and `test_thought_message_omits_the_car_session_hold`.
- Finding: the tick dropped the lock while deciding the hold, so a session that ended in that gap could be written back as still live for one broadcast.
  - Fix: the lock covers the read and the stored hold together.
  - Evidence: `_apply_cached_world_body_hold` in `services/orion-substrate-runtime/app/worker.py`.
- Finding: a car act that finds no hold left no trace, and a Hub that cannot read the new row logged that only at debug.
  - Fix: the bind logs `world_body_bind_miss`. Hub logs `hub association lane read failed` at warning.
  - Evidence: `test_empty_newest_row_does_not_fall_through`. `orion/hub/association.py`.
- Finding: the speaker part was marked `observed_runtime` for a hand reading of `/proc/asound`. The running body service has not made that reading.
  - Fix: the part's evidence is `human_confirmed_hardware`.
  - Evidence: `test_mic_and_speaker_are_fitted_from_proc_asound`.
- Finding: the bind tests never ran the real SQL, and a traverse close whose hold id is missing from `open_loops` would store salience 0.0 once the posterior flag is on.
  - Fix: a Postgres test stamps the newest hold from a real jsonb row. A missed salience lookup does not write a row.
  - Evidence: `test_a_body_act_stamps_the_hold_from_a_real_jsonb_row` and `test_a_hold_missing_from_open_loops_does_not_store_salience_zero`. 12 passed on a throwaway database.

## Restart required

```text
No restart from this worktree.

After this merges, from clean main synced with origin/main, rebuild together:
orion-hub and orion-substrate-runtime, then orion-sql-writer.
Hub must be on this commit before substrate writes a row that contains the
three keys. Hub removes those keys from the message to thought, so an older
thought does not fail the turn. An older Hub drops the broadcast for that
turn and lets the turn continue.

The speaker leaf and the battery reason show only after a later
orion-body-runtime deploy.

Use scripts/safe_docker_build.sh. Do not deploy from this worktree.
```

## Risks / concerns

- Severity: medium
- Concern: if substrate-runtime is rebuilt before Hub, an older Hub cannot read the new row. That turn keeps going, without the attention broadcast.
- Mitigation: rebuild Hub and substrate-runtime from this same commit, Hub first or together. The message to thought does not carry the three keys.
- Severity: low
- Concern: the speaker fact is true in the repo and UNVERIFIED on the running car until body-runtime is deployed.
- Mitigation: the speech bridge is not built. Issues #5034 and #5035 stay open.
- Issues opened: issue #5066 (the 360 second ceiling misses some measured gaps). issue #5067 (the speaker has not been heard). issue #5068 (after the paired deploy, one chat turn must still return a stance). issue #5069 (the posterior patch must not store a missed hold as salience 0). issue #5071 (a missed stamp is only a container log). issue #5072 (the deploy script does not keep Hub and substrate together). issue #5073 (nothing compares the declared speaker to the live audio leaf).
- Issues closed: issue #5031, when this merges

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5060
