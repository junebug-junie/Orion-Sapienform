## Why this exists

On 2026-12-16 five services on the athena machine lost their graphics cards for 42 hours, and nobody was told. The body sensors stored an error text where the card reading should be. The speech service kept saying its card was fine. The cause is how the containers asked Docker for the card: the host's service manager (systemd) was never told about it, so a routine reload of system services can take the card away from a running container.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` for GPU, CUDA, biometrics and sensor designs, and the issue list. This is a repair of one outage.

## What came before

- PR #1901 gave the speech service a watchdog that restarts it when the card is lost. It asked the running process, which kept answering yes, so this change also asks a new process.
- PR #2697 moved sight and speech between athena's two cards and named each card by its slot address. The fix here does not start with a slot address, so cards are now named by their own ID.
- PR #4406 removed full host access from the sensor and chat-execution containers. They have since asked for the card in the form that a reload can break.

## Related tickets

- Five athena containers lost the GPU and the sensors recorded an error instead of a reading: issue #5345. This covers its steps 2, 3 and 4 in code. It stays open until the deploy and a real reload are checked.
- GPU numbers should fail loudly on a host that lacks NVIDIA's container tools: issue #4413. With this change such a container should refuse to start. That is not tested.
- When one card of a host fails, the body report shows none of that host's unscheduled cards: issue #5352. This change causes it; the fix is a follow-up.

## What this changes

- After the deploy, a reload of system services should no longer take the card away from a running container, on athena and circe.
- If the speech service loses its card, it notices within about a minute and restarts itself once. If the card is still gone, it stays up for listening only, and Docker marks it unhealthy.
- When a card cannot be read, the body sensors record a missing reading and count an error. They never store an error text as a card, and never repeat an old reading.
- If one card of several fails, the others keep reporting heat. The total for the machine is left out, because it would be wrong.

## What this does not do

- It changes nothing live until the services are redeployed. That needs Juniper's yes.
- It does not prove that a card survives a real reload. No reload has happened on athena since the containers were restarted on 2026-12-17.
- It does not alert anyone when a container stays unhealthy. An alert for that exists but has never been stored (issue #5362).
- With no card reading, the two GPU pressure values (`gpu_util`, `gpu_mem`) are still 0, as before. `gpu_util` is one of seven parts of the body sensors' strain number. The strain that sets Orion's arousal does not read it. Changing the 0 would change what Orion feels, so it is left alone.

## Summary

- `runtime: nvidia` in all 13 compose files that asked for a card without it.
- Cards are pinned by UUID. That runtime refuses a PCI bus id.
- The speech watchdog and `/health` run `nvidia-smi -L` as a new process, as well as asking torch.
- The sensor script reports failed, partial and unwritable reads. The collector reads only the file its own run wrote, with a 26 s limit, off the event loop.
- A static check fails when a compose service asks for a card without the runtime, or names one by PCI bus id.

## Outcome moved

A lost GPU goes from silent for 42 hours to: speech restarts itself, and the sensor reading is absent with an error counted.

## Current architecture

Docker on athena uses the systemd cgroup driver. On a reload, systemd re-applies only the devices on its own list for each container. Containers that used `device_ids` without the nvidia runtime (and `gpus: all` on athena) had no GPU on that list. Hub uses `runtime: nvidia` and does.

## Architecture touched

Compose GPU requests for biometrics, cortex-exec, vector-host, vision-host (athena and circe files), vision-edge, whisper-tts, affectgpt-worker, diffusion-host, kev, world-model and the strata lanes of llamacpp-host; the GPU sensor script and collector; the speech watchdog; CI.

## Files changed

- `services/*/docker-compose*.yml` (13): `runtime: nvidia`, UUID pins.
- `orion/sensors/gpu_host_stats.sh`, `services/orion-biometrics/app/utils.py`, `metrics.py`, `main.py`: honest GPU reads.
- `orion/telemetry/biometrics_pipeline.py`: no host total from a partial read.
- `services/orion-whisper-tts/app/cuda_watchdog.py`, `main.py`: new-process check.
- `tests/test_compose_gpu_runtime.py`: the new check. `.github/workflows/`: it runs in the static gates; the collector tests run in the biometrics workflow; a new workflow runs the speech GPU tests.
- Four `.env_example` files, READMEs, tests.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `gpu_watts_total` and `gpu_count` are absent when part of the cards cannot be read. Speech `/health` gives `cuda_available: null` when the check itself cannot run and torch says yes.
- Compatibility notes: the sensor script is mounted from the checkout, so it goes live at the pull, before the image is rebuilt. The old image works with it when every card reads. If one card fails in that window, the old image stores no card at all (run on 2026-12-17 with a fake `nvidia-smi`). So biometrics is rebuilt right after the pull.
- Speech `/health` says `"status": "degraded"` when the card is lost, the container healthcheck reads it, and the bus heartbeat carries `details.cuda_available`.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- Changed values (PCI bus id to UUID): `VISION_HOST_GPU_DEVICE_ID`, `VISION_EDGE_GPU_DEVICE_ID`, `WHISPER_TTS_GPU_DEVICE_ID`, `VECTOR_HOST_RERANK_GPU_DEVICE_ID`
- `.env_example` updated: yes
- local `.env` synced on athena with `--force-keys` for those four keys, and `--check` exits 0. The compose files on main accept a UUID too.
- skipped keys requiring operator action: none

## Tests run

```text
tests/test_compose_gpu_runtime.py                     4 passed
services/orion-biometrics/tests                       202 passed, 2 failed
services/orion-whisper-tts/tests                      108 passed
  its two GPU files, clean venv with the CI packages  37 passed
measurement, energy, pipeline and roster tests        1 failed, the rest passed
```

The three failures also fail without this branch: `test_hecate_expected_offline`, `test_circe_node_availability_reflects_expected_offline`, `test_review_disk_and_net_rates_are_not_promoted_to_physical_quantities`. The full test folders of vision-host, vision-edge, vector-host, llamacpp-host and world-model do not load on this machine, so only their GPU pin tests ran.

## Evals run

```text
None. There is no eval harness for this path.
```

## Docker/build/smoke checks

```text
Sensor script on the athena host: exit 0, both cards read.
nvidia-smi -L check on athena: True in 0.04 s.
docker run on athena, runtime nvidia + UUID: one card, on systemd's list, torch ran on it.
docker run on circe, runtime nvidia + index: works for one card and for two, on systemd's list.
docker compose config: correct for cortex-exec, vector-host, vision-host, whisper-tts, vision-edge, kev, biometrics.
Control reading, 2026-12-17 22:10Z, before any deploy: all nine athena containers of the old form
have no GPU on systemd's device list, and Hub (runtime nvidia) has six entries. On circe the two
strata lanes and kev have none.
UNVERIFIED: the exact compose form (driver nvidia + device_ids + runtime nvidia) has not been started.
UNVERIFIED: cortex-exec with this runtime. It also mounts the host's nvidia-smi at the same path.
UNVERIFIED: a card surviving a real `systemctl daemon-reload`.
```

## Review findings fixed

Two rounds by a review subagent. The second round was clean except for issue #5352.

- Finding: a CSV that could not be written looked like success, so an old reading was stored as new.
  - Fix: the script exits 1, and the collector reads only the file that run wrote.
  - Evidence: `test_a_csv_that_cannot_be_written_is_an_error_not_an_old_reading`
- Finding: one lost card hid every card on the host, and so its heat.
  - Fix: the good cards are kept, and the host total is left out.
  - Evidence: `test_one_lost_card_keeps_the_others_but_gives_no_total`
- Finding: with no `nvidia-smi` in the container, the speech watchdog ignored torch's own "no".
  - Fix: torch's "no" counts when the check cannot run.
  - Evidence: `test_torch_false_counts_even_when_nvidia_smi_is_missing`
- Finding: a stuck driver could freeze the whole biometrics service.
  - Fix: a 26 s limit, off the event loop.
  - Evidence: `test_a_stuck_nvidia_smi_ends_with_an_error` (covers the limit, not the event loop)
- Finding: the compose check missed several ways to ask for a card, and an empty file list would pass.
  - Fix: both covered.
  - Evidence: `tests/test_compose_gpu_runtime.py`
- Finding: a stale comment in the cortex-exec compose file, and no CI for the speech tests.
  - Fix: comment corrected, workflow added.
  - Evidence: the 37 tests pass in a clean environment with only the workflow's packages.

- Finding (Orion's second review): a card that is gone for good would restart speech about every minute, and health still said ok.
  - Fix: one restart per lost card, then it stays up without speech output. Health says degraded, and Docker says unhealthy.
  - Evidence: `test_startup_without_a_gpu_never_restarts`, `test_the_container_healthcheck_fails_when_the_gpu_is_lost`
- Finding (third subagent review): one bad check at boot, or a missing `nvidia-smi`, turned that restart off.
  - Fix: ask twice, and trust torch when the check cannot run.
  - Evidence: `test_one_bad_probe_at_boot_does_not_turn_the_watchdog_off`, `test_a_boot_check_that_cannot_run_trusts_torch`

Issues opened: issue #5352, issue #5356, issue #5357, issue #5362.

## Restart required

Not run. Needs Juniper's yes. Deploy from the primary checkout after the merge, one at a time, smallest first, and check `nvidia-smi -L` and the container's systemd device list after each:

```text
athena: biometrics (its script is live from the pull), whisper-tts, vector-host, vision-host, vision-host-qwen, the four cortex-exec containers (chat goes through them)
circe:  kev, strata chat, strata agent, biometrics, world-model
```

Not running on 2026-12-17, so nothing to restart: vision-edge, diffusion, affectgpt-worker, the circe qwen sight lane and the hecate strata test. They take the new form, untested, when next started. Check the card then.

The two strata lanes on circe are not on its automatic rebuild list, so they must be recreated by hand.

## Risks / concerns

- Severity: medium
- Concern: the compose form is untested, so a container may not start at deploy.
- Mitigation: the sensors and speech go first, and reverting the commit brings the old form back.

- Severity: medium
- Concern: until the deploy, the next reload takes the cards again. Athena's automatic upgrade job reloaded systemd three times on 2026-12-17 (06:21Z to 06:27Z, in the journal), while the cards were already lost. It is next due 2026-12-18 about 07:00Z.
- Mitigation: deploy before then, or check the cards after it.

- Severity: low
- Concern: an unreadable GPU still counts as calm in the sensors' strain number (issue #5356), and strata cards are pinned by index, with no check at start (issue #5357).
- Mitigation: both are tickets.

- Severity: low
- Concern: if the GPU driver hangs for good, each 30 s tick can leave one stuck `nvidia-smi` behind.
- Mitigation: the service keeps running and counts an error each time. Before, it froze.

- Severity: low
- Concern: on circe, plain `gpus: all` containers already had their cards on systemd's list, and on athena they did not. Docker is 29.4.1 there and 29.1.3 here. The cause of the difference is unknown.
- Mitigation: the nvidia runtime put the card on the list on both hosts.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5353
