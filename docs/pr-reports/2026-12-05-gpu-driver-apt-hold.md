## Summary

- Add `scripts/ops/gpu_driver_apt_hold.py` to blacklist + `apt-mark hold` NVIDIA/kernel packages on GPU hosts so unattended-upgrades cannot break a live driver.
- Ship apt drop-in template `51orion-gpu-driver-hold`, a 20-minute systemd check timer, and runbook `docs/runbooks/2026-12-05-gpu-driver-apt-hold.md`.
- Timer prints one CRITICAL journal line when `/var/run/reboot-required` is set for NVIDIA/kernel packages (or `nvidia-smi` / NVRM mismatch). Never auto-reboots.
- Deterministic unit tests under `tests/scripts/test_gpu_driver_apt_hold.py` (no live apt).

## Outcome moved

Stops the failure mode that took circe down on 2026-12-04: security auto-upgrades moved NVIDIA userspace while the old kernel module stayed loaded, `nvidia-persistenced` died, and gpu2 stuck in pool fault until reboot.

## Current architecture

Ubuntu Server defaults on circe: `unattended-upgrades` enabled, empty Package-Blacklist, empty `apt-mark` holds, Automatic-Reboot false. No Orion ops job watched reboot-required for GPU packages.

## Architecture touched

Host ops only (circe / atlas / hecate). No Orion service, schema, or bus change. Pattern mirrors `scripts/ops/gpu_power_limits.py`.

## Files changed

- `scripts/ops/gpu_driver_apt_hold.py`: install / uninstall / status / check
- `scripts/ops/51orion-gpu-driver-hold`: apt.conf.d blacklist template
- `scripts/ops/orion-gpu-driver-apt-hold-check.service` + `.timer`: journal CRITICAL probe
- `docs/runbooks/2026-12-05-gpu-driver-apt-hold.md`: Juniper sudo install + planned-upgrade path
- `tests/scripts/test_gpu_driver_apt_hold.py`: blacklist, hold filter, check logic

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: live effect only after Juniper runs sudo install on each GPU host

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: n/a
- skipped keys requiring operator action: n/a

## Tests run

```text
/mnt/scripts/Orion-Sapienform/venv/bin/pytest tests/scripts/test_gpu_driver_apt_hold.py -q
14 passed in 0.30s
```

## Evals run

```text
n/a (ops script)
```

## Docker/build/smoke checks

```text
No Docker rebuild. Live install needs Juniper sudo after merge + pull on circe.
```

## Review findings fixed

- Finding: n/a (pre-open)
  - Fix:
  - Evidence:

## Restart required

```text
No Orion service restart. After merge + pull on circe:

ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install

Then atlas/hecate when SSH works.
```

## Risks / concerns

- Severity: medium (ops)
- Concern: held packages mean NVIDIA/kernel security fixes wait for a planned reboot window.
- Mitigation: runbook documents uninstall → upgrade → reboot → reinstall. Timer CRITICAL when reboot-required still appears for other reasons with a dead smi/mismatch.
- Issues: none opened/closed. Atlas/hecate SSH timed out from agent host on 2026-12-05 — install there later.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4451
