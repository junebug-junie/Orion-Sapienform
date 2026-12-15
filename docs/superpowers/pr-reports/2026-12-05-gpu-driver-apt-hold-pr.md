## Summary

- GPU hosts get an ops job that blacklists NVIDIA + kernel packages from unattended-upgrades and `apt-mark hold`s the matching installed packages.
- A 20-minute systemd timer runs `check`: if `/var/run/reboot-required` is set and the pending packages (or nvidia-smi / NVRM mismatch) look GPU-related, it prints one CRITICAL line. It never auto-reboots.
- Checked-in apt.conf drop-in template `scripts/ops/51orion-gpu-driver-hold` (Ubuntu Package-Blacklist regex style).
- Runbook for Juniper's sudo install on circe (atlas/hecate same pattern when SSH works).
- Deterministic tests with temp dirs / mocks — no live apt.

## Outcome moved

Silent NVIDIA/kernel auto-upgrades under a live module (the 2026-12-04 circe gpu2 fault path) are blocked once Juniper runs install. Pending reboot that matters for the driver surfaces as journal CRITICAL instead of a dead GPU.

## Current architecture

Ubuntu defaults on GPU hosts: unattended-upgrades ON, Package-Blacklist empty, apt-mark holds empty, Automatic-Reboot false. Nothing stopped driver packages from changing under the loaded module.

## Architecture touched

- Host-level ops script + systemd timer (same thin pattern as `gpu_power_limits.py`).
- No Orion service, schema, bus, or env change.
- Live install is Juniper-only (sudo); this PR ships the installable artifacts only. Live install: **UNVERIFIED**.

## Files changed

- `scripts/ops/gpu_driver_apt_hold.py`: new. Verbs: install, uninstall, status, check.
- `scripts/ops/51orion-gpu-driver-hold`: new apt.conf.d blacklist template.
- `scripts/ops/orion-gpu-driver-apt-hold-check.service`, `.timer`: new.
- `docs/runbooks/2026-12-05-gpu-driver-apt-hold.md`: new. Install, check, intentional upgrade, rollback.
- `tests/scripts/test_gpu_driver_apt_hold.py`: new. 30 tests.
- `docs/superpowers/pr-reports/2026-12-05-gpu-driver-apt-hold-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none in Orion services
- Compatibility notes: host apt policy only after Juniper runs install

## Env/config changes

- Added keys: none in any `.env_example`. Optional overrides `ORION_GPU_DRIVER_APT_HOLD_*` are test/operator path redirects only.
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/scripts/test_gpu_driver_apt_hold.py -q -p no:cacheprovider
-> 30 passed
git diff --check -> clean
```

## Evals run

```text
None: host apt actuator with deterministic unit tests. Live proof is Juniper's install + status on circe.
```

## Docker/build/smoke checks

```text
Not applicable (no Docker service). Live install not run (agents may not sudo on circe).
DRY_RUN / temp-root install paths covered by unit tests.
```

## Review findings fixed

- Finding (self): install tracked every matching installed package in `held.txt`, including packages already held by someone else, so uninstall would unhold foreign holds.
  - Fix: track only packages this tool newly held, merged with prior `held.txt`.
  - Evidence: `install()` held-file write path; `test_install_writes_blacklist_and_held_file`.

## Restart required

```text
No Orion service restart. After merge + pull on circe, Juniper runs:

  ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install

Then verify without sudo:

  ssh circe@circe /usr/local/sbin/orion-gpu-driver-apt-hold status
```

## Risks / concerns

- Severity: medium until live install
- Concern: atlas/hecate SSH timed out from the agent host; holds are not installed there until Juniper can reach them.
- Mitigation: runbook lists the same one-liner for `atlas@atlas` and `hecate@hecate`. Circe is the known incident host and the first install target.
- Issues opened/closed: none

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4451
