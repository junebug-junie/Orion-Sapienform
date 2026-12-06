# GPU driver apt hold (stop silent NVIDIA/kernel auto-upgrades)

**[GO, Juniper, sudo]** Every command below that starts with `sudo`, or uses `ssh -t ... sudo`, is for
Juniper to run. Agents may not run sudo (CLAUDE.md section 8 / power-limits pattern).

## What it does, plainly

On 2026-12-04 ~06:10 UTC, circe's `unattended-upgrades` upgraded the NVIDIA 580 stack and removed
`nvidia-firmware-580-server-580.178.04` while the running kernel module was still 580.178.04.
`nvidia-persistenced` died; gpu2 faulted. Ubuntu left Package-Blacklist empty, apt-mark holds empty,
and Automatic-Reboot false — so packages changed under a live module with no reboot.

This job stops that:

- Writes `/etc/apt/apt.conf.d/51orion-gpu-driver-hold` so unattended-upgrades skips NVIDIA and
  kernel packages (`nvidia-*`, `libnvidia-*`, `linux-modules-nvidia-*`, `linux-objects-nvidia-*`,
  `linux-signatures-nvidia-*`, `linux-image-*`, `linux-headers-*`, `linux-modules-*`).
- `apt-mark hold`s the matching packages already installed (list tracked under
  `/var/lib/orion-gpu-driver-apt-hold/held.txt`).
- Every 20 minutes, a oneshot check looks for `/var/run/reboot-required` plus NVIDIA/kernel pkgs
  (or a dead `nvidia-smi` / NVRM vs userspace mismatch). It prints one CRITICAL line to the journal.
  It never reboots and never turns on Automatic-Reboot.

## Install (circe first)

After this PR is merged and circe has pulled main:

```bash
ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install
```

Same pattern on the other GPU hosts when SSH works:

```bash
ssh -t atlas@atlas sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install
ssh -t hecate@hecate sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install
```

(As of 2026-12-05, atlas and hecate SSH timed out from the agent host — install there later.)

Install copies the script to `/usr/local/sbin/orion-gpu-driver-apt-hold`, the apt drop-in, and the
timer+service units. Re-run `install` after a change to the script, drop-in, or units.

## Check (no sudo where possible)

```bash
ssh circe@circe /usr/local/sbin/orion-gpu-driver-apt-hold status
ssh circe@circe test -f /etc/apt/apt.conf.d/51orion-gpu-driver-hold && echo blacklist_ok
ssh circe@circe apt-mark showhold | head
ssh circe@circe test -f /var/run/reboot-required && echo reboot_pending || echo no_reboot_flag
ssh circe@circe systemctl list-timers orion-gpu-driver-apt-hold-check.timer --no-pager
ssh circe@circe journalctl -u orion-gpu-driver-apt-hold-check --since today --no-pager
```

Expected after a fresh install with no pending reboot:
- `status` JSON has `"blacklist_path_present": true`, a non-empty `"holds"` list, `"reboot_required": false`,
  `"nvidia_smi_ok": true`.
- Timer is active.

## Intentionally upgrade later (planned reboot)

1. Uninstall (unholds + removes blacklist + stops timer):

```bash
ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py uninstall
```

2. Upgrade NVIDIA/kernel the normal way (`apt update` / `apt install` / unattended once allowed).
3. Reboot the host when ready.
4. Confirm `nvidia-smi` and the new module version look right.
5. Re-install the hold:

```bash
ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install
```

## Rollback

Same as uninstall above. Security updates for non-blacklisted packages keep flowing; only the
driver/kernel set stays held until you intentionally unhold.

## Alerting

v1: journal CRITICAL from the timer unit is enough. Watch:

```bash
ssh circe@circe journalctl -u orion-gpu-driver-apt-hold-check -p crit --since today --no-pager
```

No Automatic-Reboot. A human plans the reboot.
