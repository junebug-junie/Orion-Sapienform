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
- Every 20 minutes, a oneshot check prints one CRITICAL journal line when `nvidia-smi` is dead or
  NVRM vs userspace versions mismatch (always — the 2026-12-04 incident did not reliably set
  reboot-required), or when `/var/run/reboot-required` lists NVIDIA/kernel packages. It never
  reboots and never turns on Automatic-Reboot.
- `held_meta.json` records `held_at` (UTC hold-in-force age; preserved across reinstalls
  while holds remain) and `last_install_at` (always updates on install). If state was
  wiped but live apt-mark holds remain, install reseeds from live holds and sets
  `held_at_reseeded: true` so age-zero is honest. Every `check` writes
  `/var/lib/orion-gpu-driver-apt-hold/last_check.json`; `status` exposes
  `last_check_at` / `last_check_ok` / `last_check_reason` / `last_check_age_s` /
  `check_stale` (missing or older than 40 minutes ≈ 2× timer) plus `held_file_vs_live`.
  Planned uninstall writes `hold_suspended.json` and keeps `last_check.json`.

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
  `"nvidia_smi_ok": true`, `"hold_suspended": false`, and (after the timer has fired once) a fresh
  `"last_check_at"` with `"last_check_ok": true` and `"check_stale": false`.
- Timer is active.

Re-install after script/unit changes must use the **repo** path (the sbin copy does not
stage the blacklist template beside itself):

```bash
ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install
```

## Intentionally upgrade later (planned reboot)

1. Uninstall (unholds + removes blacklist + stops/removes timer units). This does **not**
   erase all evidence: it writes `/var/lib/orion-gpu-driver-apt-hold/hold_suspended.json`
   (`reason: planned_upgrade`, prior `held_at`, package list, `suspended_at`) and keeps
   `last_check.json` plus the sbin entrypoint so `status` still reports
   `hold_suspended: true` / `suspended_at` during the window. The timer stays off while
   packages intentionally move.

```bash
ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py uninstall
ssh circe@circe /usr/local/sbin/orion-gpu-driver-apt-hold status
# expect hold_suspended=true until reinstall
```

2. Upgrade NVIDIA/kernel the normal way (`apt update` / `apt install` / unattended once allowed).
3. Reboot the host when ready.
4. Confirm `nvidia-smi` and the new module version look right.
5. Re-install the hold (clears `hold_suspended.json`, re-enables the timer):

```bash
ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install
```

## Rollback

Same as uninstall above. Security updates for non-blacklisted packages keep flowing; only the
driver/kernel set stays held until you intentionally unhold.

## Alerting

v1 is still **manual**: nothing in Orion tails this journal unit or pages Juniper
(issue #4458). Operator cadence until that lands:

1. Whenever Hub / gpu-pool faults a circe card, run `status` and read `last_check_at`,
   `last_check_ok`, `last_check_reason`, `last_check_age_s`, `check_stale`, plus
   CRITICAL lines in the unit journal.
2. At least weekly, glance at `held_at` age and `check_stale` (proof the timer is not
   silent). Cadence and any max held-kernel age are owned by Juniper via issue #4459 —
   **none is coded** in this tool. Silent-timer paging still belongs under issue #4458
   (Done-when today covers check-hit notify only; stale `last_check` must also page).

```bash
ssh circe@circe /usr/local/sbin/orion-gpu-driver-apt-hold status
ssh circe@circe journalctl -u orion-gpu-driver-apt-hold-check -p crit --since today --no-pager
```

No Automatic-Reboot. A human plans the reboot. Kernel/NVIDIA security fixes stay held
until that planned window.
