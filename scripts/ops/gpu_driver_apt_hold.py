#!/usr/bin/env python3
"""Hold NVIDIA + kernel packages on GPU hosts so unattended-upgrades cannot break the live driver.

Context: on 2026-12-04 circe's unattended-upgrades upgraded the NVIDIA 580 stack and removed
firmware while the running module was still the old version; nvidia-persistenced died and gpu2
faulted. Ubuntu defaults leave Package-Blacklist empty and apt-mark holds empty, with
Automatic-Reboot false — so packages change under a still-running module.

This job (root, stdlib only):
  install    write apt.conf.d blacklist drop-in, apt-mark hold matching installed packages,
             install a 20-minute systemd timer that runs `check`
  uninstall  remove drop-in, unhold packages this tool held, remove timer units;
             write hold_suspended.json (planned upgrade); keep last_check.json + sbin
  status     one JSON object: holds, blacklist, reboot_required, pkgs, nvidia-smi,
             last_check_age_s / check_stale, hold_suspended marker fields
  check      CRITICAL + exit 1 when nvidia-smi is broken or NVRM vs userspace mismatch
             (always — the 2026-12-04 incident did not reliably set reboot-required), OR when
             /var/run/reboot-required is set AND reboot-required.pkgs looks GPU/kernel related.
             Never auto-reboots. Does not enable Automatic-Reboot.

Runbook: docs/runbooks/2026-12-05-gpu-driver-apt-hold.md
Usage (as root on circe), one line from athena:
    ssh -t circe@circe sudo /mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install
DRY_RUN=1 prints install/uninstall commands instead of running them (used by the tests).

Path overrides (tests): ORION_GPU_DRIVER_APT_HOLD_ROOT (state+etc+unit prefix under a temp tree),
ORION_GPU_DRIVER_APT_HOLD_REBOOT_REQUIRED, ORION_GPU_DRIVER_APT_HOLD_REBOOT_PKGS,
ORION_GPU_DRIVER_APT_HOLD_NVIDIA_VERSION, ORION_GPU_DRIVER_APT_HOLD_BLACKLIST_DST.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Prefixes that match Unattended-Upgrade::Package-Blacklist regexes in the drop-in template.
# Kept as plain prefixes for apt-mark / dpkg filtering (unattended-upgrades uses Python re.search).
HOLD_PREFIXES: tuple[str, ...] = (
    "nvidia-",
    "libnvidia-",
    "linux-modules-nvidia-",
    "linux-objects-nvidia-",
    "linux-signatures-nvidia-",
    "linux-image-",
    "linux-headers-",
    "linux-modules-",
)

# Packages listed in reboot-required.pkgs that mean a GPU/kernel reboot is needed.
REBOOT_PKG_MARKERS: tuple[str, ...] = (
    "nvidia-",
    "libnvidia-",
    "linux-modules-nvidia-",
    "linux-objects-nvidia-",
    "linux-signatures-nvidia-",
    "linux-image-",
    "linux-modules-",
)

SBIN = "/usr/local/sbin/orion-gpu-driver-apt-hold"
UNIT_DIR = "/etc/systemd/system"
UNITS = (
    "orion-gpu-driver-apt-hold-check.service",
    "orion-gpu-driver-apt-hold-check.timer",
)
BLACKLIST_NAME = "51orion-gpu-driver-hold"
BLACKLIST_DST = Path("/etc/apt/apt.conf.d") / BLACKLIST_NAME
STATE_DIR = Path("/var/lib/orion-gpu-driver-apt-hold")
HELD_FILE = STATE_DIR / "held.txt"
HELD_META_FILE = STATE_DIR / "held_meta.json"
LAST_CHECK_FILE = STATE_DIR / "last_check.json"
HOLD_SUSPENDED_FILE = STATE_DIR / "hold_suspended.json"
REBOOT_REQUIRED = Path("/var/run/reboot-required")
REBOOT_PKGS = Path("/var/run/reboot-required.pkgs")
NVIDIA_VERSION = Path("/proc/driver/nvidia/version")
SMI_TIMEOUT_S = 30
# Timer is every 20 minutes; stale ≈ older than ~2× interval (or missing).
CHECK_STALE_AFTER_S = 2400
# Canonical install entrypoint when the sbin copy has no sibling blacklist template.
REPO_INSTALL_PATH = (
    "/mnt/scripts/Orion-Sapienform/scripts/ops/gpu_driver_apt_hold.py install"
)


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _paths() -> dict[str, Path]:
    """Resolve live paths, honoring ORION_GPU_DRIVER_APT_HOLD_* overrides for tests."""
    root = os.environ.get("ORION_GPU_DRIVER_APT_HOLD_ROOT")
    if root:
        base = Path(root)
        state = base / "var" / "lib" / "orion-gpu-driver-apt-hold"
        return {
            "blacklist": Path(
                os.environ.get(
                    "ORION_GPU_DRIVER_APT_HOLD_BLACKLIST_DST",
                    str(base / "etc" / "apt" / "apt.conf.d" / BLACKLIST_NAME),
                )
            ),
            "state_dir": state,
            "held_file": state / "held.txt",
            "held_meta": state / "held_meta.json",
            "last_check": state / "last_check.json",
            "hold_suspended": state / "hold_suspended.json",
            "unit_dir": base / "etc" / "systemd" / "system",
            "sbin": base / "usr" / "local" / "sbin" / "orion-gpu-driver-apt-hold",
            "reboot_required": Path(
                os.environ.get(
                    "ORION_GPU_DRIVER_APT_HOLD_REBOOT_REQUIRED",
                    str(base / "var" / "run" / "reboot-required"),
                )
            ),
            "reboot_pkgs": Path(
                os.environ.get(
                    "ORION_GPU_DRIVER_APT_HOLD_REBOOT_PKGS",
                    str(base / "var" / "run" / "reboot-required.pkgs"),
                )
            ),
            "nvidia_version": Path(
                os.environ.get(
                    "ORION_GPU_DRIVER_APT_HOLD_NVIDIA_VERSION",
                    str(base / "proc" / "driver" / "nvidia" / "version"),
                )
            ),
        }
    return {
        "blacklist": Path(
            os.environ.get("ORION_GPU_DRIVER_APT_HOLD_BLACKLIST_DST", str(BLACKLIST_DST))
        ),
        "state_dir": STATE_DIR,
        "held_file": HELD_FILE,
        "held_meta": HELD_META_FILE,
        "last_check": LAST_CHECK_FILE,
        "hold_suspended": HOLD_SUSPENDED_FILE,
        "unit_dir": Path(UNIT_DIR),
        "sbin": Path(SBIN),
        "reboot_required": Path(
            os.environ.get("ORION_GPU_DRIVER_APT_HOLD_REBOOT_REQUIRED", str(REBOOT_REQUIRED))
        ),
        "reboot_pkgs": Path(
            os.environ.get("ORION_GPU_DRIVER_APT_HOLD_REBOOT_PKGS", str(REBOOT_PKGS))
        ),
        "nvidia_version": Path(
            os.environ.get("ORION_GPU_DRIVER_APT_HOLD_NVIDIA_VERSION", str(NVIDIA_VERSION))
        ),
    }


def template_path() -> Path:
    return Path(__file__).resolve().parent / BLACKLIST_NAME


def package_matches_hold(name: str) -> bool:
    """True when an installed package name is covered by our blacklist prefixes."""
    return any(name.startswith(p) for p in HOLD_PREFIXES)


def parse_blacklist_regexes(text: str) -> list[str]:
    """Pull quoted Package-Blacklist regex strings from an apt.conf drop-in."""
    return re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', text)


def filter_hold_candidates(packages: list[str]) -> list[str]:
    """Stable unique package names that should be apt-mark held."""
    seen: set[str] = set()
    out: list[str] = []
    for name in packages:
        name = name.strip()
        if not name or name in seen or not package_matches_hold(name):
            continue
        seen.add(name)
        out.append(name)
    return out


def reboot_pkgs_gpu_related(text: str) -> bool:
    """True when reboot-required.pkgs mentions NVIDIA or kernel packages we care about."""
    for line in text.splitlines():
        pkg = line.strip()
        if not pkg or pkg.startswith("#"):
            continue
        if any(pkg.startswith(m) for m in REBOOT_PKG_MARKERS):
            return True
    return False


def parse_nvrm_version(text: str) -> str | None:
    """Kernel module version from /proc/driver/nvidia/version (NVRM line)."""
    for line in text.splitlines():
        if "NVRM version:" not in line:
            continue
        # e.g. NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.178.04  Release Build ...
        m = re.search(r"\b(\d+\.\d+(?:\.\d+)?)\b", line)
        return m.group(1) if m else None
    return None


def parse_smi_driver_version(text: str) -> str | None:
    """Driver version from `nvidia-smi --query-gpu=driver_version --format=csv,noheader`."""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("driver_version"):
            continue
        # Multi-GPU: first column is enough; versions should match across cards.
        ver = line.split(",")[0].strip()
        if re.fullmatch(r"\d+\.\d+(?:\.\d+)?", ver):
            return ver
    return None


def _run(cmd: list[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    if os.environ.get("DRY_RUN"):
        print(" ".join(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return subprocess.run(
        cmd,
        check=check,
        capture_output=capture,
        text=True,
        start_new_session=True,
    )


def list_installed_packages() -> list[str]:
    cp = _run(
        ["dpkg-query", "-W", "-f", "${Package}\\n"],
        check=False,
        capture=True,
    )
    if cp.returncode != 0:
        return []
    return [line.strip() for line in (cp.stdout or "").splitlines() if line.strip()]


def apt_mark_hold(packages: list[str]) -> None:
    if not packages:
        return
    _run(["apt-mark", "hold", *packages])


def apt_mark_unhold(packages: list[str]) -> None:
    if not packages:
        return
    _run(["apt-mark", "unhold", *packages], check=False)


def apt_mark_showhold() -> list[str]:
    cp = _run(["apt-mark", "showhold"], check=False, capture=True)
    if cp.returncode != 0:
        return []
    return [line.strip() for line in (cp.stdout or "").splitlines() if line.strip()]


def read_held_file(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def write_held_file(path: Path, packages: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{p}\n" for p in packages))


def write_held_meta(
    path: Path,
    *,
    packages: list[str],
    held_at: str,
    last_install_at: str,
    held_at_reseeded: bool = False,
) -> None:
    """Record hold-in-force age (held_at) and last install time (last_install_at).

    ``held_at_reseeded`` is true when held.txt/meta were wiped but live apt-mark
    holds still matched our prefixes — age is reset honestly, not pretended.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "held_at": held_at,
        "last_install_at": last_install_at,
        "packages": list(packages),
        "tool": "gpu_driver_apt_hold",
    }
    if held_at_reseeded:
        payload["held_at_reseeded"] = True
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")


def read_held_meta(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def write_hold_suspended(
    path: Path,
    *,
    packages: list[str],
    held_at: str | None,
    reason: str = "planned_upgrade",
) -> None:
    """Durable marker while holds are intentionally off (reboot pending)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suspended_at = _utc_now_iso()
    path.write_text(
        json.dumps(
            {
                "held_at": held_at,
                "note": f"hold off since {suspended_at}, reboot pending",
                "packages": list(packages),
                "reason": reason,
                "suspended_at": suspended_at,
                "tool": "gpu_driver_apt_hold",
            },
            sort_keys=True,
        )
        + "\n"
    )


def read_hold_suspended(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def clear_hold_suspended(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        print(f"rm {path}: {exc}", file=sys.stderr)


def write_last_check(path: Path, *, ok: bool, reason: str | None) -> None:
    """Persist the latest check outcome so silence is inspectable without journald."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "checked_at": _utc_now_iso(),
                "ok": bool(ok),
                "reason": reason,
            },
            sort_keys=True,
        )
        + "\n"
    )


def read_last_check(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def last_check_age_seconds(checked_at: object) -> int | None:
    """Seconds since ``checked_at`` ISO stamp, or None when missing/unparseable."""
    if not isinstance(checked_at, str) or not checked_at.strip():
        return None
    from datetime import datetime, timezone

    try:
        ts = checked_at.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
    except (ValueError, TypeError, OSError):
        return None


def check_is_stale(age_s: int | None, *, stale_after_s: int = CHECK_STALE_AFTER_S) -> bool:
    """True when last_check is missing/unparseable or older than ~2× timer interval."""
    return age_s is None or age_s > stale_after_s


def live_prefix_holds() -> list[str]:
    """apt-mark showhold filtered to our NVIDIA/kernel prefixes."""
    return [p for p in apt_mark_showhold() if package_matches_hold(p)]


def held_file_vs_live(held_file: Path) -> dict[str, list[str]]:
    """Diff state file vs live apt-mark holds (prefix-filtered)."""
    file_set = set(read_held_file(held_file))
    live_set = set(live_prefix_holds())
    return {
        "only_in_file": sorted(file_set - live_set),
        "only_live": sorted(live_set - file_set),
    }


def nvidia_smi_ok() -> tuple[bool, str | None]:
    """(ok, driver_version). ok only when exit 0 and stdout has a parseable version.

    Exit 0 with empty/garbage stdout is not ok. Hang/TimeoutExpired → False.
    """
    if shutil.which("nvidia-smi") is None:
        return False, None
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=SMI_TIMEOUT_S,
            start_new_session=True,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False, None
    if cp.returncode != 0:
        return False, None
    ver = parse_smi_driver_version(cp.stdout or "")
    if not ver:
        return False, None
    return True, ver


def nvrm_userspace_mismatch(nvidia_version_path: Path, smi_version: str | None) -> bool:
    """True when both versions are known and differ."""
    if not smi_version or not nvidia_version_path.is_file():
        return False
    try:
        nvrm = parse_nvrm_version(nvidia_version_path.read_text(errors="replace"))
    except OSError:
        return False
    if not nvrm:
        return False
    return nvrm != smi_version


def check_critical_reason(paths: dict[str, Path] | None = None) -> str | None:
    """Return a CRITICAL reason string, or None when check should pass.

    ``nvidia-smi`` failure and NVRM/userspace mismatch always count — the 2026-12-04
    circe incident was a userspace/firmware change under a live module, which does
    not reliably set ``/var/run/reboot-required``. Pending GPU/kernel packages in
    ``reboot-required.pkgs`` still require the reboot flag (that is what the flag
    means).
    """
    paths = paths or _paths()

    smi_ok, smi_ver = nvidia_smi_ok()
    mismatch = nvrm_userspace_mismatch(paths["nvidia_version"], smi_ver)

    pkgs_hit = False
    if paths["reboot_required"].exists():
        pkgs_text = ""
        if paths["reboot_pkgs"].is_file():
            try:
                pkgs_text = paths["reboot_pkgs"].read_text(errors="replace")
            except OSError:
                pkgs_text = ""
        pkgs_hit = reboot_pkgs_gpu_related(pkgs_text)

    if not (pkgs_hit or (not smi_ok) or mismatch):
        return None

    bits: list[str] = []
    if pkgs_hit:
        bits.append("reboot-required.pkgs lists NVIDIA/kernel packages")
    if not smi_ok:
        bits.append("nvidia-smi failed")
    if mismatch:
        bits.append("NVRM/userspace driver version mismatch")
    return (
        "CRITICAL: GPU host needs a planned reboot "
        f"({'; '.join(bits)}; do NOT auto-reboot — see docs/runbooks/2026-12-05-gpu-driver-apt-hold.md)"
    )


def cmd_check() -> int:
    paths = _paths()
    reason = check_critical_reason(paths)
    ok = reason is None
    try:
        write_last_check(paths["last_check"], ok=ok, reason=reason)
    except OSError as exc:
        print(f"failed to write last_check.json: {exc}", file=sys.stderr)
    if ok:
        return 0
    print(reason, flush=True)
    print(reason, file=sys.stderr, flush=True)
    return 1


def cmd_status() -> int:
    paths = _paths()
    held = read_held_file(paths["held_file"])
    live_holds = live_prefix_holds()
    # Prefer live apt-mark when available; fall back to our state file.
    holds = live_holds if live_holds or not held else held
    drift = held_file_vs_live(paths["held_file"])
    meta = read_held_meta(paths["held_meta"])
    last_check = read_last_check(paths["last_check"])
    age_s = last_check_age_seconds(last_check.get("checked_at"))
    suspended = read_hold_suspended(paths["hold_suspended"])
    pkgs_snippet = ""
    if paths["reboot_pkgs"].is_file():
        try:
            pkgs_snippet = paths["reboot_pkgs"].read_text(errors="replace")[:500]
        except OSError as exc:
            pkgs_snippet = f"<unreadable: {exc}>"
    smi_ok, _ = nvidia_smi_ok()
    row = {
        "holds": holds,
        "held_at": meta.get("held_at"),
        "held_at_reseeded": bool(meta.get("held_at_reseeded")),
        "last_install_at": meta.get("last_install_at"),
        "held_file_vs_live": drift,
        "blacklist_path_present": paths["blacklist"].is_file(),
        "reboot_required": paths["reboot_required"].exists(),
        "reboot_pkgs_snippet": pkgs_snippet,
        "nvidia_smi_ok": smi_ok,
        "last_check_at": last_check.get("checked_at"),
        "last_check_ok": last_check.get("ok"),
        "last_check_reason": last_check.get("reason"),
        "last_check_age_s": age_s,
        "check_stale": check_is_stale(age_s),
        "hold_suspended": bool(suspended),
        "suspended_at": suspended.get("suspended_at"),
        "suspend_reason": suspended.get("reason"),
    }
    print(json.dumps(row), flush=True)
    return 0


def install() -> int:
    paths = _paths()
    here = Path(__file__).resolve().parent
    template = template_path()
    if not template.is_file():
        print(
            "blacklist template not found next to this script "
            f"({template}). The copy under /usr/local/sbin does not stage the "
            "template. Re-run install from the repo checkout:\n"
            f"  {REPO_INSTALL_PATH}",
            file=sys.stderr,
        )
        return 1

    # Validate template covers required patterns before writing.
    regexes = parse_blacklist_regexes(template.read_text())
    required = (
        "nvidia-",
        "libnvidia-",
        "linux-modules-nvidia-",
        "linux-objects-nvidia-",
        "linux-signatures-nvidia-",
        "linux-image-",
        "linux-headers-",
        "linux-modules-",
    )
    missing = [r for r in required if r not in regexes]
    if missing:
        print(f"blacklist template missing patterns: {missing}", file=sys.stderr)
        return 1

    sbin = paths["sbin"]
    unit_dir = paths["unit_dir"]
    blacklist = paths["blacklist"]

    if os.environ.get("DRY_RUN"):
        print(f"install -m 0755 {here / 'gpu_driver_apt_hold.py'} {sbin}")
        print(f"install -m 0644 {template} {blacklist}")
        for unit in UNITS:
            print(f"install -m 0644 {here / unit} {unit_dir / unit}")
        print("systemctl daemon-reload")
        print("systemctl enable --now orion-gpu-driver-apt-hold-check.timer")
        print(f"# apt-mark hold <matching packages>; write {paths['held_file']}")
        return 0

    sbin.parent.mkdir(parents=True, exist_ok=True)
    blacklist.parent.mkdir(parents=True, exist_ok=True)
    unit_dir.mkdir(parents=True, exist_ok=True)
    paths["state_dir"].mkdir(parents=True, exist_ok=True)

    _run(["install", "-m", "0755", str(here / "gpu_driver_apt_hold.py"), str(sbin)])
    _run(["install", "-m", "0644", str(template), str(blacklist)])
    for unit in UNITS:
        _run(["install", "-m", "0644", str(here / unit), str(unit_dir / unit)])

    candidates = filter_hold_candidates(list_installed_packages())
    already = set(apt_mark_showhold())
    to_hold = [p for p in candidates if p not in already]
    previously_held_by_us = set(read_held_file(paths["held_file"]))
    seeded_from_live = False
    # If state was wiped but apt-mark holds remain, seed tracked from live
    # prefix-filtered holds (same fallback uninstall uses) so we do not treat
    # an empty held.txt as "no holds" and zero the age.
    if not previously_held_by_us:
        live_seed = live_prefix_holds()
        if live_seed:
            previously_held_by_us = set(live_seed)
            seeded_from_live = True
            print(
                f"held.txt missing/empty; seeding tracked from live apt-mark "
                f"({len(live_seed)} prefix matches)",
                file=sys.stderr,
            )
    # Track packages this tool held (prior/seeded state + newly held).
    if to_hold:
        apt_mark_hold(to_hold)
    tracked = sorted(previously_held_by_us | set(to_hold))
    write_held_file(paths["held_file"], tracked)
    prior_meta = read_held_meta(paths["held_meta"])
    prior_held_at = prior_meta.get("held_at")
    now = _utc_now_iso()
    # held_at = hold-in-force age: keep prior stamp when holds remain and we already
    # recorded one. If meta was wiped but live holds exist, reseed age=now and
    # mark held_at_reseeded so status does not pretend continuous age.
    # last_install_at always moves on every install.
    held_at_reseeded = False
    if isinstance(prior_held_at, str) and prior_held_at and tracked:
        held_at = prior_held_at
        held_at_reseeded = bool(prior_meta.get("held_at_reseeded"))
    elif seeded_from_live and tracked:
        held_at = now
        held_at_reseeded = True
    else:
        held_at = now
    write_held_meta(
        paths["held_meta"],
        packages=tracked,
        held_at=held_at,
        last_install_at=now,
        held_at_reseeded=held_at_reseeded,
    )
    clear_hold_suspended(paths["hold_suspended"])
    # Optional inspection copy of the blacklist template in the state dir (not used
    # as the install source — re-install from sbin still needs the repo path).
    try:
        staged = paths["state_dir"] / BLACKLIST_NAME
        staged.write_text(template.read_text())
    except OSError as exc:
        print(f"warning: could not stage blacklist copy under state dir: {exc}", file=sys.stderr)

    # Only touch systemd when installing to the live host paths (not a test root tree).
    if not os.environ.get("ORION_GPU_DRIVER_APT_HOLD_ROOT"):
        _run(["systemctl", "daemon-reload"])
        _run(["systemctl", "enable", "--now", "orion-gpu-driver-apt-hold-check.timer"])
        _run([str(sbin), "status"])
    else:
        print(json.dumps({"held": tracked, "blacklist": str(blacklist)}), flush=True)
    return 0


def uninstall() -> int:
    paths = _paths()
    failed = False

    if not os.environ.get("ORION_GPU_DRIVER_APT_HOLD_ROOT") and not os.environ.get("DRY_RUN"):
        for cmd in (
            ["systemctl", "disable", "--now", "orion-gpu-driver-apt-hold-check.timer"],
            ["systemctl", "stop", "orion-gpu-driver-apt-hold-check.service"],
        ):
            try:
                _run(cmd, check=False)
            except OSError as exc:
                print(f"{' '.join(cmd)}: {exc}", file=sys.stderr)

    held = read_held_file(paths["held_file"])
    # If the state file is missing/empty, still unhold our prefix set from live apt-mark
    # so a wiped /var/lib/... cannot leave silent holds behind.
    if not held:
        held = live_prefix_holds()
        if held:
            print(
                f"held.txt missing/empty; falling back to live apt-mark showhold "
                f"({len(held)} prefix matches)",
                file=sys.stderr,
            )
    prior_meta = read_held_meta(paths["held_meta"])
    prior_held_at = prior_meta.get("held_at")
    if not isinstance(prior_held_at, str):
        prior_held_at = None

    if os.environ.get("DRY_RUN"):
        print(f"# write {paths['hold_suspended']} (planned_upgrade); keep {paths['last_check']} + sbin")
        print(f"rm -f {paths['blacklist']} "
              f"{' '.join(str(paths['unit_dir'] / u) for u in UNITS)}")
        print(
            f"rm -f {paths['held_file']} {paths['held_meta']} "
            f"{paths['state_dir'] / BLACKLIST_NAME}"
        )
        print("systemctl daemon-reload")
        return 0

    # Write suspend marker before tearing down so planned-upgrade windows keep
    # evidence a hold existed. Keep last_check.json and the sbin entrypoint so
    # `status` still reports hold_suspended / last_check through the window.
    try:
        write_hold_suspended(
            paths["hold_suspended"],
            packages=held,
            held_at=prior_held_at,
            reason="planned_upgrade",
        )
    except OSError as exc:
        failed = True
        print(f"write hold_suspended.json failed: {exc}", file=sys.stderr)

    if held:
        try:
            apt_mark_unhold(held)
        except (subprocess.CalledProcessError, OSError) as exc:
            failed = True
            print(f"apt-mark unhold failed: {exc}", file=sys.stderr)

    for path in (paths["blacklist"], *(paths["unit_dir"] / u for u in UNITS)):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            failed = True
            print(f"rm {path}: {exc}", file=sys.stderr)

    for path in (
        paths["held_file"],
        paths["held_meta"],
        paths["state_dir"] / BLACKLIST_NAME,
    ):
        try:
            if path.is_file():
                path.unlink()
        except OSError as exc:
            print(f"rm {path}: {exc}", file=sys.stderr)

    if not os.environ.get("ORION_GPU_DRIVER_APT_HOLD_ROOT"):
        try:
            _run(["systemctl", "daemon-reload"], check=False)
        except OSError as exc:
            print(f"systemctl daemon-reload: {exc}", file=sys.stderr)

    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    verb = argv[0] if argv else ""
    if verb == "install":
        return install()
    if verb == "uninstall":
        return uninstall()
    if verb == "status":
        return cmd_status()
    if verb == "check":
        return cmd_check()
    print("usage: gpu_driver_apt_hold.py install|uninstall|status|check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
