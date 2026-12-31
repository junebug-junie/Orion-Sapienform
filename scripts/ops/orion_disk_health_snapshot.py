#!/usr/bin/env python3
"""Host-side disk health snapshot for skills.storage.disk_health_snapshot.v1.

Why (safe-sandbox spec D4, 2026-12-03): the skill used to run smartctl and nvme inside cortex-exec, which
needed privileged: true (block devices). A privileged container leads back to the host, so Orion's Docker
door refuses exec into it, and every cortex-exec lane carried it for this one skill. Now the host runs the
probes on a timer (deploy/systemd/orion-disk-health-snapshot.timer, every 30 min, as root, from a
root-owned copy in /usr/local/libexec/orion) and writes the raw JSON; cortex-exec reads it through a read-only bind and normalizes it as before.

Output: <outdir>/<node>.json, written atomically (temp file + rename), mode 0644:
  {"schema": "orion.disk_health_raw.v1", "node_name", "observed_at_utc",
   "devices": [{"device", "smartctl_exit", "smartctl" (parsed JSON or null), "error" (or null),
                "nvme_smart_log" (parsed JSON or null)}]}

Stdlib only. Run: sudo python3 scripts/ops/orion_disk_health_snapshot.py [--outdir DIR] [--node NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA = "orion.disk_health_raw.v1"
DEFAULT_OUTDIR = "/mnt/telemetry/disk_health"
TIMEOUT_SEC = 20


def discover_block_devices(sys_block: Path = Path("/sys/block"), dev: Path = Path("/dev"),
                           max_devices: int = 12) -> list[str]:
    """Whole disks (nvme0n1, sda, vda), not partitions, loops or device-mapper. Same filter the skill used."""
    if not sys_block.is_dir():
        return []
    out: list[str] = []
    for p in sorted(sys_block.iterdir()):
        name = p.name
        if name.startswith(("loop", "dm-", "sr", "zd", "md", "ram", "fd")):
            continue
        if not (re.fullmatch(r"nvme\d+n\d+", name) or re.fullmatch(r"sd[a-z]+", name)
                or re.fullmatch(r"vd[a-z]+", name)):
            continue
        if (dev / name).exists():
            out.append(str(dev / name))
        if len(out) >= max_devices:
            break
    return out


def _run_json(argv: list[str]) -> tuple[Optional[int], Optional[Any], Optional[str]]:
    tool = Path(argv[0]).name
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=TIMEOUT_SEC, check=False)
    except FileNotFoundError:
        return None, None, f"{tool}_not_installed"
    except subprocess.TimeoutExpired:
        return None, None, f"{tool}_timeout"
    if not (proc.stdout or "").strip():
        return proc.returncode, None, f"{tool}_no_output"
    try:
        return proc.returncode, json.loads(proc.stdout), None
    except ValueError:
        return proc.returncode, None, f"{tool}_json_parse_failed"


def probe(device: str, smartctl: str, nvme: str) -> dict[str, Any]:
    code, data, error = _run_json([smartctl, "--json", "-a", device])
    item: dict[str, Any] = {"device": device, "smartctl_exit": code, "smartctl": data, "error": error,
                            "nvme_smart_log": None}
    if "nvme" in Path(device).name:
        ncode, ndata, _ = _run_json([nvme, "smart-log", device, "--output-format=json"])
        if ncode == 0 and isinstance(ndata, dict):
            item["nvme_smart_log"] = ndata
    return item


def write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", default=os.environ.get("ORION_DISK_HEALTH_DIR", DEFAULT_OUTDIR))
    ap.add_argument("--node", default=os.environ.get("NODE_NAME") or socket.gethostname().split(".")[0])
    args = ap.parse_args(argv)
    smartctl = shutil.which("smartctl") or "/usr/sbin/smartctl"
    nvme = shutil.which("nvme") or "/usr/sbin/nvme"
    devices = discover_block_devices()
    payload = {
        "schema": SCHEMA,
        "node_name": args.node,
        "observed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "devices": [probe(d, smartctl, nvme) for d in devices],
    }
    out = Path(args.outdir) / f"{args.node}.json"
    write_atomic(out, payload)
    print(f"orion_disk_health_snapshot: wrote {out} ({len(devices)} devices)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
