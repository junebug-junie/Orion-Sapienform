#!/usr/bin/env python3
"""Post-deploy census: fetch Layer 1 surprise channels and print counts per source.

Not in CI (needs live Postgres). After deploying field-digester + sql-writer:

  make causal-geometry-channel-census
  POSTGRES_URI=... python3 scripts/causal_geometry_channel_census.py

Prints source row counts, kept channels by prefix (body/bus/mind/world), and
channels dropped for missingness or constancy. Does not run pairwise scoring.

Then runs the message-link read (issue #4869) on the same window and exits 1 when no channel
is sent by the sensor service, or no kept pair shares a message trail: request and reply pairs always do, so none means the read or a channel name broke.
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.substrate.causal_geometry_channels import fetch_surprise_channels  # noqa: E402
from orion.substrate.causal_geometry_engine import DEFAULT_WINDOW_HOURS  # noqa: E402
from orion.substrate.causal_geometry_links import LINK_SAME_TRAIL, SENSOR_ORGAN, load_links  # noqa: E402


def _postgres_uri() -> str:
    env = (os.environ.get("POSTGRES_URI") or "").strip()
    if env:
        return env
    env_path = REPO_ROOT / "services" / "orion-field-digester" / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("POSTGRES_URI="):
                return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("POSTGRES_URI is not set (env or services/orion-field-digester/.env)")


def main() -> int:
    uri = _postgres_uri()
    window_end = datetime.now(timezone.utc)
    window_start = window_end - timedelta(hours=DEFAULT_WINDOW_HOURS)
    channels, counts, members = fetch_surprise_channels(uri, window_start, window_end)
    print(f"window_start={window_start.isoformat()} window_end={window_end.isoformat()}")
    print("source_rows:")
    for key in sorted(k for k in counts if not str(k).startswith("meta:")):
        print(f"  {key}: {counts[key]}")
    by_src: dict[str, int] = {}
    for name in channels:
        src = name.split(":", 1)[0] if ":" in name else "other"
        by_src[src] = by_src.get(src, 0) + 1
    print(f"channels_kept: {len(channels)}")
    for src in ("body", "bus", "mind", "world"):
        print(f"  {src}: {by_src.get(src, 0)}")
    extra = sorted(s for s in by_src if s not in {"body", "bus", "mind", "world"})
    for src in extra:
        print(f"  {src}: {by_src[src]}")
    print("dropped_missing:")
    missing = {k: v for k, v in counts.items() if str(k).startswith("meta:dropped_missing:")}
    if missing:
        for key, val in sorted(missing.items()):
            print(f"  {key.rsplit(':', 1)[-1]}: {val}")
    else:
        print("  (none)")
    print("dropped_constant:")
    constant = {k: v for k, v in counts.items() if str(k).startswith("meta:dropped_constant:")}
    if constant:
        for key, val in sorted(constant.items()):
            print(f"  {key.rsplit(':', 1)[-1]}: {val}")
    else:
        print("  (none)")
    print(
        "copy_merge: before="
        f"{counts.get('meta:channels_before_copy_merge', 0)} after="
        f"{counts.get('meta:channels_after_copy_merge', 0)} groups="
        f"{counts.get('meta:copy_groups_merged', 0)}"
    )
    links = load_links(uri, window_start, window_end)
    bus = [n for n in channels if any(m.startswith("bus:") for m in members[n])]
    found = Counter(links.classify(members[a], members[b]) for a, b in combinations(bus, 2))
    print("bus_pair_links: " + " ".join(f"{k}={n}" for k, n in sorted(found.items())))
    if not found[LINK_SAME_TRAIL]:
        print("FAIL: no pair shares a message trail; the link read or the channel names are broken", file=sys.stderr)
        return 1
    if not any(SENSOR_ORGAN in by for by in links.publisher_share.values()):
        print(f"FAIL: no channel is sent by {SENSOR_ORGAN!r}; sensor_service labels are broken", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
