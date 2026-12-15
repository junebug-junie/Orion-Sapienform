#!/usr/bin/env python3
"""Does the Orion Energy tab's month-so-far money equal the body report's? Read-only, over Hub's HTTP API.

Both price each Orion hour at that hour's next-kWh rate, and hours RMP has not priced yet at its latest rate, so they must agree to within --tolerance dollars.
The tab is computed when asked; the body reading is up to a few minutes old, worth about $0.01 per 3 minutes.

    python3 scripts/check_energy_tab_money.py            # exit 0 agree, 1 disagree, 2 cannot compare
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timedelta


def compare(tab: dict, report: dict, tolerance: float) -> tuple[int, str]:
    if not tab.get("ok") or not tab.get("buckets"):
        return 2, f"cannot compare: the tab's API has no data ({tab.get('error')})"
    b = tab["buckets"][-1]
    if "orion_usd_carried" not in b:
        return 2, "cannot compare: the running Hub predates PR #5109 (no orion_usd_carried)"
    energy = next((x for x in report.get("limits") or [] if x.get("constraint") == "energy"), None)
    level = ((energy or {}).get("now") or {}).get("level")
    if b["orion_usd_carried"] is None or level is None:
        return 2, f"cannot compare: tab={b['orion_usd_carried']} body={level}"
    asked, start = (datetime.fromisoformat(v.replace("Z", "+00:00")) for v in (report["generated_at"], b["start"]))
    if asked - start < timedelta(minutes=15):
        return 2, "cannot compare: the month just began, and the body reading can still be last month's total"
    gap = abs(b["orion_usd_carried"] - level)
    text = (f"{b['label']}: tab ${b['orion_usd_carried']:.2f} over {b['orion_hours']} h / {b['orion_kwh']} kWh "
            f"({b['orion_priced_hours']} h priced, {b['carried_hours']} h at the latest rate); "
            f"body report ${level:.4f} at {report.get('generated_at')}; gap ${gap:.3f}, allowed ${tolerance:.2f}")
    return (0, "ok " + text) if gap <= tolerance else (1, "MISMATCH " + text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hub", default="http://localhost:8080")
    ap.add_argument("--tolerance", type=float, default=0.10)
    args = ap.parse_args()

    def get(path: str) -> dict:
        with urllib.request.urlopen(args.hub + path, timeout=60) as r:
            return json.load(r)

    try:
        code, text = compare(get("/api/energy/orion?grain=month&periods=2"), get("/api/body-economy/report"), args.tolerance)
    except (OSError, ValueError) as exc:
        code, text = 2, f"cannot compare: {exc}"
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
