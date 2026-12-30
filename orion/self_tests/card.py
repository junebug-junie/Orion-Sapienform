"""What Juniper's card in Hub shows of the tests on Orion's mind (services/orion-hub/scripts/self_test_desk.py, static/js/self-tests.js).

Never which run drew what, and no count before the end. ``few`` says only that fewer runs than expected take part."""
from __future__ import annotations

import json
from typing import Any

from orion.self_tests.draw import BLOCK


def card_body(rows: list[dict]) -> dict[str, Any]:
    tests = []
    for r in rows:
        state = ("answered" if r["words"] else "stopped") if r["ended_at"] else "running" if r["started_at"] else "waiting" if r["yes_at"] else "asked"
        tests.append({"test_id": r["test_id"], "state": state, "losses": r["losses"], "of": BLOCK, "expects": r["expects"], "because": r["because"],
                      "size": r["size_sd"], "needs": list(r["needs"]), "few": r["few"], "added_by": r["added_by"], "stopped_by": r["stopped_by"], "words": json.loads(r["words"]) if r["words"] else [],
                      **{k: r[k].isoformat() if r[k] else None for k in ("yes_at", "started_at", "ends_at", "ended_at")}})
    return {"ok": True, "enabled": True, "open": sum(t["state"] in ("asked", "waiting", "running") for t in tests), "tests": tests}
