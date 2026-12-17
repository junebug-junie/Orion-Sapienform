#!/usr/bin/env python3
"""Before orion-mind is rolled back to an image older than issue #5156 or #5158: make Prime's saved state readable for it.

An older image refuses the records in ``pending_changes``, starts empty, and its first save wipes the concerns Prime holds.
Stop orion-mind first, run this with --apply, then start the older image. Without --apply it only prints.

An image older than issue #5158 also refuses the list of thoughts the agenda started (``agenda_thoughts_at``). Without it, the next new
image may start up to 8 more in that day. The agenda itself (orion:prime:agenda) stays: an older image does not read it.

It also removes the saved presence: left there, the next new image would take the whole rollback for one long pause and move
every time limit by it. It keeps the switch and the turns heard while off: the next new image takes both up. An older image
does not know the switch, so this says when the switch is off. The old value is kept for 7 days.

    python3 scripts/prime_state_to_plain.py --redis-url redis://<host>:6379/0 [--apply]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

KEY = "orion:prime:state"
PRESENCE_KEY = "orion:prime:presence:latest"
SWITCH_KEY = "orion:prime:presence:switch"
KEEP_SEC = 7 * 86400


def plain(state: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in state.items() if k not in ("pending_dropped", "agenda_thoughts_at")}
    out["pending_changes"] = [c["text"] if isinstance(c, dict) else c for c in state.get("pending_changes", [])]
    out["open_nominations"] = [{k: v for k, v in n.items() if k != "run_id"} for n in state.get("open_nominations", [])]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redis-url", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    import redis

    r = redis.Redis.from_url(args.redis_url, decode_responses=True, socket_timeout=3)
    raw = r.get(KEY)
    if not raw:
        print("no saved state: nothing to do")
        return 0
    new = json.dumps(plain(json.loads(raw)))
    if json.loads(r.get(SWITCH_KEY) or "{}").get("off"):
        print("WARNING: Prime is switched off. The older image does not know the switch: Prime will think again when it starts.",
              file=sys.stderr)
    if not args.apply:
        print(new)
        return 0
    time.sleep(20)  # orion-mind saves every 15 s: a state that moves means it still runs
    if r.get(KEY) != raw:
        print("Prime's state is still changing: stop orion-mind first", file=sys.stderr)
        return 1
    r.set(KEY + ":before_plain", raw, ex=KEEP_SEC)
    r.set(KEY, new)
    r.delete(PRESENCE_KEY)
    print(f"written; the old value is in {KEY}:before_plain for 7 days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
