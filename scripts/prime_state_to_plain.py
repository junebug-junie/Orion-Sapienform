#!/usr/bin/env python3
"""Before orion-mind is rolled back to an image older than issue #5156 or #5158: make Prime's saved state readable for it.

An older image refuses the records in ``pending_changes``, starts empty, and its first save wipes the concerns Prime holds.
Stop orion-mind first, run this with --apply, then start the older image. Without --apply it only prints.

An image older than issue #5158 also refuses the list of thoughts the agenda started (``agenda_thoughts_at``). Without it, the next new
image may start up to 8 more in that day. The agenda itself (orion:prime:agenda) stays: an older image does not read it.

An image older than the needs that reach for a want (2026-12-25) refuses ``needs.reached`` and ``needs.silence_offers``: they are taken out.

It also removes the saved presence: left there, the next new image would take the whole rollback for one long pause and move
every time limit by it. It keeps the switch and the turns heard while off: the next new image takes both up. An older image
does not know the switch, so this says when the switch is off. The old value is kept for 7 days.

An image older than PR #5758 also refuses the whole take-on record (orion:prime:intentions) when one entry is about something
that won Orion's attention. This takes those entries out, open and done, and leaves every other take-on. The run of an open one
may still finish, but nobody stores its reply, and its act closes at its horizon. When only that is needed (the older image is from
after issue #5158), add --attention-wins-only: the saved state and the presence are then left as they are.

An image older than the general take-on (2026-12-23, source ``own_choice``) refuses the take-on record the same way. Every use of
this script takes those entries out too. When only that is needed (the older image has PR #5808), add --own-choices-only: every
other take-on stays. An image from before PR #5808 also does not know the live check of a letter fix (``letter_verify``): for one
from between PR #5758 and PR #5808 add --own-choices-and-checks-only. Every use of this script but --own-choices-only takes the
checks out. It also drops the note that a closed take-on's run may still be working
(``cancel_until``): the older image does not ask again, so such a run goes on until its own deadline.

    python3 scripts/prime_state_to_plain.py --redis-url redis://<host>:6379/0 [--attention-wins-only | --own-choices-only |
        --own-choices-and-checks-only] [--apply]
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
INTENTIONS_KEY = "orion:prime:intentions"
KEEP_SEC = 7 * 86400


def plain(state: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in state.items() if k not in ("pending_dropped", "agenda_thoughts_at")}
    out["pending_changes"] = [c["text"] if isinstance(c, dict) else c for c in state.get("pending_changes", [])]
    if isinstance(state.get("needs"), dict):  # a need that reached for a want (ORION_NEED_REACH_ENABLED)
        out["needs"] = {k: v for k, v in state["needs"].items() if k not in ("reached", "silence_offers")}
    out["open_nominations"] = [{k: v for k, v in n.items() if k != "run_id"} for n in state.get("open_nominations", [])]
    return out


NEWER_SOURCES = ("attention_win", "letter_verify", "own_choice")
NEWER_FIELDS = ("carry_ref", "cancel_until")   # on an ended take-on of any source


def without_sources(record: dict[str, Any], sources: tuple[str, ...] = NEWER_SOURCES) -> dict[str, Any]:
    """``record`` as an image from before ``sources`` can read it. ``NEWER_FIELDS`` came with own_choice, so they go too."""
    return {**record, **{k: [{f: v for f, v in e.items() if f not in NEWER_FIELDS} for e in record.get(k, [])
                             if e.get("source") not in sources] for k in ("open", "done")}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redis-url", required=True)
    only = ap.add_mutually_exclusive_group()
    only.add_argument("--attention-wins-only", action="store_true")
    only.add_argument("--own-choices-only", action="store_true")
    only.add_argument("--own-choices-and-checks-only", action="store_true")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    import redis

    r = redis.Redis.from_url(args.redis_url, decode_responses=True, socket_timeout=3)
    raw, taken = r.get(KEY), r.get(INTENTIONS_KEY)
    new: dict[str, str] = {}
    if raw and not (args.attention_wins_only or args.own_choices_only or args.own_choices_and_checks_only):
        new[KEY] = json.dumps(plain(json.loads(raw)))
    gone = (("own_choice",) if args.own_choices_only else
            ("letter_verify", "own_choice") if args.own_choices_and_checks_only else NEWER_SOURCES)
    if taken and (kept := without_sources(json.loads(taken), gone)) != json.loads(taken):
        new[INTENTIONS_KEY] = json.dumps(kept)
    if not new:
        print("nothing to change")
        return 0
    if json.loads(r.get(SWITCH_KEY) or "{}").get("off"):
        print("WARNING: Prime is switched off. The older image does not know the switch: Prime will think again when it starts.",
              file=sys.stderr)
    if not args.apply:
        for key, value in new.items():
            print(f"{key}\n{value}")
        return 0
    time.sleep(20)  # orion-mind saves every 15 s: a state that moves means it still runs
    if r.get(KEY) != raw or r.get(INTENTIONS_KEY) != taken:
        print("Prime's state is still changing: stop orion-mind first", file=sys.stderr)
        return 1
    for key, value in new.items():
        r.set(key + ":before_plain", raw if key == KEY else taken, ex=KEEP_SEC)
        r.set(key, value)
        print(f"written; the old value is in {key}:before_plain for 7 days")
    if KEY in new:
        r.delete(PRESENCE_KEY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
