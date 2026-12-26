"""Who would have had the turns: past quiet stretches replayed through the real picker rules
(docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md, acceptance checks 1 to 3).

Times and ids only, no words. For each past reverie time it asks kinds_by_least_recent, dice_due and pick_anchor what would
come first, and assumes that kind has material and its question is sent while there is room. So it checks the
RULES, not how many questions Orion would really write.

    python services/orion-thought/evals/reverie_turns_replay.py input.json
    input: {"reveries": [iso time, ...], "memories": [[doc_id, iso created_at], ...]}
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from app.reverie_dice import dice_due
from app.reverie_seeds import FAR_MEMORY_ANCHOR_REST_DAYS, LivedDoc, kinds_by_least_recent, pick_anchor

DAY = timedelta(hours=24)


def replay(times: list[datetime], memories: list[tuple[str, datetime]], *, dice: bool, cap: int = 3) -> dict[str, Any]:
    last_used: dict[str, datetime] = {}
    rows: list[tuple[datetime, str, bool, str | None]] = []  # at, kind, sent, anchor
    no_anchor = 0
    for now in sorted(times):
        room = sum(1 for at, _, sent, _ in rows if sent and now - at < DAY) < cap
        hands = [at for at, kind, _, _ in rows if kind == "dice"]
        state = {"first_at": hands[0] if hands else None, "last_at": hands[-1] if hands else None,
                 "last_sent_at": hands[-1] if hands else None, "waiting": 0}
        order = kinds_by_least_recent(last_used)
        if room and dice_due(state, enabled=dice, now=now):
            order = ["dice", *order]
        anchor = None
        if order[0] == "far_memory":
            docs = {i: LivedDoc(i, "", at, at) for i, at in memories if at <= now}
            rested = {a for at, _, _, a in rows if a and now - at < timedelta(days=FAR_MEMORY_ANCHOR_REST_DAYS)}
            found = pick_anchor(docs, set(docs), rested)
            if found is None:
                no_anchor += 1
                order = order[1:]
            else:
                anchor = found.doc_id
        rows.append((now, order[0], room, anchor))
        last_used[order[0]] = now
    sent = [(at, kind) for at, kind, ok, _ in rows if ok]
    gaps = [b[0] - a[0] for i, a in enumerate(rows) for b in rows[i + 1:] if a[3] and a[3] == b[3]]
    hands = [at for at, kind in sent if kind == "dice"]
    return {
        "reveries": len(rows), "sent": dict(Counter(k for _, k in sent)), "kept_not_sent": len(rows) - len(sent),
        "most_sent_in_24h": max((sum(1 for at, _ in sent if t <= at < t + DAY) for t, _ in sent), default=0),
        "most_dice_in_24h": max((sum(1 for at in hands if t <= at < t + DAY) for t in hands), default=0),
        "dice_days": (hands[-1] - hands[0]).total_seconds() / 86400 if hands else 0.0,
        "anchor_repeats_within_rest": sum(1 for g in gaps if g < timedelta(days=FAR_MEMORY_ANCHOR_REST_DAYS)),
        "different_anchors": len({a for *_, a in rows if a}), "no_anchor": no_anchor,
    }


def main(path: str) -> None:
    data = json.load(open(path, encoding="utf-8"))
    times = [datetime.fromisoformat(t) for t in data["reveries"]]
    memories = [(i, datetime.fromisoformat(t)) for i, t in data["memories"]]
    for dice in (True, False):
        print(json.dumps({"dice": dice, **replay(times, memories, dice=dice)}, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
