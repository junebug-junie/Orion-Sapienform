"""The next full turn's words for with-you events Orion has not been told of."""
from __future__ import annotations

from typing import Any, Iterable, Mapping


def format_untold(events: Iterable[Mapping[str, Any]]) -> str:
    rows = list(events)
    if not rows:
        return ""
    lines = [
        "With-you asks: events you have not been told of yet. Her words are whole. "
        "Reply is not Yes. Yes and No are her clicks. A try stays open until you answer it.",
    ]
    for e in rows:
        ask = e.get("ask_id")
        eid = e.get("event_id")
        act = e.get("act")
        bits = [f"{act} {ask} ({eid})"]
        if e.get("want_id"):
            bits.append(f"want {e['want_id']}")
        if e.get("try_event_id"):
            bits.append(f"try {e['try_event_id']}")
        if e.get("decision"):
            bits.append(str(e["decision"]))
        words = e.get("words") or e.get("reply_text")
        if words:
            bits.append(str(words))
        lines.append("- " + "; ".join(bits))
    return "\n".join(lines)
