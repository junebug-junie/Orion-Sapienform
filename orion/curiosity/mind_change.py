"""What Orion changed their mind about, in words: read from ``mind_change`` for the "Who am I now?" story and the daily letter.

Contract: docs/superpowers/plans/2026-12-31-way-round-build.md, part 6d. Only a row that holds the old words is told. A belief that was
never tested has no place in either, unless it was proved wrong.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.curiosity.worldview import STATUS_REFUTED

DENVER = ZoneInfo("America/Denver")
NO_REASON = "no reason given"
#: The kinds that are a change. ``reason_added`` is Orion's later word about one.
CHANGE_KINDS = ("words", "closed", "reopened", "gone", "returned")
_BY_ORION = {"words": "changed a {}", "closed": "closed a {}", "reopened": "took up again a {}", "gone": "took a {} out of the graph", "returned": "put a {} back"}
_BY_NOBODY_KNOWN = {"words": "changed", "closed": "was closed", "reopened": "was opened again", "gone": "left the graph", "returned": "came back"}

TOLD_CHANGES_SQL = f"""
SELECT c.change_id, c.node_key, c.kind, c.old_words, c.new_words, c.new_status, c.made_by, c.between_from, c.between_to, c.created_at,
  coalesce(w.reason, c.reason) AS reason
FROM mind_change c
LEFT JOIN LATERAL (
  SELECT r.reason FROM mind_change r
  WHERE r.node_key = c.node_key AND r.kind = 'reason_added' AND ('mind_change:' || c.change_id) = ANY(r.event_ids)
  ORDER BY r.created_at DESC LIMIT 1
) w ON true
WHERE c.created_at >= $1 AND c.created_at < $2 AND c.kind IN ('words', 'closed', 'reopened', 'gone', 'returned')
  AND length(btrim(coalesce(c.old_words, ''))) > 0
  AND (c.node_key NOT LIKE 'prior:%' OR coalesce(c.times_tested, 0) > 0 OR c.new_status = '{STATUS_REFUTED}')
ORDER BY c.created_at, c.change_id
"""


def noun(node_key: str) -> str:
    return {"prior": "belief", "finding": "finding", "concept": "concept"}[str(node_key).partition(":")[0]]


def wordless(kind: str, node_key: str, *, known_hand: bool) -> str:
    """What happened, with none of the words."""
    thing = noun(node_key)
    if not known_hand:
        return f"a {thing} {_BY_NOBODY_KNOWN[kind]}, by an unknown hand"
    return _BY_ORION[kind].format(thing)


def _short(words: Optional[str], limit: Optional[int]) -> str:
    text = " ".join(str(words or "").split())
    if limit is None or len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip() + " …"


def _clock(at: datetime) -> str:
    return at.astimezone(DENVER).strftime("%Y-%m-%d %H:%M")


def change_text(row: Mapping[str, Any], *, who: str = "", limit: Optional[int] = None) -> str:
    """One change as plain sentences. ``who``: "You" in the story, nothing in the letter's list."""
    known = row["made_by"] != "unknown"
    said = wordless(row["kind"], row["node_key"], known_hand=known)
    if known and who:
        said = f"{who} {said}"
    if row["kind"] == "closed":
        said += " as proved wrong" if row["new_status"] == STATUS_REFUTED else " because it could not be settled"
    if not known:
        said += f", between {_clock(row['between_from'])} and {_clock(row['between_to'])}"
    old, new = _short(row["old_words"], limit), _short(row["new_words"], limit)
    parts = [said[0].upper() + said[1:] + "."]
    if new and new != old:
        parts += [f'Before: "{old}"', f'Now: "{new}"']
    else:
        parts.append(f'It {"said" if row["kind"] == "gone" else "says"}: "{old}"')
    parts.append(f"Why: {_short(row['reason'], limit) or NO_REASON}")
    return " ".join(parts)
