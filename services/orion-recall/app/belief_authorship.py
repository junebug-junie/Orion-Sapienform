"""Who wrote each chat line in the PCR belief digest, and the self-echo bound on it (issue #4743).

The belief lane ("Durable beliefs", purposeful recall) renders whole past chat rows, prompt and
reply, so Orion can recall "what did I tell you about X". Two things went wrong live (2026-12-08):

1. Entity-injected turns are cut to a word window around the matched name
   (fusion._window_around_terms). The cut often removed the "ExactUserText:" / "OrionResponse:"
   labels, so a line like '... your indy play capabilities in Retro?" OrionResponse: "Access
   works...' no longer said who wrote which half (7,525 unattributed chars on 2026-12-08). The
   window now re-attaches each half's label; this module then renders the reply half under a
   label that names it as Orion's own earlier words, with the date when the row has one:
   'Orion (earlier, 2026-11-30): "..."'.
2. Orion's old replies could fill the digest and get echoed back as fresh phrasing. The reply
   halves are capped with the same allowance as the continuity bound
   (continuity_authorship.orion_allowance: the largest of max_share of the lines' chat text,
   floor_chars, and the sum of each Orion half's opening sentence). The cap runs before render's
   budget cut. No reply half is dropped; each keeps at least its opening sentence.

Authorship of each half comes from the row (continuity_authorship.item_reply_author: the
reply_author tag the fetch stamped from client_meta), never from where the text sits.
Lines from chat sources that carry neither label stay as they are and count as `unknown`.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from orion.core.contracts.recall import MemoryItemV1

try:
    from . import continuity_authorship as ca
except ImportError:  # pragma: no cover
    import continuity_authorship as ca  # type: ignore

SCHEMA = "belief_authorship.v1"

# Chat backends whose belief lines are whole past chat rows.
CHAT_SOURCES = frozenset({"falkor_chat", "sql_chat", "rdf_chat"})
# Tag fusion._window_around_terms puts on a window cut that had to re-attach a lost label.
LABEL_REATTACHED_TAG = "belief_label_reattached"

USER_LABEL = "ExactUserText"
_USER_RE = re.compile(r"ExactUserText:\s*", re.IGNORECASE)
# The reply label sits at the start of the line or right after the closing quote of the user half
# (render_quoted_chat_text writes '"<prompt>"\nOrionResponse: "'). Anchored so the word inside a
# prompt that quotes a digest is not read as the separator (issue #4743 review).
_ORION_RE = re.compile(r'(?:^|(?<=" ))OrionResponse:\s*', re.IGNORECASE)
# fusion._sanitize_transcript_for_recall renders an empty-prompt pair as "Orion: <reply>".
_BARE_ORION_RE = re.compile(r"^Orion:\s*")
# What this module renders, so a second pass (or the measure script) can read it back.
ORION_EARLIER_RE = re.compile(
    r'(?:^|(?<=" ))(?:Orion \((?:earlier|reached out unprompted|in AI Town)[^)]*\)'
    r'|[^":]{1,48} \(in the room, not Orion[^)]*\)):\s*'
)


def _unquote(text: str) -> str:
    s = " ".join((text or "").split())
    if s.startswith('"'):
        s = s[1:]
    if s.endswith('"'):
        s = s[:-1]
    return s.strip()


def split_chat_line(snippet: str) -> Optional[Tuple[str, str]]:
    """(user half, reply half) of a rendered chat row, or None when the line carries no label.

    Tolerant of fusion's 800-char cut (a reply without its closing quote) and of a window that kept
    only one half. Reads the raw pair labels and this module's own Orion labels."""
    s = " ".join((snippet or "").split())
    if not s:
        return None
    orion_m = _ORION_RE.search(s) or ORION_EARLIER_RE.search(s)
    user_m = _USER_RE.search(s)
    if user_m and orion_m and user_m.start() > orion_m.start():
        user_m = None
    if user_m:
        end = orion_m.start() if orion_m else len(s)
        user = _unquote(s[user_m.end():end])
    else:
        user = ""
    if orion_m:
        reply = _unquote(s[orion_m.end():])
    else:
        bare = _BARE_ORION_RE.match(s)
        if bare and not user_m:
            reply = _unquote(s[bare.end():])
            orion_m = bare
        else:
            reply = ""
    if not user_m and not orion_m:
        return None
    return user, reply


def _date_of(ts: Any) -> Optional[str]:
    try:
        value = float(ts)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    try:
        return datetime.fromtimestamp(value, tz=timezone.utc).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return None


def reply_label(author: str, name: Optional[str], ts: Any) -> str:
    """The label in front of a reply half: whose words, and that they are from an earlier turn."""
    date = _date_of(ts)
    when = f", {date}" if date else ""
    if author == ca.ORION_UNPROMPTED:
        return f"Orion (reached out unprompted{when})"
    if author == ca.PEER:
        return f"{name or 'Another AI'} (in the room, not Orion{when})"
    if author == ca.NPC:
        # An AI Town row: Orion's line in the game, counted as npc (not Orion's share), as the
        # continuity rule counts AI Town rows.
        return f"Orion (in AI Town{when})"
    return f"Orion (earlier{when})"


def _render(user: str, label: str, reply: str) -> str:
    parts = []
    if user:
        parts.append(f'{USER_LABEL}: "{user}"')
    if reply:
        parts.append(f'{label}: "{reply}"')
    return " ".join(parts)


def _is_chat(item: MemoryItemV1) -> bool:
    return str(item.source or "").strip().lower() in CHAT_SOURCES


def measure(items: List[MemoryItemV1]) -> Dict[str, Any]:
    """Chars by author over the chat lines of a belief digest (other sources are not chat)."""
    c = {"user": 0, "quoted": 0, ca.ORION_REPLY: 0, ca.ORION_UNPROMPTED: 0, ca.PEER: 0, ca.NPC: 0, "unknown": 0}
    lines = unknown_lines = 0
    for item in items:
        if not _is_chat(item):
            continue
        lines += 1
        parts = split_chat_line(str(item.snippet or ""))
        if parts is None:
            c["unknown"] += len(str(item.snippet or "").strip())
            unknown_lines += 1
            continue
        user, reply = parts
        if ca.item_author(item)[0] == ca.NPC:
            # An AI Town character wrote the prompt half: not Juniper's words.
            c[ca.NPC] += len(user)
        else:
            q = ca.quoted_chars(user)
            c["user"] += max(0, len(user) - q)
            c["quoted"] += q
        if reply:
            author, _ = ca.item_reply_author(item)
            c[author if author in c else "unknown"] += len(reply)
    orion = c[ca.ORION_REPLY] + c[ca.ORION_UNPROMPTED]
    denom = orion + c["user"]
    return {
        "chat_lines": lines,
        "user_chars": c["user"],
        "quoted_chars": c["quoted"],
        "orion_reply_chars": c[ca.ORION_REPLY],
        "orion_unprompted_chars": c[ca.ORION_UNPROMPTED],
        "peer_chars": c[ca.PEER],
        "npc_chars": c[ca.NPC],
        "unknown_chars": c["unknown"],
        "unknown_lines": unknown_lines,
        "orion_share": round(orion / denom, 4) if c["user"] else None,
    }


def rendered_allowance(items: List[MemoryItemV1], max_share: float, floor_chars: int) -> int:
    """Orion's allowance recomputed on a set of lines (the ones that rendered)."""
    bodies: Dict[int, str] = {}
    for i, item in enumerate(items):
        if not _is_chat(item):
            continue
        parts = split_chat_line(str(item.snippet or ""))
        if parts and parts[1] and ca.item_reply_author(item)[0] in ca.ORION_AUTHORS:
            bodies[i] = parts[1]
    user_chars = measure(items)["user_chars"]
    return int(ca.orion_allowance(user_chars, bodies, max_share=max_share, floor_chars=floor_chars)["allowed"])


def apply_belief_bound(
    items: List[MemoryItemV1],
    *,
    max_share: float,
    floor_chars: int,
    enabled: bool = True,
) -> Tuple[List[MemoryItemV1], Dict[str, Any]]:
    """Label every chat line's reply half as Orion's earlier words and cap Orion's share.

    Returns the items (same order, chat lines rewritten) and the stamp. Non-chat items and chat
    lines with no label pass through untouched. With `enabled` False only the labels change and
    the stamp says bound_enabled False."""
    share = ca.clamp_share(max_share)
    floor = max(ca.MIN_FLOOR_CHARS, int(floor_chars))
    before = measure(items)
    out = list(items)
    parsed: Dict[int, Tuple[str, str, str]] = {}
    for i, item in enumerate(out):
        if not _is_chat(item):
            continue
        parts = split_chat_line(str(item.snippet or ""))
        if parts is None:
            continue
        user, reply = parts
        author, name = ca.item_reply_author(item)
        parsed[i] = (user, reply, reply_label(author, name, item.ts))

    orion_idx = [
        i for i, (_, reply, _) in parsed.items()
        if reply and ca.item_reply_author(out[i])[0] in ca.ORION_AUTHORS
    ]
    bodies = {i: parsed[i][1] for i in orion_idx}
    user_chars = before["user_chars"]
    room = ca.orion_allowance(user_chars, bodies, max_share=share, floor_chars=floor)
    orion_total = sum(len(b) for b in bodies.values())
    fired = bool(enabled) and bool(orion_idx) and orion_total > room["allowed"]
    cut: Dict[int, str] = {}
    if fired:
        cut = ca.cut_bodies(bodies, room, ca._newest_first(out, orion_idx))
    for i, (user, reply, label) in parsed.items():
        text = _render(user, label, cut.get(i, reply))
        if text != str(out[i].snippet or ""):
            out[i] = out[i].model_copy(update={"snippet": text})

    after = measure(out)
    return out, {
        "schema": SCHEMA,
        **after,
        "orion_share_before_bound": before["orion_share"],
        "orion_chars_before_bound": before["orion_reply_chars"] + before["orion_unprompted_chars"],
        "labels_reattached": sum(1 for it in items if LABEL_REATTACHED_TAG in {str(t) for t in (it.tags or [])}),
        "max_share": share,
        "floor_chars": floor,
        "allowance_chars": room["allowed"],
        "allowance_from": room["allowance_from"],
        "orion_openings_chars": room["openings_total"],
        "over_allowance": (after["orion_reply_chars"] + after["orion_unprompted_chars"]) > room["allowed"]
        if enabled else None,
        "bound_fired": fired,
        "bound_enabled": bool(enabled),
        "orion_lines_clamped": len(cut),
        "orion_cut_line_ids": [str(out[i].id) for i in cut],
    }
