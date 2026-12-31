"""Who wrote each line of the PCR continuity thread, and the self-echo bound on it.

Evidence and the metric quality gate:
docs/superpowers/evidence/2026-12-08-continuity-self-echo-gate/README.md (Epic 4 of
docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md).

Authorship rule. The author of a continuity line comes from the chat_history_log row the
line was rendered from: its prompt column, its response column, and its client_meta. Never
from the label a renderer put in front of the text, and never from where the text sits.

1. A row with a non-empty prompt renders as that prompt only (render_transcript_user_only).
   The line is Juniper's own words: author `user`. Fenced blocks inside it (``` ... ```)
   are pasted material (coding-session output, logs, another agent's text). They count as
   `quoted`, not as Juniper and not as Orion.
2. A row with an empty prompt renders as its response. That text is never `user`, even when
   it arrives under a user-shaped label (`ExactUserText: ""`). Its author is:
   - `peer` when client_meta.external_responder names a responder (Claude in the room);
   - `orion_unprompted` when client_meta.unsolicited is true (outreach, retro commentary,
     consult briefs, intention carries -- every door that writes an unprompted row);
   - `orion_reply` otherwise.
3. AI Town rows (client_meta.external_room.platform == "aitown") are `npc`. A row whose prompt is not known to be
   Juniper's (chat_source_tagging.said_row) is `someone`.
4. Hub backfill / rehydrated rows follow the same rule: the stored columns decide, so a row
   Hub rehydrated or backfilled counts exactly like the live row it copies.

The share. orion_share = orion chars / (orion chars + user chars). Quoted, peer, npc, someone and
unknown chars are reported but sit outside both numerator and denominator, so pasted or
third-party text can neither dilute the share toward "calm" nor inflate it. With no user and
no Orion chars the share is None (no thread), never 0.0: an empty thread is not a calm one.

The bound. Each Orion line keeps at least its opening sentence (capped at `floor_chars`).
Orion's total room is the largest of `max_share` of the thread (measured as above),
`floor_chars`, and the sum of those openings; room beyond the openings goes to the newest lines first. Lines are cut at a
sentence end. No Orion line with text is dropped; an empty one is. The bound never cuts or drops
a user line (the older user-only render caps each at 280 chars). The caller renders the thread
oldest first.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from orion.core.contracts.recall import MemoryItemV1
from orion.text_fit import fit_to_budget

try:
    from .chat_source_tagging import AITOWN_TAG, _meta_dict, chat_source_platform, is_someones
except ImportError:  # pragma: no cover
    from chat_source_tagging import AITOWN_TAG, _meta_dict, chat_source_platform, is_someones  # type: ignore

SCHEMA = "continuity_authorship.v1"

USER = "user"
ORION_REPLY = "orion_reply"
ORION_UNPROMPTED = "orion_unprompted"
PEER = "peer"
NPC = "npc"
SOMEONE = "someone"
UNKNOWN = "unknown"
ORION_AUTHORS = (ORION_REPLY, ORION_UNPROMPTED)

AUTHOR_TAG = "author:"
AUTHOR_NAME_TAG = "author_name:"

# Shorter than this after the cut, an Orion line says nothing; drop it instead.
MIN_ORION_LINE_CHARS = 60

# Closed fences only. An opening fence with no close is counted as Juniper's words: the user-only
# render cuts her line at 280 chars, so a lone fence is usually a cut, and swallowing the rest of
# the line would shrink her side and make Orion's share read higher than it is (Orion r1 q7).
_FENCE = re.compile(r"```.*?```", re.DOTALL)
_ORION_RESPONSE = re.compile(r"OrionResponse:\s*", re.IGNORECASE)
_USER_LINE = re.compile(r'^Older_user_turn:\s*"?(.*?)"?$', re.DOTALL)
# fetch_chat_messages renders "{role}: {text}"; the role label is not Juniper's words.
_ROLE_LABEL = re.compile(r"^(?:user|human)\s*:\s*", re.IGNORECASE)
# Rendered user-only lines start like this; only a line that still starts with the pair
# label (the user-only render failed) can carry a leaked Orion reply.
_PAIR_PREFIX = "exactusertext:"


def clamp_share(value: Any) -> float:
    """max_share in [0, 0.95]: 1.0 would make the cap arithmetic divide by zero."""
    try:
        share = float(value)
    except (TypeError, ValueError):
        share = 0.25
    return max(0.0, min(0.95, share))


def _truthy(value: Any) -> bool:
    return value is True or str(value).strip().lower() == "true"


def row_line_author(prompt: Any, response: Any, client_meta: Any) -> Tuple[str, Optional[str]]:
    """(author, responder name) of the line continuity renders for one chat_history_log row."""
    platform, _ = chat_source_platform(client_meta)
    if platform == AITOWN_TAG:
        return NPC, None
    if str(prompt or "").strip():
        return (SOMEONE if is_someones(client_meta) else USER), None
    return response_author(client_meta)


def response_author(client_meta: Any) -> Tuple[str, Optional[str]]:
    """(author, responder name) of a chat_history_log row's response column: who wrote the reply
    half of the row, whether or not the row also has a prompt. Same rule as an empty-prompt row
    in row_line_author (the belief lane renders both halves, issue #4743)."""
    platform, _ = chat_source_platform(client_meta)
    if platform == AITOWN_TAG:
        return NPC, None
    meta = _meta_dict(client_meta)
    responder = meta.get("external_responder")
    if isinstance(responder, dict) and (responder.get("participant_kind") or responder.get("participant_id")):
        name = str(responder.get("participant_name") or responder.get("participant_id") or "").strip()
        return PEER, name or None
    if _truthy(meta.get("unsolicited")):
        return ORION_UNPROMPTED, None
    return ORION_REPLY, None


def message_role_author(role: Any) -> str:
    """Author of a fetch_chat_messages row (one message per row, a role column)."""
    r = str(role or "").strip().lower()
    if r in ("user", "human"):
        return USER
    if r in ("assistant", "orion"):
        return ORION_REPLY
    return UNKNOWN


def author_tags(author: str, name: Optional[str] = None) -> List[str]:
    tags = [f"{AUTHOR_TAG}{author}"]
    if name:
        tags.append(f"{AUTHOR_NAME_TAG}{name}")
    return tags


REPLY_AUTHOR_TAG = "reply_author:"
REPLY_AUTHOR_NAME_TAG = "reply_author_name:"


def reply_tags(author: str, name: Optional[str] = None) -> List[str]:
    tags = [f"{REPLY_AUTHOR_TAG}{author}"]
    if name:
        tags.append(f"{REPLY_AUTHOR_NAME_TAG}{name}")
    return tags


def reply_author_tags(client_meta: Any) -> List[str]:
    """Tags naming who wrote the response half of a row (belief lane, issue #4743)."""
    return reply_tags(*response_author(client_meta))


def item_reply_author(item: MemoryItemV1) -> Tuple[str, Optional[str]]:
    """(author, name) of the response half of a chat item. A row whose prompt is empty carries its
    reply author in the author tag; a row with a prompt carries it in reply_author. No tag that
    names the reply's author (rdf_chat, any fetch path without client_meta) reads as `unknown`:
    the author comes from the row or not at all, never from a default (Orion r1 q3 on PR #4786)."""
    author, name = None, None
    for tag in item.tags or []:
        t = str(tag)
        if t.startswith(REPLY_AUTHOR_TAG):
            author = t[len(REPLY_AUTHOR_TAG):] or None
        elif t.startswith(REPLY_AUTHOR_NAME_TAG):
            name = t[len(REPLY_AUTHOR_NAME_TAG):] or None
    if author:
        return author, name
    row_author, row_name = item_author(item)
    if row_author in (*ORION_AUTHORS, PEER, NPC):
        return row_author, row_name
    return UNKNOWN, None


def item_author(item: MemoryItemV1) -> Tuple[str, Optional[str]]:
    author, name = UNKNOWN, None
    for tag in item.tags or []:
        t = str(tag)
        if t.startswith(AUTHOR_TAG):
            author = t[len(AUTHOR_TAG):] or UNKNOWN
        elif t.startswith(AUTHOR_NAME_TAG):
            name = t[len(AUTHOR_NAME_TAG):] or None
    return author, name


def quoted_chars(text: str) -> int:
    return sum(len(m.group(0)) for m in _FENCE.finditer(text or ""))


def _response_body(snippet: str) -> str:
    """The response text of an Orion/peer line, without any renderer label in front of it."""
    s = (snippet or "").strip()
    m = _ORION_RESPONSE.search(s)
    if m:
        body = s[m.end():].strip()
        if body.startswith('"'):
            body = body[1:]
            if body.endswith('"'):
                body = body[:-1]
        return body.strip()
    head, sep, rest = s.partition(":")
    if sep and len(head) <= 48 and "\n" not in head:
        return rest.strip()
    return s


def _label(author: str, name: Optional[str]) -> str:
    if author == ORION_UNPROMPTED:
        return "Orion (reached out unprompted)"
    if author == PEER:
        return f"{name or 'Another AI'} (in the room, not Orion)"
    return "Orion"


def _split_user_line(snippet: str) -> Tuple[int, int, int]:
    """(user chars, quoted chars, leaked Orion chars) of a user-authored line. A user line that
    still carries an OrionResponse part (user-only render failed) counts that part as Orion's."""
    s = (snippet or "").strip()
    leaked = 0
    if s.lower().startswith(_PAIR_PREFIX):
        m = _ORION_RESPONSE.search(s)
        if m:
            leaked = len(s[m.end():].strip().strip('"'))
            s = s[: m.start()].strip()
        s = s[len(_PAIR_PREFIX):].strip().strip('"')
        text = s
    else:
        um = _USER_LINE.match(s)
        text = um.group(1) if um else _ROLE_LABEL.sub("", s)
    q = quoted_chars(text)
    return max(0, len(text) - q), q, leaked


def measure(items: List[MemoryItemV1]) -> Dict[str, Any]:
    counts = {USER: 0, "quoted": 0, ORION_REPLY: 0, ORION_UNPROMPTED: 0, PEER: 0, NPC: 0, SOMEONE: 0, UNKNOWN: 0}
    for item in items:
        author, _ = item_author(item)
        snippet = str(item.snippet or "")
        if author == USER:
            user, quoted, leaked = _split_user_line(snippet)
            counts[USER] += user
            counts["quoted"] += quoted
            counts[ORION_REPLY] += leaked
        elif author in counts:
            counts[author] += len(_response_body(snippet)) if author in (*ORION_AUTHORS, PEER) else len(snippet)
        else:
            counts[UNKNOWN] += len(snippet)
    orion = counts[ORION_REPLY] + counts[ORION_UNPROMPTED]
    denom = orion + counts[USER]
    return {
        "user_chars": counts[USER],
        "quoted_chars": counts["quoted"],
        "orion_reply_chars": counts[ORION_REPLY],
        "orion_unprompted_chars": counts[ORION_UNPROMPTED],
        "peer_chars": counts[PEER],
        "npc_chars": counts[NPC],
        "someone_chars": counts[SOMEONE],
        "unknown_chars": counts[UNKNOWN],
        # Undefined (None) when Juniper has no words in the thread: an outreach-only thread
        # reads 1.0 by arithmetic, not by echo (Orion r3 q3). outreach_only flags that case.
        "orion_share": round(orion / denom, 4) if counts[USER] else None,
        "outreach_only": bool(orion) and not counts[USER],
    }


def measure_only(items: List[MemoryItemV1], *, max_share: float, floor_chars: int) -> Dict[str, Any]:
    """The stamp with the bound switched off: what the thread holds, nothing changed."""
    now = measure(items)
    return {
        "schema": SCHEMA,
        **now,
        "orion_share_before_bound": now["orion_share"],
        "orion_chars_before_bound": now["orion_reply_chars"] + now["orion_unprompted_chars"],
        "max_share": clamp_share(max_share),
        "floor_chars": int(floor_chars),
        "bound_fired": False,
        "bound_enabled": False,
        "orion_lines_clamped": 0,
        "orion_lines_dropped": 0,
    }


def no_thread_stamp(*, max_share: float, floor_chars: int, bound_enabled: bool) -> Dict[str, Any]:
    """The stamp for a continuity render with no chat thread (issue #4792). Fusion selected no
    chat line, so the bound had nothing to cap: every chat count is 0 and orion_share is None
    (undefined, never a calm 0.0). The worker still stamps the turn, because the block can hold
    lived memories, and a block with no stamp reads as a lost stamp to the harness-governor.
    bound_enabled is the live setting: true when the bound would have run on a thread."""
    stamp = measure_only([], max_share=max_share, floor_chars=floor_chars)
    stamp.update(
        bound_enabled=bool(bound_enabled),
        over_allowance=False,
        rendered_lines=0,
        unknown_lines=0,
        fusion_selected_ids=[],
        duplicate_turn_ids=0,
        rendered_ids=[],
        not_rendered_ids=[],
        latest_user_line_kept=True,
    )
    return stamp


def author_census(call_ids: List[List[str]], rows_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Rows by author class (Orion r2 on PR #4786), from each chat_history_log row's own columns
    (keys p, r, m: prompt, response, client_meta). reply = who wrote the response column
    (response_author); line = who the continuity line is (row_line_author: user when the row has a
    prompt). Ids with a kind prefix (card:..., concept_region:...) are not chat rows and are only
    counted (non_chat_ids). A bare id with no readable row counts as unknown. response_author calls a reply
    Orion's unless the row is AI Town, external_responder or unsolicited, which rests on how rows
    are written today, not on positive evidence (issue #4805): this census shows how many replies
    rest on that default. Used by evals/run_belief_self_echo_live_replay.py."""
    classes = (ORION_REPLY, ORION_UNPROMPTED, PEER, NPC, UNKNOWN)
    reply = {k: 0 for k in classes}
    line = {k: 0 for k in (USER, SOMEONE, *classes)}
    seen: set = set()
    non_chat: set = set()
    for ids in call_ids:
        for i in ids or []:
            if ":" in str(i):
                non_chat.add(i)
                continue
            if i in seen:
                continue
            seen.add(i)
            row = rows_by_id.get(i)
            if row is None:
                reply[UNKNOWN] += 1
                line[UNKNOWN] += 1
                continue
            reply[response_author(row.get("m"))[0]] += 1
            line[row_line_author(row.get("p"), row.get("r"), row.get("m"))[0]] += 1
    return {"rows": len(seen), "non_chat_ids": len(non_chat), "reply_author": reply, "line_author": line}


# What a continuity block can hold (stamp["block_holds"], issue #4792).
HOLDS_CHAT_THREAD = "chat_thread"
HOLDS_LIVED_MEMORIES = "lived_memories"
# The lived reader ran degraded and its block says it found nothing (0 lines).
HOLDS_LIVED_NONE_FOUND = "lived_none_found"
# Lines rendered that carry no chat author (no Juniper, Orion, peer or AI Town chars).
HOLDS_OTHER_LINES = "other_lines"
# Self-ledger cites appended after fusion (issue #4546). Counted apart from chat authors.
HOLDS_SELF_LEDGER = "self_ledger"
# The block has text from before the lived memories, but fusion's bound left no stamp: nobody
# measured who wrote it. Never reported as "held nothing" (Orion r1 q2 on PR #4810); the
# harness-governor still warns continuity_authorship_missing and the measure script counts the
# turn as unstamped.
# Defensive: fusion stamps whenever it rendered items, so this fires only if something drops
# the stamp between fusion and the worker. Not expected live.
HOLDS_NOT_MEASURED = "not_measured"


def stamp_block_holds(
    stamp: Dict[str, Any], *, lived_rendered: bool, lived_lines: int, not_measured: bool = False,
    lived_chars: int = 0, self_ledger_lines: int = 0,
) -> Dict[str, Any]:
    """Name what the continuity block holds: the chat thread (lines the bound measured), the
    lived memories appended after it, both, nothing, or text nobody measured (not_measured).
    The governor and scripts/measure_continuity_self_echo.py read this to tell a lived-memory-only
    block from a chat thread.

    chat_thread counts unknown_chars too (Orion r1 q4 on PR #4810): a thread whose lines all came
    out with no author is still a thread, and its unknown lines fail acceptance on their own
    (turns_with_unknown_lines). other_lines is left for rendered lines with no chars at all.

    lived_lines_in_reply: the lived lines recall put in the block it returned (recall does not
    trim the lived block after it renders it). A cut made later by cortex-exec or the harness is
    not counted here.

    lived_chars: chars of those lived lines (each incl. its "(kind · id · date)" prefix), with no author class (Orion r2 q2 on PR #4810). Most
    lived lines are Orion's own remembered prose, some are about Juniper; no rule tells them apart
    yet, so they are counted apart from every chat author field and no cap reads them."""
    holds: List[str] = []
    if not_measured:
        holds.append(HOLDS_NOT_MEASURED)
    chat_chars = sum(int(stamp.get(k) or 0) for k in (
        "user_chars", "quoted_chars", "orion_reply_chars", "orion_unprompted_chars", "peer_chars", "npc_chars",
        "someone_chars", "unknown_chars"))
    if chat_chars > 0:
        holds.append(HOLDS_CHAT_THREAD)
    elif int(stamp.get("rendered_lines") or 0) > 0:
        holds.append(HOLDS_OTHER_LINES)
    if lived_rendered:
        holds.append(HOLDS_LIVED_MEMORIES if lived_lines > 0 else HOLDS_LIVED_NONE_FOUND)
    if int(self_ledger_lines) > 0:
        holds.append(HOLDS_SELF_LEDGER)
    stamp["block_holds"] = holds
    stamp["lived_lines_in_reply"] = int(lived_lines)
    stamp["lived_chars"] = int(lived_chars)
    stamp["self_ledger_lines_in_reply"] = int(self_ledger_lines)
    return stamp


_OPENING = re.compile(r"^.*?[.!?](?=\s|$)", re.DOTALL)
# Juniper's user-only line cap (render_transcript_user_only, snippet_dedupe): same here.
USER_LINE_MAX_CHARS = 280
_ELLIPSIS = "…"
# What a cut line ends with: a space and the ellipsis.
_MARK = " " + _ELLIPSIS
_SENTENCE_MARK = re.compile(r"[.!?]$")
# Below this a cut line could keep nothing but the mark; the bound treats a smaller floor as this.
MIN_FLOOR_CHARS = 40


def opening_sentence_len(body: str, cap: Optional[int] = None) -> int:
    """Length of the first sentence of `body` (the whole body when it has no sentence end),
    never more than `cap` when one is given (Orion r3 q2: a body with no sentence end)."""
    m = _OPENING.match(body or "")
    n = len(m.group(0)) if m else len(body or "")
    return min(n, int(cap)) if cap is not None else n


def _relean_user_line(snippet: str) -> Optional[str]:
    """A user line that still carries the pair label (the user-only render failed upstream) cut
    back to Juniper's words only, so the leaked reply is removed, not charged to Orion's room."""
    s = (snippet or "").strip()
    if not s.lower().startswith(_PAIR_PREFIX):
        return None
    rest = s[len(_PAIR_PREFIX):].strip()
    m = _ORION_RESPONSE.search(rest)
    user = (rest[: m.start()] if m else rest).strip().strip('"').strip()
    if len(user) > USER_LINE_MAX_CHARS:
        user = user[: USER_LINE_MAX_CHARS - 1].rstrip() + _ELLIPSIS
    return f'Older_user_turn: "{user}"'


def _newest_first(items: List[MemoryItemV1], idxs: List[int]) -> List[int]:
    """Timed lines newest first, untimed lines after them (an untimed line is treated as oldest)."""
    timed = sorted((i for i in idxs if items[i].ts is not None), key=lambda i: -float(items[i].ts or 0.0))
    return timed + [i for i in idxs if items[i].ts is None]


def _cut(body: str, budget: int, opening: int) -> str:
    """`body` cut to `budget` chars. Every cut ends with an ellipsis, so the model can see the line
    was shortened (Orion r2 on PR #4741, q7); the ellipsis counts inside the budget. A cut ends at a
    sentence end when the opening sentence fits, else at a word boundary (fit_to_budget)."""
    if budget >= len(body):
        return body
    head = body[:opening].rstrip()
    cut = fit_to_budget(body, budget)
    whole_opening = bool(_SENTENCE_MARK.search(head)) and len(head) + len(_MARK) <= budget
    if whole_opening and not (len(cut) <= budget and len(cut) > len(head) + len(_MARK)):
        return head + _MARK
    return cut


def orion_allowance(
    user_chars: int,
    bodies: Dict[Any, str],
    *,
    max_share: float,
    floor_chars: int,
) -> Dict[str, Any]:
    """Orion's room in a thread: the largest of max_share of the thread (from Juniper's chars),
    floor_chars, and the sum of every Orion line's opening sentence (each capped at floor_chars).
    One rule for the continuity bound and the belief bound (issue #4743). `bodies` maps a line key
    to that Orion line's text. Callers pass a clamped share and a floor already at
    MIN_FLOOR_CHARS or more."""
    share = clamp_share(max_share)
    floor = int(floor_chars)
    share_allowance = int(share / (1.0 - share) * int(user_chars))
    # A line longer than its opening keeps the opening plus room for the cut mark, and the two
    # together stay within floor_chars.
    openings: Dict[Any, int] = {}
    for i, body in bodies.items():
        whole = opening_sentence_len(body, floor)
        openings[i] = whole if len(body) <= whole else opening_sentence_len(body, max(1, floor - len(_MARK)))
    base = {
        i: len(body) if len(body) <= openings[i] else min(len(body), openings[i] + len(_MARK))
        for i, body in bodies.items()
    }
    openings_total = sum(base.values())
    allowed = max(share_allowance, floor, openings_total)
    return {
        "allowed": allowed,
        "share_allowance": share_allowance,
        "openings_total": openings_total,
        "openings": openings,
        "base": base,
        "floor": floor,
        "allowance_from": (
            "share" if share_allowance >= max(floor, openings_total)
            else "openings" if openings_total > floor
            else "floor"
        ),
    }


def cut_bodies(bodies: Dict[Any, str], room: Dict[str, Any], newest_first: List[Any]) -> Dict[Any, str]:
    """The Orion lines the allowance shortens, key -> cut text. Each line keeps its opening; room
    left after the openings goes to `newest_first` in that order."""
    budget = dict(room["base"])
    remaining = room["allowed"] - room["openings_total"]
    for key in newest_first:
        extra = min(remaining, len(bodies[key]) - budget[key])
        budget[key] += extra
        remaining -= extra
    out: Dict[Any, str] = {}
    for key, body in bodies.items():
        if budget[key] >= len(body):
            continue
        out[key] = _cut(body, budget[key], room["openings"][key])
    return out


def apply_self_echo_bound(
    items: List[MemoryItemV1],
    *,
    max_share: float,
    floor_chars: int,
) -> Tuple[List[MemoryItemV1], Dict[str, Any]]:
    """Relabel Orion/peer lines by their real author and cap Orion's share of the thread.

    Allowance. Every Orion line first keeps its opening sentence, capped at `floor_chars`
    (Orion r2 on PR #4679: with one shared 280-char floor, one ~1,900-char newest outreach ate it
    all and older Orion lines dropped). Orion's total room is the largest of the share term
    (max_share of Juniper's words), floor_chars, and the sum of those openings. Room left after the openings
    goes to the newest lines first (untimed lines count as oldest). No Orion line with text is
    dropped. A user line that still carries a leaked reply is cut back to Juniper's words first,
    so the leak is removed instead of being charged to Orion's room.

    Returns the items to render (input order kept) and the stamp for run_artifact. Items
    without an author tag pass through untouched and count as `unknown`."""
    before = measure(items)
    share = clamp_share(max_share)
    # A floor smaller than one short phrase would leave cut lines holding only the ellipsis.
    floor = max(MIN_FLOOR_CHARS, int(floor_chars))
    out: List[MemoryItemV1] = []
    orion_idx: List[int] = []
    empty_dropped = releaned = 0
    for item in items:
        author, name = item_author(item)
        if author == USER:
            lean = _relean_user_line(str(item.snippet or ""))
            if lean is not None:
                item = item.model_copy(update={"snippet": lean})
                releaned += 1
        elif author in (*ORION_AUTHORS, PEER):
            body = _response_body(str(item.snippet or ""))
            if not body:
                # A row with no prompt and no response: nothing to show, never a bare label.
                empty_dropped += 1
                continue
            item = item.model_copy(update={"snippet": f"{_label(author, name)}: {body}"})
            if author in ORION_AUTHORS:
                orion_idx.append(len(out))
        out.append(item)

    mid = measure(out)
    orion_total = mid["orion_reply_chars"] + mid["orion_unprompted_chars"]
    bodies = {i: str(out[i].snippet).partition(": ")[2] for i in orion_idx}
    room = orion_allowance(mid["user_chars"], bodies, max_share=share, floor_chars=floor)
    allowed, floor_total, share_allowance = room["allowed"], room["openings_total"], room["share_allowance"]
    clamped = 0
    cut_ids: List[str] = []
    fired = bool(orion_idx) and orion_total > allowed
    if fired:
        cut = cut_bodies(bodies, room, _newest_first(out, orion_idx))
        for idx, text in cut.items():
            label = str(out[idx].snippet).partition(": ")[0]
            out[idx] = out[idx].model_copy(update={"snippet": f"{label}: {text}"})
            clamped += 1
            cut_ids.append(str(out[idx].id))

    after = measure(out)
    return out, {
        "schema": SCHEMA,
        **after,
        "orion_share_before_bound": before["orion_share"],
        "orion_chars_before_bound": orion_total,
        "leaked_reply_chars_removed": before["orion_reply_chars"] - mid["orion_reply_chars"],
        "user_lines_releaned": releaned,
        "max_share": share,
        "floor_chars": floor,
        # Acceptance compares Orion's chars to allowance_chars, not orion_share to max_share: the
        # openings term can give Orion more than max_share on a short thread (Orion r3 q2).
        "over_allowance": (after["orion_reply_chars"] + after["orion_unprompted_chars"]) > allowed,
        # Which term set Orion's room this turn: the share of Juniper's words, the floor, or the
        # sum of every Orion line's opening sentence (each capped at floor_chars).
        "allowance_chars": allowed,
        "allowance_from": room["allowance_from"],
        "orion_openings_chars": floor_total,
        "bound_fired": fired,
        "bound_enabled": True,
        "orion_lines_clamped": clamped,
        # Which lines the bound shortened (each ends with the ellipsis).
        "orion_cut_line_ids": cut_ids,
        "orion_lines_dropped": empty_dropped,
    }


def latest_user_item_id(items: List[MemoryItemV1]) -> Optional[str]:
    users = [it for it in items if item_author(it)[0] == USER]
    if not users:
        return None
    return max(users, key=lambda it: it.ts or 0.0).id
