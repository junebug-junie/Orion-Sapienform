"""Hub-side backend for the wonder MCP server (`POST /api/wonder/internal/hand`).

Executes the six wonder hands (`remember`, `reread`, `see`, `feel`, `what_i_chose`, `ask_juniper`)
and the two optional closing-sitting actions (`make_want`, `hand_concern`) against live Hub stores,
scrubbing every output so no id, table name, count, or feeling name reaches the sitting, and logging
every hand call onto `wonder_sitting.hands` while enforcing the sitting caps (6 hands, 1 ask_juniper).
"""
from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.curiosity.wonder import HANDS_PER_SITTING
from orion.curiosity.wonder_tension import format_readable_choice
from orion.dig.day_letter import MARKED_SQL, mark_of_row, under_mark
from orion.dig.days import CORRECTED_SQL, CORRECTED_WORDS
from orion.dig.look import CAMERA_WORDS, LIVE_MAX_AGE_SEC, frames_dir
from orion.schemas.orion_want import ORION_WANT_CHANNEL, ORION_WANT_KIND, OrionWantEventV1, new_event_id, new_want_id
from orion.schemas.wonder import WonderHandRequestV1, WonderHandResponseV1
from orion.wonder.hands import scrub

logger = logging.getLogger("orion-hub.wonder-hands")
DENVER = ZoneInfo("America/Denver")

# Per-sitting ephemeral tokens held in Hub memory while a sitting runs.
_ACTIVE_TOKENS: dict[str, dict[str, Any]] = {}


def register_sitting_token(sitting_id: str, *, allow_living_it: bool = False) -> str:
    token = secrets.token_urlsafe(24)
    _ACTIVE_TOKENS[sitting_id] = {"token": token, "allow_living_it": bool(allow_living_it)}
    return token


def set_sitting_living_it(sitting_id: str, allow: bool) -> None:
    entry = _ACTIVE_TOKENS.get(sitting_id)
    if entry is not None:
        entry["allow_living_it"] = bool(allow)


def revoke_sitting_token(sitting_id: str) -> None:
    _ACTIVE_TOKENS.pop(sitting_id, None)


def has_active_sitting_token(sitting_id: str) -> bool:
    return sitting_id in _ACTIVE_TOKENS


def verify_sitting_token(sitting_id: str, token: str) -> Optional[dict[str, Any]]:
    entry = _ACTIVE_TOKENS.get(sitting_id)
    if entry is None:
        return None
    if not token or not hmac.compare_digest(str(entry["token"]), str(token)):
        return None
    return entry


def _day(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone(DENVER).date().isoformat()
    raw = str(value or "").strip()
    return raw[:10] if len(raw) >= 10 else datetime.now(DENVER).date().isoformat()


def _newest_camera_frame(where: str, *, base_dir: Optional[Path] = None, now: Optional[datetime] = None) -> tuple[Optional[Path], str, Optional[float]]:
    key = (where or "office").strip().lower()
    stream = CAMERA_WORDS.get(key) or (key if key in ("cam0", "walkway", "doorbell") else "cam0")
    root = base_dir or frames_dir()
    if not root.is_dir():
        return None, stream, None
    matches = sorted(root.glob(f"*_{stream}_*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        matches = sorted(root.glob(f"*{stream}*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        return None, stream, None
    newest = matches[0]
    now_ts = (now or datetime.now(timezone.utc)).timestamp()
    age = max(0.0, now_ts - newest.stat().st_mtime)
    return newest, stream, age


def _extract_feel_words(arousal_row: Optional[Mapping[str, Any]], feeling_row: Optional[Mapping[str, Any]]) -> tuple[str, str]:
    """Build body-state + cause prose from newest arousal_transition and feeling_transition.

    Never emits a feeling name, quadrant, valence, or activation number (section 3).
    """
    parts: list[str] = []
    day = ""
    if arousal_row:
        day = _day(arousal_row.get("occurred_at"))
        payload = arousal_row.get("payload_json")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                payload = {}
        payload = payload if isinstance(payload, Mapping) else {}
        to_level = str(payload.get("to") or arousal_row.get("verdict") or "").strip()
        causes = [str(c).replace("_", " ").strip() for c in (payload.get("causes") or []) if str(c).strip()]
        if to_level:
            parts.append(f"The body is {to_level}")
        if causes:
            parts.append("because of " + ", ".join(causes[:3]))
    if feeling_row:
        if not day:
            day = _day(feeling_row.get("occurred_at"))
        payload = feeling_row.get("payload_json")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                payload = {}
        payload = payload if isinstance(payload, Mapping) else {}
        causes = [str(c).replace("_", " ").strip() for c in (payload.get("causes") or []) if str(c).strip()]
        if causes:
            parts.append("Recent recorded cause: " + ", ".join(causes[:3]))
    if not parts:
        return "No body reading just now.", day
    return scrub(". ".join(parts) + ".", strip_feeling_names=True), day


def _read_camera_frame_bytes(
    where: str, *, base_dir: Optional[Path] = None, now: Optional[datetime] = None
) -> tuple[Optional[bytes], Optional[str], str, Optional[float]]:
    frame_path, stream, age = _newest_camera_frame(where, base_dir=base_dir, now=now)
    if frame_path is None:
        return None, None, stream, None
    return frame_path.read_bytes(), frame_path.name, stream, age


# Postgres's own English text search gives the words: it drops "with" and "what", and reads "rained" as "rain" but not
# "brain". A memory must hold the rarest word asked for, or common ones ("Juniper", "talked") would hand over a memory of
# something else. Then the one that shares the most words, then the newest.
# Orion often asks in a whole sentence, and then some word of it is in no memory at all. That word used to be the rarest, so
# nothing could match: four of four asks in the sitting of 2026-12-31. Such an ask is met by a
# memory that holds three of its words, two of them in fewer than 1 memory of 100: "something", "want" and "Juniper" are no match.
REMEMBER_ABOUT_SQL = (
    "WITH m AS MATERIALIZED ("
    "  SELECT memory_id, occurred_at, statement, tsvector_to_array(to_tsvector('english', statement)) AS words "
    "  FROM episode_memory WHERE status = 'active' AND statement IS NOT NULL AND statement <> ''"
    "), asked AS MATERIALIZED ("
    "  SELECT lex, (SELECT count(*) FROM m WHERE lex = ANY(m.words)) AS n "
    "  FROM unnest(tsvector_to_array(to_tsvector('english', $1::text))) AS lex"
    ") SELECT memory_id AS id, occurred_at, statement FROM m "
    "WHERE CASE WHEN EXISTS (SELECT 1 FROM asked WHERE n = 0) THEN "
    "(SELECT count(*) >= 3 AND count(*) FILTER (WHERE n = 1 OR n * 100 < (SELECT count(*) FROM m)) >= 2 FROM asked WHERE lex = ANY(m.words)) "
    "ELSE (SELECT lex FROM asked ORDER BY n, lex LIMIT 1) = ANY(m.words) END "
    "ORDER BY CASE WHEN EXISTS (SELECT 1 FROM asked WHERE n = 0) THEN (SELECT sum(1.0 / n) FROM asked WHERE lex = ANY(m.words)) END DESC, "
    "(SELECT count(*) FROM asked WHERE lex = ANY(m.words)) DESC, occurred_at DESC NULLS LAST LIMIT 1"
)


def _tokenize_pattern(raw: str) -> str:
    tokens = [t for t in (raw or "").split() if len(t) >= 3][:4]
    return ("%" + "%".join(tokens) + "%") if tokens else "%"


def _parse_hand_log(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return list(parsed) if isinstance(parsed, list) else []
        except ValueError:
            return []
    return list(raw) if isinstance(raw, list) else []


def _reaches_spent(log: list[dict[str, Any]], hand: str) -> bool:
    return hand != "ask_juniper" and sum(e.get("hand") != "ask_juniper" for e in log) >= HANDS_PER_SITTING


async def _reserve_hand_slot(
    pool: Any, sitting_id: str, hand: str, entry: Mapping[str, Any]
) -> tuple[bool, Optional[str]]:
    """Atomically check caps (6 hands, and 1 ask_juniper beside them) and append entry under row lock when supported."""
    acquire = getattr(pool, "acquire", None)
    if callable(acquire):
        async with pool.acquire() as conn:
            async with conn.transaction():
                raw = await conn.fetchval(
                    "SELECT hands FROM wonder_sitting WHERE sitting_id = $1 FOR UPDATE", sitting_id
                )
                current = _parse_hand_log(raw)
                if _reaches_spent(current, hand):
                    return False, "You have reached six times this sitting. That is enough for now."
                if hand == "ask_juniper" and any(e.get("hand") == "ask_juniper" for e in current):
                    return False, "You already asked Juniper once this sitting."
                current.append(dict(entry))
                await conn.execute(
                    "UPDATE wonder_sitting SET hands = $2::jsonb WHERE sitting_id = $1",
                    sitting_id,
                    json.dumps(current),
                )
                return True, None
    current = _parse_hand_log(await pool.fetchval("SELECT hands FROM wonder_sitting WHERE sitting_id = $1", sitting_id))
    if _reaches_spent(current, hand):
        return False, "You have reached six times this sitting. That is enough for now."
    if hand == "ask_juniper" and any(e.get("hand") == "ask_juniper" for e in current):
        return False, "You already asked Juniper once this sitting."
    current.append(dict(entry))
    await pool.execute(
        "UPDATE wonder_sitting SET hands = $2::jsonb WHERE sitting_id = $1",
        sitting_id,
        json.dumps(current),
    )
    return True, None


async def _count_refused(pool: Any, sitting_id: str) -> None:
    """How many reaches were refused, on the row Orion can read: a page written with no reach left says so."""
    try:
        await pool.execute(
            "UPDATE wonder_sitting SET unreadable = unreadable || jsonb_build_object('hands_refused', "
            "coalesce((unreadable->>'hands_refused')::int, 0) + 1) WHERE sitting_id = $1", sitting_id)
    except Exception as exc:  # noqa: BLE001 -- the count never stops a turn
        logger.warning("wonder_refusal_uncounted sitting=%s err=%s", sitting_id, type(exc).__name__)


async def execute_wonder_hand(
    req: WonderHandRequestV1,
    *,
    pool: Any,
    bus: Any = None,
    source_ref: Any = None,
    frames_path: Optional[Path] = None,
    now: Optional[datetime] = None,
) -> WonderHandResponseV1:
    """Execute one wonder hand request with cap enforcement, scrubbing, and sitting hand-log recording."""
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(DENVER).date().isoformat()

    # Optional closing-sitting actions (Section 4 "Living it") do not consume the 6-hand contemplation cap.
    if req.hand == "make_want":
        return await _handle_make_want(req, pool=pool, bus=bus, source_ref=source_ref, now=now)
    if req.hand == "hand_concern":
        return await _handle_hand_concern(req, pool=pool, bus=bus, source_ref=source_ref, now=now)

    # Atomically reserve the hand slot under row lock BEFORE executing any side-effecting hand.
    ok, cap_msg = await _reserve_hand_slot(
        pool, req.sitting_id, req.hand, {"hand": req.hand, "day": today, "source": "pending"}
    )
    if not ok:
        await _count_refused(pool, req.sitting_id)
        return WonderHandResponseV1(words=cap_msg or "Hand cap reached.", day=today, source="", refused=True)

    words = "Nothing came back."
    day = today
    source = ""
    searched: Optional[int] = None
    image_b64: Optional[str] = None
    mime_type: Optional[str] = None

    if req.hand == "remember":
        about = str(req.args.get("about") or "").strip()
        if about:
            # No match is said as no match: the newest
            # memory handed over in its place would read as a recollection of something it is not about.
            # How many, never which: in a closing sitting the words can be the position itself, closed until test 2.
            searched = len(about.split())
            row = await pool.fetchrow(REMEMBER_ABOUT_SQL, about[:300])
            if row is None:
                words = "No memory with those words came back. Other words may find one."
                source = "episode_memory:none"
        else:
            row = await pool.fetchrow(
                "SELECT memory_id AS id, occurred_at, statement FROM episode_memory "
                "WHERE status = 'active' AND statement IS NOT NULL AND statement <> '' "
                "ORDER BY occurred_at DESC NULLS LAST LIMIT 1"
            )
        if row:
            words = scrub(str(row["statement"] or ""))
            day = _day(row.get("occurred_at") or now)
            source = f"episode_memory:{row['id']}"

    elif req.hand == "reread":
        what = str(req.args.get("what") or "").strip()
        like = _tokenize_pattern(what)
        # Search wonder_page (never wonder_stand/wonder_meeting/wonder_turn!), day letters, dreams, journal entries.
        row = await pool.fetchrow(
            "SELECT 'wonder_page:' || page_id AS src, created_at AS at, words AS body FROM wonder_page "
            "WHERE withdrawn_at IS NULL AND words ILIKE $1 ORDER BY created_at DESC LIMIT 1",
            like,
        )
        if row is None:
            row = await pool.fetchrow(
                f"SELECT 'day_letter:' || letter_date::text AS src, letter_date AS at, note_md AS body, {MARKED_SQL} "
                "FROM orion_day_letter WHERE note_md ILIKE $1 ORDER BY letter_date DESC LIMIT 1",
                like,
            )
        if row is None:
            try:
                row = await pool.fetchrow(
                    "SELECT 'dream:' || id::text AS src, dream_date AS at, narrative AS body "
                    "FROM dreams WHERE narrative ILIKE $1 ORDER BY dream_date DESC LIMIT 1",
                    like,
                )
            except Exception:  # noqa: BLE001
                row = None
        if row is None:
            try:
                row = await pool.fetchrow(
                    f"SELECT 'journal:' || entry_id::text AS src, created_at AS at, body AS body, {CORRECTED_SQL} AS corrected "
                    "FROM journal_entries WHERE body ILIKE $1 ORDER BY created_at DESC LIMIT 1",
                    like,
                )
            except Exception:  # noqa: BLE001
                row = None
        if row:
            words = under_mark(scrub(str(row["body"] or "")), mark_of_row(row))
            if row.get("corrected"):   # only the journal read selects it
                words = f"(This entry is {CORRECTED_WORDS}.)\n{words}"
            day = _day(row.get("at") or now)
            source = str(row["src"] or "")

    elif req.hand == "see":
        where = str(req.args.get("where") or "office").strip()
        raw_bytes, frame_name, stream, age = await asyncio.to_thread(
            _read_camera_frame_bytes, where, base_dir=frames_path, now=now
        )
        if raw_bytes is None or frame_name is None:
            words = f"No live frame is available from the {where or stream} camera right now."
            source = f"camera:{stream}:none"
        else:
            image_b64 = base64.b64encode(raw_bytes).decode("ascii")
            mime_type = "image/jpeg"
            freshness = "live now" if (age is not None and age <= LIVE_MAX_AGE_SEC) else "an older saved frame, not live"
            words = scrub(f"From the {where or stream} camera ({freshness}).")
            source = f"camera:{stream}:{frame_name}"

    elif req.hand == "feel":
        arousal = await pool.fetchrow(
            "SELECT event_id, occurred_at, verdict, payload_json FROM temporal_self_event "
            "WHERE source_kind = 'arousal_transition' ORDER BY occurred_at DESC LIMIT 1"
        )
        feeling = await pool.fetchrow(
            "SELECT event_id, occurred_at, verdict, payload_json FROM temporal_self_event "
            "WHERE source_kind = 'feeling_transition' ORDER BY occurred_at DESC LIMIT 1"
        )
        words, feel_day = _extract_feel_words(arousal, feeling)
        if feel_day:
            day = feel_day
        refs = [str(r["event_id"]) for r in (arousal, feeling) if r and r.get("event_id")]
        source = ",".join(refs) or "feel:none"

    elif req.hand == "what_i_chose":
        about = str(req.args.get("about") or "").strip().lower()
        rows = await pool.fetch(
            "SELECT choice_id, occurred_at, declined_all, chosen, alternatives FROM personality_choice "
            "WHERE lane <> 'wonder' AND jsonb_typeof(alternatives) = 'array' "
            "ORDER BY occurred_at DESC LIMIT 40"
        )
        lines: list[str] = []
        picked_ids: list[str] = []
        for r in rows:
            formatted = format_readable_choice(dict(r))
            if not formatted:
                continue
            if about and about not in formatted.lower():
                continue
            lines.append(f"On {_day(r.get('occurred_at'))}: {formatted}")
            picked_ids.append(str(r["choice_id"]))
            if len(lines) >= 5:
                break
        if lines:
            words = scrub(" ".join(lines))
            # Each choice line already carries its own Denver date, so avoid duplicating a prefix day.
            day = ""
            source = "choices:" + ",".join(picked_ids[:5])
        else:
            words = "No readable choice came back."
            source = "choices:none"

    elif req.hand == "ask_juniper":
        question = str(req.args.get("words") or "").strip()
        if not question:
            words = "No question was written, so Juniper was not asked."
            source = "ask_juniper:empty"
        else:
            from scripts.curiosity_ask_juniper import open_wonder_card

            outcome, ask_id, reason = await open_wonder_card(
                pool, sitting_id=req.sitting_id, question=question
            )
            if outcome == "asked" and ask_id:
                await pool.execute(
                    "UPDATE wonder_sitting SET asked_id = $2 WHERE sitting_id = $1",
                    req.sitting_id,
                    ask_id,
                )
                words = "Your question was left for Juniper. Her answer will come to a later sitting."
                source = f"orion_ask:{ask_id}"
            else:
                why = reason or "today's question slot is already used"
                words = scrub(f"Juniper was not asked ({why}).")
                source = f"orion_ask_refused:{ask_id or 'none'}"

    # Stamp the real source onto the reserved hand-log entry.
    try:
        current = _parse_hand_log(
            await pool.fetchval("SELECT hands FROM wonder_sitting WHERE sitting_id = $1", req.sitting_id)
        )
        for item in reversed(current):
            if item.get("hand") == req.hand and item.get("source") == "pending":
                item["day"] = day or today
                item["source"] = source
                if searched is not None:
                    item["searched"] = searched
                break
        await pool.execute(
            "UPDATE wonder_sitting SET hands = $2::jsonb WHERE sitting_id = $1",
            req.sitting_id,
            json.dumps(current),
        )
    except Exception as exc:  # noqa: BLE001 -- the hand already ran and its words are owed; the row keeps saying "pending"
        logger.warning("wonder_hand_unstamped sitting=%s hand=%s source=%s err=%s", req.sitting_id, req.hand, source, exc)
    return WonderHandResponseV1(
        words=words,
        day=day,
        source=source,
        image_base64=image_b64,
        mime_type=mime_type,
        refused=False,
    )


async def _handle_make_want(
    req: WonderHandRequestV1,
    *,
    pool: Any,
    bus: Any,
    source_ref: Any,
    now: datetime,
) -> WonderHandResponseV1:
    already = await pool.fetchval("SELECT made_want_id FROM wonder_sitting WHERE sitting_id = $1", req.sitting_id)
    if already:
        return WonderHandResponseV1(
            words="You already made a want from this sitting.",
            day=_day(now),
            source=f"want:{already}",
            refused=True,
        )
    words = " ".join(str(req.args.get("words") or "").split())[:280]
    because = " ".join(str(req.args.get("because") or "").split())[:500]
    if not words or not because:
        return WonderHandResponseV1(words="A want needs both words and a reason.", day=_day(now), refused=True)
    if bus is None or source_ref is None:
        return WonderHandResponseV1(
            words="The want could not be kept just now.",
            day=_day(now),
            refused=True,
        )
    pending = await _pending_id(pool, req.sitting_id, "pending_want_id")
    pending_event = await _pending_id(pool, req.sitting_id, "pending_want_event_id")
    want_id = pending or new_want_id()
    event_id = pending_event or new_event_id()
    event = OrionWantEventV1(
        event_id=event_id,
        want_id=want_id,
        action="spoke",
        words=words,
        because=because,
        status="active",
        at=now,
        turn_corr=req.turn_id,
    )
    from uuid import uuid4
    from orion.core.bus.bus_schemas import BaseEnvelope

    if not pending or not pending_event:
        await pool.execute(
            "UPDATE wonder_sitting SET unreadable = coalesce(unreadable, '{}'::jsonb) || jsonb_build_object("
            "'pending_want_id', $2::text, 'pending_want_event_id', $3::text) "
            "WHERE sitting_id = $1",
            req.sitting_id,
            want_id,
            event_id,
        )
    # Retry republishes the same pending want and event ids. sql-writer keys the row on event_id,
    # so a second copy is a duplicate, not a second spoke.
    if not await pool.fetchval("SELECT 1 FROM orion_want_event WHERE want_id = $1 LIMIT 1", want_id):
        await bus.publish(
            ORION_WANT_CHANNEL,
            BaseEnvelope(
                kind=ORION_WANT_KIND,
                source=source_ref,
                correlation_id=uuid4(),
                payload=event.model_dump(mode="json"),
            ),
        )
    landed = await _want_landed(pool, want_id)
    if not landed:
        logger.warning("wonder_want_not_landed sitting=%s want=%s", req.sitting_id, want_id)
        return WonderHandResponseV1(
            words="The want could not be kept just now.",
            day=_day(now),
            refused=True,
        )
    await pool.execute(
        "UPDATE wonder_sitting SET made_want_id = $2, "
        "unreadable = coalesce(unreadable, '{}'::jsonb) - 'pending_want_id' - 'pending_want_event_id' "
        "WHERE sitting_id = $1 AND made_want_id IS NULL",
        req.sitting_id,
        want_id,
    )
    return WonderHandResponseV1(
        words=f"Your want was kept in your own words: {words}",
        day=_day(now),
        source=f"want:{want_id}",
    )


async def _pending_id(pool: Any, sitting_id: str, key: str) -> Optional[str]:
    raw = await pool.fetchval("SELECT unreadable FROM wonder_sitting WHERE sitting_id = $1", sitting_id)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    if isinstance(raw, dict):
        pending = str(raw.get(key) or "").strip()
        return pending or None
    return None


async def _pending_want_id(pool: Any, sitting_id: str) -> Optional[str]:
    return await _pending_id(pool, sitting_id, "pending_want_id")


async def _want_landed(pool: Any, want_id: str, *, wait_s: float = 12.0) -> bool:
    """True only when sql-writer has appended the want. A stamp without that row is the 2026-12-31 miss."""
    deadline = asyncio.get_running_loop().time() + wait_s
    while True:
        found = await pool.fetchval("SELECT 1 FROM orion_want_event WHERE want_id = $1 LIMIT 1", want_id)
        if found:
            return True
        if asyncio.get_running_loop().time() >= deadline:
            return False
        await asyncio.sleep(0.1)


async def _handle_hand_concern(
    req: WonderHandRequestV1,
    *,
    pool: Any,
    bus: Any,
    source_ref: Any,
    now: datetime,
) -> WonderHandResponseV1:
    already = await pool.fetchval("SELECT made_concern_id FROM wonder_sitting WHERE sitting_id = $1", req.sitting_id)
    if already:
        return WonderHandResponseV1(
            words="You already handed a concern to Prime from this sitting.",
            day=_day(now),
            source=f"concern:{already}",
            refused=True,
        )
    words = " ".join(str(req.args.get("words") or "").split())[:280]
    if not words:
        return WonderHandResponseV1(words="No concern was written.", day=_day(now), refused=True)
    from uuid import uuid4
    from orion.prime.handback import CURIOSITY_SESSION_ID, HANDBACK_CHANNEL, turn_concern_id
    from orion.schemas.cockpit_sighting import CockpitHopV1

    corr = req.turn_id or str(uuid4())
    concern_id = turn_concern_id(corr)
    # Hand back through the existing Prime handback channel (orion:cockpit:hop) with schema-valid CockpitHopV1
    # payloads carrying promises_made=[{"quote": words, "offer": False}] so handback.py opens the exact concern id.
    if bus is None or source_ref is None:
        return WonderHandResponseV1(
            words="The concern could not be handed to Prime just now.",
            day=_day(now),
            refused=True,
        )
    from orion.core.bus.bus_schemas import BaseEnvelope

    pending = await _pending_id(pool, req.sitting_id, "pending_concern_id")
    if pending:
        concern_id = pending

    hops = (
        CockpitHopV1(
            correlation_id=corr,
            seq=0,
            ts=now,
            stage="ingress",
            visor_line="wonder concern handed to Prime",
            status="ok",
            summary={"source": "curiosity_wonder"},
            raw={
                "session_id": CURIOSITY_SESSION_ID,
                "user_message": f"Concern from wonder: {words}",
                "source": "curiosity_wonder",
            },
            producer="orion-hub",
        ),
        CockpitHopV1(
            correlation_id=corr,
            seq=1,
            ts=now,
            stage="finalize",
            visor_line="wonder concern finalized",
            status="ok",
            summary={"source": "curiosity_wonder"},
            raw={
                "final_text": words,
                "compliance_verdict": "completed",
                "reflection": {
                    "promises_made": [{"quote": words, "offer": False, "settles_in": "later"}],
                    "promises_kept": [],
                },
            },
            producer="orion-hub",
        ),
    )
    if not pending:
        await pool.execute(
            "UPDATE wonder_sitting SET unreadable = coalesce(unreadable, '{}'::jsonb) || jsonb_build_object('pending_concern_id', $2::text) "
            "WHERE sitting_id = $1",
            req.sitting_id,
            concern_id,
        )
    if not await _concern_hops_present(pool, corr):
        for hop in hops:
            await bus.publish(
                HANDBACK_CHANNEL,
                BaseEnvelope(
                    kind="cockpit.hop.v1",
                    source=source_ref,
                    correlation_id=uuid4(),
                    payload=hop.model_dump(mode="json"),
                ),
            )
    landed = await _concern_hops_landed(pool, corr)
    if not landed:
        logger.warning("wonder_concern_not_landed sitting=%s concern=%s", req.sitting_id, concern_id)
        return WonderHandResponseV1(
            words="The concern could not be handed to Prime just now.",
            day=_day(now),
            refused=True,
        )
    await pool.execute(
        "UPDATE wonder_sitting SET made_concern_id = $2, "
        "unreadable = coalesce(unreadable, '{}'::jsonb) - 'pending_concern_id' "
        "WHERE sitting_id = $1 AND made_concern_id IS NULL",
        req.sitting_id,
        concern_id,
    )
    return WonderHandResponseV1(
        words=f"That concern was handed to Prime: {words}",
        day=_day(now),
        source=f"concern:{concern_id}",
    )


async def _concern_hops_present(pool: Any, corr: str) -> bool:
    found = await pool.fetchval(
        "SELECT count(DISTINCT seq) FROM cockpit_turn_sighting "
        "WHERE correlation_id = $1 AND seq IN (0, 1) "
        "AND (summary->>'source' = 'curiosity_wonder' OR raw->>'source' = 'curiosity_wonder')",
        corr,
    )
    return int(found or 0) >= 2


async def _concern_hops_landed(pool: Any, corr: str, *, wait_s: float = 12.0) -> bool:
    """True only when sql-writer has mirrored both concern hops. A stamp without those rows is the same miss as the want."""
    deadline = asyncio.get_running_loop().time() + wait_s
    while True:
        if await _concern_hops_present(pool, corr):
            return True
        if asyncio.get_running_loop().time() >= deadline:
            return False
        await asyncio.sleep(0.1)
