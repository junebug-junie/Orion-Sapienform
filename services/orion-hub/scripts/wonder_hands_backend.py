"""Hub-side backend for the wonder MCP server (`POST /api/wonder/internal/hand`).

Executes the six wonder hands (`remember`, `reread`, `see`, `feel`, `what_i_chose`, `ask_juniper`)
and the two optional closing-sitting actions (`make_want`, `hand_concern`) against live Hub stores,
scrubbing every output so no id, table name, count, or feeling name reaches the sitting, and logging
every hand call onto `wonder_sitting.hands` while enforcing the sitting caps (6 hands, 1 ask_juniper).
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.curiosity.wonder import HANDS_PER_SITTING
from orion.curiosity.wonder_tension import format_readable_choice
from orion.dig.look import CAMERA_WORDS, LIVE_MAX_AGE_SEC, frames_dir
from orion.schemas.orion_want import ORION_WANT_CHANNEL, ORION_WANT_KIND, OrionWantEventV1, new_want_id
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


async def _append_hand_log(pool: Any, sitting_id: str, entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = await pool.fetchval("SELECT hands FROM wonder_sitting WHERE sitting_id = $1", sitting_id)
    if isinstance(raw, str):
        try:
            current = json.loads(raw)
        except ValueError:
            current = []
    elif isinstance(raw, list):
        current = list(raw)
    else:
        current = []
    current.append(dict(entry))
    await pool.execute(
        "UPDATE wonder_sitting SET hands = $2::jsonb WHERE sitting_id = $1",
        sitting_id,
        json.dumps(current),
    )
    return current


async def _current_hand_log(pool: Any, sitting_id: str) -> list[dict[str, Any]]:
    raw = await pool.fetchval("SELECT hands FROM wonder_sitting WHERE sitting_id = $1", sitting_id)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return list(parsed) if isinstance(parsed, list) else []
        except ValueError:
            return []
    return list(raw) if isinstance(raw, list) else []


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
    log = await _current_hand_log(pool, req.sitting_id)

    # Optional closing-sitting actions (Section 4 "Living it") do not consume the 6-hand contemplation cap.
    if req.hand == "make_want":
        return await _handle_make_want(req, pool=pool, bus=bus, source_ref=source_ref, now=now)
    if req.hand == "hand_concern":
        return await _handle_hand_concern(req, pool=pool, bus=bus, source_ref=source_ref, now=now)

    if len(log) >= HANDS_PER_SITTING:
        return WonderHandResponseV1(
            words="You have reached six times this sitting. That is enough for now.",
            day=today,
            source="",
            refused=True,
        )

    if req.hand == "ask_juniper" and any(e.get("hand") == "ask_juniper" for e in log):
        return WonderHandResponseV1(
            words="You already asked Juniper once this sitting.",
            day=today,
            source="",
            refused=True,
        )

    words = "Nothing came back."
    day = today
    source = ""
    image_b64: Optional[str] = None
    mime_type: Optional[str] = None

    if req.hand == "remember":
        about = str(req.args.get("about") or "").strip()
        row = None
        if about:
            tokens = [t for t in about.split() if len(t) >= 3][:4]
            if tokens:
                pattern = "%" + "%".join(tokens) + "%"
                row = await pool.fetchrow(
                    "SELECT id, occurred_at, statement FROM episode_memory "
                    "WHERE status = 'active' AND statement IS NOT NULL AND statement <> '' "
                    "AND statement ILIKE $1 ORDER BY occurred_at DESC NULLS LAST LIMIT 1",
                    pattern,
                )
        if row is None:
            row = await pool.fetchrow(
                "SELECT id, occurred_at, statement FROM episode_memory "
                "WHERE status = 'active' AND statement IS NOT NULL AND statement <> '' "
                "ORDER BY occurred_at DESC NULLS LAST LIMIT 1"
            )
        if row:
            words = scrub(str(row["statement"] or ""))
            day = _day(row.get("occurred_at") or now)
            source = f"episode_memory:{row['id']}"

    elif req.hand == "reread":
        what = str(req.args.get("what") or "").strip()
        like = f"%{what[:60]}%" if what else "%"
        # Search day letters, dreams, wonder_page (never wonder_stand/wonder_meeting/wonder_turn!), journal entries.
        row = await pool.fetchrow(
            "SELECT 'wonder_page:' || page_id AS src, created_at AS at, words AS body FROM wonder_page "
            "WHERE withdrawn_at IS NULL AND words ILIKE $1 ORDER BY created_at DESC LIMIT 1",
            like,
        )
        if row is None:
            row = await pool.fetchrow(
                "SELECT 'day_letter:' || letter_date::text AS src, letter_date AS at, note_md AS body "
                "FROM orion_day_letter WHERE note_md ILIKE $1 ORDER BY letter_date DESC LIMIT 1",
                like,
            )
        if row is None:
            try:
                row = await pool.fetchrow(
                    "SELECT 'dream_day:' || dream_date::text AS src, created_at AS at, summary AS body "
                    "FROM dream_day WHERE summary ILIKE $1 ORDER BY created_at DESC LIMIT 1",
                    like,
                )
            except Exception:  # noqa: BLE001
                row = None
        if row:
            words = scrub(str(row["body"] or ""))
            day = _day(row.get("at") or now)
            source = str(row["src"] or "")

    elif req.hand == "see":
        where = str(req.args.get("where") or "office").strip()
        frame_path, stream, age = _newest_camera_frame(where, base_dir=frames_path, now=now)
        if frame_path is None:
            words = f"No live frame is available from the {where or stream} camera right now."
            source = f"camera:{stream}:none"
        else:
            raw_bytes = frame_path.read_bytes()
            image_b64 = base64.b64encode(raw_bytes).decode("ascii")
            mime_type = "image/jpeg"
            freshness = "live now" if (age is not None and age <= LIVE_MAX_AGE_SEC) else "an older saved frame, not live"
            words = scrub(f"From the {where or stream} camera ({freshness}).")
            source = f"camera:{stream}:{frame_path.name}"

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
            day = _day(rows[0].get("occurred_at") or now)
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

    await _append_hand_log(pool, req.sitting_id, {"hand": req.hand, "day": day, "source": source})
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
    words = " ".join(str(req.args.get("words") or "").split())[:280]
    because = " ".join(str(req.args.get("because") or "").split())[:500]
    if not words or not because:
        return WonderHandResponseV1(words="A want needs both words and a reason.", day=_day(now), refused=True)
    want_id = new_want_id()
    event = OrionWantEventV1(
        want_id=want_id,
        action="spoke",
        words=words,
        because=because,
        status="active",
        at=now,
        turn_corr=req.turn_id,
    )
    if bus is not None and source_ref is not None:
        from uuid import uuid4
        from orion.core.bus.bus_schemas import BaseEnvelope

        await bus.publish(
            ORION_WANT_CHANNEL,
            BaseEnvelope(
                kind=ORION_WANT_KIND,
                source=source_ref,
                correlation_id=uuid4(),
                payload=event.model_dump(mode="json"),
            ),
        )
    await pool.execute(
        "UPDATE wonder_sitting SET made_want_id = $2 WHERE sitting_id = $1",
        req.sitting_id,
        want_id,
    )
    return WonderHandResponseV1(
        words=f"Your want was kept in your own words: {words}",
        day=_day(now),
        source=f"want:{want_id}",
    )


async def _handle_hand_concern(
    req: WonderHandRequestV1,
    *,
    pool: Any,
    bus: Any,
    source_ref: Any,
    now: datetime,
) -> WonderHandResponseV1:
    words = " ".join(str(req.args.get("words") or "").split())[:280]
    if not words:
        return WonderHandResponseV1(words="No concern was written.", day=_day(now), refused=True)
    import hashlib

    concern_id = "wonder-" + hashlib.sha256(f"{req.sitting_id}|{words}".encode("utf-8")).hexdigest()[:12]
    # Hand back through the existing Prime handback channel (orion:cockpit:hop) with a structured promise_made,
    # never copying the sitting's turns or positions (only the one line Orion chose to hand Prime).
    if bus is not None and source_ref is not None:
        from uuid import uuid4
        from orion.core.bus.bus_schemas import BaseEnvelope
        from orion.prime.handback import CURIOSITY_SESSION_ID, HANDBACK_CHANNEL

        corr = req.turn_id or str(uuid4())
        for stage, raw in (
            (
                "ingress",
                {"session_id": CURIOSITY_SESSION_ID, "user_message": f"Concern from wonder: {words}", "source": "curiosity_wonder"},
            ),
            (
                "finalize",
                {
                    "final_text": words,
                    "compliance_verdict": "completed",
                    "reflection": {
                        "promises_made": [{"text": words, "offer": False, "settles_in": "later"}],
                        "promises_kept": [],
                    },
                },
            ),
        ):
            await bus.publish(
                HANDBACK_CHANNEL,
                BaseEnvelope(
                    kind="cockpit.hop.v1",
                    source=source_ref,
                    correlation_id=uuid4(),
                    payload={"correlation_id": corr, "stage": stage, "raw": raw},
                ),
            )
    await pool.execute(
        "UPDATE wonder_sitting SET made_concern_id = $2 WHERE sitting_id = $1",
        req.sitting_id,
        concern_id,
    )
    return WonderHandResponseV1(
        words=f"That concern was handed to Prime: {words}",
        day=_day(now),
        source=f"concern:{concern_id}",
    )
