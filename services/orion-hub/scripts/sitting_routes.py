"""The sitting: Juniper checks past camera visits in one go, and says whether Orion had the right person.

Contract: docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md. Page: templates/sitting.html,
static/js/sitting.js, linked from "People Orion knows".

- ``GET  /sitting``: the page.
- ``GET  /api/sitting``: an unfinished sitting's progress, or how many visits a new one would hold. Writes nothing.
- ``POST /api/sitting/start``: resumes the unfinished sitting, or picks a new one. All its cards. With a ``sitting_id`` it gives that
  sitting, finished or not, and never picks.
- ``POST /api/sitting/checks/{check_id}/answer``: right | wrong (with who it was) | unsure.
- ``POST /api/sitting/checks/{check_id}/undo``: back to unanswered. Any correction it wrote is withdrawn.
- ``GET  /api/sitting/{sitting_id}/result``: per camera, how it went and whether it passed (orion/vision/belief_gate.py).
  Only for a finished sitting: a running count would tell her what kind of card she just answered.

**What is picked.** Up to 70 visits a clue named (``vision_visit_belief``): 60 count, the rest is for "can't tell". At most 10 per
person. A camera is judged by its own 20 checks, so cameras that can reach 20 are filled to 20 first; an even split over four
would leave every one of them short. Plus up to 30 plain random visits named by today's rule: a body look alone at or above 0.90 put the visit in a group that
already had a name, on the same days as the visits above: an older date would tell her which kind a card is. How we know it was the body: the visit's first picture had no usable face, and the lane for "somebody who was
here a moment ago" cannot open a new visit. Visits from before she named the group, and pictures she already judged, are left out. So is a
name with no row in ``person``: a "no" would carry it into the correction Orion reads, and the check that keeps private names off
GitHub knows only that table.

**Blind.** The page never learns which of the two a card is. Card order is the random check_id.

**A name she types** that is not in the list makes a ``person`` row (Juniper, 2026-12-25), the same one a camera card would make, and
Orion reads it in the correction. Only a name the check for GitHub knows in full from that table: every word with a capital and no
remark. Anything else ("mail carrier", "Quillon (Zelda)", a pet's name) stays on her check row, and the correction says only that the name was wrong. Taken back, the
row stays, but no list shows it any more. A typed name is never logged.
"""

from __future__ import annotations

import logging
import random
import uuid
from collections import Counter
from datetime import datetime, time, timedelta, timezone
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from orion.memory.mesh_edge import PERSON_NAMES_SQL
from orion.person_model.record import minted_person_id, name_key
from orion.privacy.public_text import name_hashes, wholly_known
from orion.vision.belief_gate import CAMERA_CHECKED, CHECKED, CHECKS_SQL, PEOPLE_SQL, gate, kept_names, person_key, under_kept_names

from scripts import ask_routes
from scripts.people_routes import SAID_IN_A_SITTING

try:
    from asyncpg.exceptions import InsufficientPrivilegeError as _NoAccess
except ImportError:  # pragma: no cover - optional in minimal dev envs
    _NoAccess = None  # type: ignore[misc, assignment]

logger = logging.getLogger("orion-hub.sitting")

router = APIRouter(tags=["sitting"])

BELIEFS, PER_PERSON, BODY_JOINS = CHECKED + 10, 10, 30
FACES, PICTURES = 4, 6      # on one card: face pictures first, then the whole person
BODY_JOIN = "body_join"
BODY_JOIN_DAYS = timedelta(days=14)     # without a named visit to take the days from
PICK_TIMEOUT_SEC = 20
PEOPLE_KINDS = ["person", "man", "woman", "child", "kid"]
LOCAL_TZ = ZoneInfo("America/Denver")
CAMERAS = {"doorbell": "Front door", "walkway": "Walkway", "cam0": "Office", "carbon": "Laptop"}
CLUES = {"face": "Face", "face_enlarged": "Small face, enlarged", BODY_JOIN: "Body only"}

_HAS_PICTURE = "coalesce(c.face_thumb_ref, c.thumb_ref) LIKE 'thumb:%'"

_MODEL_SQL = "SELECT model_version FROM vision_visit_belief ORDER BY decided_at DESC LIMIT 1"
# Only visits that were over for 30 minutes when they were decided: a picked visit is never decided again (app/vision_belief.py), so a
# visit decided half way (somebody still in the room, or the writer stopped) would leave out whoever came later. Names from saved copies ('face_saved') say nothing about a live camera.
_BELIEFS_SQL = f"""
SELECT b.belief_id AS id, b.stream_id, b.person_label, b.top_clue, b.started_at FROM vision_visit_belief b
WHERE b.answer_kind = 'known' AND b.revoked_at IS NULL AND b.model_version = ({_MODEL_SQL})
  AND b.top_clue <> 'face_saved' AND b.decided_at > b.ended_at + interval '30 minutes'
  AND NOT EXISTS (SELECT 1 FROM vision_office_session o WHERE o.session_id = b.visit_id
                  AND coalesce(o.ended_at, o.last_seen_at) + interval '30 minutes' >= b.decided_at)
  AND NOT EXISTS (SELECT 1 FROM vision_belief_check k WHERE k.belief_id = b.belief_id)
  AND EXISTS (SELECT 1 FROM unnest(b.crop_ids) AS u(crop_id) JOIN vision_crop_observation c USING (crop_id) WHERE {_HAS_PICTURE})
"""

# One row per visit of a named group, with its pictures, between $2 and $3. See "What is picked" above.
_JOINED = f"""
SELECT s.sighting_id AS id, s.individual_id, s.stream_id, btrim(i.label) AS person_label, s.started_at,
       array_agg(c.crop_id ORDER BY c.observed_at, c.crop_id) AS crop_ids
FROM vision_individual_sighting s
JOIN vision_individual i ON i.individual_id = s.individual_id
JOIN vision_crop_observation c ON c.individual_id = s.individual_id AND c.stream_id = s.stream_id
                              AND c.observed_at BETWEEN s.started_at AND s.ended_at
WHERE i.kind = ANY($1::text[]) AND btrim(i.label) <> '' AND s.started_at > i.labeled_at AND s.started_at BETWEEN $2 AND $3
  AND NOT s.stationary AND NOT s.zone_no_embed
  AND EXISTS (SELECT 1 FROM person p WHERE lower(btrim(p.display_name)) = lower(btrim(i.label)))
  AND NOT EXISTS (SELECT 1 FROM vision_belief_check k WHERE k.source = 'body_join' AND k.individual_id = s.individual_id
                  AND k.crop_ids && ARRAY(SELECT x.crop_id FROM vision_crop_observation x WHERE x.individual_id = s.individual_id
                                          AND x.observed_at BETWEEN s.started_at AND s.ended_at))
GROUP BY s.sighting_id, s.individual_id, s.stream_id, s.started_at, s.ended_at, i.label
HAVING (array_agg(c.face_embedding IS NULL ORDER BY c.observed_at, c.crop_id))[1] AND bool_or({_HAS_PICTURE})
  AND NOT EXISTS (SELECT 1 FROM vision_ask_picture_verdict v WHERE v.verdict IN ('same', 'different')
                  AND v.crop_id = ANY(array_agg(c.crop_id)))
"""

_INSERT_BELIEFS = """
INSERT INTO vision_belief_check (check_id, sitting_id, source, belief_id, stream_id, clue, said_label, was_told, crop_ids,
                                 model_version, seen_at, picked_at)
SELECT p.check_id, $3, 'belief', b.belief_id, b.stream_id, b.top_clue, b.person_label, NOT b.shadow, b.crop_ids,
       b.model_version, b.started_at, now()
FROM unnest($1::text[], $2::text[]) AS p(belief_id, check_id) JOIN vision_visit_belief b USING (belief_id)
WHERE b.answer_kind = 'known'
"""

_INSERT_JOINED = f"""
INSERT INTO vision_belief_check (check_id, sitting_id, source, individual_id, stream_id, clue, said_label, was_told, crop_ids,
                                 seen_at, picked_at)
SELECT p.check_id, $6, 'body_join', j.individual_id, j.stream_id, 'body_join', j.person_label, true, j.crop_ids, j.started_at, now()
FROM unnest($4::text[], $5::text[]) AS p(id, check_id) JOIN ({_JOINED}) j USING (id)
"""

_OPEN_SQL = """
SELECT sitting_id FROM vision_belief_check GROUP BY sitting_id HAVING bool_or(verdict IS NULL)
ORDER BY max(picked_at) DESC LIMIT 1
"""
_PROGRESS_SQL = """
SELECT count(*) AS total, count(verdict) AS answered,
       (array_agg(check_id ORDER BY answered_at DESC, check_id) FILTER (WHERE verdict IS NOT NULL))[1] AS last_answered
FROM vision_belief_check WHERE sitting_id = $1
"""
_CARDS_SQL = """
SELECT check_id, stream_id, said_label, seen_at, verdict IS NOT NULL AS answered FROM vision_belief_check
WHERE sitting_id = $1 ORDER BY check_id
"""
# Pictures of each card, spread evenly over the visit: neighbours in time look the same.
_PICTURES_SQL = """
WITH shown AS (
  SELECT k.check_id, x.kind, x.ref, min(c.observed_at) AS at
  FROM vision_belief_check k CROSS JOIN LATERAL unnest(k.crop_ids) AS u(crop_id)
  JOIN vision_crop_observation c USING (crop_id)
  CROSS JOIN LATERAL (VALUES (0, c.face_thumb_ref), (1, c.thumb_ref)) AS x(kind, ref)
  WHERE k.sitting_id = $1 AND x.ref LIKE 'thumb:%' GROUP BY 1, 2, 3
), numbered AS (
  SELECT *, row_number() OVER (PARTITION BY check_id, kind ORDER BY at, ref) - 1 AS n,
         count(*) OVER (PARTITION BY check_id, kind) AS total, CASE kind WHEN 0 THEN $2::int ELSE $3::int END AS want
  FROM shown
)
SELECT check_id, ref FROM numbered WHERE n = 0 OR n * want / total <> (n - 1) * want / total ORDER BY check_id, kind, at, ref
"""
# A name left with nothing that points at it (a typo she took back) is not offered, as on the People page.
_KNOWN_PEOPLE_SQL = f"""
SELECT p.person_id, p.display_name AS name FROM person p
WHERE p.status = 'active' AND p.merged_into IS NULL AND p.role NOT IN ('self', 'animal') AND (p.person_id NOT LIKE 'person-%'
    OR EXISTS (SELECT 1 FROM person_link l WHERE l.person_id = p.person_id AND l.revoked_at IS NULL)
    OR EXISTS (SELECT 1 FROM person_fact f WHERE f.person_id = p.person_id AND f.removed_at IS NULL)
    OR EXISTS (SELECT 1 FROM person m WHERE m.merged_into = p.person_id) OR {SAID_IN_A_SITTING})
ORDER BY lower(p.display_name), p.person_id
"""
_EVERYBODY_SQL = "SELECT person_id, display_name, role, status, merged_into FROM person"
# Whom the name on a card means, also through "same person as".
_PERSON_OF_NAME_SQL = """
SELECT coalesce(merged_into, person_id) FROM person
WHERE lower(btrim(display_name)) = lower(btrim($1)) AND role NOT IN ('self', 'animal')
"""


class Who(BaseModel):
    kind: Literal["known", "other", "stranger"]
    person_id: str = Field(default="", max_length=200)
    name: str = Field(default="", max_length=ask_routes.MAX_ANSWER_CHARS)


class StartBody(BaseModel):
    sitting_id: str = Field(default="", max_length=64)


class AnswerBody(BaseModel):
    verdict: Literal["right", "wrong", "unsure"]
    who: Optional[Who] = None


def pick_beliefs(rows: Iterable[Mapping[str, Any]], rng: random.Random, checks: Iterable[Mapping[str, Any]] = ()) -> list[str]:
    """Ids, random within a person. ``checks``: the answers the gate reads. The gate counts at most PER_PERSON right ones of one
    person at a camera, and over all cameras, so a visit that could add to neither is not picked. First every camera that can reach
    CAMERA_CHECKED is filled to it, the nearest first, then the cameras in turn. Within a camera the people take turns: the gate
    wants many people, not many visits of one. Enlarged faces are judged apart, so they come after the plain ones."""
    rows, checks = list(rows), list(checks)
    rng.shuffle(rows)
    done = {key: g.checked for key, g in gate(checks).items()}
    here: Counter = Counter()          # (clue, camera), person -> right answers, and picks of this sitting
    overall: Counter = Counter()       # clue, person -> the same over all cameras
    for r in checks:
        if r["verdict"] == "right":
            here[(r["clue"], r["stream_id"]), person_key(r["said_label"])] += 1
            overall[r["clue"], person_key(r["said_label"])] += 1
    queues: dict[tuple[str, str], list] = {}
    for r in rows:
        queues.setdefault((r["top_clue"], r["stream_id"]), []).append((r["id"], person_key(r["person_label"])))
    need, supply = {}, {}
    for key, q in queues.items():
        nth: Counter = Counter({who: here[key, who] for _, who in q})      # whoever was checked least goes first
        turn = []
        for item in q:
            nth[item[1]] += 1
            turn.append(nth[item[1]])
        queues[key] = [item for _, item in sorted(zip(turn, q), key=lambda x: -x[0])]      # popped from the end
        supply[key] = sum(max(0, min(n, PER_PERSON) - here[key, who]) for who, n in nth.items())
        need[key] = max(0, CAMERA_CHECKED - done.get(key, 0))
    people: Counter = Counter()
    out: list[str] = []

    def take(key: tuple[str, str]) -> bool:
        while queues[key]:
            visit, who = queues[key].pop()
            counts_here = here[key, who] < PER_PERSON
            if people[who] < PER_PERSON and counts_here and (need[key] > 0 or overall[key[0], who] < PER_PERSON):
                people[who] += 1
                here[key, who] += 1
                overall[key[0], who] += 1
                need[key] -= 1
                out.append(visit)
                return True
        return False

    for key in sorted((k for k in queues if 0 < need[k] <= supply[k]), key=lambda k: (k[0] != "face", need[k])):
        if len(out) + need[key] <= BELIEFS:
            while need[key] > 0 and take(key):
                pass
    for plain in (True, False):
        live = [k for k in queues if (k[0] == "face") is plain]
        while live and len(out) < BELIEFS:
            live = [k for k in live if len(out) < BELIEFS and take(k)]
    return out


def pick_joined(rows: Sequence[Mapping[str, Any]], rng: random.Random) -> list[str]:
    """Ids: plain random, so the share that is wrong is the share of today's rule."""
    return [r["id"] for r in rng.sample(list(rows), min(BODY_JOINS, len(rows)))]


def _fail(exc: BaseException) -> None:
    if _NoAccess is not None and isinstance(exc, _NoAccess):
        logger.warning("sitting_no_access error=%s", exc)
        raise HTTPException(status_code=503, detail="sitting_no_access") from exc
    ask_routes._raise_store_http(exc)


def _when(at: datetime) -> str:
    local = at.astimezone(LOCAL_TZ)
    return f"{local:%A} {local.day} {local:%B}, {local.hour % 12 or 12}:{local:%M %p}"


async def _checks(conn: Any, kept: Mapping[str, str]) -> list[dict[str, Any]]:
    """The rows orion-sql-writer asks the same gate about: every finished sitting, the running model only."""
    rows = await conn.fetch(CHECKS_SQL.replace(":model", "$1"), await conn.fetchval(_MODEL_SQL))
    return under_kept_names(map(dict, rows), kept)


async def _kept(conn: Any) -> dict[str, str]:
    return kept_names(tuple(r) for r in await conn.fetch(PEOPLE_SQL))


def whole_days(times: Sequence[datetime], now: datetime) -> tuple[datetime, datetime]:
    """From the start of the first local day to the end of the last one, and never into a visit that may still be going on."""
    first, last = min(times).astimezone(LOCAL_TZ).date(), max(times).astimezone(LOCAL_TZ).date()
    midnight = lambda day: datetime.combine(day, time(), LOCAL_TZ)  # noqa: E731
    return midnight(first), min(midnight(last + timedelta(days=1)) - timedelta(microseconds=1), now - timedelta(minutes=30))


async def _pick(conn: Any) -> tuple[list[str], list[str], tuple[datetime, datetime]]:
    """Beliefs, body joins, and the days the body joins were taken from."""
    rng = random.SystemRandom()
    kept = await _kept(conn)
    rows = under_kept_names(map(dict, await conn.fetch(_BELIEFS_SQL)), kept, "person_label")
    beliefs = pick_beliefs(rows, rng, await _checks(conn, kept))
    picked = set(beliefs)
    days = [r["started_at"] for r in rows if r["id"] in picked]
    now = datetime.now(timezone.utc)
    span = whole_days(days, now) if days else (now - BODY_JOIN_DAYS, now)
    joined = await conn.fetch(f"SELECT id FROM ({_JOINED}) j", PEOPLE_KINDS, *span, timeout=PICK_TIMEOUT_SEC)
    return beliefs, pick_joined(joined, rng), span


async def _progress(conn: Any, sitting_id: str) -> dict[str, Any]:
    r = await conn.fetchrow(_PROGRESS_SQL, sitting_id)
    return {"sitting_id": sitting_id, "total": r["total"], "answered": r["answered"], "last_answered": r["last_answered"]}


@router.get("/sitting")
async def sitting_page() -> HTMLResponse:
    from .main import TEMPLATES_DIR, build_hub_ui_asset_version

    template = (TEMPLATES_DIR / "sitting.html").read_text(encoding="utf-8")
    return HTMLResponse(template.replace("{{HUB_UI_ASSET_VERSION}}", build_hub_ui_asset_version()),
                        headers={"Cache-Control": "no-store"})


@router.get("/api/sitting")
async def sitting_state(request: Request) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            current = await conn.fetchval(_OPEN_SQL)
            if current:
                return {"ok": True, "open": await _progress(conn, current)}
            beliefs, joined, _ = await _pick(conn)
            last = await conn.fetchval("SELECT sitting_id FROM vision_belief_check ORDER BY picked_at DESC LIMIT 1")
    except Exception as exc:
        _fail(exc)
    return {"ok": True, "open": None, "ready": len(beliefs) + len(joined), "named_visits": len(beliefs), "goal": CHECKED,
            "last_sitting": last}


@router.post("/api/sitting/start")
async def start_sitting(request: Request, body: Optional[StartBody] = None) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                # Two tabs, or a double tap: the second one waits and finds the first one's sitting.
                await conn.execute("SELECT pg_advisory_xact_lock(hashtext('vision_belief_sitting'))")
                sitting_id = (body.sitting_id if body else "") or await conn.fetchval(_OPEN_SQL)
                if sitting_id is None:
                    beliefs, joined, span = await _pick(conn)
                    if not beliefs and not joined:
                        raise HTTPException(status_code=409, detail="nothing_to_check")
                    sitting_id = uuid.uuid4().hex
                    ids = lambda picked: [uuid.uuid4().hex for _ in picked]  # noqa: E731
                    await conn.execute(_INSERT_BELIEFS, beliefs, ids(beliefs), sitting_id)
                    await conn.execute(_INSERT_JOINED, PEOPLE_KINDS, *span, joined, ids(joined), sitting_id)
                    logger.info("sitting_started sitting_id=%s beliefs=%d body_joins=%d", sitting_id, len(beliefs), len(joined))
            pictures: dict[str, list[str]] = {}
            for r in await conn.fetch(_PICTURES_SQL, sitting_id, FACES, PICTURES):
                refs = pictures.setdefault(r["check_id"], [])
                if r["ref"] not in refs and len(refs) < PICTURES:
                    refs.append(r["ref"])
            cards = [{"check_id": r["check_id"], "camera": camera_words(r["stream_id"]), "when": _when(r["seen_at"]),
                      "name": r["said_label"], "pictures": pictures.get(r["check_id"], []), "answered": r["answered"]}
                     for r in await conn.fetch(_CARDS_SQL, sitting_id)]
            people = [dict(r) for r in await conn.fetch(_KNOWN_PEOPLE_SQL)]
            progress = await _progress(conn, sitting_id)
            if not cards:
                raise HTTPException(status_code=404, detail="sitting_not_found")
    except HTTPException:
        raise
    except Exception as exc:
        _fail(exc)
    return {"ok": True, **progress, "cards": cards, "people": people}


def camera_words(stream_id: str) -> str:
    return CAMERAS.get(stream_id, stream_id)


async def _typed(conn: Any, name: str) -> tuple[str, str]:
    """(person_id, name) of whom a typed name means; no id when that is nobody, or more than one. Makes the person row when nobody has
    that name yet: in the caller's transaction, so an answer that is refused leaves no row."""
    rows = {r["person_id"]: r for r in await conn.fetch(_EVERYBODY_SQL)}
    key = name_key(name)
    same = [r for r in rows.values() if name_key(r["display_name"]) == key]
    if not same and key and wholly_known(name, name_hashes([name])):
        await conn.execute("INSERT INTO person (person_id, display_name) VALUES ($1, $2) ON CONFLICT (person_id) DO NOTHING",
                           minted_person_id(key), name)
        logger.info("sitting_person_added person_id=%s", minted_person_id(key))
        return minted_person_id(key), name
    kept = [rows.get(i) for i in {r["merged_into"] or r["person_id"] for r in same if r["role"] not in ("self", "animal")}]
    if len(kept) == 1 and kept[0] and kept[0]["status"] == "active" and kept[0]["merged_into"] is None:
        return kept[0]["person_id"], kept[0]["display_name"]
    return "", name


async def _who_it_was(conn: Any, said: str, who: Optional[Who]) -> tuple[Optional[str], Optional[str]]:
    """(her answer, what Orion may read of it). The second is empty for a name the check for GitHub would not know in full: that check
    is asked about the text Orion would read and the rows it really loads, not about what she typed."""
    if who is None:
        raise HTTPException(status_code=422, detail="who_missing")
    if who.kind == "stranger":
        return None, None
    if who.kind == "other":
        typed = ask_routes.clean_name(who.name)
        if not typed:
            raise HTTPException(status_code=422, detail="name_empty")
        person_id, name = await _typed(conn, typed)
    else:
        known = {r["person_id"]: r["name"] for r in await conn.fetch(_KNOWN_PEOPLE_SQL)}
        if who.person_id not in known:
            raise HTTPException(status_code=422, detail="person_not_known")
        person_id, name = who.person_id, known[who.person_id]
    said_ids = {r[0] for r in await conn.fetch(_PERSON_OF_NAME_SQL, said)}
    if person_id in said_ids or name.casefold() == said.strip().casefold():
        raise HTTPException(status_code=422, detail="that_is_who_orion_said")
    people = name_hashes([r["text"] for r in await conn.fetch(PERSON_NAMES_SQL)])
    return name, name if wholly_known(name, people) else None


async def _save(request: Request, check_id: str, body: Optional[AnswerBody]) -> dict[str, Any]:
    """Her answer on one card, or None to take it back. The same answer twice changes nothing."""
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                k = await conn.fetchrow("SELECT sitting_id, said_label, verdict, true_label FROM vision_belief_check "
                                        "WHERE check_id = $1 FOR UPDATE", check_id)
                if k is None:
                    raise HTTPException(status_code=404, detail="check_not_found")
                verdict, label, told = (body.verdict if body else None), None, None
                if verdict == "right":
                    label = k["said_label"]
                elif verdict == "wrong":
                    label, told = await _who_it_was(conn, k["said_label"], body.who)
                if (verdict, label) != (k["verdict"], k["true_label"]):
                    await conn.execute(
                        "UPDATE vision_belief_check SET verdict = $2::text, true_label = $3, "
                        "answered_at = CASE WHEN $2::text IS NULL THEN NULL ELSE now() END WHERE check_id = $1",
                        check_id, verdict, label)
                    await conn.execute("UPDATE vision_name_correction SET withdrawn_at = now() "
                                       "WHERE check_id = $1 AND withdrawn_at IS NULL", check_id)
                    if verdict == "wrong":
                        await conn.execute(
                            "INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, true_label, "
                            "was_told, seen_at, corrected_at) SELECT $2, check_id, stream_id, said_label, $3, was_told, seen_at, now() "
                            "FROM vision_belief_check WHERE check_id = $1", check_id, uuid.uuid4().hex, told)
                progress = await _progress(conn, k["sitting_id"])
                people = [dict(r) for r in await conn.fetch(_KNOWN_PEOPLE_SQL)]      # a typed name is in the list from the next card on
                # Which cards, not how many: the page sees that another device answered one and took one back.
                ids = await conn.fetchval("SELECT array_agg(check_id) FILTER (WHERE verdict IS NOT NULL) FROM vision_belief_check "
                                          "WHERE sitting_id = $1", k["sitting_id"])
    except HTTPException:
        raise
    except Exception as exc:
        _fail(exc)
    logger.info("sitting_answer check_id=%s verdict=%s answered=%d total=%d", check_id, verdict, progress["answered"], progress["total"])
    return {"ok": True, **progress, "answered_ids": ids or [], "people": people}


@router.post("/api/sitting/checks/{check_id}/answer")
async def answer_check(request: Request, check_id: str, body: AnswerBody) -> dict[str, Any]:
    return await _save(request, check_id, body)


@router.post("/api/sitting/checks/{check_id}/undo")
async def undo_check(request: Request, check_id: str) -> dict[str, Any]:
    return await _save(request, check_id, None)


@router.get("/api/sitting/{sitting_id}/result")
async def sitting_result(request: Request, sitting_id: str) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            progress = await _progress(conn, sitting_id)
            if not progress["total"]:
                raise HTTPException(status_code=404, detail="sitting_not_found")
            if progress["answered"] < progress["total"]:
                raise HTTPException(status_code=409, detail="sitting_not_finished")
            mine = await conn.fetch("SELECT source, clue, stream_id, verdict FROM vision_belief_check WHERE sitting_id = $1", sitting_id)
            gates = gate(await _checks(conn, await _kept(conn)))
    except HTTPException:
        raise
    except Exception as exc:
        _fail(exc)
    counts: dict[tuple[str, str], Counter] = {}
    for r in mine:
        counts.setdefault((r["clue"], r["stream_id"]), Counter())[r["verdict"]] += 1

    def row(clue: str, camera: str) -> dict[str, Any]:
        c, g = counts.get((clue, camera), Counter()), gates.get((clue, camera))
        out = {"camera": camera_words(camera), "clue": CLUES.get(clue, clue), "right": c["right"], "wrong": c["wrong"], "unsure": c["unsure"]}
        if clue != BODY_JOIN:
            out.update(passed=bool(g and g.passed), why=g.why if g else "no yes or no yet")
        return out

    new = sorted({k for k in counts if k[0] != BODY_JOIN} | set(gates))
    return {"ok": True, **progress, "cameras": [row(*k) for k in new],
            "today": [row(*k) for k in sorted(counts) if k[0] == BODY_JOIN]}
