"""The sitting: Juniper checks past camera visits in one go, and says whether Orion had the right person.

Contract: docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md. Page: templates/sitting.html,
static/js/sitting.js, linked from "People Orion knows".

- ``GET  /sitting``: the page.
- ``GET  /api/sitting``: an unfinished sitting's progress, or how many visits a new one would hold. Writes nothing.
- ``POST /api/sitting/start``: resumes the unfinished sitting, or picks a new one. All its cards. With a ``sitting_id`` it gives that
  sitting, finished or not, and never picks.
- ``POST /api/sitting/checks/{check_id}/answer``: right | wrong (with who it was) | unsure.
- ``POST /api/sitting/checks/{check_id}/undo``: back to unanswered. Any correction it wrote is withdrawn.
- Both also take a "Who is this?" card. ``{verdict: "mixed", pictures: [...]}`` names every picture of a card by itself.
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

**"Who is this?"** (``vision_who_card``, 2026-12-29). At most 10 visits no camera could name: close to somebody, or seen on other days. They
come after all the other cards and look different on purpose: no name was said, so there is nothing to be blind about. The gate never
sees them (it reads ``vision_belief_check`` only), and no correction is written. Her answer is told to Orion instead (``vision_who_told``,
Juniper's yes of 2026-12-29): orion-durable-runs makes one moment of it in Orion's own record. "Can't tell" tells nothing, and undo or
another answer takes the row back. The two other tables hold what she typed, so Orion never reads those.

**More than one person on a card** (``vision_picture_answer``, 2026-12-29). She names every picture shown. A picture she was not shown gets no
answer. The card itself becomes "can't tell" when somebody on it is the name Orion said, or when that stays open, and "wrong" when nobody is.

**Looking again** at a card she could not tell never changes what a sitting counted: she has seen the counts by then, so it is not blind.
The verdict stays "can't tell", and her answer goes on the pictures she was shown: they teach faces. A "no" still gives Orion a correction.
The page says so with ``again``. Without it, another answer to a card that has one is refused (409 ``already_answered``): it comes from a double
tap, an old tab or a second device. Only undo, which empties the card first, lets her answer it afresh.
Without the three new tables the page works as before them.

**A name she types** that is not in the list makes a ``person`` row (Juniper, 2026-12-25), the same one a camera card would make, and
Orion reads it in the correction. Only a name the check for GitHub knows in full from that table: every word with a capital and no
remark. Anything else ("mail carrier", "Quillon (Zelda)", a pet's name) stays on her check row, and the correction says only that the name was wrong.
What a "Who is this?" card tells Orion follows the same rule: it says only that somebody was there whose name Orion is not given. Taken back, the
row stays, but no list shows it any more. A typed name is never logged. On a picture or a "Who is this?" card her words are kept too,
and orion-sql-writer lets only a name of the first kind into an album (app/vision_person_model.py): Orion must never be given those columns.
"""

from __future__ import annotations

import asyncio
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
from orion.vision.belief_gate import FACE_RULE, PEOPLE, WRONG, _capped, BODY_RULE, BODY_RULE_SINCE, CAMERA_CHECKED, CHECKED, CHECKS_SQL, PEOPLE_SQL, gate, kept_names, person_key, under_kept_names

from scripts import ask_routes
from scripts.people_routes import picture_answers_ready, said_in_a_sitting

try:
    from asyncpg.exceptions import InsufficientPrivilegeError as _NoAccess
except ImportError:  # pragma: no cover - optional in minimal dev envs
    _NoAccess = None  # type: ignore[misc, assignment]

logger = logging.getLogger("orion-hub.sitting")

router = APIRouter(tags=["sitting"])

BELIEFS, PER_PERSON, BODY_JOINS, WHO_CARDS = CHECKED + 10, 10, 30, 10
NEAR_MISS = 0.35            # how alike the nearest known face must be for "who is this?"
FACES, PICTURES = 4, 6      # on one card: pictures with a face first, at least FACES of them if there are, then the others
BODY_JOIN = "body_join"
BODY_JOIN_DAYS = timedelta(days=14)     # without a named visit to take the days from
PICK_TIMEOUT_SEC = 20
PEOPLE_KINDS = ["person", "man", "woman", "child", "kid"]
LOCAL_TZ = ZoneInfo("America/Denver")
CAMERAS = {"doorbell": "Front door", "walkway": "Walkway", "cam0": "Office", "carbon": "Laptop"}
CLUES = {"face": "Face", "face_enlarged": "Small face, enlarged", BODY_JOIN: "Body only"}

_HAS_PICTURE = "coalesce(c.face_thumb_ref, c.thumb_ref) LIKE 'thumb:%'"

# Only visits that were over for 30 minutes when they were decided: a picked visit is never decided again (app/vision_belief.py), so a
# visit decided half way (somebody still in the room, or the writer stopped) would leave out whoever came later. Names from saved copies ('face_saved') say nothing about a live camera.
_BELIEFS_SQL = f"""
SELECT b.belief_id AS id, b.stream_id, b.person_label, b.top_clue, b.started_at FROM vision_visit_belief b
WHERE b.answer_kind = 'known' AND b.revoked_at IS NULL AND b.model_version = '{FACE_RULE}'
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
  AND s.started_at >= '{BODY_RULE_SINCE}'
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

# Visits no camera could name. A picture she already judged, on any card, is not asked about again.
_WHO_SQL = f"""
SELECT b.belief_id AS id, b.stream_id, btrim(b.clues->>'nearest') AS nearest FROM vision_visit_belief b
WHERE (b.answer_kind = 'familiar' OR (b.answer_kind = 'unclear' AND (b.clues->>'best')::numeric >= {NEAR_MISS}))
  AND b.revoked_at IS NULL AND b.model_version = '{FACE_RULE}' AND b.decided_at > b.ended_at + interval '30 minutes'
  AND NOT EXISTS (SELECT 1 FROM vision_office_session o WHERE o.session_id = b.visit_id
                  AND coalesce(o.ended_at, o.last_seen_at) + interval '30 minutes' >= b.decided_at)
  AND NOT EXISTS (SELECT 1 FROM vision_who_card w WHERE w.belief_id = b.belief_id OR w.crop_ids && b.crop_ids)
  AND NOT EXISTS (SELECT 1 FROM vision_belief_check k WHERE k.crop_ids && b.crop_ids)
  AND NOT EXISTS (SELECT 1 FROM vision_ask_picture_verdict v WHERE v.verdict IN ('same', 'different') AND v.crop_id = ANY(b.crop_ids))
  AND EXISTS (SELECT 1 FROM unnest(b.crop_ids) AS u(crop_id) JOIN vision_crop_observation c USING (crop_id) WHERE {_HAS_PICTURE})
"""
# Everybody she named in a sitting so far, once per card.
_NAMED_SQL = """
SELECT true_label FROM vision_belief_check WHERE true_label IS NOT NULL
UNION ALL SELECT true_label FROM vision_who_card WHERE true_label IS NOT NULL
"""
_INSERT_WHO = """
INSERT INTO vision_who_card (card_id, sitting_id, belief_id, stream_id, why, nearest_label, best, crop_ids, seen_at, picked_at)
SELECT p.card_id, $3, b.belief_id, b.stream_id, CASE b.answer_kind WHEN 'familiar' THEN 'familiar' ELSE 'near_miss' END,
       b.clues->>'nearest', (b.clues->>'best')::real, b.crop_ids, b.started_at, now()
FROM unnest($1::text[], $2::text[]) AS p(belief_id, card_id) JOIN vision_visit_belief b USING (belief_id)
WHERE b.answer_kind IN ('unclear', 'familiar')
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
                                 model_version, seen_at, picked_at)
SELECT p.check_id, $6, 'body_join', j.individual_id, j.stream_id, 'body_join', j.person_label, true, j.crop_ids, '{BODY_RULE}', j.started_at, now()
FROM unnest($4::text[], $5::text[]) AS p(id, check_id) JOIN ({_JOINED}) j USING (id)
"""

# Both kinds of card as one list, for the page's own progress. The gate does not use it.
_CHECK_CARDS = "SELECT check_id AS id, sitting_id, picked_at, answered_at, verdict AS answer FROM vision_belief_check"
_ALL_CARDS = {False: f"({_CHECK_CARDS}) k",
              True: f"({_CHECK_CARDS} UNION ALL SELECT card_id, sitting_id, picked_at, answered_at, answer FROM vision_who_card) k"}
_OPEN_SQL = """
SELECT sitting_id FROM {cards} GROUP BY sitting_id HAVING bool_or(answer IS NULL)
ORDER BY max(picked_at) DESC LIMIT 1
"""
_PROGRESS_SQL = """
SELECT count(*) AS total, count(answer) AS answered,
       (array_agg(id ORDER BY answered_at DESC, id) FILTER (WHERE answer IS NOT NULL))[1] AS last_answered
FROM {cards} WHERE sitting_id = $1
"""
_CARDS_SQL = """
SELECT check_id, stream_id, said_label, seen_at, verdict IS NOT NULL AS answered FROM vision_belief_check
WHERE sitting_id = $1 ORDER BY check_id
"""
_WHO_CARDS_SQL = """
SELECT card_id AS check_id, stream_id, seen_at, answer IS NOT NULL AS answered FROM vision_who_card
WHERE sitting_id = $1 ORDER BY card_id
"""


def _pictures_sql(table: str, card_id: str, by: str) -> str:
    """The pictures of each card where ``by`` = $1. One picture is one crop: the close-up of the face and the whole figure together. They are
    spread evenly over the visit, because neighbours in time look the same. Copies of one picture are shown once."""
    return f"""
WITH shown AS (
  SELECT card_id, min(crop_id) AS crop_id, face, whole, min(observed_at) AS at, CASE WHEN face IS NULL THEN 1 ELSE 0 END AS kind
  FROM (SELECT k.{card_id} AS card_id, c.crop_id, c.observed_at, CASE WHEN c.face_thumb_ref LIKE 'thumb:%' THEN c.face_thumb_ref END AS face,
               CASE WHEN c.thumb_ref LIKE 'thumb:%' THEN c.thumb_ref END AS whole
        FROM {table} k CROSS JOIN LATERAL unnest(k.crop_ids) AS u(crop_id) JOIN vision_crop_observation c USING (crop_id)
        WHERE k.{by} = $1) p
  WHERE coalesce(face, whole) IS NOT NULL GROUP BY card_id, face, whole
), counted AS (
  SELECT *, row_number() OVER (PARTITION BY card_id, kind ORDER BY at, crop_id) - 1 AS n, count(*) OVER (PARTITION BY card_id, kind) AS total,
         count(*) FILTER (WHERE kind = 0) OVER (PARTITION BY card_id) AS faces, count(*) FILTER (WHERE kind = 1) OVER (PARTITION BY card_id) AS others
  FROM shown
), numbered AS (
  SELECT *, CASE kind WHEN 0 THEN greatest($2::int, $3::int - others) ELSE $3::int - least(faces, $2::int) END AS want FROM counted
)
SELECT card_id, crop_id, array_remove(ARRAY[face, whole], NULL) AS refs FROM numbered
WHERE n = 0 OR n * want / total <> (n - 1) * want / total ORDER BY card_id, kind, at, crop_id
"""


# A name left with nothing that points at it (a typo she took back) is not offered, as on the People page.
_KNOWN_PEOPLE_SQL = """
SELECT p.person_id, p.display_name AS name FROM person p
WHERE p.status = 'active' AND p.merged_into IS NULL AND p.role NOT IN ('self', 'animal') AND (p.person_id NOT LIKE 'person-%'
    OR EXISTS (SELECT 1 FROM person_link l WHERE l.person_id = p.person_id AND l.revoked_at IS NULL)
    OR EXISTS (SELECT 1 FROM person_fact f WHERE f.person_id = p.person_id AND f.removed_at IS NULL)
    OR EXISTS (SELECT 1 FROM person m WHERE m.merged_into = p.person_id) OR {said})
ORDER BY lower(p.display_name), p.person_id
"""
_EVERYBODY_SQL = "SELECT person_id, display_name, role, status, merged_into FROM person WHERE status <> 'met'"  # 'met': opened by Orion, no camera name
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


class PictureAnswer(Who):
    crop_id: str = Field(max_length=200)
    kind: Literal["said", "known", "other", "stranger", "unsure"]        # said: the name on the card


class AnswerBody(BaseModel):
    verdict: Literal["right", "wrong", "unsure", "who", "mixed"]        # who: on a "Who is this?" card only
    who: Optional[Who] = None
    pictures: list[PictureAnswer] = Field(default_factory=list, max_length=PICTURES)
    again: bool = False         # "Look again": she knows the card has an answer, and means to give another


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


def pick_who(rows: Iterable[Mapping[str, Any]], rng: random.Random, named: Iterable[str] = ()) -> list[str]:
    """Ids. The cameras take turns, and within a camera the visit whose nearest person she named least so far goes first: the gate wants
    many people. ``named``: the names she gave in sittings, one per card."""
    rows = list(rows)
    rng.shuffle(rows)
    times: Counter = Counter(map(person_key, named))
    queues: dict[str, list] = {}
    for r in rows:
        queues.setdefault(r["stream_id"], []).append((r["id"], person_key(r["nearest"] or "")))
    out: list[str] = []
    while any(queues.values()) and len(out) < WHO_CARDS:
        for q in queues.values():
            if q and len(out) < WHO_CARDS:
                visit = min(q, key=lambda x: times[x[1]])
                q.remove(visit)
                times[visit[1]] += 1
                out.append(visit[0])
    return out


def _fail(exc: BaseException) -> None:
    if _NoAccess is not None and isinstance(exc, _NoAccess):
        logger.warning("sitting_no_access error=%s", exc)
        raise HTTPException(status_code=503, detail="sitting_no_access") from exc
    if isinstance(exc, asyncio.TimeoutError):       # on the Hub's Python 3.10 this is not the TimeoutError that ask_routes knows
        logger.warning("sitting_store_timeout")
        raise HTTPException(status_code=503, detail="ask_store_unavailable") from exc
    ask_routes._raise_store_http(exc)


def _when(at: datetime) -> str:
    local = at.astimezone(LOCAL_TZ)
    return f"{local:%A} {local.day} {local:%B}, {local.hour % 12 or 12}:{local:%M %p}"


async def _checks(conn: Any, kept: Mapping[str, str]) -> list[dict[str, Any]]:
    """The rows orion-sql-writer asks the same gate about: every finished sitting, the running model only."""
    rows = await conn.fetch(CHECKS_SQL.replace(":model", "$1"), FACE_RULE)
    return under_kept_names(map(dict, rows), kept)


def gate_state(checks: Sequence[Mapping[str, Any]], waiting: Optional[Sequence[Mapping[str, Any]]] = None) -> dict[str, Any]:
    """How far the clue with the most checks is, over all cameras. A wrong one stays for as long as the rule runs, so past
    ``allowed`` more checks open nothing. ``waiting``: the visits she could check. With it, ``could`` is where the count ends if every
    one of them is right, so the page can say when that is still too few. None while a sitting is open: its cards are not in it."""
    clue = max(Counter(r["clue"] for r in checks).items(), key=lambda x: x[1], default=("face", 0))[0]      # a new rule starts from zero
    mine = _capped(r for r in checks if r["clue"] == clue)
    could = {}
    if waiting is not None:
        most = _capped([*mine, *({"verdict": "right", "said_label": r["person_label"]} for r in waiting if r["top_clue"] == clue)])
        could = {"could": len(most), "could_people": len({person_key(r["said_label"]) for r in most}), "people_needed": PEOPLE}
    return {**could, "clue": CLUES.get(clue, clue), "checked": len(mine), "needed": CHECKED, "wrong": sum(r["verdict"] == "wrong" for r in mine), "allowed": WRONG,
            "passed": any(g.passed for g in gate(checks).values())}


async def _kept(conn: Any) -> dict[str, str]:
    return kept_names(tuple(r) for r in await conn.fetch(PEOPLE_SQL))


def whole_days(times: Sequence[datetime], now: datetime) -> tuple[datetime, datetime]:
    """From the start of the first local day to the end of the last one, and never into a visit that may still be going on."""
    first, last = min(times).astimezone(LOCAL_TZ).date(), max(times).astimezone(LOCAL_TZ).date()
    midnight = lambda day: datetime.combine(day, time(), LOCAL_TZ)  # noqa: E731
    return midnight(first), min(midnight(last + timedelta(days=1)) - timedelta(microseconds=1), now - timedelta(minutes=30))


async def _pick(conn: Any) -> tuple[list[str], list[str], tuple[datetime, datetime], list[dict[str, Any]]]:
    """Beliefs, body joins, the days the body joins were taken from, and every visit the beliefs were picked from."""
    rng = random.SystemRandom()
    kept = await _kept(conn)
    rows = under_kept_names(map(dict, await conn.fetch(_BELIEFS_SQL)), kept, "person_label")
    beliefs = pick_beliefs(rows, rng, await _checks(conn, kept))
    picked = set(beliefs)
    days = [r["started_at"] for r in rows if r["id"] in picked]
    now = datetime.now(timezone.utc)
    span = whole_days(days, now) if days else (now - BODY_JOIN_DAYS, now)
    joined = await conn.fetch(f"SELECT id FROM ({_JOINED}) j", PEOPLE_KINDS, *span, timeout=PICK_TIMEOUT_SEC)
    return beliefs, pick_joined(joined, rng), span, rows


async def _pick_who(conn: Any) -> list[str]:
    kept = await _kept(conn)
    rows = [dict(r, nearest=r["nearest"] or "") for r in await conn.fetch(_WHO_SQL)]
    named = [kept.get(person_key(r[0]), r[0]) for r in await conn.fetch(_NAMED_SQL)]
    return pick_who(under_kept_names(rows, kept, "nearest"), random.SystemRandom(), named)


async def _known_people(conn: Any, new: bool) -> list[dict[str, Any]]:
    return [dict(r) for r in await conn.fetch(_KNOWN_PEOPLE_SQL.format(said=said_in_a_sitting(new)))]


async def _progress(conn: Any, sitting_id: str, new: bool) -> dict[str, Any]:
    r = await conn.fetchrow(_PROGRESS_SQL.format(cards=_ALL_CARDS[new]), sitting_id)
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
        return await asyncio.wait_for(_state(pool), PICK_TIMEOUT_SEC)       # all of it: the Hub home waits for this number
    except Exception as exc:
        _fail(exc)


async def _state(pool: Any) -> dict[str, Any]:
    async with pool.acquire() as conn:
        new = await picture_answers_ready(conn)
        current = await conn.fetchval(_OPEN_SQL.format(cards=_ALL_CARDS[new]))
        if current:
            return {"ok": True, "open": await _progress(conn, current, new), "gate": gate_state(await _checks(conn, await _kept(conn)))}
        beliefs, joined, _, waiting = await _pick(conn)
        who = {"who": len(await _pick_who(conn))} if new else {}        # "up to": one of them can be on a card of the other kind
        last = await conn.fetchval(f"SELECT sitting_id FROM {_ALL_CARDS[new]} ORDER BY picked_at DESC LIMIT 1")
        # With nothing to check, this tells "all checked" from "nobody has looked at the cameras for days".
        looked = await conn.fetchval("SELECT max(decided_at) FROM vision_visit_belief")
        state = gate_state(await _checks(conn, await _kept(conn)), waiting)      # none left to check is not the same as passed
    return {"ok": True, "open": None, "ready": len(beliefs) + len(joined), "named_visits": len(beliefs), "goal": CHECKED,
            "last_sitting": last, "last_looked": _when(looked) if looked else None, "gate": state, **who}


@router.post("/api/sitting/start")
async def start_sitting(request: Request, body: Optional[StartBody] = None) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                # Two tabs, or a double tap: the second one waits and finds the first one's sitting.
                await conn.execute("SELECT pg_advisory_xact_lock(hashtext('vision_belief_sitting'))")
                new = await picture_answers_ready(conn)
                if not new:
                    logger.warning("sitting_without_picture_answers: apply manual_migration_sitting_pictures_v1.sql and its orion_hub grants")
                sitting_id = (body.sitting_id if body else "") or await conn.fetchval(_OPEN_SQL.format(cards=_ALL_CARDS[new]))
                if sitting_id is None:
                    beliefs, joined, span, _ = await _pick(conn)
                    sitting_id = uuid.uuid4().hex
                    ids = lambda picked: [uuid.uuid4().hex for _ in picked]  # noqa: E731
                    await conn.execute(_INSERT_BELIEFS, beliefs, ids(beliefs), sitting_id)
                    await conn.execute(_INSERT_JOINED, PEOPLE_KINDS, *span, joined, ids(joined), sitting_id)
                    who = await _pick_who(conn) if new else []      # after the checks are written: no visit is on two cards
                    if who:
                        await conn.execute(_INSERT_WHO, who, ids(who), sitting_id)
                    if not beliefs and not joined and not who:
                        raise HTTPException(status_code=409, detail="nothing_to_check")
                    logger.info("sitting_started sitting_id=%s beliefs=%d body_joins=%d who=%d", sitting_id, len(beliefs), len(joined), len(who))
            pictures = await _pictures(conn, sitting_id, "vision_belief_check", "check_id", "sitting_id")
            cards = [{"check_id": r["check_id"], "camera": camera_words(r["stream_id"]), "when": _when(r["seen_at"]),
                      "name": r["said_label"], "pictures": pictures.get(r["check_id"], []), "answered": r["answered"]}
                     for r in await conn.fetch(_CARDS_SQL, sitting_id)]
            if new:                                                 # after all the others
                pictures = await _pictures(conn, sitting_id, "vision_who_card", "card_id", "sitting_id")
                cards += [{"check_id": r["check_id"], "who": True, "camera": camera_words(r["stream_id"]), "when": _when(r["seen_at"]),
                           "pictures": pictures.get(r["check_id"], []), "answered": r["answered"]}
                          for r in await conn.fetch(_WHO_CARDS_SQL, sitting_id)]
            people = await _known_people(conn, new)
            progress = await _progress(conn, sitting_id, new)
            if not cards:
                raise HTTPException(status_code=404, detail="sitting_not_found")
    except HTTPException:
        raise
    except Exception as exc:
        _fail(exc)
    return {"ok": True, **progress, "cards": cards, "people": people, "by_picture": new}


async def _pictures(conn: Any, key: str, table: str, card_id: str, by: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in await conn.fetch(_pictures_sql(table, card_id, by), key, FACES, PICTURES):
        out.setdefault(r["card_id"], []).append({"crop_id": r["crop_id"], "refs": r["refs"]})
    return out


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


async def _who_it_was(conn: Any, who: Optional[Who], new: bool) -> tuple[str, Optional[str], Optional[str]]:
    """(person id, her answer, what Orion may read of it). The last is empty for a name the check for GitHub would not know in full: that
    check is asked about the text Orion would read and the rows it really loads, not about what she typed."""
    if who is None:
        raise HTTPException(status_code=422, detail="who_missing")
    if who.kind == "stranger":
        return "", None, None
    if who.kind == "other":
        typed = ask_routes.clean_name(who.name)
        if not typed:
            raise HTTPException(status_code=422, detail="name_empty")
        person_id, name = await _typed(conn, typed)
    else:
        known = {r["person_id"]: r["name"] for r in await _known_people(conn, new)}
        if who.person_id not in known:
            raise HTTPException(status_code=422, detail="person_not_known")
        person_id, name = who.person_id, known[who.person_id]
    people = name_hashes([r["text"] for r in await conn.fetch(PERSON_NAMES_SQL)])
    return person_id, name, name if wholly_known(name, people) else None


async def _is_said(conn: Any, said: str, person_id: str, name: Optional[str]) -> bool:
    if name is None:
        return False
    return person_id in {r[0] for r in await conn.fetch(_PERSON_OF_NAME_SQL, said)} or name.casefold() == said.strip().casefold()


async def _picture_answers(conn: Any, body: AnswerBody, shown: Iterable[str], said: str = "") -> tuple[dict[str, tuple], list[tuple]]:
    """(crop id -> (answer, name) as it is saved, (name, what Orion may read of it) of every picture but "can't tell").
    ``shown``: the pictures on the card. Each needs one answer, and nothing else may have one."""
    order = {crop_id: n for n, crop_id in enumerate(shown)}
    shown, given = set(order), [p.crop_id for p in body.pictures]
    if len(given) != len(set(given)) or not set(given) <= shown:
        raise HTTPException(status_code=422, detail="picture_not_on_this_card")
    if not shown or set(given) != shown:
        raise HTTPException(status_code=422, detail="every_picture_needs_an_answer")
    saved: dict[str, tuple] = {}
    names: list[tuple] = []
    for p in sorted(body.pictures, key=lambda p: order[p.crop_id]):
        if p.kind == "unsure":
            saved[p.crop_id] = ("unsure", None)
            continue
        if p.kind == "said" and not said:
            raise HTTPException(status_code=422, detail="no_name_was_said")
        person_id, name, told = ("", said, said) if p.kind == "said" else await _who_it_was(conn, p, True)
        if said and await _is_said(conn, said, person_id, name):
            name = told = said              # one spelling, so that no reader takes them for somebody else
        saved[p.crop_id] = ("named", name) if name else ("stranger", None)
        names.append((name, told))
    return saved, names


async def _check_answer(conn: Any, body: AnswerBody, said: str, shown: Iterable[str], new: bool) -> tuple:
    """(verdict, her answer, what Orion may read of it, pictures) of a card with a name on it."""
    if body.verdict == "right":
        return "right", said, None, {}
    if body.verdict == "unsure":
        return "unsure", None, None, {}
    if body.verdict == "wrong":
        person_id, name, told = await _who_it_was(conn, body.who, new)
        if await _is_said(conn, said, person_id, name):
            raise HTTPException(status_code=422, detail="that_is_who_orion_said")
        return "wrong", name, told, {}
    if body.verdict != "mixed":
        raise HTTPException(status_code=422, detail="this_card_has_a_name")
    pictures, names = await _picture_answers(conn, body, shown, said)
    if not names:                           # "can't tell" on every picture is "can't tell"
        return "unsure", None, None, {}
    # "Wrong" goes to Orion as a correction, so it needs a picture-by-picture no. One she cannot tell could still be the one Orion said.
    if len(names) < len(pictures) or any(name == said for name, _ in names):
        return "unsure", None, None, pictures
    label, told = names[0] if len(set(names)) == 1 else (None, None)
    return "wrong", label, told, pictures


async def _who_answer(conn: Any, body: AnswerBody, shown: Iterable[str]) -> tuple:
    """(answer, name, pictures, what Orion is told) of a "Who is this?" card."""
    if body.verdict == "unsure":
        return "unsure", None, {}, None
    if body.verdict == "who":
        _, name, told = await _who_it_was(conn, body.who, True)
        return "named" if name else "stranger", name, {}, _told([(name, told)], True)
    if body.verdict != "mixed":
        raise HTTPException(status_code=422, detail="no_name_was_said")
    pictures, names = await _picture_answers(conn, body, shown)
    return ("mixed", None, pictures, _told(names, len(names) == len(pictures))) if names else ("unsure", None, {}, None)


def _told(names: Sequence[tuple], every_picture: bool) -> tuple[str, list[str], bool]:
    """(answer, names, other_people) of a ``vision_who_told`` row, from the (name, what Orion may read of it) pairs. ``every_picture``: she could
    tell all of them. A name Orion may not read only makes ``other_people`` true."""
    people = {name and (name_key(name) or name): told for name, told in names}
    readable = [told for told in people.values() if told]
    alone = every_picture and len(people) == 1
    return ("mixed" if not alone else "named" if names[0][0] else "stranger"), readable, len(readable) < len(people)


async def _save_pictures(conn: Any, card_id: str, pictures: Mapping[str, tuple]) -> bool:
    """The answers per picture of one card, all of them at once. True when that changed something. Her old ones are deleted: a row left
    behind would go on teaching a face after she took it back."""
    old = {r["crop_id"]: (r["answer"], r["true_label"])
           for r in await conn.fetch("SELECT crop_id, answer, true_label FROM vision_picture_answer WHERE card_id = $1", card_id)}
    if old == pictures:
        return False
    await conn.execute("DELETE FROM vision_picture_answer WHERE card_id = $1", card_id)
    await conn.executemany("INSERT INTO vision_picture_answer (card_id, crop_id, answer, true_label, answered_at) VALUES ($1, $2, $3, $4, now())",
                           [(card_id, crop_id, answer, name) for crop_id, (answer, name) in pictures.items()])
    return True


def _not_over_another(before: Optional[str], body: Optional[AnswerBody]) -> None:
    """These answers decide whether a camera may say a name. So a different one is refused on a card that has one already (a double tap, an
    old tab, the phone and the laptop at once): it needs an undo first. In the caller's transaction, so nothing of it is kept."""
    if body and before is not None:
        raise HTTPException(status_code=409, detail="already_answered")


async def _save_check(conn: Any, k: Mapping[str, Any], check_id: str, body: Optional[AnswerBody], new: bool) -> Optional[str]:
    if new and k["verdict"] == "unsure" and (body or await _looked_again(conn, check_id)):
        return await _save_again(conn, k["said_label"], check_id, body)
    shown: Iterable[str] = ()
    if body and body.verdict == "mixed":
        if not new:
            raise HTTPException(status_code=503, detail="ask_schema_missing")
        shown = [p["crop_id"] for p in (await _pictures(conn, check_id, "vision_belief_check", "check_id", "check_id")).get(check_id, [])]
    verdict, label, told, pictures = await _check_answer(conn, body, k["said_label"], shown, new) if body else (None, None, None, {})
    changed = (verdict, label) != (k["verdict"], k["true_label"])
    if (new and await _save_pictures(conn, check_id, pictures)) or changed:
        _not_over_another(k["verdict"], body)
        await conn.execute(
            "UPDATE vision_belief_check SET verdict = $2::text, true_label = $3, "
            "answered_at = CASE WHEN $2::text IS NULL THEN NULL ELSE now() END WHERE check_id = $1",
            check_id, verdict, label)
    if changed:
        await _correct(conn, check_id, verdict == "wrong", told)
    return verdict


async def _correct(conn: Any, check_id: str, wrong: bool, told: Optional[str]) -> None:
    """What Orion reads about this card from now on: that the name was wrong, or nothing."""
    await conn.execute("UPDATE vision_name_correction SET withdrawn_at = now() WHERE check_id = $1 AND withdrawn_at IS NULL", check_id)
    if wrong:
        await conn.execute(
            "INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, true_label, "
            "was_told, seen_at, corrected_at) SELECT $2, check_id, stream_id, said_label, $3, was_told, seen_at, now() "
            "FROM vision_belief_check WHERE check_id = $1", check_id, uuid.uuid4().hex, told)


async def _looked_again(conn: Any, check_id: str) -> bool:
    """Were its pictures answered after the card? In one go, both have the time of that one transaction."""
    return await conn.fetchval("SELECT EXISTS (SELECT 1 FROM vision_picture_answer a JOIN vision_belief_check k ON k.check_id = a.card_id "
                               "WHERE k.check_id = $1 AND a.answered_at > k.answered_at)", check_id)


async def _save_again(conn: Any, said: str, check_id: str, body: Optional[AnswerBody]) -> str:
    """A new answer to a card that says "can't tell" (see "Looking again" above), or None to take that one back. The card's own row is
    not written, so no count and no gate can change."""
    wrong, told, pictures = False, None, {}
    if body and body.verdict != "unsure":
        shown = [p["crop_id"] for p in (await _pictures(conn, check_id, "vision_belief_check", "check_id", "check_id")).get(check_id, [])]
        if not shown:
            raise HTTPException(status_code=422, detail="every_picture_needs_an_answer")
        verdict, label, told, pictures = await _check_answer(conn, body, said, shown, True)
        wrong = verdict == "wrong"
        if verdict in ("right", "wrong") and not pictures:       # one answer for the whole card
            pictures = dict.fromkeys(shown, ("named", label) if label else ("stranger", None))
    if await _save_pictures(conn, check_id, pictures):
        if not (body and body.again):
            _not_over_another("unsure", body)
        await _correct(conn, check_id, wrong, told)
    return "unsure"


async def _save_who(conn: Any, k: Mapping[str, Any], card_id: str, body: Optional[AnswerBody]) -> Optional[str]:
    shown = ()
    if body and body.verdict == "mixed":
        shown = [p["crop_id"] for p in (await _pictures(conn, card_id, "vision_who_card", "card_id", "card_id")).get(card_id, [])]
    answer, label, pictures, told = await _who_answer(conn, body, shown) if body else (None, None, {}, None)
    if await _save_pictures(conn, card_id, pictures) or (answer, label) != (k["answer"], k["true_label"]):
        if not (body and body.again):
            _not_over_another(k["answer"], body)
        await conn.execute("UPDATE vision_who_card SET answer = $2::text, true_label = $3, "
                           "answered_at = CASE WHEN $2::text IS NULL THEN NULL ELSE now() END WHERE card_id = $1", card_id, answer, label)
        await _tell(conn, card_id, told)
    return answer


async def _tell(conn: Any, card_id: str, told: Optional[tuple]) -> None:
    """What Orion reads about this card from now on, or nothing. An answer that tells the same as before leaves the row alone: to take it
    back and say it again would be two moments of nothing."""
    live = await conn.fetchrow("SELECT answer, names, other_people FROM vision_who_told WHERE card_id = $1 AND withdrawn_at IS NULL", card_id)
    if told == (tuple(live) if live else None):
        return
    await conn.execute("UPDATE vision_who_told SET withdrawn_at = now() WHERE card_id = $1 AND withdrawn_at IS NULL", card_id)
    if told:
        await conn.execute("INSERT INTO vision_who_told (told_id, card_id, belief_id, stream_id, seen_at, answer, names, other_people, told_at) "
                           "SELECT $2, card_id, belief_id, stream_id, seen_at, $3, $4, $5, now() FROM vision_who_card WHERE card_id = $1",
                           card_id, uuid.uuid4().hex, *told)


async def _save(request: Request, check_id: str, body: Optional[AnswerBody]) -> dict[str, Any]:
    """Her answer on one card of either kind, or None to take it back. The same answer twice changes nothing; another one is refused."""
    pool = ask_routes._pool(request)
    before = None
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                new = await picture_answers_ready(conn)
                k = await conn.fetchrow("SELECT sitting_id, said_label, verdict, true_label FROM vision_belief_check "
                                        "WHERE check_id = $1 FOR UPDATE", check_id)
                who = await conn.fetchrow("SELECT sitting_id, answer, true_label FROM vision_who_card WHERE card_id = $1 FOR UPDATE",
                                          check_id) if new and k is None else None
                if k is None and who is None:
                    raise HTTPException(status_code=404, detail="check_not_found")
                before = k["verdict"] if k else who["answer"]
                if body and body.again and before is None:      # undone elsewhere: now it would count, though she has seen the counts
                    raise HTTPException(status_code=409, detail="card_is_open_again")
                verdict = await _save_check(conn, k, check_id, body, new) if k else await _save_who(conn, who, check_id, body)
                sitting_id = (k or who)["sitting_id"]
                progress = await _progress(conn, sitting_id, new)
                people = await _known_people(conn, new)     # a typed name is in the list from the next card on
                # Which cards, not how many: the page sees that another device answered one and took one back.
                ids = await conn.fetchval(f"SELECT array_agg(id) FILTER (WHERE answer IS NOT NULL) FROM {_ALL_CARDS[new]} "
                                          "WHERE sitting_id = $1", sitting_id)
    except HTTPException as exc:
        # Orion reads this log: an answer that tried to replace another one leaves a line too. Never a name.
        logger.info("sitting_answer_refused check_id=%s before=%s asked=%s again=%s reason=%s", check_id if exc.status_code != 404 else "unknown",
                    before, body.verdict if body else "undo", bool(body and body.again), exc.detail)
        raise
    except Exception as exc:
        _fail(exc)
    logger.info("sitting_answer check_id=%s before=%s verdict=%s answered=%d total=%d", check_id, before, verdict, progress["answered"], progress["total"])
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
            new = await picture_answers_ready(conn)
            progress = await _progress(conn, sitting_id, new)
            if not progress["total"]:
                raise HTTPException(status_code=404, detail="sitting_not_found")
            if progress["answered"] < progress["total"]:
                raise HTTPException(status_code=409, detail="sitting_not_finished")
            mine = await conn.fetch("SELECT source, clue, stream_id, verdict FROM vision_belief_check WHERE sitting_id = $1", sitting_id)
            gates = gate(await _checks(conn, await _kept(conn)))
            more: dict[str, Any] = {}
            if new:
                who = Counter(r["answer"] for r in await conn.fetch("SELECT answer FROM vision_who_card WHERE sitting_id = $1", sitting_id))
                # "Can't tell" on the whole card. One where she named pictures has its answers already, and one without pictures can have none.
                seen = {i for t, c in (("vision_belief_check", "check_id"), ("vision_who_card", "card_id"))
                        for i in await _pictures(conn, sitting_id, t, c, "sitting_id")}
                again = await conn.fetch(f"SELECT id FROM {_ALL_CARDS[True]} WHERE sitting_id = $1 AND answer = 'unsure' "
                                         "AND NOT EXISTS (SELECT 1 FROM vision_picture_answer a WHERE a.card_id = k.id) ORDER BY id", sitting_id)
                more = {"who": {a: who[a] for a in ("named", "stranger", "mixed", "unsure")}, "look_again": [r["id"] for r in again if r["id"] in seen]}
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
            "today": [row(*k) for k in sorted(counts) if k[0] == BODY_JOIN], **more}
