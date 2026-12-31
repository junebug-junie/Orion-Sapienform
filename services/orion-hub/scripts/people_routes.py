"""People Orion knows: one card per person, and Juniper's corrections (2026-10-22).

Spec: docs/superpowers/specs/2026-10-22-people-one-record-design.md section 5.

Reads the person record that orion-sql-writer keeps (``person``, ``person_link``,
``person_fact``; app/person_record.py) and lets Juniper correct it:

- ``GET  /api/people``: everyone except Orion, most-seen first, with camera days,
  a picture, facts in her words, and the open question about them (if any).
- ``POST /api/people/{person_id}/facts``: add what she knows (voice ``hub_edit``).
- ``POST /api/people/{person_id}/facts/{fact_id}/remove``: a fact stops counting
  (``removed_at``; never deleted). That category is not asked again.
- ``POST /api/people/{person_id}/same-as``: ``{"into": <person_id>}`` says this name
  is the same person as another (a first name and a full name, a nickname). The
  name is kept as "also called", its facts move over, its open question closes,
  and orion-sql-writer moves its camera links on its next tick. ``{"into": null}``
  undoes it, and the facts that moved with the name go back with it. What she says is kept in
  ``person_join``; who is one with whom is worked out from that and from what Orion said
  (orion/someone/groups.py). Orion's "these are two people" always wins: such a join is refused
  with Orion's reason (409), and one of hers that Orion took apart is on both cards
  (``orion_says_two``), with the reason and the facts that went back.
- ``POST /api/people/{person_id}/status``: ``not_a_person`` for names like a
  delivery company or two people named together. Orion stops asking about them
  and their open question closes; ``active`` undoes it.

Camera links are changed where they come from (renaming on a camera card), not
here: an unlink here would be undone by the next tick that reads the same name.

An animal (role ``animal``, 2026-12-17) is on the same list. It has no camera links: its days and
picture come only from walkway stories where Juniper's latest answer names it (``_ANIMAL_SIGHTINGS_SQL``).
Each person carries the categories their card may hold; any other is refused (``category_not_for_them``).

Same asyncpg pool as the ask card (``app.state.memory_pg_pool``); every DB call is
awaited. Text from the database is rendered by static/js/people.js with
textContent only.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from orion.person_model.facts import SOURCE_KIND_PERSON_FACT, VOICE_HUB_EDIT, categories_for, category_keys
from orion.person_model.pictures import confirmed_pictures_sql, newest_distinct
from orion.person_model.resolve import PERSONS_SQL, ROADS_SQL, People
from orion.someone import groups
from orion.someone.joins import two_people

from scripts import ask_routes

logger = logging.getLogger("orion-hub.people")

router = APIRouter(tags=["people"])

MAX_FACT_CHARS = ask_routes.MAX_ANSWER_CHARS
MAX_PEOPLE = 200
LOCAL_TZ = ZoneInfo("America/Denver")  # a "day" a sighting is counted on is a local day

# She named this person herself in a sitting (sitting_routes.py), and did not take it back.
SAID_IN_A_SITTING = ("EXISTS (SELECT 1 FROM vision_name_correction n WHERE n.withdrawn_at IS NULL "
                     "AND lower(btrim(n.true_label)) = lower(btrim(p.display_name)))")
# The same, said on one picture or on a "Who is this?" card.
_SAID_ON_A_PICTURE = "".join(f" OR EXISTS (SELECT 1 FROM {t} n WHERE lower(btrim(n.true_label)) = lower(btrim(p.display_name)))"
                             for t in ("vision_who_card", "vision_picture_answer"))
_PICTURE_ANSWERS_READY_SQL = """
SELECT bool_and(coalesce(has_table_privilege(to_regclass(t), p), false))
FROM (VALUES ('vision_who_card', 'SELECT'), ('vision_who_card', 'INSERT'), ('vision_who_card', 'UPDATE'),
             ('vision_picture_answer', 'SELECT'), ('vision_picture_answer', 'INSERT'), ('vision_picture_answer', 'DELETE'),
             ('vision_who_told', 'SELECT'), ('vision_who_told', 'INSERT'), ('vision_who_told', 'UPDATE')) AS x(t, p)
"""


async def picture_answers_ready(conn: Any) -> bool:
    """Are the tables of manual_migration_sitting_pictures_v1.sql there, and may the Hub use them? Until then everything works as before."""
    return bool(await conn.fetchval(_PICTURE_ANSWERS_READY_SQL))


def said_in_a_sitting(on_pictures: bool) -> str:
    return f"({SAID_IN_A_SITTING}{_SAID_ON_A_PICTURE if on_pictures else ''})"


_LIST_SQL = """
SELECT p.person_id, p.display_name, p.role, p.status,
       count(*) FILTER (WHERE l.source_kind = 'vision_individual') AS clusters,
       count(*) FILTER (WHERE l.source_kind = 'vision_belonging') AS belongings,
       coalesce(sum(i.distinct_days) FILTER (WHERE l.source_kind = 'vision_individual'), 0) AS days,
       max(i.last_seen_at) FILTER (WHERE l.source_kind = 'vision_individual') AS last_seen_at
FROM person p
LEFT JOIN person_link l ON l.person_id = p.person_id AND l.revoked_at IS NULL
LEFT JOIN vision_individual i ON i.individual_id = l.source_ref
WHERE p.role <> 'self' AND p.merged_into IS NULL AND p.status <> 'met'  -- 'met': opened by Orion, no camera behind them
GROUP BY p.person_id
-- A name left with no link and nothing said about it (a corrected typo) is not shown.
HAVING p.role IN ('interlocutor', 'animal') OR count(l.link_id) > 0
    OR EXISTS (SELECT 1 FROM person_fact f JOIN person q ON q.person_id = f.person_id
               WHERE p.person_id IN (q.person_id, q.merged_into) AND f.removed_at IS NULL)
    OR {said}
ORDER BY (p.status = 'active') DESC, days DESC, lower(p.display_name), p.person_id
LIMIT $1
"""

# The newest picture she herself tied to each person (orion/person_model/pictures.py):
# a camera cluster can hold more than one person, so its own pictures are not used.
_THUMB_SQL = confirmed_pictures_sql("$1::text[]")

# Names she said are the same person as someone shown ("Also called ..."). 'met': somebody Orion opened and joined to them, by the name
# Orion was told, or a road to them.
_ALIASES_SQL = """
SELECT p.merged_into, p.person_id, p.status = 'met' AS by_orion,
  coalesce(nullif(btrim(p.display_name), ''), nullif(btrim(p.said_name), ''),
    (SELECT min(l.source_ref) FROM person_link l WHERE l.person_id = p.person_id AND l.revoked_at IS NULL), 'somebody with no name') AS name
FROM person p WHERE p.merged_into = ANY($1::text[]) ORDER BY lower(p.display_name), p.person_id
"""

# Both tables of manual_migration_orion_someone_v1.sql, and may the Hub read them?
_JOINS_READY_SQL = """
SELECT bool_and(coalesce(has_table_privilege(to_regclass(t)::oid, 'SELECT'), false)) FROM (VALUES ('person_join'), ('orion_someone_event')) x(t)
"""
_APART_SQL = """
SELECT event_id, person_id, action, other_person_id, road_ref, refused, because, stored_at FROM orion_someone_event
WHERE action = 'apart' AND refused IS NULL ORDER BY stored_at, event_id
"""
_SAY_SQL = "INSERT INTO person_join (join_id, person_id, other_person_id, same, said_by, moved_facts) VALUES ($1, $2, $3, $4, $5, $6::text[])"

_FACTS_SQL = """
SELECT f.fact_id, coalesce(p.merged_into, p.person_id) AS person_id, f.category, f.value_text, f.voice, f.created_at
FROM person_fact f JOIN person p ON p.person_id = f.person_id
WHERE coalesce(p.merged_into, p.person_id) = ANY($1::text[]) AND f.removed_at IS NULL
ORDER BY 2, f.created_at, f.fact_id
"""

_OPEN_ASK_SQL = """
SELECT ask_id, question, split_part(source_ref, '|', 1) AS person_id FROM orion_ask
WHERE source_kind = $2 AND status = 'open' AND (expires_at IS NULL OR expires_at > now())
  AND split_part(source_ref, '|', 1) = ANY($1::text[])
"""


# Walkway stories where her latest answer about one walker or companion is this animal's name
# (or an earlier name joined to it). Never a cluster match: a camera cluster mixes dogs. The answer
# must be about an animal's cluster (or one since deleted): a person, or a bicycle with its rider's
# name, can share the name. The kinds are walkway_rollup.LIVING_KINDS without "person".
_ANIMAL_SIGHTINGS_SQL = """
WITH said AS (
  SELECT DISTINCT ON (a.answer_detail->>'story_id', a.source_ref)
         a.answer_detail->>'story_id' AS story_id, a.answer_detail->>'action' AS action,
         a.answer_detail->>'name' AS name, a.image_ref, a.source_ref AS individual_id
  FROM orion_ask a
  WHERE a.status = 'answered' AND a.answer_detail->>'via' = 'motion_story'
    AND a.answer_detail->>'story_id' IS NOT NULL
  ORDER BY a.answer_detail->>'story_id', a.source_ref, a.answered_at DESC, a.created_at DESC, a.ask_id DESC
)
SELECT coalesce(p.merged_into, p.person_id) AS person_id, s.started_at, said.image_ref
FROM said JOIN vision_motion_story s ON s.story_id = said.story_id
JOIN person p ON p.role = 'animal' AND lower(btrim(p.display_name)) = lower(btrim(said.name))
LEFT JOIN vision_individual i ON i.individual_id = said.individual_id
WHERE said.action IN ('name', 'confirm', 'someone_else')
  AND (i.kind IS NULL OR i.kind IN ('dog', 'cat', 'bird', 'horse', 'animal'))
  AND coalesce(p.merged_into, p.person_id) = ANY($1::text[])
ORDER BY s.started_at DESC, s.story_id
"""


class FactBody(BaseModel):
    category: str = Field(min_length=1, max_length=64)
    value: str = Field(min_length=1, max_length=MAX_FACT_CHARS)


class SameAsBody(BaseModel):
    # The person kept; null undoes an earlier "same person".
    into: Optional[str] = Field(default=None, max_length=200)


class StatusBody(BaseModel):
    status: Literal["active", "not_a_person"]


def category_label(key: str) -> str:
    return key.replace("_", " ").capitalize()


def _iso(value: Any) -> Optional[str]:
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()
    return value


@router.get("/api/people")
async def list_people(request: Request) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(_LIST_SQL.format(said=said_in_a_sitting(await picture_answers_ready(conn))), MAX_PEOPLE)
            ids = [r["person_id"] for r in rows]
            thumbs = {pid: refs[0] for pid, refs in newest_distinct(
                [(r["person_id"], r["image_ref"], r["at"]) for r in await conn.fetch(_THUMB_SQL, ids)], 1).items()}
            animals = [r["person_id"] for r in rows if r["role"] == "animal"]
            sightings = await conn.fetch(_ANIMAL_SIGHTINGS_SQL, animals) if animals else []
            fact_rows = await conn.fetch(_FACTS_SQL, ids)
            asks = {r["person_id"]: r for r in await conn.fetch(_OPEN_ASK_SQL, ids, SOURCE_KIND_PERSON_FACT)}
            aliases: dict[str, list] = {}
            for r in await conn.fetch(_ALIASES_SQL, ids):
                aliases.setdefault(r["merged_into"], []).append(
                    {"person_id": r["person_id"], "name": r["name"], **({"by_orion": True} if r["by_orion"] else {})})
            joins_read = bool(await conn.fetchval(_JOINS_READY_SQL))
            undone = await _undone_by_orion(conn) if joins_read else {}
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    seen: dict[str, dict[str, Any]] = {}      # newest first
    for s in sightings:
        one = seen.setdefault(s["person_id"], {"days": set(), "last": s["started_at"], "image": None})
        one["days"].add(s["started_at"].astimezone(LOCAL_TZ).date())
        one["image"] = one["image"] or s["image_ref"]
    facts: dict[str, list] = {}
    for f in fact_rows:
        facts.setdefault(f["person_id"], []).append({
            "fact_id": f["fact_id"], "category": f["category"], "label": category_label(f["category"]),
            "value": f["value_text"], "voice": f["voice"], "created_at": _iso(f["created_at"])})
    people = []
    for r in rows:
        pid = r["person_id"]
        ask = asks.get(pid)
        sighted = seen.get(pid) if r["role"] == "animal" else None
        people.append({
            "person_id": pid, "name": r["display_name"], "role": r["role"], "status": r["status"],
            "clusters": int(r["clusters"]), "belongings": int(r["belongings"]), "days": len(sighted["days"]) if sighted else int(r["days"]),
            "last_seen_at": _iso(sighted["last"] if sighted else r["last_seen_at"]),
            "image_ref": sighted["image"] if sighted else thumbs.get(pid),
            "categories": [{"key": k, "label": category_label(k)} for k in categories_for(r["role"])],
            "facts": facts.get(pid, []), "also_called": aliases.get(pid, []),
            "open_question": {"ask_id": ask["ask_id"], "question": ask["question"]} if ask else None,
            "orion_says_two": undone.get(pid, []),
        })
    # joins_read false: whether Orion took a join of hers apart could not be looked up. It is not "no".
    return {"ok": True, "people": people, "joins_read": joins_read}


async def _people(conn: Any) -> People:
    return People([dict(r) for r in await conn.fetch(PERSONS_SQL)], [dict(r) for r in await conn.fetch(ROADS_SQL)])


async def _undone_by_orion(conn: Any) -> dict[str, list[dict[str, Any]]]:
    """Joins of hers that Orion's "these are two people" took apart, for the cards of both."""
    lost = groups.standing([dict(r) for r in await conn.fetch(groups.SAYINGS_SQL)]).lost
    if not lost:
        return {}
    people, out = await _people(conn), {}
    for join, by in lost.values():
        one, other = people.kept(join["a"]), people.kept(join["b"])
        if one is None or other is None or one == other:
            continue
        facts = await conn.fetch("SELECT category, value_text FROM person_fact WHERE fact_id = ANY($1::text[]) AND removed_at IS NULL "
                                 "ORDER BY created_at, fact_id", list(join["facts"] or ()))
        note = {"person_id": join["a"], "name": people.name(join["a"]) or "somebody with no name", "other": people.name(join["b"]) or "somebody with no name",
                "because": by["because"], "at": _iso(by["at"]), "facts": [f"{category_label(f['category'])}: {f['value_text']}" for f in facts],
                "facts_known": join["said_by"] == groups.JUNIPER}
        for pid in (one, other):
            out.setdefault(pid, []).append(note)
    return out


async def _person_exists(conn: Any, person_id: str) -> None:
    if not await conn.fetchval("SELECT 1 FROM person WHERE person_id = $1 AND role <> 'self'", person_id):
        raise HTTPException(status_code=404, detail="person_not_found")


@router.post("/api/people/{person_id}/facts")
async def add_fact(request: Request, person_id: str, body: FactBody) -> dict[str, Any]:
    category = body.category.strip()
    if category not in category_keys():
        raise HTTPException(status_code=422, detail="unknown_category")
    value = " ".join(body.value.split())
    if not value:
        raise HTTPException(status_code=422, detail="value_empty")
    fact_id = hashlib.md5(f"{person_id}|{category}|{VOICE_HUB_EDIT}|{uuid.uuid4().hex}".encode()).hexdigest()
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            await _person_exists(conn, person_id)
            role = await conn.fetchval(
                "SELECT k.role FROM person p JOIN person k ON k.person_id = coalesce(p.merged_into, p.person_id) "
                "WHERE p.person_id = $1", person_id)
            if category not in categories_for(role):
                raise HTTPException(status_code=422, detail="category_not_for_them")
            # A joined name's facts belong to the person kept.
            await conn.execute(
                "INSERT INTO person_fact (fact_id, person_id, category, value_text, voice, source_ref) "
                "SELECT $1, coalesce(merged_into, person_id), $3, $4, $5, 'hub' FROM person WHERE person_id = $2",
                fact_id, person_id, category, value, VOICE_HUB_EDIT)
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    logger.info("person_fact_added person_id=%s category=%s fact_id=%s", person_id, category, fact_id)
    return {"ok": True, "fact_id": fact_id}


@router.post("/api/people/{person_id}/facts/{fact_id}/remove")
async def remove_fact(request: Request, person_id: str, fact_id: str) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            moved = await conn.fetchval(
                "UPDATE person_fact SET removed_at = now() WHERE fact_id = $1 "
                "AND person_id IN (SELECT person_id FROM person WHERE $2 IN (person_id, merged_into)) AND removed_at IS NULL RETURNING fact_id", fact_id, person_id)
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    if not moved:
        raise HTTPException(status_code=404, detail="fact_not_found")
    logger.info("person_fact_removed person_id=%s fact_id=%s", person_id, fact_id)
    return {"ok": True}


@router.post("/api/people/{person_id}/status")
async def set_status(request: Request, person_id: str, body: StatusBody) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    closed: list = []
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await _person_exists(conn, person_id)
                await conn.execute("UPDATE person SET status = $2, updated_at = now() WHERE person_id = $1",
                                   person_id, body.status)
                if body.status == "not_a_person":
                    # Same shape as a Dismiss: the question leaves the list and is not asked again.
                    closed = list(await conn.fetch(
                        "UPDATE orion_ask SET status = 'dismissed', answered_at = now() "
                        "WHERE source_kind = $1 AND status = 'open' AND split_part(source_ref, '|', 1) = $2 "
                        "RETURNING ask_id, status, answer, answered_at, source_kind, source_ref",
                        SOURCE_KIND_PERSON_FACT, person_id))
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    for row in closed:
        await ask_routes._publish_answered(ask_routes._event_from_row(row))
    logger.info("person_status person_id=%s status=%s asks_closed=%d", person_id, body.status, len(closed))
    return {"ok": True, "status": body.status, "closed_asks": [r["ask_id"] for r in closed]}


async def _say(conn: Any, a: str, b: str, same: bool, by: str = groups.JUNIPER, facts: tuple = ()) -> dict[str, Any]:
    await conn.execute(_SAY_SQL, f"personjoin_{uuid.uuid4().hex[:12]}", a, b, same, by, list(facts))
    return groups.said(a, b, same, by)


async def _regroup(conn: Any, people: People, sayings: list[dict[str, Any]], *, keep: Optional[str] = None) -> dict[str, Optional[str]]:
    changed = groups.regroup(people, groups.standing(sayings), keep=keep)
    for pid, into in changed.items():
        await conn.execute("UPDATE person SET merged_into = $2, updated_at = now() WHERE person_id = $1", pid, into)
    return changed


async def _undo_join(conn: Any, people: People, sayings: list[dict[str, Any]], person_id: str) -> None:
    """She says that this name is its own person. Whoever was joined to this very name stays with it."""
    kept = people.kept(person_id)
    if kept != person_id:
        while way := groups.standing(sayings).way(person_id, kept):
            sayings.append(await _say(conn, person_id, next(iter(way[0] - {person_id})), False))
        if not groups.standing(sayings).juniper_said_two({person_id}, {kept}):
            sayings.append(await _say(conn, person_id, kept, False))
    # And what Orion had taken apart: she has read it.
    for join, _by in list(groups.standing(sayings).lost.values()):
        if join["a"] == person_id:
            sayings.append(await _say(conn, person_id, join["b"], False))
    changed = await _regroup(conn, people, sayings)
    for fact, home, was in groups.facts_home(sayings, people, changed):
        await conn.execute("UPDATE person_fact SET person_id = $1 WHERE fact_id = $2 AND person_id = ANY($3::text[])", home, fact, was)


@router.post("/api/people/{person_id}/same-as")
async def same_as(request: Request, person_id: str, body: SameAsBody) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    into = (body.into or "").strip() or None
    closed: list = []
    moved = 0
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                # One lock with orion-sql-writer, which joins and parts people by Orion's words, so two at once cannot leave a two-step chain.
                await conn.execute(groups.LOCK_SQL)
                me = await conn.fetchrow(
                    "SELECT role, merged_into FROM person WHERE person_id = $1 AND role <> 'self' FOR UPDATE", person_id)
                if me is None:
                    raise HTTPException(status_code=404, detail="person_not_found")
                people = await _people(conn)
                sayings = [dict(r) for r in await conn.fetch(groups.SAYINGS_SQL)]
                for a, b in groups.unsaid(people, groups.standing(sayings)):
                    sayings.append(await _say(conn, a, b, True, groups.ON_RECORD))
                if into is None:
                    await _undo_join(conn, people, sayings, person_id)
                else:
                    if into == person_id:
                        raise HTTPException(status_code=422, detail="same_as_itself")
                    # The interlocutor's own card is always the one kept, also when it was joined to this one before that was a rule.
                    if any(people.rows[i]["role"] == "interlocutor" for i in people.ids(person_id) | {person_id}):
                        raise HTTPException(status_code=422, detail="interlocutor_is_kept")
                    target = await conn.fetchrow(
                        "SELECT merged_into, status, role FROM person WHERE person_id = $1 AND role <> 'self' FOR UPDATE",
                        into)
                    if target is None:
                        raise HTTPException(status_code=404, detail="person_not_found")
                    if (me["role"] == "animal") != (target["role"] == "animal"):
                        raise HTTPException(status_code=422, detail="animal_and_person")
                    if target["merged_into"] is not None:
                        raise HTTPException(status_code=422, detail="into_is_merged")
                    if target["status"] != "active":
                        raise HTTPException(status_code=422, detail="into_is_not_a_person")
                    if me["merged_into"] is not None:
                        raise HTTPException(status_code=422, detail="is_joined_already")
                    apart = [dict(r) for r in await conn.fetch(_APART_SQL)]
                    if (two := two_people(apart, people, people.ids(person_id), people.ids(into))) is not None:
                        why = next(e for e in apart if e["event_id"] == two)
                        raise HTTPException(status_code=409, detail={"code": "orion_said_two_people", "because": why["because"], "at": _iso(why["stored_at"])})
                    # Anyone already joined to this person follows it, so a chain stays one step.
                    facts = [r["fact_id"] for r in await conn.fetch(
                        "UPDATE person_fact SET person_id = $2 WHERE person_id = $1 RETURNING fact_id", person_id, into)]
                    moved = len(facts)
                    sayings.append(await _say(conn, person_id, into, True, facts=tuple(facts)))
                    await _regroup(conn, people, sayings, keep=into)
                    # Its open question closes; so does one about the kept person whose
                    # category the moved facts already answer.
                    closed = list(await conn.fetch(
                        "UPDATE orion_ask a SET status = 'dismissed', answered_at = now() "
                        "WHERE a.source_kind = $1 AND a.status = 'open' AND (split_part(a.source_ref, '|', 1) = $2 "
                        "  OR (split_part(a.source_ref, '|', 1) = $3 AND EXISTS (SELECT 1 FROM person_fact f "
                        "      WHERE f.person_id = $3 AND f.category = split_part(a.source_ref, '|', 2)))) "
                        "RETURNING ask_id, status, answer, answered_at, source_kind, source_ref",
                        SOURCE_KIND_PERSON_FACT, person_id, into))
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    for row in closed:
        await ask_routes._publish_answered(ask_routes._event_from_row(row))
    logger.info("person_same_as person_id=%s into=%s facts_moved=%d asks_closed=%d",
                person_id, into, moved, len(closed))
    return {"ok": True, "into": into, "facts_moved": moved, "closed_asks": [r["ask_id"] for r in closed]}
