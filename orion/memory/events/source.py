"""Read conversations and their memories for the test stories. Read only, and no model.

``fetch`` runs one SELECT and gives back rows. On the host that is ``docker exec`` psql as ``orion_readonly``
in a read-only transaction (``ReadOnlyPsql``). Text goes from the database into the private pool file and is
never printed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from orion.memory.episode.distill import is_workflow_command_reply
from orion.memory.episode.validate import MIN_NAME_CHARS, _contains_word, fold_text, referent_name
from orion.memory.events.store import Pool
from orion.person_model.told_name import told_name_in
from orion.schemas.said import SPEAKER_ORION, words_are_junipers_sql
from orion.schemas.memory_event import (
    DETAIL_PREFIX,
    THING_PREFIX,
    StoryConversationV1,
    StoryDetailV1,
    StoryThingV1,
    StoryTurnV1,
)

Fetch = Callable[[str], list[dict[str, Any]]]
# What makes two conversations "share a person or place" (spec section 3). An ``event:`` key is a hint too.
SHARED_KINDS = ("person", "place", "animal", "event")

# Closed chats with Juniper herself (no outside room, and nobody else spoke in it), with the memories still in use.
# Days and counts are integers this module formats itself.
CONVERSATIONS_SQL = f"""
SELECT e.episode_id,
       (SELECT json_agg(json_build_object('memory_id', m.memory_id, 'statement', m.statement, 'voice', m.voice,
               'keys', (SELECT coalesce(json_agg(DISTINCT r.referent_key), '[]'::json)
                        FROM episode_memory_referent r WHERE r.memory_id = m.memory_id))
               ORDER BY m.created_at, m.memory_id)
        FROM episode_memory m WHERE m.episode_id = e.episode_id AND m.status = 'active') AS details,
       (SELECT json_agg(t ORDER BY t.created_at, t.turn_id)
        FROM (SELECT DISTINCT ON (h.correlation_id) h.correlation_id AS turn_id,
                     CASE WHEN h.speaker = '{SPEAKER_ORION}' THEN '' ELSE coalesce(h.prompt, '') END AS prompt,
                     coalesce(h.response, '') AS response, h.created_at AT TIME ZONE 'UTC' AS created_at
              FROM chat_history_log h
              WHERE h.correlation_id IN (SELECT x->>'correlation_id' FROM jsonb_array_elements(e.turns) x)
              ORDER BY h.correlation_id, h.created_at) t) AS turns
FROM memory_episode_shadow e
WHERE e.status = 'closed' AND e.episode_status = 'closed' AND e.source_platform IS NULL
  AND e.started_at > now() - make_interval(days => {{days}})
  AND NOT EXISTS (SELECT 1 FROM chat_history_log s
                  WHERE s.correlation_id IN (SELECT x->>'correlation_id' FROM jsonb_array_elements(e.turns) x)
                    AND s.speaker IS DISTINCT FROM '{SPEAKER_ORION}' AND NOT {words_are_junipers_sql('s')})
  AND (SELECT count(*) FROM episode_memory m WHERE m.episode_id = e.episode_id AND m.status = 'active') >= {{min_details}}
ORDER BY e.started_at
"""
# Somebody Orion opened ('met') comes with the name they gave (said_name, through jsonb: older databases have no such column), or with none.
# ``told``: the name is only what somebody told Orion.
PEOPLE_SQL = """
SELECT p.person_id, coalesce(nullif(btrim(p.display_name), ''), to_jsonb(p) ->> 'said_name') AS display_name, p.role, p.merged_into,
       btrim(coalesce(p.display_name, '')) = '' AS told,
       (SELECT f.value_text FROM person_fact f
        WHERE f.person_id = p.person_id AND f.category = 'pronouns' AND f.removed_at IS NULL
        ORDER BY f.created_at DESC LIMIT 1) AS pronouns
FROM person p WHERE p.status IN ('active', 'met') ORDER BY p.person_id
"""


def host_fetch() -> Fetch:
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    psql = ReadOnlyPsql()

    def fetch(sql: str) -> list[dict[str, Any]]:
        out, code = psql.run(f"SELECT coalesce(json_agg(q), '[]'::json) FROM ({sql.strip()}) q", ["-At"])
        if code != 0:
            # psql's message can hold a value from a row, so only the fact is passed on.
            raise RuntimeError(f"the database read failed (psql exit {code})")
        # psql's output is split into lines on the way here, and a chat may hold a line separator (U+2028).
        return json.loads(out, strict=False)

    return fetch


def _pronouns(value: Any) -> str | None:
    """A stated set ("she/her"), or None. A longer sentence is not a set, and guessing is not allowed."""
    from orion.person_model.person import _FORMS, normalize_pronouns

    found = normalize_pronouns(value)
    return next((key for key, forms in _FORMS.items() if found in (key, forms.subject)), None)


def people_from_rows(rows: Iterable[dict[str, Any]]) -> list[StoryThingV1]:
    """The people page. A merged name is an alias of the person kept. Somebody with no name on any of their rows can not be found in words."""
    rows = list(rows)
    also: dict[str, list[str]] = {}
    for r in rows:
        if r.get("merged_into") and r.get("display_name"):
            also.setdefault(r["merged_into"], []).append(r["display_name"])
    names = {r["person_id"]: ([r["display_name"]] if r.get("display_name") else []) + also.get(r["person_id"], []) for r in rows}
    return [StoryThingV1(
        ref=THING_PREFIX + r["person_id"], name=names[r["person_id"]][0], aliases=names[r["person_id"]][1:],
        kind="animal" if r["role"] == "animal" else "person",
        role={"interlocutor": "juniper", "self": "orion"}.get(r["role"], "other"), pronouns=_pronouns(r.get("pronouns")))
        for r in rows if not r.get("merged_into") and names[r["person_id"]]]


@dataclass(frozen=True)
class KnownName:
    ref: str
    name: str
    told: bool = False      # only told to Orion, by whoever it is about


def names_from_rows(rows: Iterable[dict[str, Any]]) -> list[KnownName]:
    return [KnownName(THING_PREFIX + (r.get("merged_into") or r["person_id"]), r["display_name"], bool(r.get("told"))) for r in rows if r.get("display_name")]


def whose_name(names: Iterable[KnownName], people: list[StoryThingV1]) -> dict[str, StoryThingV1]:
    """A name -> the one person it leads to. Juniper and Orion come first, then a name on record, then one that was only told: nobody takes a
    person's memories by choosing their name. Two of equal standing lead to nobody, and a wrong link is worse than none."""
    things: dict[str, StoryThingV1] = {p.ref: p for p in people}
    best: dict[str, tuple[int, set[str]]] = {}
    for n in names:
        if n.ref not in things:
            continue
        rank = 0 if things[n.ref].role in ("juniper", "orion") else 2 if n.told else 1
        had = best.get(fold_text(n.name))
        if had is None or rank < had[0]:
            best[fold_text(n.name)] = (rank, {n.ref})
        elif rank == had[0]:
            had[1].add(n.ref)
    return {name: things[next(iter(refs))] for name, (_, refs) in best.items() if len(refs) == 1}


def pool_from_rows(rows: Iterable[dict[str, Any]], people: list[StoryThingV1], names: Iterable[KnownName] | None = None) -> Pool:
    """``names``: from names_from_rows. Without it every name counts as one on record."""
    names = [KnownName(p.ref, n) for p in people for n in (p.name, *p.aliases)] if names is None else list(names)
    by_name = whose_name(names, people)
    pool = Pool()
    for r in rows:
        if not r.get("turns") or not r.get("details"):
            continue
        things = {p.ref: p for p in people if p.role in ("juniper", "orion")}
        details = []
        for d in r["details"]:
            shared = []
            for key in d["keys"]:
                kind, name = key.partition(":")[0], referent_name(key)
                if not name:
                    continue
                thing = by_name.get(name) if kind in ("person", "animal") else None
                if thing is None:
                    thing = StoryThingV1(ref=THING_PREFIX + key, name=key.partition(":")[2].replace("-", " "), kind=kind)
                if kind != "event":   # an old event label is a hint, not a thing to link to
                    things.setdefault(thing.ref, thing)
                if kind in SHARED_KINDS:
                    shared.append(thing.ref)
            details.append(StoryDetailV1(ref=DETAIL_PREFIX + str(d["memory_id"]), statement=d["statement"],
                                         voice=d["voice"], things=list(dict.fromkeys(shared))))
        turns = [StoryTurnV1(turn_id=t["turn_id"], prompt=t["prompt"], response=t["response"], created_at=t["created_at"],
                             is_command=is_workflow_command_reply(t["response"])) for t in r["turns"]]
        as_said = "\n".join(x for t in turns for x in (t.prompt, t.response))
        said = fold_text(as_said)
        for n in names:   # someone named in the chat whom no memory is linked to
            key = fold_text(n.name)
            thing = by_name.get(key)
            if thing is not None and thing.ref == n.ref and len(key) >= MIN_NAME_CHARS and (
                    told_name_in(as_said, n.name) if n.told else _contains_word(said, key)):
                things.setdefault(thing.ref, thing)
        pool.conversations.append(StoryConversationV1(conversation_id=r["episode_id"], turns=turns, details=details))
        pool.things[r["episode_id"]] = list(things.values())
    return pool


def load_pool(fetch: Fetch, *, days: int, min_details: int) -> Pool:
    rows = fetch(PEOPLE_SQL)
    people = people_from_rows(rows)
    if sum(1 for p in people if p.role == "juniper") != 1:
        raise RuntimeError("the people page does not name Juniper exactly once")
    return pool_from_rows(fetch(CONVERSATIONS_SQL.format(days=int(days), min_details=int(min_details))), people, names_from_rows(rows))
