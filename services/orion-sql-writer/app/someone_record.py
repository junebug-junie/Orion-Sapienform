"""One act of Orion's on somebody -> its row in ``orion_someone_event``, and what it changes in ``person`` and ``person_link``.

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, sections 2 and 5. Both happen in one transaction, behind one
lock, so a redelivered act changes nothing twice. An act that can not be done (two people who are known to be two, a handle that is
somebody else's) is stored with ``refused`` and changes nothing: what Orion said is never lost, and no reader counts it.

* Somebody Orion opens has status ``met`` and an empty ``display_name``. The name Orion was told is in ``said_name``, which no camera
  reader looks at, so a name typed on a camera card never joins them.
* "These are one" sets ``merged_into``, one level deep, as Juniper's own "same person" does. "These are two" takes it back.
* Nothing is deleted: a road that is taken back has ``revoked_at``.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

from sqlalchemy import text

from orion.person_model.joins import keeper, refuse_same, said_by, standing_apart
from orion.person_model.record import Link
from orion.person_model.resolve import PERSONS_SQL, ROADS_SQL, People

logger = logging.getLogger("sql-writer.someone")

LOCK = "SELECT pg_advisory_xact_lock(hashtext('orion_someone_event'))"
COLUMNS = ("event_id", "person_id", "action", "because", "cites", "at", "turn_corr", "person_kind", "said_name", "known_through", "road_kind",
           "road_ref", "other_person_id", "said_by", "look_on", "owes", "open_kind", "words", "closes_event_id", "refused")
INSERT_SQL = (f"INSERT INTO orion_someone_event ({', '.join(COLUMNS)}) VALUES ("
              + ", ".join("CAST(:cites AS jsonb)" if c == "cites" else f":{c}" for c in COLUMNS) + ")")
CAMERAS_SQL = "SELECT person_id FROM person_link WHERE source_kind LIKE 'vision%' AND revoked_at IS NULL"
DIFFERENT_SQL = """
SELECT EXISTS (SELECT 1 FROM vision_individual_pair_verdict v
  JOIN person_link x ON x.source_ref = v.individual_a AND x.source_kind = 'vision_individual' AND x.revoked_at IS NULL
  JOIN person_link y ON y.source_ref = v.individual_b AND y.source_kind = 'vision_individual' AND y.revoked_at IS NULL
  WHERE v.verdict = 'different' AND ((x.person_id = ANY(:a) AND y.person_id = ANY(:b)) OR (x.person_id = ANY(:b) AND y.person_id = ANY(:a))))
"""


def store_someone_event(sess: Any, row: dict) -> bool:
    """False for an act that is stored already."""
    sess.execute(text(LOCK))
    if sess.execute(text("SELECT 1 FROM orion_someone_event WHERE event_id = :e"), {"e": row["event_id"]}).first():
        sess.rollback()
        return False
    full = {c: row.get(c) for c in COLUMNS}
    full["because"], full["turn_corr"] = full["because"] or "", full["turn_corr"] or ""
    full["refused"] = _apply(sess, full)
    if full["refused"]:
        logger.warning("someone_act_refused event_id=%s action=%s", full["event_id"], full["action"])  # no name and no reason: a log is not private
    sess.execute(text(INSERT_SQL), {**full, "cites": json.dumps(full["cites"] or [])})
    sess.commit()
    return True


def _people(sess: Any) -> People:
    return People(sess.execute(text(PERSONS_SQL)).mappings().all(), sess.execute(text(ROADS_SQL)).mappings().all())


def _events(sess: Any, actions: tuple[str, ...]) -> list[dict]:
    return [dict(r) for r in sess.execute(text(
        "SELECT event_id, person_id, action, other_person_id, road_ref, open_kind, refused FROM orion_someone_event WHERE action = ANY(:a) "
        "ORDER BY stored_at, event_id"), {"a": list(actions)}).mappings()]


def _cited_chat(sess: Any, cites: list[dict]) -> list[dict]:
    ids = [c["ref"].split(":", 1)[1] for c in cites or [] if c["ref"].startswith("chat_history_log:")]
    return [dict(r) for r in sess.execute(text("SELECT id, speaker, speaker_basis, door FROM chat_history_log WHERE id = ANY(:i)"), {"i": ids}).mappings()]


def _apply(sess: Any, e: dict) -> Optional[str]:
    """Does what the act asks, or says why not. Every check is before the first change."""
    a, people = e["action"], _people(sess)
    if a == "open":
        return _open(sess, e, people)
    pid = people.kept(e["person_id"])
    if pid is None:
        return "nobody with that id is on record"
    if a in ("same", "apart"):
        if e["road_ref"]:
            return (_join_road if a == "same" else _leave_road)(sess, e, people, pid)
        if e["said_name"]:
            return _name(sess, e, people, pid)
        return (_same if a == "same" else _apart)(sess, e, people)
    if a == "answered":
        asked = next((x for x in _events(sess, ("asked",)) if x["event_id"] == e["closes_event_id"] and not x["refused"]), None)
        if asked is None or people.kept(asked["person_id"]) != pid:
            return "nothing like that is open with them"
        if asked["open_kind"] == "correction" and not said_by(_cited_chat(sess, e["cites"]), people, people.ids(pid)):
            return "a correction is settled by their own words or by Juniper's"
    return None


def _owner(people: People, e: dict) -> Optional[str]:
    return next((people.kept(r["person_id"]) for r in people.roads if (r["source_kind"], r["source_ref"]) == (e["road_kind"], e["road_ref"])), None)


def _spoke(sess: Any, e: dict, people: People, ids: set[str]) -> set[str]:
    """Whose words this rests on, when Orion says it is somebody else's word and a cited row is spoken by them."""
    return said_by(_cited_chat(sess, e["cites"]), people, ids) & {e["said_by"]}


def _add_road(sess: Any, e: dict, pid: str) -> None:
    link = Link(pid, e["road_kind"], e["road_ref"], e["said_by"] or "orion", f"orion_someone_event:{e['event_id']}")
    sess.execute(text("INSERT INTO person_link (link_id, person_id, source_kind, source_ref, decided_by, evidence_ref) VALUES (:i, :p, :k, :r, :d, :e) "
                      "ON CONFLICT DO NOTHING"),
                 {"i": link.link_id, "p": pid, "k": link.source_kind, "r": link.source_ref, "d": link.decided_by, "e": link.evidence_ref})


def _open(sess: Any, e: dict, people: People) -> Optional[str]:
    if e["person_id"] in people.rows:
        return "somebody with that id is on record already"
    if e["road_ref"] and (owner := _owner(people, e)) is not None:
        return f"that road leads to somebody on record already: {owner}"
    said = next(c["ref"] for c in e["cites"] if c["kind"] != "sighting")
    sess.execute(text("INSERT INTO person (person_id, display_name, role, status, kind, opened_by, opened_from, said_name) "
                      "VALUES (:p, '', 'other', 'met', :k, 'orion', :f, :n)"), {"p": e["person_id"], "k": e["person_kind"], "f": said, "n": e["said_name"]})
    if e["road_ref"]:
        _add_road(sess, e, e["person_id"])
    return None


def _join_road(sess: Any, e: dict, people: People, pid: str) -> Optional[str]:
    if e["said_by"] != "orion" and not _spoke(sess, e, people, people.ids(pid) | {e["road_ref"]}):
        return f"no cited row was said by {e['said_by']}"
    if people.role(pid) in ("self", "animal"):
        return "that is not somebody who comes by a road"
    if (owner := _owner(people, e)) is not None:
        return "that road is theirs already" if owner == pid else f"that road leads to somebody else on record: {owner}"
    if (two := standing_apart(_events(sess, ("apart",)), people.ids(pid), road=e["road_ref"])) is not None:
        return f"you said that road is not theirs, in {two}, and that always wins"
    _add_road(sess, e, pid)
    return None


def _leave_road(sess: Any, e: dict, people: People, pid: str) -> Optional[str]:
    if _owner(people, e) != pid:
        return "that road is not theirs"
    sess.execute(text("UPDATE person_link SET revoked_at = now() WHERE source_kind = :k AND source_ref = :r AND revoked_at IS NULL"),
                 {"k": e["road_kind"], "r": e["road_ref"]})
    return None


def _name(sess: Any, e: dict, people: People, pid: str) -> Optional[str]:
    if people.rows[pid]["status"] != "met":
        return "their name is on record already, and it is not yours to change"
    sess.execute(text("UPDATE person SET said_name = :n, updated_at = now() WHERE person_id = :p"), {"n": e["said_name"], "p": pid})
    return None


def _same(sess: Any, e: dict, people: People) -> Optional[str]:
    a, b = e["person_id"], e["other_person_id"]
    ids_a, ids_b = people.ids(a), people.ids(b)
    cameras = {r[0] for r in sess.execute(text(CAMERAS_SQL))}
    different = bool(cameras & ids_a and cameras & ids_b and sess.execute(text(DIFFERENT_SQL), {"a": sorted(ids_a), "b": sorted(ids_b)}).scalar())
    why = refuse_same(a, b, people=people, events=_events(sess, ("apart",)), cameras=cameras, different=different,
                      spoke=_spoke(sess, e, people, ids_a | ids_b))
    if why is None:
        kept, merged = keeper(a, b, people)
        # One level deep: whoever was kept as the merged one goes along.
        sess.execute(text("UPDATE person SET merged_into = :k, updated_at = now() WHERE person_id = :m OR merged_into = :m"), {"k": kept, "m": merged})
    return why


def _apart(sess: Any, e: dict, people: People) -> Optional[str]:
    """Two people. When they were one, the row that is not the kept one stands alone again, and takes along whoever came with it."""
    a, b = e["person_id"], e["other_person_id"]
    if people.kept(b) is None:
        return "one of them is not on record"
    if people.kept(a) != people.kept(b):
        return None  # two already: the act keeps it so
    kept = people.kept(a)
    out = b if a == kept else a
    other = a if out == b else b
    sess.execute(text("UPDATE person SET merged_into = NULL, updated_at = now() WHERE person_id = :o"), {"o": out})
    pairs = [{x["person_id"], x["other_person_id"]} for x in _events(sess, ("same",)) if x["other_person_id"] and not x["refused"]]
    came_along = [i for i in people.ids(kept) - {out, other, kept} if {i, out} in pairs and {i, kept} not in pairs and {i, other} not in pairs]
    if came_along:
        sess.execute(text("UPDATE person SET merged_into = :o, updated_at = now() WHERE person_id = ANY(:i)"), {"o": out, "i": came_along})
    return None


__all__ = ["store_someone_event"]
