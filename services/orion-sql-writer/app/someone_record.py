"""One act of Orion's on somebody -> its row in ``orion_someone_event``, and what it changes in ``person`` and ``person_link``.

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, sections 2 and 5. Both happen in one transaction, behind one
lock, so a redelivered act changes nothing twice. An act that can not be done (two people who are known to be two, a handle that is
somebody else's) is stored with ``refused`` and changes nothing: what Orion said is never lost, and no reader counts it.

* Somebody Orion opens has status ``met`` and an empty ``display_name``. The name Orion was told is in ``said_name``, which no camera
  reader looks at, so a name typed on a camera card never joins them.
* Every act, road and name is stored on the id Orion named. ``merged_into`` (one level deep, as for Juniper's own "same person") is worked out
  again from all that was said (orion/someone/groups.py) whenever Orion says that two are one or two, so "these are two" leaves nothing of one
  on the other. What Juniper told about one of them goes back with them.
* Nothing is deleted: a road that is taken back has ``revoked_at``.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import text

from orion.someone import groups
from orion.someone.joins import refuse_same, said_by, standing_apart, unproven_camera
from orion.person_model.record import Link
from orion.person_model.resolve import PERSONS_SQL, ROADS_SQL, People
from orion.schemas.orion_someone import ROAD_KINDS

logger = logging.getLogger("sql-writer.someone")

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
    sess.execute(text(groups.LOCK_SQL))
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
        "SELECT event_id, person_id, action, other_person_id, road_ref, said_name, open_kind, refused FROM orion_someone_event WHERE action = ANY(:a) "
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
            return (_name if a == "same" else _not_their_name)(sess, e, people, pid)
        return (_same if a == "same" else _apart)(sess, e, people)
    if a == "answered":
        asked = next((x for x in _events(sess, ("asked",)) if x["event_id"] == e["closes_event_id"] and not x["refused"]), None)
        if asked is None or people.kept(asked["person_id"]) != pid:
            return "nothing like that is open with them"
        if asked["open_kind"] == "correction" and not said_by(_cited_chat(sess, e["cites"]), people, people.ids(pid)):
            return "a correction is settled by their own words or by Juniper's"
    return None


def _owner(people: People, e: dict) -> Optional[str]:
    """Whoever that string leads to already, also as a road of another kind: a reader looks a speaker up by the string alone."""
    return next((people.kept(r["person_id"]) for r in people.roads if r["source_ref"] == e["road_ref"]), None)


def _spoke(sess: Any, e: dict, people: People, ids: set[str]) -> set[str]:
    """Whose words this rests on, when Orion says it is somebody else's word and a cited row is spoken by them."""
    return said_by(_cited_chat(sess, e["cites"]), people, ids) & {e["said_by"]}


def _cameras(sess: Any) -> set[str]:
    return {r[0] for r in sess.execute(text(CAMERAS_SQL))}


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
    # Only by a road that was theirs before this act: whoever writes from the new one can say anything about themselves.
    if (why := unproven_camera(people.ids(pid), _cameras(sess), _spoke(sess, e, people, people.ids(pid)))) is not None:
        return why
    _add_road(sess, e, e["person_id"])
    return None


def _leave_road(sess: Any, e: dict, people: People, pid: str) -> Optional[str]:
    """Not theirs. Said before anybody was joined to it, it stands all the same: it keeps that road from them later."""
    owner = _owner(people, e)
    if owner not in (None, pid):
        return f"that road leads to somebody else on record: {owner}"
    # By the string, whatever kind of road it was joined as: that is how a reader looks it up.
    sess.execute(text("UPDATE person_link SET revoked_at = now() WHERE source_kind = ANY(:k) AND source_ref = :r AND revoked_at IS NULL"),
                 {"k": list(ROAD_KINDS), "r": e["road_ref"]})
    return None


def _name(sess: Any, e: dict, people: People, pid: str) -> Optional[str]:
    if people.rows[pid]["status"] != "met":
        return "their name is on record already, and it is not yours to change"
    sess.execute(text("UPDATE person SET said_name = :n, updated_at = now() WHERE person_id = :p"), {"n": e["said_name"], "p": e["person_id"]})
    return None


def _not_their_name(sess: Any, e: dict, people: People, pid: str) -> Optional[str]:
    """Takes back a name Orion was told. The one that was said before it is theirs again."""
    if people.rows[e["person_id"]]["said_name"] != e["said_name"]:
        return "that is not the name you were told for them"
    names: list[str] = []
    for x in _events(sess, ("open", "same", "apart")):
        if x["person_id"] == e["person_id"] and x["said_name"] and not x["refused"]:
            names = [n for n in names if n != x["said_name"]] + ([x["said_name"]] if x["action"] != "apart" else [])
    names = [n for n in names if n != e["said_name"]]
    sess.execute(text("UPDATE person SET said_name = :n, updated_at = now() WHERE person_id = :p"), {"n": names[-1] if names else None, "p": e["person_id"]})
    return None


def _sayings(sess: Any, people: People) -> list[dict]:
    """All that was said about who is one with whom. Two that were joined before that was kept are written down first."""
    got = [dict(r) for r in sess.execute(text(groups.SAYINGS_SQL)).mappings()]
    for a, b in groups.unsaid(people, groups.standing(got)):
        sess.execute(text("INSERT INTO person_join (join_id, person_id, other_person_id, same, said_by) VALUES (:i, :a, :b, true, :s)"),
                     {"i": f"personjoin_{uuid4().hex[:12]}", "a": a, "b": b, "s": groups.ON_RECORD})
        got.append(groups.said(a, b, True, groups.ON_RECORD))
    return got


def _regroup(sess: Any, people: People, sayings: list[dict]) -> None:
    changed = groups.regroup(people, groups.standing(sayings))
    for pid, into in changed.items():
        sess.execute(text("UPDATE person SET merged_into = :k, updated_at = now() WHERE person_id = :p"), {"k": into, "p": pid})
    for fact, home, was in groups.facts_home(sayings, people, changed):
        sess.execute(text("UPDATE person_fact SET person_id = :h WHERE fact_id = :f AND person_id = ANY(:w)"), {"h": home, "f": fact, "w": was})


def _same(sess: Any, e: dict, people: People) -> Optional[str]:
    a, b = e["person_id"], e["other_person_id"]
    ids_a, ids_b, cameras = people.ids(a), people.ids(b), _cameras(sess)
    sayings = _sayings(sess, people)
    different = groups.standing(sayings).juniper_said_two(ids_a, ids_b) or bool(
        cameras & ids_a and cameras & ids_b and sess.execute(text(DIFFERENT_SQL), {"a": sorted(ids_a), "b": sorted(ids_b)}).scalar())
    why = refuse_same(a, b, people=people, events=_events(sess, ("apart",)), cameras=cameras, different=different,
                      spoke_a=_spoke(sess, e, people, ids_a), spoke_b=_spoke(sess, e, people, ids_b))
    if why is None:
        _regroup(sess, people, [*sayings, groups.said(a, b, True, groups.ORION)])
    return why


def _apart(sess: Any, e: dict, people: People) -> Optional[str]:
    """Two people. When they were one, only what still stands joins anybody to either of them."""
    a, b = e["person_id"], e["other_person_id"]
    if people.kept(b) is None:
        return "one of them is not on record"
    if people.kept(a) == people.kept(b):
        _regroup(sess, people, [*_sayings(sess, people), groups.said(a, b, False, groups.ORION)])
    return None


__all__ = ["store_someone_event"]
