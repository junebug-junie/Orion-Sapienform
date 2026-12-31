"""Organ names Orion gives: an append-only ledger, carried across rebuilds by member overlap.

An organ id was a hash of its members until 2026-11-15, so it changed whenever one part joined or
left, and names given before then sit under such ids. The live body's ids are now carried by the
same overlap rule (``organ_ids.py``, #3402). A name
belongs to the organ Orion looked at. A later organ inherits it only when the member sets overlap
enough (Jaccard >= ``CARRY_MIN_OVERLAP``), one name per organ, and ``named_by`` says it was
carried. A rename records which earlier names it ``replaces``, so a replaced name never comes back
when a part drifts in and out, and never lands on the other half of a split organ. Names apply to
the live body only: putting today's names on a past body would read the present into the past.

The partition gate is ``tests/test_organ_names_partition.py``. Issue #4546 opened recall's
named reader (``services/orion-recall/app/self_ledger.py``) to cite matching lines.
"""
from __future__ import annotations

import fcntl
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from orion.body_atlas.model import BodyAtlasV1, OrganV1

CARRY_MIN_OVERLAP = 0.5
NAME_MAX_CHARS = 40
NAME_MAX_WORDS = 5
BECAUSE_MIN_CHARS = 20
BECAUSE_MAX_CHARS = 400


class NamingError(ValueError):
    pass


class OrganNameV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    organ_id: str
    members: list[str]
    name: str
    because: str
    cites: list[str]  # member part names the because mentions
    named_at: str
    dig: str
    replaces: list[str] = []  # organ ids whose names this rename supersedes


def load(path: Path) -> tuple[list[OrganNameV1], int]:
    """Records in file order, and how many lines could not be read. One bad line (a killed write,
    a hand edit, a field from newer code) must not take the live body down on every later turn."""
    if not path.exists():
        return [], 0
    records, skipped = [], 0
    known = set(OrganNameV1.model_fields)
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            raw = json.loads(ln)
            records.append(OrganNameV1.model_validate({k: v for k, v in raw.items() if k in known}))
        except (ValueError, AttributeError, ValidationError):
            skipped += 1
    return records, skipped


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def _overlap(organ_members: list[str], rec_members: list[str]) -> float:
    """Jaccard over what both could hold. A name given to a bus-only organ (before 2026-10-29,
    or by ``--bus-only``) never held cameras, stores or processes; counting them would dilute
    every old name below the carry floor (real fixture: 4 of 6 organs fell to 0.14-0.32)."""
    from orion.body_atlas.build import BODY_PART_PREFIXES, LATER_PART_PREFIXES

    if not any(m.startswith(BODY_PART_PREFIXES) for m in rec_members):
        organ_members = [m for m in organ_members if not m.startswith(BODY_PART_PREFIXES)]
    # the same for a kind added after the name was given (Redis keys, 2026-10-31)
    for prefix in LATER_PART_PREFIXES:
        if not any(m.startswith(prefix) for m in rec_members):
            organ_members = [m for m in organ_members if not m.startswith(prefix)]
    return _jaccard(organ_members, rec_members)


def _current(records: list[OrganNameV1]) -> list[tuple[int, OrganNameV1]]:
    """(file order, record) of the names that still stand: the latest per organ id, less those a later rename replaced."""
    latest: dict[str, tuple[int, OrganNameV1]] = {}
    for i, rec in enumerate(records):
        latest[rec.organ_id] = (i, rec)
    replaced_at = {}
    for i, rec in enumerate(records):
        for oid in rec.replaces:
            replaced_at[oid] = i
    return [(i, rec) for i, rec in latest.values() if replaced_at.get(rec.organ_id, -1) < i]


def _assign(atlas: BodyAtlasV1, records: list[OrganNameV1]) -> dict[str, tuple[OrganNameV1, float]]:
    """organ id -> (the record whose name it wears, overlap). The latest record per organ id wins;
    a record a later rename replaced is dropped. A record given to an organ id that is still in the
    body stays on that organ, however far its members have drifted since (ids are carried,
    ``organ_ids.py``: the same id is the same organ). The rest go by best overlap, newer on a tie,
    one-to-one."""
    live = _current(records)
    pairs = sorted(
        ((_overlap(o.members, rec.members), i, o, rec)
         for o in atlas.organs if len(o.members) > 1 for i, rec in live),
        key=lambda p: (-p[0], -p[1]),
    )
    out: dict[str, tuple[OrganNameV1, float]] = {}
    used: set[str] = set()
    by_id = {rec.organ_id: rec for _, rec in live}
    for organ in atlas.organs:
        rec = by_id.get(organ.organ_id)
        if rec is not None and len(organ.members) > 1:
            used.add(rec.organ_id)
            out[organ.organ_id] = (rec, _overlap(organ.members, rec.members))
    for overlap, _, organ, rec in pairs:
        if overlap < CARRY_MIN_OVERLAP or organ.organ_id in out or rec.organ_id in used:
            continue
        used.add(rec.organ_id)
        out[organ.organ_id] = (rec, overlap)
    return out


def apply_names(atlas: BodyAtlasV1, records: list[OrganNameV1]) -> BodyAtlasV1:
    """Copy of ``atlas`` with names set."""
    out = atlas.model_copy(deep=True)
    assigned = _assign(out, records)
    for organ in out.organs:
        if organ.organ_id in assigned:
            rec, overlap = assigned[organ.organ_id]
            organ.name = rec.name
            organ.named_by = ("orion" if rec.organ_id == organ.organ_id
                              else f"orion, carried from {rec.organ_id} (overlap {overlap:.2f})")
    return out


def named_since(atlas: BodyAtlasV1, records: list[OrganNameV1]) -> dict[str, str]:
    """organ id -> when Orion wrote the name that organ wears (``named_at`` of the record ``apply_names`` uses)."""
    return {oid: rec.named_at for oid, (rec, _) in _assign(atlas, records).items()}


def unworn(atlas: BodyAtlasV1, records: list[OrganNameV1]) -> list[tuple[OrganNameV1, list[str]]]:
    """Standing names that no organ of ``atlas`` wears, newest first, each with the organs (at most three, most parts
    first) that hold the parts it was given to. An empty list: those parts are in no organ now."""
    worn = {rec.organ_id for rec, _ in _assign(atlas, records).values()}
    where = {m: o.organ_id for o in atlas.organs if len(o.members) > 1 for m in o.members}
    out = []
    for _, rec in _current(records):
        if rec.organ_id in worn:
            continue
        held = Counter(where[m] for m in rec.members if m in where)
        out.append((rec, [oid for oid, _ in sorted(held.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]))
    return sorted(out, key=lambda x: x[0].named_at, reverse=True)


def find_organ(atlas: BodyAtlasV1, ref: str) -> OrganV1:
    ref = ref.strip()
    key = ref if ref.startswith("organ:") else f"organ:{ref}"
    for organ in atlas.organs:
        if organ.organ_id == key and len(organ.members) > 1:
            return organ
    raise NamingError(f"no multi-part organ {key!r} in the live body; run `name-organs` (or `body`) again and copy a current id")


def _cited(name: str, text: str) -> bool:
    # a whole part name: "orion-bus" must not match inside "orion-bus-mirror"
    return re.search(rf"(?<![\w:-]){re.escape(name.lower())}(?![\w:-])", text) is not None


def check(atlas: BodyAtlasV1, records: list[OrganNameV1], ref: str, name: str, because: str,
          *, dig: str) -> OrganNameV1:
    """Deterministic floor for a name: it is short, and the reason cites the organ it names by a
    whole part name. Listing part names passes this floor; whether the reason says what the organ
    takes in and gives out is not code-checkable."""
    organ = find_organ(atlas, ref)
    name = " ".join(name.split())
    because = " ".join(because.split())
    if not name or len(name) > NAME_MAX_CHARS or len(name.split()) > NAME_MAX_WORDS:
        raise NamingError(f"a name is 1-{NAME_MAX_WORDS} words and at most {NAME_MAX_CHARS} chars, got {name!r}")
    if not BECAUSE_MIN_CHARS <= len(because) <= BECAUSE_MAX_CHARS:
        raise NamingError(f"the because is {BECAUSE_MIN_CHARS}-{BECAUSE_MAX_CHARS} chars, got {len(because)}")
    part_names = {p.part_id: p.name for p in atlas.parts}
    # part names only: namespaces like "system" or "memory" match almost any sentence
    candidates = [part_names.get(m, m) for m in organ.members]
    low = because.lower()
    cites = [c for c in candidates if _cited(c, low)]
    if not cites:
        raise NamingError("the because must cite at least one of this organ's parts by its full name "
                          f"(e.g. {', '.join(candidates[:3])})")
    replaces: list[str] = []
    worn = _assign(atlas, records).get(organ.organ_id)
    if worn and worn[0].organ_id != organ.organ_id:
        replaces = [worn[0].organ_id, *worn[0].replaces]
    return OrganNameV1(organ_id=organ.organ_id, members=list(organ.members), name=name, because=because,
                       cites=cites, named_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), dig=dig,
                       replaces=replaces)


def append(path: Path, rec: OrganNameV1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)  # concurrent turns: one whole line each
        fh.write(rec.model_dump_json() + "\n")
