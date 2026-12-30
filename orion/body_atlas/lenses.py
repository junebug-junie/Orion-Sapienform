"""A lens is a rung plus a projection over one body atlas.

Design: ``docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`` (PR #5952).
Local Pydantic, not a bus schema. Ids come from the atlas (and rule-held capacities). Labels
are those ids: Patch 1 does not open the self-word ledgers. A failed source is ``unread``,
never drawn as empty.

Time joins obey Orion's PR #5952 round-2 rules:
- Each moment carries its own ``id_space`` (``carried`` vs ``member_hash``), computed from
  ``organ_ids.jsonl`` *as of that moment's timestamp*, not today's latest ids.
- Joining a ``carried`` moment with a ``member_hash`` moment is refused, naming both dates.
- When two ``carried`` moments have a changed organ id, Jaccard >= 0.5 on members is emitted
  as a labeled inferred match (both ids + overlap), never drawn as identity and never
  painted as gone+born.
- Snapshot ``name`` fields are always stripped.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orion.body_atlas.cache_read import CachedCapacitiesV1, CachedRoleV1, CachedWordsV1
from orion.body_atlas.capacities import CapacityReadingV1, RoleEvidenceV1
from orion.body_atlas.model import BodyAtlasV1, OrganV1, PartV1
from orion.body_atlas.names import CARRY_MIN_OVERLAP
from orion.body_atlas.organ_ids import OrganIdV1
from orion.body_atlas.reminiscence import BodySnapshotV1

RUNGS = ("parts", "flows", "organs", "capacities", "portrait")
PROJECTIONS = ("structure", "placement", "status", "time", "vsm")
DEFAULT_PROJECTION: dict[str, str] = {
    "parts": "structure",
    "flows": "structure",
    "organs": "structure",
    "capacities": "vsm",
    "portrait": "structure",
}
CAP_IDS = ("cap:s1", "cap:s2", "cap:s3", "cap:s4", "cap:s5", "cap:metabolism")
JOB_TO_CAP = {
    "S1": "cap:s1",
    "S2": "cap:s2",
    "S3": "cap:s3",
    "S3*": "cap:s3",
    "S4": "cap:s4",
    "S5": "cap:s5",
    "metabolism": "cap:metabolism",
}
ALLOWED_FACT_KEYS = frozenset({
    "kind", "status", "member_count", "host", "live", "placement", "job", "gap_id",
    # who says a part holds its jobs ("S2 by rule, S5 by Orion's checked claim"); a rule's candidates, which hold
    # nothing; when Orion wrote the words the node wears; and that a line rests on a declared list alone
    "held_by", "candidates", "written_at", "evidence",
})
STRENGTH_WORDS = {"rule": "by rule", "confirmed": "confirmed by Juniper", "claimed": "by Orion's checked claim"}
_STRENGTH_ORDER = ("rule", "confirmed", "claimed", "candidate")
CARRIED_CUTOVER_DATE = "2026-11-15"
MAX_FLOW_EDGES = 24
MAX_MEMBER_NODES = 36


class LensError(ValueError):
    """The spec cannot be drawn. The message names the refused pair or mixed dates."""


class LensSpecV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rung: Literal["parts", "flows", "organs", "capacities", "portrait"]
    projection: Literal["structure", "placement", "status", "time", "vsm"]
    focus_id: str | None = None
    at: str = "now"
    join_at: str | None = None


class LensNodeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    rung: str
    label: str
    kind: str
    status: str | None = None
    cites: list[str] = Field(default_factory=list)
    facts: dict[str, str] = Field(default_factory=dict)


class LensEdgeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    target: str
    relation: str
    weight: float = 1.0


class UnreadV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    detail: str = ""


class InferredMatchV1(BaseModel):
    """Two carried organ ids matched by member overlap (>= 0.5 Jaccard), not identity."""

    model_config = ConfigDict(extra="forbid")

    past_id: str
    now_id: str
    jaccard: float


class CountV1(BaseModel):
    """How much of the body a frame holds: ``shown`` of ``total``, and the rule that picked them."""

    model_config = ConfigDict(extra="forbid")

    what: str
    shown: int
    total: int
    picked_by: str = ""


class BodyLensV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["body_lens.v1"] = "body_lens.v1"
    spec: LensSpecV1
    atlas_as_of: str
    id_space: Literal["carried", "member_hash", "mixed"] = "carried"
    moments: list[dict[str, str]] = Field(default_factory=list)
    patch_level: int = 1
    wired: dict[str, bool] = Field(
        default_factory=lambda: {
            "labels": False, "stale": False, "born": False, "gone": False, "names": False,
        }
    )
    nodes: list[LensNodeV1] = Field(default_factory=list)
    edges: list[LensEdgeV1] = Field(default_factory=list)
    counts: list[CountV1] = Field(default_factory=list)
    unread: list[UnreadV1] = Field(default_factory=list)
    stale: list[dict[str, str]] = Field(default_factory=list)
    unchecked: list[dict[str, str]] = Field(default_factory=list)  # failed on a read with a blind spot: not STALE
    unworn_names: list[dict[str, Any]] = Field(default_factory=list)  # organs rung: names no organ wears now
    day_note: str = ""  # one earlier day on its own: what that day could not read
    gone: list[str] = Field(default_factory=list)
    born: list[str] = Field(default_factory=list)
    inferred_matches: list[InferredMatchV1] = Field(default_factory=list)
    # time projection: a gone organ id -> the live organs its parts went to (a split or a merge), from the same
    # member overlap ``reminiscence.body_diff`` reads. Empty when the parts left the body or are single parts now.
    related: dict[str, list[str]] = Field(default_factory=dict)
    # time projection over the archive: sources read on only one of the two days. What such a source shows can look
    # born or gone when only the reader changed.
    reader_change: list[UnreadV1] = Field(default_factory=list)
    note: str = ""


def flow_id(source: str, target: str, relation: str) -> str:
    return f"flow:{source}|{target}|{relation}"


def host_portrait_id(part: PartV1) -> str:
    if part.name.startswith("host:"):
        return part.name
    if part.part_id.startswith("part:host:"):
        return part.part_id[len("part:"):]
    return f"host:{part.name}"


def unread_of(atlas: BodyAtlasV1) -> list[UnreadV1]:
    out = []
    for read in atlas.sources.reads:
        if read.status in ("unread", "partial"):
            out.append(UnreadV1(source=read.name, detail=read.detail or read.status))
    return out


def strip_snapshot_names(snap: BodySnapshotV1 | dict[str, Any]) -> BodySnapshotV1:
    """Return a copy of ``snap`` with all organ ``name`` fields stripped (ids and members only)."""
    model = snap if isinstance(snap, BodySnapshotV1) else BodySnapshotV1.model_validate(snap)
    clean_organs = [o.model_copy(update={"name": None}) for o in model.organs]
    return model.model_copy(update={"organs": clean_organs})


def _parse_utc(ts: str | None) -> datetime | None:
    s = str(ts or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def moment_id_space(
    snapshot: BodySnapshotV1 | dict[str, Any],
    organ_id_records: list[OrganIdV1],
) -> Literal["carried", "member_hash"]:
    """Decide ``carried`` vs ``member_hash`` using ``organ_ids.jsonl`` *as of that moment*.

    PR #5952 section 6: a moment is ``carried`` when the organ-id ledger had started by
    ``taken_at`` AND every multi-part organ id on the snapshot is an id the ledger had
    already assigned by that time. Matching today's ledger would mis-label past days.
    """
    if not organ_id_records:
        return "member_hash"
    if isinstance(snapshot, BodySnapshotV1):
        taken_dt = _parse_utc(snapshot.taken_at or snapshot.atlas_as_of)
        multi_ids = [o.organ_id for o in snapshot.organs if len(o.members) > 1]
    else:
        taken_dt = _parse_utc(snapshot.get("taken_at") or snapshot.get("atlas_as_of"))
        multi_ids = [
            o.get("organ_id") for o in (snapshot.get("organs") or [])
            if o.get("organ_id") and len(o.get("members") or []) > 1
        ]
    if taken_dt is None:
        return "member_hash"

    # Records whose as_of <= taken_at (timezone-normalized datetime comparison)
    assigned_by_then = set()
    for r in organ_id_records:
        r_dt = _parse_utc(r.as_of)
        if r_dt is not None and r_dt <= taken_dt:
            assigned_by_then.add(r.organ_id)
    if not assigned_by_then:
        return "member_hash"
    if not multi_ids:
        return "carried"
    return "carried" if all(oid in assigned_by_then for oid in multi_ids) else "member_hash"


def jaccard(a: set[str], b: set[str]) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _refuse(spec: LensSpecV1) -> None:
    if spec.rung not in RUNGS:
        raise LensError(f"unknown rung {spec.rung!r}")
    if spec.projection not in PROJECTIONS:
        raise LensError(f"unknown projection {spec.projection!r}")
    if spec.projection == "vsm" and spec.rung == "portrait":
        raise LensError("vsm on rung portrait is refused")
    if spec.projection == "time" and not spec.join_at:
        raise LensError("time without join_at is refused")
    if spec.rung == "capacities" and spec.projection not in ("vsm", "structure", "status", "time"):
        raise LensError(f"{spec.projection} on rung capacities is refused")
    if spec.rung == "portrait" and spec.projection not in ("structure", "placement", "status", "time"):
        raise LensError(f"{spec.projection} on rung portrait is refused")


def _part_map(atlas: BodyAtlasV1) -> dict[str, PartV1]:
    return {p.part_id: p for p in atlas.parts}


def _organ_of(atlas: BodyAtlasV1, part_id: str) -> OrganV1 | None:
    for organ in atlas.organs:
        if part_id in organ.members:
            return organ
    return None


def _clean_facts(facts: dict[str, str] | None) -> dict[str, str]:
    if not facts:
        return {}
    return {k: str(v) for k, v in facts.items() if k in ALLOWED_FACT_KEYS and str(v) != ""}


def _node(id_: str, rung: str, kind: str, *, status: str | None = None,
          cites: list[str] | None = None, facts: dict[str, str] | None = None) -> LensNodeV1:
    return LensNodeV1(
        id=id_, rung=rung, label=id_, kind=kind, status=status,
        cites=list(cites or []), facts=_clean_facts(facts),
    )


def _hosts(atlas: BodyAtlasV1) -> list[PartV1]:
    return [p for p in atlas.parts if p.kind == "host"]


def _host_placed_counts(atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> dict[str, tuple[int, int]]:
    totals: dict[str, set[str]] = {}
    live: dict[str, set[str]] = {}
    for flow in atlas.flows:
        if flow.relation != "runs_on":
            continue
        totals.setdefault(flow.target, set()).add(flow.source)
        src = parts.get(flow.source)
        if src and src.status == "live":
            live.setdefault(flow.target, set()).add(flow.source)
    return {hid: (len(s), len(live.get(hid, ()))) for hid, s in totals.items()}


def _visible_parts(atlas: BodyAtlasV1, *, focus_id: str | None) -> list[PartV1]:
    out = []
    for part in atlas.parts:
        if part.status == "transient" and part.part_id != focus_id:
            continue
        out.append(part)
    return out


CapacityLike = CapacityReadingV1 | CachedCapacitiesV1


def role_rows(reading: CapacityLike | None) -> list[RoleEvidenceV1 | CachedRoleV1]:
    """One row per (part, job), the strongest word winning: a rule, then Juniper's confirmation, then Orion's checked
    claim, then a bare candidate. Any other shape is refused: it would read as "nobody holds anything"."""
    if reading is None:
        return []
    if isinstance(reading, CapacityReadingV1):
        rows = [*reading.roles, *reading.confirmed, *reading.claimed]
    elif isinstance(reading, CachedCapacitiesV1):
        rows = list(reading.roles)
    else:
        raise LensError(f"not a capacity reading: {type(reading).__name__}")
    best: dict[tuple[str, str], RoleEvidenceV1 | CachedRoleV1] = {}
    for r in rows:
        key = (r.part_id, r.role)
        if key not in best or _STRENGTH_ORDER.index(r.strength) < _STRENGTH_ORDER.index(best[key].strength):
            best[key] = r
    return list(best.values())


def capacity_holders(reading: CapacityLike | None, *, rules_only: bool = False) -> dict[str, list[str]]:
    """cap id -> the parts that hold it. A candidate holds nothing, as in ``capacities.holders`` and the portrait."""
    holders: dict[str, list[str]] = {cap: [] for cap in CAP_IDS}
    for r in role_rows(reading):
        cap = JOB_TO_CAP.get(r.role)
        if r.strength == "candidate" or (rules_only and r.strength != "rule"):
            continue
        if cap and r.part_id not in holders[cap]:
            holders[cap].append(r.part_id)
    return holders


def held_by(reading: CapacityLike | None) -> dict[str, str]:
    """part id -> who says it holds each of its jobs."""
    out: dict[str, list[str]] = {}
    for r in role_rows(reading):
        if r.strength != "candidate" and r.role in JOB_TO_CAP:
            out.setdefault(r.part_id, []).append(f"{r.role} {STRENGTH_WORDS[r.strength]}")
    return {pid: ", ".join(said) for pid, said in out.items()}


def candidates_of(reading: CapacityLike | None) -> dict[str, str]:
    """cap id -> parts a rule only suggests for it. Named on the capacity, never drawn as holders."""
    out: dict[str, list[str]] = {}
    for r in role_rows(reading):
        if r.strength == "candidate" and r.role in JOB_TO_CAP:
            out.setdefault(JOB_TO_CAP[r.role], []).append(f"{r.part_id} ({r.role})")
    return {cap: ", ".join(names) for cap, names in out.items()}


def _ledgers_read(reading: CapacityLike) -> bool:
    return reading.ledgers_read if isinstance(reading, CachedCapacitiesV1) else bool(reading.capacities)


def reader_change(now: BodyAtlasV1, past: BodyAtlasV1) -> list[UnreadV1]:
    """Sources whose read differs between two atlases (read then and not now, or the other way round)."""
    a = {r.name: r.status for r in past.sources.reads}
    b = {r.name: r.status for r in now.sources.reads}
    return [UnreadV1(source=name, detail=f"{a.get(name, 'not tried')} on {past.as_of[:10]}, "
                                         f"{b.get(name, 'not tried')} on {now.as_of[:10]}")
            for name in sorted(a.keys() | b.keys()) if a.get(name) != b.get(name)]


def _reader_change_note(changes: list[UnreadV1]) -> str:
    if not changes:
        return ""
    return (f"What could be read changed between the two days ({len(changes)} source(s), first: {changes[0].source}). "
            "Some of what is listed as born or gone may be the reader, not the body. ")


def _assert_unique_flows(atlas: BodyAtlasV1) -> None:
    seen: set[tuple[str, str, str]] = set()
    for flow in atlas.flows:
        key = (flow.source, flow.target, flow.relation)
        if key in seen:
            raise LensError(f"duplicate flow triple {key}")
        seen.add(key)


def _strip_atlas_names(atlas: BodyAtlasV1) -> BodyAtlasV1:
    organs = [o.model_copy(update={"name": None, "named_by": None}) for o in atlas.organs]
    return atlas.model_copy(update={"organs": organs})


def build_lens(
    atlas: BodyAtlasV1,
    spec: LensSpecV1,
    *,
    capacities: CapacityReadingV1 | None = None,
    past: BodySnapshotV1 | dict[str, Any] | None = None,
    id_space: Literal["carried", "member_hash", "mixed"] = "carried",
    past_id_space: Literal["carried", "member_hash"] | None = None,
    organ_id_records: list[OrganIdV1] | None = None,
    past_atlas: BodyAtlasV1 | None = None,
    past_capacities: CapacityLike | None = None,
    words: CachedWordsV1 | None = None,
) -> BodyLensV1:
    """Pure: same atlas and spec give the same lens. Node ids exist in the source.

    ``past_atlas`` / ``past_capacities``: one archived earlier day (``cache_read.read_archive_day``), for the flows
    and capacities rungs in time, which a reminiscence snapshot cannot serve (it has no flows)."""
    _refuse(spec)
    _assert_unique_flows(atlas)
    atlas = _strip_atlas_names(atlas)
    parts = _part_map(atlas)
    unread = unread_of(atlas)
    clean_past = strip_snapshot_names(past) if past is not None else None

    lens = BodyLensV1(
        spec=spec,
        atlas_as_of=atlas.as_of,
        id_space=id_space,
        moments=[{"at": spec.at, "id_space": id_space}],
        unread=unread,
    )

    if spec.projection == "time":
        _fill_time(
            lens, atlas, parts, clean_past,
            past_id_space=past_id_space,
            organ_id_records=organ_id_records,
            past_atlas=past_atlas,
            past_capacities=past_capacities,
            capacities=capacities,
        )
    elif spec.rung == "portrait":
        _fill_portrait(lens, atlas, parts)
    elif spec.rung == "capacities":
        _fill_capacities(lens, atlas, parts, capacities)
    elif spec.rung == "organs":
        _fill_organs(lens, atlas, parts)
    elif spec.rung == "flows":
        _fill_flows(lens, atlas, parts)
    else:
        _fill_parts(lens, atlas, parts)

    if spec.at != "now":
        lens.day_note = past_day_note(atlas)
    if words is not None and words.ledgers_status in ("read", "partial"):
        _apply_words(lens, words)

    lens.nodes.sort(key=lambda n: n.id)
    lens.edges.sort(key=lambda e: e.id)
    lens.inferred_matches.sort(key=lambda m: (m.past_id, m.now_id))
    return lens


def word_for(words: CachedWordsV1, kind: str, ident: str) -> str | None:
    """Orion's own words for one node, or None."""
    if kind == "organ":
        return words.organ_names.get(ident)
    if kind == "capacity":
        return words.capacity_sentences.get(ident)
    if kind in ("whole", "host"):
        return words.portrait_lines.get(ident)
    return None


def stale_rows(words: CachedWordsV1) -> list[dict[str, str]]:
    """One row per written line that no longer holds: the id, why the check broke, and when Orion wrote the line."""
    return sorted(({"id": s.id, "failed": s.failed, "written_at": words.written_at.get(s.id, "")}
                   for s in words.stale), key=lambda x: x["id"])


def unchecked_rows(words: CachedWordsV1) -> list[dict[str, str]]:
    """One row per written line whose check failed while a source it may need was not read."""
    def last(ident: str) -> str:
        got = words.last_check.get(ident)
        if got is None:
            return "no check that could tell is on record"
        return f"it {'held' if got.held else 'failed'} at {got.at[:16]}Z, on the atlas read by {got.writer}"
    return sorted(({"id": s.id, "failed": s.failed, "written_at": words.written_at.get(s.id, ""),
                    "last_check": last(s.id)} for s in words.unchecked), key=lambda x: x["id"])


DECLARED_ONLY = "holds, but what runs there is declared, not observed"


def unworn_rows(words: CachedWordsV1) -> list[dict[str, Any]]:
    return [u.model_dump() for u in words.unworn_names]


def past_day_note(atlas: BodyAtlasV1) -> str:
    """For one archived day on its own: a thin day must not read as a quiet body."""
    day, missing = atlas.as_of[:10], unread_of(atlas)
    if not atlas.sources.reads:
        return f"The atlas of {day} does not say which sources it read."
    if not missing:
        return f"On {day} every source that was tried could be read."
    names = ", ".join(u.source for u in missing[:3]) + (f" and {len(missing) - 3} more" if len(missing) > 3 else "")
    return (f"On {day}, {len(missing)} source(s) could not be read: {names}. What is missing here may be the reader, "
            "not the body.")


def _apply_words(lens: BodyLensV1, words: CachedWordsV1) -> None:
    """Patch 4: put Orion's already-checked organ names, capacity sentences, portrait lines, and STALE notices
    onto the lens. Stable ids never move; past snapshot nodes never wear today's names.

    ``wired`` says what happened on this lens, not that the switch is on: ``names`` when an organ here wears a name,
    ``labels`` when any node here wears words, ``stale`` when a stale check ran on at least one written line."""
    named = worded = False
    node_ids = {n.id for n in lens.nodes}
    for node in lens.nodes:
        said = word_for(words, node.kind, node.id)
        if said:
            node.label = said
            if words.written_at.get(node.id):
                node.facts["written_at"] = words.written_at[node.id]
            if node.id in words.declared_only:
                node.facts["evidence"] = DECLARED_ONLY
            worded = True
            named = named or node.kind == "organ"
    lens.stale = [s for s in stale_rows(words)
                  if s["id"] in node_ids or lens.spec.rung in ("portrait", "capacities")]
    lens.unchecked = [s for s in unchecked_rows(words)
                      if s["id"] in node_ids or lens.spec.rung in ("portrait", "capacities")]
    if lens.spec.rung == "organs":
        lens.unworn_names = unworn_rows(words)
    checked = bool(words.capacity_sentences or words.portrait_lines or words.stale)
    lens.wired = {**lens.wired, "labels": worded, "names": named, "stale": checked}
    if worded or lens.stale:
        lens.patch_level = 4


def _fill_portrait(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> None:
    focus = lens.spec.focus_id
    counts = _host_placed_counts(atlas, parts)
    hosts = _hosts(atlas)
    if focus and focus.startswith("host:"):
        hosts = [h for h in hosts if host_portrait_id(h) == focus] or hosts
    lens.nodes.append(_node("whole", "portrait", "whole", cites=list(CAP_IDS)))
    for host in hosts:
        hid = host_portrait_id(host)
        placed_total, placed_live = counts.get(host.part_id, (0, 0))
        facts = {
            "kind": "host",
            "status": host.status,
            "live": str(placed_live),
            "member_count": str(placed_total or host.facts.get("services_observed") or 0),
        }
        lens.nodes.append(_node(hid, "portrait", "host", status=host.status, cites=[host.part_id], facts=facts))
        host_key = hid.removeprefix("host:")
        placed = [o.organ_id for o in atlas.organs if host_key in o.placement]
        for organ_id in placed:
            lens.edges.append(LensEdgeV1(
                id=f"cite:{hid}|{organ_id}", source=hid, target=organ_id, relation="places",
            ))
            if not any(n.id == organ_id for n in lens.nodes):
                organ = next(o for o in atlas.organs if o.organ_id == organ_id)
                live_m = sum(1 for m in organ.members if m in parts and parts[m].status == "live")
                lens.nodes.append(_node(
                    organ_id, "organs", "organ",
                    cites=list(organ.members),
                    facts={"member_count": str(len(organ.members)), "live": str(live_m), "kind": "organ"},
                ))
    lens.counts.append(CountV1(what="hosts", shown=len(hosts), total=len(_hosts(atlas)), picked_by="the focused host"))
    lens.note = "Hosts are rooms. Hosts never join organs."


def _fill_capacities(
    lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1],
    reading: CapacityLike | None,
) -> None:
    holders = capacity_holders(reading)
    said_by = held_by(reading)
    maybe = candidates_of(reading)
    focus = lens.spec.focus_id
    if focus and focus.startswith("cap:") and focus not in CAP_IDS:
        raise LensError(f"unknown capacity {focus}")
    gap_by_cap: dict[str, str] = {}
    if reading is not None:
        for gap in reading.gaps:
            for cap in CAP_IDS:
                job = cap.removeprefix("cap:")
                if gap.gap_id.startswith(f"gap:{job}"):
                    gap_by_cap.setdefault(cap, gap.gap_id)
    for cap in CAP_IDS:
        held = [h for h in holders[cap] if h in parts]
        facts = {"job": cap.removeprefix("cap:")}
        if cap in gap_by_cap:
            facts["gap_id"] = gap_by_cap[cap]
        if cap in maybe:
            facts["candidates"] = maybe[cap]
        lens.nodes.append(_node(cap, "capacities", "capacity", cites=held, facts=facts))
        for part_id in held:
            part = parts[part_id]
            if not any(n.id == part_id for n in lens.nodes):
                lens.nodes.append(_node(
                    part_id, "parts", part.kind, status=part.status,
                    facts={"kind": part.kind, "status": part.status, "held_by": said_by.get(part_id, "")},
                ))
            lens.edges.append(LensEdgeV1(
                id=f"holds:{part_id}|{cap}", source=part_id, target=cap, relation="holds",
            ))
    all_holders = {h for hs in holders.values() for h in hs}
    lens.counts.append(CountV1(what="holding parts", shown=len(all_holders & set(parts)), total=len(all_holders),
                               picked_by="holders this atlas has"))
    lens.note = "A capacity cites holder parts, never an organ."


def _fill_organs(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> None:
    focus = lens.spec.focus_id
    counts = _host_placed_counts(atlas, parts)
    in_focus: list[OrganV1] = []
    if focus and focus.startswith("organ:"):
        in_focus = [o for o in atlas.organs if o.organ_id == focus]
    elif focus and focus.startswith("part:"):
        in_focus = [o for o in atlas.organs if focus in o.members][:1]
    elif focus and focus.startswith("host:"):
        in_focus = [o for o in atlas.organs if focus.removeprefix("host:") in o.placement]
    organs = in_focus or list(atlas.organs)

    show_members = bool(focus and not focus.startswith("host:") and len(organs) == 1)
    for organ in organs:
        if len(organ.members) < 2 and not (focus and organ.organ_id == focus):
            continue
        live_m = sum(1 for m in organ.members if m in parts and parts[m].status == "live")
        lens.nodes.append(_node(
            organ.organ_id, "organs", "organ",
            cites=list(organ.members),
            facts={
                "kind": "organ",
                "member_count": str(len(organ.members)),
                "live": str(live_m),
                "placement": ",".join(f"{h}:{n}" for h, n in sorted(organ.placement.items())),
            },
        ))
        if show_members:
            non_hosts = [m for m in organ.members if m in parts and parts[m].kind != "host" and parts[m].status != "transient"]
            ordered: list[str] = []
            if organ.hub in non_hosts:
                ordered.append(organ.hub)
            if focus and focus.startswith("part:") and focus in parts and focus in organ.members and focus not in ordered:
                ordered.append(focus)
            for m in non_hosts:
                if m not in ordered:
                    ordered.append(m)
            named = ", then the focused part" if focus in ordered and focus != organ.hub else ""
            lens.counts.append(CountV1(
                what="members", shown=min(len(ordered), MAX_MEMBER_NODES), total=len(organ.members),
                picked_by=f"hub{named}, then strongest first; transient left out",
            ))
            for member_id in ordered[:MAX_MEMBER_NODES]:
                part = parts[member_id]
                lens.nodes.append(_node(
                    member_id, "parts", part.kind, status=part.status,
                    cites=[], facts={"kind": part.kind, "status": part.status},
                ))
                lens.edges.append(LensEdgeV1(
                    id=f"member:{organ.organ_id}|{member_id}",
                    source=member_id, target=organ.organ_id, relation="member",
                ))
    lens.counts.append(CountV1(
        what="organs", shown=sum(1 for n in lens.nodes if n.kind == "organ"), total=len(atlas.organs),
        picked_by="in focus" if in_focus else "organs of two or more parts",
    ))
    # Hosts sit on a separate layer; never join organs.
    hosts = _hosts(atlas)
    if focus and focus.startswith("host:"):
        hosts = [h for h in hosts if host_portrait_id(h) == focus] or hosts
    for host in hosts:
        hid = host_portrait_id(host)
        placed_total, placed_live = counts.get(host.part_id, (0, 0))
        lens.nodes.append(_node(
            hid, "portrait", "host", status=host.status, cites=[host.part_id],
            facts={"kind": "host", "status": host.status, "member_count": str(placed_total), "live": str(placed_live)},
        ))
    lens.counts.append(CountV1(what="hosts", shown=len(hosts), total=len(_hosts(atlas)), picked_by="the focused host"))
    node_ids = {n.id for n in lens.nodes}
    for flow in atlas.organ_flows:
        if flow.source in node_ids and flow.target in node_ids:
            lens.edges.append(LensEdgeV1(
                id=flow_id(flow.source, flow.target, "organ_flow"),
                source=flow.source, target=flow.target, relation="organ_flow", weight=flow.weight,
            ))
    lens.note = "Organs are clusters. Hosts sit on a second layer and are not members."


def pick_connected_members(
    live_parts: list[PartV1],
    dim_parts: list[PartV1],
    flows: list[Any],
    *,
    seeds: tuple[str | None, ...] = (),
    live_quota: int,
    dim_quota: int,
) -> list[PartV1]:
    """Pick live + dim organ members by expanding along strongest intra-organ flows from ``seeds``.

    Avoids drawing disconnected alphabetical slices of a large organ when real internal wiring exists.
    """
    visible_ids = {p.part_id for p in live_parts} | {p.part_id for p in dim_parts}
    adj: dict[str, dict[str, float]] = {pid: {} for pid in visible_ids}
    total_w: dict[str, float] = {pid: 0.0 for pid in visible_ids}
    for f in flows:
        if f.source in visible_ids and f.target in visible_ids and f.source != f.target:
            w = float(getattr(f, "weight", 1.0) or 0.0)
            adj[f.source][f.target] = adj[f.source].get(f.target, 0.0) + w
            adj[f.target][f.source] = adj[f.target].get(f.source, 0.0) + w
            total_w[f.source] += w
            total_w[f.target] += w

    live_by_id = {p.part_id: p for p in live_parts}
    picked_live: list[PartV1] = []
    picked_ids: set[str] = set()
    for seed in seeds:
        if seed and seed in live_by_id and seed not in picked_ids and len(picked_live) < live_quota:
            picked_live.append(live_by_id[seed])
            picked_ids.add(seed)
    rem_live = [p for p in live_parts if p.part_id not in picked_ids]
    while len(picked_live) < live_quota and rem_live:
        if not picked_ids:
            best = min(rem_live, key=lambda p: (-total_w[p.part_id], p.part_id))
        else:
            best = min(
                rem_live,
                key=lambda p: (
                    -sum(adj[p.part_id].get(pid, 0.0) for pid in picked_ids),
                    -total_w[p.part_id],
                    p.part_id,
                ),
            )
        picked_live.append(best)
        picked_ids.add(best.part_id)
        rem_live = [p for p in rem_live if p.part_id != best.part_id]

    dim_ranked = sorted(
        dim_parts,
        key=lambda p: (
            -sum(adj[p.part_id].get(pid, 0.0) for pid in picked_ids),
            -total_w[p.part_id],
            p.part_id,
        ),
    )
    return picked_live + dim_ranked[:dim_quota]


def _fill_parts(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> None:
    focus = lens.spec.focus_id
    chosen: list[PartV1]
    what, total, picked_by = "parts", 0, "transient left out"
    if focus and focus.startswith("organ:"):
        organ = next((o for o in atlas.organs if o.organ_id == focus), None)
        ids = organ.members if organ else []
        visible = [parts[i] for i in ids if i in parts and parts[i].kind != "host" and parts[i].status != "transient"]
        live_v = [p for p in visible if p.status == "live"]
        dim_v = [p for p in visible if p.status != "live"]
        dim_quota = min(len(dim_v), 8)
        what, total = "members", len(ids)
        picked_by = "hub + strongest internal flows, plus up to 8 dim; transient left out"
        chosen = pick_connected_members(
            live_v, dim_v, atlas.flows,
            seeds=(organ.hub if organ else None,),
            live_quota=MAX_MEMBER_NODES - dim_quota,
            dim_quota=dim_quota,
        )
    elif focus and focus.startswith("host:"):
        host_part_id = f"part:{focus}"
        placed_ids = sorted({f.source for f in atlas.flows if f.relation == "runs_on" and f.target == host_part_id})
        chosen = [parts[i] for i in placed_ids if i in parts and parts[i].status != "transient"][:MAX_MEMBER_NODES]
        what, total, picked_by = "parts placed here", len(placed_ids), "first by id; transient left out"
    elif focus and focus.startswith("part:") and focus in parts:
        chosen = [parts[focus]]
        what = ""  # one part, asked for by id
        if lens.spec.projection in ("placement", "structure"):
            for flow in atlas.flows:
                if flow.relation == "runs_on" and flow.source == focus and flow.target in parts:
                    chosen.append(parts[flow.target])
                    lens.edges.append(LensEdgeV1(
                        id=flow_id(flow.source, flow.target, flow.relation),
                        source=flow.source, target=flow.target, relation=flow.relation, weight=flow.weight,
                    ))
    else:
        everything = [p for p in atlas.parts if p.kind != "host"]
        chosen = [p for p in _visible_parts(atlas, focus_id=focus) if p.kind != "host"][:MAX_MEMBER_NODES]
        total, picked_by = len(everything), "first in atlas order; transient left out"
    if what:
        lens.counts.append(CountV1(what=what, shown=len(chosen), total=total, picked_by=picked_by))

    chosen_ids = {p.part_id for p in chosen}
    host_by_part = {f.source: f.target for f in atlas.flows if f.relation == "runs_on"}
    for part in chosen:
        facts = {"kind": part.kind, "status": part.status}
        if part.part_id in host_by_part:
            facts["host"] = host_by_part[part.part_id]
        lens.nodes.append(_node(part.part_id, "parts", part.kind, status=part.status, facts=facts))

    # Include real intra-group flows when viewing multiple parts (e.g. an organ's members).
    if len(chosen) > 1 and not lens.edges:
        intra = [f for f in atlas.flows if f.source in chosen_ids and f.target in chosen_ids and f.source != f.target]
        intra.sort(key=lambda f: (-f.weight, f.source, f.target, f.relation))
        lens.counts.append(CountV1(what="flows between them", shown=min(len(intra), MAX_FLOW_EDGES), total=len(intra),
                                   picked_by="highest weight"))
        for f in intra[:MAX_FLOW_EDGES]:
            lens.edges.append(LensEdgeV1(
                id=flow_id(f.source, f.target, f.relation),
                source=f.source, target=f.target, relation=f.relation, weight=f.weight,
            ))
    lens.note = "Default parts lens hides transient parts. Status colours live, dormant, declared_only."


def _fill_flows(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> None:
    focus = lens.spec.focus_id
    flows = list(atlas.flows)
    if focus:
        flows = [f for f in flows if f.source == focus or f.target == focus]
    total = len(flows)
    flows = sorted(flows, key=lambda f: (-f.weight, f.source, f.target, f.relation))[:MAX_FLOW_EDGES]
    lens.counts.append(CountV1(what="flows", shown=len(flows), total=total, picked_by="highest weight"))
    ids: set[str] = set()
    if focus:
        ids.add(focus)
    for flow in flows:
        ids.add(flow.source)
        ids.add(flow.target)
        lens.edges.append(LensEdgeV1(
            id=flow_id(flow.source, flow.target, flow.relation),
            source=flow.source, target=flow.target, relation=flow.relation, weight=flow.weight,
        ))
    for part_id in sorted(ids):
        part = parts.get(part_id)
        if part is None:
            continue
        lens.nodes.append(_node(
            part.part_id, "parts", part.kind, status=part.status,
            facts={"kind": part.kind, "status": part.status},
        ))
    lens.note = "Flows are directed paths. A snapshot has no flows, so a time lens on this rung has no history yet."


def _resolve_past_id_space(
    past: BodySnapshotV1 | None,
    *,
    past_id_space: Literal["carried", "member_hash"] | None,
    organ_id_records: list[OrganIdV1] | None,
    now_id_space: Literal["carried", "member_hash", "mixed"],
) -> Literal["carried", "member_hash"]:
    if past_id_space is not None:
        return past_id_space
    if past is None:
        return "member_hash" if now_id_space == "member_hash" else "carried"
    if organ_id_records is not None:
        return moment_id_space(past, organ_id_records)
    # Without an organ-id ledger passed in, assume same space as now for unit fixtures.
    return "member_hash" if now_id_space == "member_hash" else "carried"


def _fill_time(
    lens: BodyLensV1,
    atlas: BodyAtlasV1,
    parts: dict[str, PartV1],
    past: BodySnapshotV1 | None,
    *,
    past_id_space: Literal["carried", "member_hash"] | None,
    organ_id_records: list[OrganIdV1] | None,
    past_atlas: BodyAtlasV1 | None = None,
    past_capacities: CapacityLike | None = None,
    capacities: CapacityLike | None = None,
) -> None:
    # Flows and capacities have history only from the daily archive (Patch 6); without a day they say so instead of
    # drawing an empty graph. Portrait has none yet.
    if lens.spec.rung in ("flows", "capacities") and past_atlas is not None:
        lens.moments = [
            {"at": past_atlas.as_of, "id_space": past_id_space or lens.id_space},
            {"at": atlas.as_of, "id_space": lens.id_space},
        ]
        lens.reader_change = reader_change(atlas, past_atlas)
        if lens.spec.rung == "flows":
            _fill_flows_time(lens, atlas, parts, past_atlas)
        else:
            _fill_capacities_time(lens, atlas, parts, capacities, past_capacities, past_atlas)
        return
    if lens.spec.rung in ("flows", "capacities", "portrait"):
        lens.note = f"The {lens.spec.rung} rung has no history yet."
        return

    resolved_past_space = _resolve_past_id_space(
        past, past_id_space=past_id_space, organ_id_records=organ_id_records, now_id_space=lens.id_space,
    )
    past_at = past.taken_at if past is not None else (lens.spec.join_at or "")
    lens.moments = [
        {"at": past_at, "id_space": resolved_past_space},
        {"at": atlas.as_of, "id_space": lens.id_space},
    ]

    # PR #5952 section 6: refuse mixed carried + member_hash joins, naming both dates.
    if past is not None and (lens.id_space == "mixed" or resolved_past_space != lens.id_space):
        raise LensError(
            f"mixed id_space time join refused: {past_at} ({resolved_past_space}) "
            f"vs {atlas.as_of} ({lens.id_space})"
        )

    if past is not None:
        lens.wired = {**lens.wired, "born": True, "gone": True}

    if lens.spec.rung == "parts":
        _fill_parts_time(lens, atlas, parts, past)
        return
    _fill_organ_time(lens, atlas, parts, past)


def _fill_parts_time(
    lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1], past: BodySnapshotV1 | None,
) -> None:
    now_parts = {p.part_id for p in atlas.parts if p.status != "transient"}
    if past is None:
        lens.unread.append(UnreadV1(source="reminiscence_body", detail="no snapshot"))
        lens.note = "No earlier body snapshot. Time is UNREAD, not an empty history."
        return
    past_parts = {pid for pid, st in past.parts.items() if st != "transient"}
    lens.born = sorted(now_parts - past_parts)
    lens.gone = sorted(past_parts - now_parts)
    shown = sorted((lens.born + lens.gone)[:MAX_MEMBER_NODES])
    lens.counts.append(CountV1(what="changed parts", shown=len(shown), total=len(lens.born) + len(lens.gone),
                               picked_by="born, then gone, by id"))
    for pid in shown:
        p = parts.get(pid)
        st = p.status if p else past.parts.get(pid)
        lens.nodes.append(_node(
            pid, "parts", p.kind if p else "part", status=st,
            facts={"kind": p.kind if p else "part", "status": "born" if pid in lens.born else "gone"},
        ))
    lens.note = f"Parts joined by id ({len(lens.born)} born, {len(lens.gone)} gone)."


def _fill_organ_time(
    lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1], past: BodySnapshotV1 | None,
) -> None:
    focus = lens.spec.focus_id
    organ = None
    if focus and focus.startswith("organ:"):
        organ = next((o for o in atlas.organs if o.organ_id == focus), None)
    elif focus and focus.startswith("part:"):
        organ = _organ_of(atlas, focus)
    if organ is None:
        organ = max(atlas.organs, key=lambda o: (len(o.members), o.organ_id), default=None)
    if organ is None:
        lens.note = "No organ to join across days."
        return
    now_members = set(organ.members)
    now_organ_ids = {o.organ_id for o in atlas.organs}
    past_members: set[str] = set()
    past_id = organ.organ_id
    match = None
    if past is None:
        lens.note = "No earlier body snapshot. Time needs a daily snapshot plus now."
        lens.unread.append(UnreadV1(source="reminiscence_body", detail="no snapshot"))
    else:
        match = next((o for o in past.organs if o.organ_id == organ.organ_id), None)
        if match is None:
            # Jaccard >= 0.5 fallback only considers past organs whose id does NOT still exist live.
            best = None
            best_j = 0.0
            for snap in past.organs:
                if snap.organ_id in now_organ_ids:
                    continue
                j = jaccard(now_members, set(snap.members))
                if j > best_j:
                    best_j, best = j, snap
            if best is not None and best_j < CARRY_MIN_OVERLAP and best.organ_id not in now_organ_ids:
                where = {m: o.organ_id for o in atlas.organs for m in o.members if len(o.members) > 1}
                went = sorted({where[m] for m in best.members if m in where})
                if went:
                    lens.related[best.organ_id] = went
            if best is not None and best_j >= CARRY_MIN_OVERLAP:
                match = best
                past_id = best.organ_id
                lens.inferred_matches.append(
                    InferredMatchV1(past_id=best.organ_id, now_id=organ.organ_id, jaccard=round(best_j, 3))
                )
                lens.note = (
                    f"Inferred match {best.organ_id} -> {organ.organ_id} "
                    f"(Jaccard {best_j:.3f}), not identity."
                )
            else:
                if best is not None and best.organ_id not in now_organ_ids:
                    lens.gone.append(best.organ_id)
                lens.born.append(organ.organ_id)
                lens.note = f"{organ.organ_id} had no carried match (overlap < {CARRY_MIN_OVERLAP})."
        if match is not None:
            past_members = set(match.members)
            lens.born = sorted(now_members - past_members)
            lens.gone = sorted(past_members - now_members)
            if not lens.note:
                overlap = jaccard(now_members, past_members)
                lens.note = (
                    f"Same carried organ id both days. Member Jaccard {overlap:.3f}. "
                    "A snapshot has no flows."
                )
    lens.nodes.append(_node(
        organ.organ_id, "organs", "organ",
        cites=sorted(now_members),
        facts={"member_count": str(len(now_members)), "kind": "organ"},
    ))
    if past is not None and match is not None:
        lens.nodes.append(_node(
            f"{past_id}@{past.taken_at}", "organs", "organ_past",
            cites=sorted(past_members),
            facts={"member_count": str(len(past_members)), "kind": "organ"},
        ))
    for part_id in sorted(now_members)[:MAX_MEMBER_NODES]:
        part = parts.get(part_id)
        status = part.status if part else None
        lens.nodes.append(_node(part_id, "parts", part.kind if part else "part", status=status))
    for part_id in lens.born[:12]:
        if not any(n.id == part_id for n in lens.nodes):
            lens.nodes.append(_node(part_id, "parts", "born", status="live", facts={"status": "born"}))
    lens.counts.append(CountV1(what="members", shown=sum(1 for n in lens.nodes if n.id in now_members),
                               total=len(now_members), picked_by="first by id, plus up to 12 born"))


def _flow_map(atlas: BodyAtlasV1) -> dict[str, Any]:
    return {flow_id(f.source, f.target, f.relation): f for f in atlas.flows}


def _fill_flows_time(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1], past: BodyAtlasV1) -> None:
    """Flows born and gone between an archived day and now, keyed by the stable ``flow:`` id (part ids are stable
    across days, so there is no id-space to refuse)."""
    lens.wired = {**lens.wired, "born": True, "gone": True}
    now, then = _flow_map(atlas), _flow_map(past)
    lens.born = sorted(set(now) - set(then))
    lens.gone = sorted(set(then) - set(now))
    ranked = ([now[i] for i in sorted(lens.born, key=lambda i: (-now[i].weight, i))]
              + [then[i] for i in sorted(lens.gone, key=lambda i: (-then[i].weight, i))])
    shown = ranked[:MAX_FLOW_EDGES]
    then_parts = _part_map(past)
    ids: set[str] = set()
    for f in shown:
        ids.update((f.source, f.target))
        lens.edges.append(LensEdgeV1(id=flow_id(f.source, f.target, f.relation), source=f.source, target=f.target,
                                     relation=f.relation, weight=f.weight))
    for pid in sorted(ids):
        part = parts.get(pid) or then_parts.get(pid)
        if part is not None:
            lens.nodes.append(_node(part.part_id, "parts", part.kind, status=part.status,
                                    facts={"kind": part.kind, "status": part.status}))
    lens.counts.append(CountV1(what="changed flows", shown=len(shown), total=len(ranked),
                               picked_by="born first, then gone, highest weight"))
    lens.note = (_reader_change_note(lens.reader_change) + f"Flows joined by id against the atlas of {past.as_of[:10]}: {len(lens.born)} born, "
                 f"{len(lens.gone)} gone, {len(set(now) & set(then))} kept.")


def _fill_capacities_time(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1],
                          reading: CapacityLike | None, past_reading: CapacityLike | None, past: BodyAtlasV1) -> None:
    """Who holds which job, now against an archived day: ``holds:<part>|<cap>`` born and gone."""
    if reading is None or past_reading is None:
        lens.unread.append(UnreadV1(source="capacities", detail="no capacity reading on one of the two days"))
        lens.note = "UNREAD: capacities could not be read on one of the two days. This is not an empty history."
        return
    lens.wired = {**lens.wired, "born": True, "gone": True}
    # One day may have read the confirmation and claim ledgers and the other not; then only the rules compare.
    rules_only = _ledgers_read(reading) != _ledgers_read(past_reading)

    def pairs(r: CapacityLike) -> set[tuple[str, str]]:
        return {(h, cap) for cap, hs in capacity_holders(r, rules_only=rules_only).items() for h in hs}
    now, then = pairs(reading), pairs(past_reading)
    hid = lambda pc: f"holds:{pc[0]}|{pc[1]}"  # noqa: E731
    lens.born = sorted(hid(x) for x in now - then)
    lens.gone = sorted(hid(x) for x in then - now)
    changed = sorted(now ^ then)
    then_parts = _part_map(past)
    seen: set[str] = set()
    for part_id, cap in changed[:MAX_FLOW_EDGES]:
        lens.edges.append(LensEdgeV1(id=hid((part_id, cap)), source=part_id, target=cap, relation="holds"))
        for ident, kind in ((part_id, "part"), (cap, "capacity")):
            if ident in seen:
                continue
            seen.add(ident)
            if kind == "capacity":
                lens.nodes.append(_node(ident, "capacities", "capacity"))
            else:
                part = parts.get(ident) or then_parts.get(ident)
                lens.nodes.append(_node(ident, "parts", part.kind if part else "part",
                                        status=part.status if part else None))
    lens.counts.append(CountV1(what="changed holders", shown=min(len(changed), MAX_FLOW_EDGES), total=len(changed),
                               picked_by="by id"))
    only = ("Confirmed and claimed holders were read on only one of the two days, so only rule-held jobs are compared. "
            if rules_only else "")
    lens.note = (_reader_change_note(lens.reader_change) + only + f"Job holders joined against the atlas of {past.as_of[:10]}: {len(lens.born)} born, "
                 f"{len(lens.gone)} gone, {len(now & then)} kept.")


def build_past_lens(
    past: BodySnapshotV1 | dict[str, Any],
    spec: LensSpecV1,
    *,
    id_space: Literal["carried", "member_hash"],
) -> BodyLensV1:
    """One earlier day from a reminiscence snapshot alone (``at=<day>``, no archive): the parts and organs rungs, ids
    and statuses only. A snapshot has no flows, capacities or portrait, so those rungs are refused, not drawn empty."""
    _refuse(spec)
    if spec.rung not in ("parts", "organs"):
        raise LensError(f"a snapshot of a past day has no {spec.rung}: the {spec.rung} rung keeps a day only from the daily archive")
    snap = strip_snapshot_names(past)
    lens = BodyLensV1(
        spec=spec, atlas_as_of=snap.atlas_as_of, id_space=id_space,
        moments=[{"at": snap.taken_at, "id_space": id_space}],
    )
    if spec.rung == "parts":
        live = sorted(pid for pid, st in snap.parts.items() if st != "transient" and not pid.startswith("part:host:"))
        for pid in live[:MAX_MEMBER_NODES]:
            lens.nodes.append(_node(pid, "parts", "part", status=snap.parts[pid], facts={"status": snap.parts[pid]}))
        lens.counts.append(CountV1(what="parts", shown=min(len(live), MAX_MEMBER_NODES), total=len(live),
                                   picked_by="first by id; transient left out"))
    else:
        multi = sorted((o for o in snap.organs if len(o.members) > 1), key=lambda o: (-len(o.members), o.organ_id))
        for o in multi:
            lens.nodes.append(_node(o.organ_id, "organs", "organ", cites=sorted(o.members),
                                    facts={"member_count": str(len(o.members)), "kind": "organ"}))
        lens.counts.append(CountV1(what="organs", shown=len(multi), total=len(snap.organs),
                                   picked_by="organs of two or more parts"))
    lens.nodes.sort(key=lambda n: n.id)
    lens.day_note = f"The snapshot of {snap.taken_at[:10]} does not record which sources could be read that day."
    lens.note = (f"Snapshot of {snap.taken_at[:10]}: ids and statuses only. A snapshot has no flows, capacities or "
                 "portrait; the id space is that day's own.")
    return lens
