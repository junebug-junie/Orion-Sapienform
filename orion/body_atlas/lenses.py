"""A lens is a rung plus a projection over one body atlas.

Design: ``docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`` (PR #5952).
Local Pydantic, not a bus schema. Ids come from the atlas (and rule-held capacities). Labels
are those ids: this patch does not open the self ledgers. A failed source is ``unread``, never
drawn as empty.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from orion.body_atlas.capacities import CapacityReadingV1
from orion.body_atlas.model import BodyAtlasV1, PartV1
from orion.body_atlas.reminiscence import BodySnapshotV1

RUNGS = ("parts", "flows", "organs", "capacities", "portrait")
PROJECTIONS = ("structure", "placement", "status", "time", "vsm")
CAP_IDS = ("cap:s1", "cap:s2", "cap:s3", "cap:s4", "cap:s5", "cap:metabolism")
JOB_TO_CAP = {
    "S1": "cap:s1",
    "S2": "cap:s2",
    "S3": "cap:s3",
    "S4": "cap:s4",
    "S5": "cap:s5",
    "metabolism": "cap:metabolism",
}
MAX_FLOW_EDGES = 24
MAX_MEMBER_NODES = 36


class LensError(ValueError):
    """The spec cannot be drawn. The message names the refused pair."""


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
    unread: list[UnreadV1] = Field(default_factory=list)
    stale: list[dict[str, str]] = Field(default_factory=list)
    gone: list[str] = Field(default_factory=list)
    born: list[str] = Field(default_factory=list)
    note: str = ""


def flow_id(source: str, target: str, relation: str) -> str:
    return f"flow:{source}|{target}|{relation}"


def host_portrait_id(part: PartV1) -> str:
    name = part.name.removeprefix("host:")
    return f"host:{name}"


def unread_of(atlas: BodyAtlasV1) -> list[UnreadV1]:
    out = []
    for read in atlas.sources.reads:
        if read.status in ("unread", "partial"):
            out.append(UnreadV1(source=read.name, detail=read.detail or read.status))
    return out


def _refuse(spec: LensSpecV1) -> None:
    if spec.rung not in RUNGS:
        raise LensError(f"unknown rung {spec.rung!r}")
    if spec.projection not in PROJECTIONS:
        raise LensError(f"unknown projection {spec.projection!r}")
    if spec.projection == "vsm" and spec.rung == "portrait":
        raise LensError("vsm on rung portrait is refused")
    if spec.projection == "time" and not spec.join_at:
        raise LensError("time without join_at is refused")
    if spec.rung == "capacities" and spec.projection not in ("vsm", "structure", "status"):
        raise LensError(f"{spec.projection} on rung capacities is refused")
    if spec.rung == "portrait" and spec.projection not in ("structure", "placement", "status"):
        raise LensError(f"{spec.projection} on rung portrait is refused")


def _part_map(atlas: BodyAtlasV1) -> dict[str, PartV1]:
    return {p.part_id: p for p in atlas.parts}


def _organ_of(atlas: BodyAtlasV1, part_id: str):
    for organ in atlas.organs:
        if part_id in organ.members:
            return organ
    return None


def _node(id_: str, rung: str, kind: str, *, status: str | None = None,
          cites: list[str] | None = None, facts: dict[str, str] | None = None) -> LensNodeV1:
    return LensNodeV1(
        id=id_, rung=rung, label=id_, kind=kind, status=status,
        cites=list(cites or []), facts=dict(facts or {}),
    )


def _hosts(atlas: BodyAtlasV1) -> list[PartV1]:
    return [p for p in atlas.parts if p.kind == "host"]


def _visible_parts(atlas: BodyAtlasV1, *, focus_id: str | None) -> list[PartV1]:
    out = []
    for part in atlas.parts:
        if part.status == "transient" and part.part_id != focus_id:
            continue
        out.append(part)
    return out


def _capacity_holders(reading: CapacityReadingV1 | None) -> dict[str, list[str]]:
    holders: dict[str, list[str]] = {cap: [] for cap in CAP_IDS}
    if reading is None:
        return holders
    for role in reading.roles:
        cap = JOB_TO_CAP.get(role.role)
        if cap and role.part_id not in holders[cap]:
            holders[cap].append(role.part_id)
    return holders


def _assert_unique_flows(atlas: BodyAtlasV1) -> None:
    seen: set[tuple[str, str, str]] = set()
    for flow in atlas.flows:
        key = (flow.source, flow.target, flow.relation)
        if key in seen:
            raise LensError(f"duplicate flow triple {key}")
        seen.add(key)


def build_lens(
    atlas: BodyAtlasV1,
    spec: LensSpecV1,
    *,
    capacities: CapacityReadingV1 | None = None,
    past: BodySnapshotV1 | None = None,
    id_space: Literal["carried", "member_hash", "mixed"] = "carried",
) -> BodyLensV1:
    """Pure: same atlas and spec give the same lens. Node ids exist in the source."""
    _refuse(spec)
    _assert_unique_flows(atlas)
    parts = _part_map(atlas)
    unread = unread_of(atlas)
    lens = BodyLensV1(
        spec=spec,
        atlas_as_of=atlas.as_of,
        id_space=id_space,
        moments=[{"at": spec.at, "id_space": id_space}],
        unread=unread,
    )

    if spec.rung == "portrait":
        _fill_portrait(lens, atlas, parts)
    elif spec.rung == "capacities":
        _fill_capacities(lens, atlas, parts, capacities)
    elif spec.rung == "organs":
        if spec.projection == "time":
            _fill_organ_time(lens, atlas, parts, past)
        else:
            _fill_organs(lens, atlas, parts)
    elif spec.rung == "flows":
        _fill_flows(lens, atlas, parts)
    else:
        _fill_parts(lens, atlas, parts)

    lens.nodes.sort(key=lambda n: n.id)
    lens.edges.sort(key=lambda e: e.id)
    return lens


def _fill_portrait(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> None:
    host_ids = []
    lens.nodes.append(_node("whole", "portrait", "whole", cites=list(CAP_IDS)))
    for host in _hosts(atlas):
        hid = host_portrait_id(host)
        host_ids.append(hid)
        facts = {"kind": "host", "status": host.status, "live": host.status}
        running = host.facts.get("services_observed")
        if running:
            facts["member_count"] = running
        lens.nodes.append(_node(hid, "portrait", "host", status=host.status, cites=[host.part_id], facts=facts))
        placed = [o.organ_id for o in atlas.organs if host.name.removeprefix("host:") in o.placement]
        for organ_id in placed:
            lens.edges.append(LensEdgeV1(
                id=f"cite:{hid}|{organ_id}", source=hid, target=organ_id, relation="places",
            ))
            if not any(n.id == organ_id for n in lens.nodes):
                organ = next(o for o in atlas.organs if o.organ_id == organ_id)
                lens.nodes.append(_node(
                    organ_id, "organs", "organ",
                    cites=list(organ.members),
                    facts={"member_count": str(len(organ.members)), "kind": "organ"},
                ))
    lens.nodes[0].cites = list(CAP_IDS)
    lens.note = "Hosts are rooms. Hosts never join organs."


def _fill_capacities(
    lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1],
    reading: CapacityReadingV1 | None,
) -> None:
    holders = _capacity_holders(reading)
    focus = lens.spec.focus_id
    for cap in CAP_IDS:
        held = [h for h in holders[cap] if h in parts]
        lens.nodes.append(_node(cap, "capacities", "capacity", cites=held, facts={"job": cap.removeprefix("cap:")}))
        for part_id in held:
            part = parts[part_id]
            if not any(n.id == part_id for n in lens.nodes):
                lens.nodes.append(_node(
                    part_id, "parts", part.kind, status=part.status,
                    facts={"kind": part.kind, "status": part.status},
                ))
            lens.edges.append(LensEdgeV1(
                id=f"holds:{part_id}|{cap}", source=part_id, target=cap, relation="holds",
            ))
    if focus and focus.startswith("cap:") and focus not in CAP_IDS:
        raise LensError(f"unknown capacity {focus}")
    lens.note = "A capacity cites holder parts, never an organ."


def _fill_organs(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> None:
    focus = lens.spec.focus_id
    organs = list(atlas.organs)
    if focus and focus.startswith("organ:"):
        organs = [o for o in organs if o.organ_id == focus] or organs
    elif focus and focus.startswith("part:"):
        found = _organ_of(atlas, focus)
        organs = [found] if found else organs

    show_members = bool(focus)
    for organ in organs:
        if len(organ.members) < 2 and not (focus and organ.organ_id == focus):
            continue
        lens.nodes.append(_node(
            organ.organ_id, "organs", "organ",
            cites=list(organ.members),
            facts={"kind": "organ", "member_count": str(len(organ.members)),
                   "placement": ",".join(f"{h}:{n}" for h, n in sorted(organ.placement.items()))},
        ))
        if show_members:
            members = [m for m in organ.members if m in parts and parts[m].status != "transient"]
            members = members[:MAX_MEMBER_NODES]
            if focus and focus.startswith("part:") and focus in organ.members and focus not in members:
                members = [focus, *members][:MAX_MEMBER_NODES]
            for member_id in members:
                part = parts[member_id]
                lens.nodes.append(_node(
                    member_id, "parts", part.kind, status=part.status,
                    cites=[], facts={"kind": part.kind, "status": part.status},
                ))
                lens.edges.append(LensEdgeV1(
                    id=f"member:{organ.organ_id}|{member_id}",
                    source=member_id, target=organ.organ_id, relation="member",
                ))
    if lens.spec.projection == "placement" or show_members:
        for host in _hosts(atlas):
            hid = host_portrait_id(host)
            lens.nodes.append(_node(
                hid, "portrait", "host", status=host.status, cites=[host.part_id],
                facts={"kind": "host", "status": host.status},
            ))
    if lens.spec.projection != "placement" or not show_members:
        for flow in atlas.organ_flows:
            if any(n.id == flow.source for n in lens.nodes) and any(n.id == flow.target for n in lens.nodes):
                lens.edges.append(LensEdgeV1(
                    id=flow_id(flow.source, flow.target, "organ_flow"),
                    source=flow.source, target=flow.target, relation="organ_flow", weight=flow.weight,
                ))
    lens.note = "Organs are clusters. Hosts sit on a second layer and are not members."


def _fill_parts(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> None:
    focus = lens.spec.focus_id
    chosen: list[PartV1]
    if focus and focus.startswith("organ:"):
        organ = next((o for o in atlas.organs if o.organ_id == focus), None)
        ids = organ.members if organ else []
        chosen = [parts[i] for i in ids if i in parts and parts[i].status != "transient"]
        chosen = chosen[:MAX_MEMBER_NODES]
    elif focus and focus.startswith("part:") and focus in parts:
        chosen = [parts[focus]]
        if lens.spec.projection == "placement":
            for flow in atlas.flows:
                if flow.relation == "runs_on" and flow.source == focus and flow.target in parts:
                    chosen.append(parts[flow.target])
                    lens.edges.append(LensEdgeV1(
                        id=flow_id(flow.source, flow.target, flow.relation),
                        source=flow.source, target=flow.target, relation=flow.relation, weight=flow.weight,
                    ))
    else:
        chosen = [p for p in _visible_parts(atlas, focus_id=focus) if p.kind != "host"][:MAX_MEMBER_NODES]
    for part in chosen:
        lens.nodes.append(_node(
            part.part_id, "parts", part.kind, status=part.status,
            facts={"kind": part.kind, "status": part.status, **(
                {"host": next((f.target for f in atlas.flows
                               if f.source == part.part_id and f.relation == "runs_on"), "")}
            )},
        ))
    lens.note = "Default parts lens hides transient parts. Status colours live, dormant, declared_only."


def _fill_flows(lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> None:
    focus = lens.spec.focus_id
    flows = list(atlas.flows)
    if focus:
        flows = [f for f in flows if f.source == focus or f.target == focus]
    flows = sorted(flows, key=lambda f: -f.weight)[:MAX_FLOW_EDGES]
    ids = set()
    if focus:
        ids.add(focus)
    for flow in flows:
        ids.add(flow.source)
        ids.add(flow.target)
        lens.edges.append(LensEdgeV1(
            id=flow_id(flow.source, flow.target, flow.relation),
            source=flow.source, target=flow.target, relation=flow.relation, weight=flow.weight,
        ))
    for part_id in ids:
        part = parts.get(part_id)
        if part is None:
            continue
        kind = "host" if part.kind == "host" else part.kind
        node_id = host_portrait_id(part) if part.kind == "host" and lens.spec.projection == "placement" else part.part_id
        # Keep part: ids on the flows rung so flow ids stay joinable.
        lens.nodes.append(_node(
            part.part_id, "parts", kind, status=part.status,
            facts={"kind": part.kind, "status": part.status},
        ))
        _ = node_id
    lens.note = "Flows are directed paths. A snapshot has no flows, so a time lens on this rung has no history yet."


def _fill_organ_time(
    lens: BodyLensV1, atlas: BodyAtlasV1, parts: dict[str, PartV1], past: BodySnapshotV1 | None,
) -> None:
    lens.wired = {**lens.wired, "born": True, "gone": True}
    lens.moments = [
        {"at": (past.taken_at if past else lens.spec.join_at or ""), "id_space": "carried" if past else "member_hash"},
        {"at": atlas.as_of, "id_space": lens.id_space},
    ]
    focus = lens.spec.focus_id
    organ = None
    if focus and focus.startswith("organ:"):
        organ = next((o for o in atlas.organs if o.organ_id == focus), None)
    if organ is None:
        organ = max(atlas.organs, key=lambda o: len(o.members), default=None)
    if organ is None:
        lens.note = "No organ to join across days."
        return
    now_members = set(organ.members)
    past_members: set[str] = set()
    past_id = organ.organ_id
    if past is None:
        lens.note = "No earlier body snapshot. Time needs a daily snapshot plus now."
        lens.unread.append(UnreadV1(source="reminiscence_body", detail="no snapshot"))
    else:
        match = next((o for o in past.organs if o.organ_id == organ.organ_id), None)
        if match is None:
            # Jaccard fallback is labelled, not identity.
            best = None
            best_j = 0.0
            for snap in past.organs:
                inter = len(now_members & set(snap.members))
                union = len(now_members | set(snap.members)) or 1
                j = inter / union
                if j > best_j:
                    best_j, best = j, snap
            if best is not None and best_j >= 0.5:
                match = best
                past_id = best.organ_id
                lens.note = (
                    f"Inferred match {best.organ_id} → {organ.organ_id} "
                    f"(Jaccard {best_j:.3f}), not identity."
                )
            else:
                lens.gone.append(best.organ_id if best else organ.organ_id)
                lens.born.append(organ.organ_id)
        if match is not None:
            past_members = set(match.members)
            lens.born = sorted(now_members - past_members)
            lens.gone = sorted(past_members - now_members)
            if not lens.note:
                kept = len(now_members & past_members)
                union = len(now_members | past_members) or 1
                lens.note = (
                    f"Same carried organ id both days. Member Jaccard {kept / union:.3f}. "
                    "A snapshot has no flows."
                )
    lens.nodes.append(_node(
        organ.organ_id, "organs", "organ",
        cites=sorted(now_members),
        facts={"member_count": str(len(now_members)), "kind": "organ"},
    ))
    if past is not None:
        lens.nodes.append(_node(
            f"{past_id}@{past.taken_at}", "organs", "organ_past",
            cites=sorted(past_members),
            facts={"member_count": str(len(past_members)), "kind": "organ", "host": past.taken_at},
        ))
    for part_id in sorted(now_members)[:MAX_MEMBER_NODES]:
        part = parts.get(part_id)
        status = part.status if part else None
        lens.nodes.append(_node(part_id, "parts", part.kind if part else "part", status=status))
    for part_id in lens.born[:12]:
        if not any(n.id == part_id for n in lens.nodes):
            lens.nodes.append(_node(part_id, "parts", "born", status="live", facts={"status": "born"}))
