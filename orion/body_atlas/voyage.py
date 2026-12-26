"""Eight-lens body voyage over a live carried atlas.

A lens is a rung plus a projection. This module is pure: same atlas, same JSON.
Labels are the stable ids. Organ names, capacity sentences, portrait lines, and
reminiscence hop text stay out. Hosts never sit inside organs.

Voyage order: portrait placement → capacities VSM → holding part → organ
membership → members → part flows → organs placement → time/4D.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from orion.body_atlas.capacities import CapacityReadingV1, read_capacities
from orion.body_atlas.model import BodyAtlasV1, OrganV1, PartV1
from orion.body_atlas.reminiscence import load_bodies

CAP_IDS = ("cap:s1", "cap:s2", "cap:s3", "cap:s4", "cap:s5", "cap:metabolism")
JOB_TO_CAP = {"S1": "cap:s1", "S2": "cap:s2", "S3": "cap:s3", "S3*": "cap:s3",
              "S4": "cap:s4", "S5": "cap:s5", "metabolism": "cap:metabolism"}
MEMBER_DRAW_CAP = 24
FLOW_DRAW_CAP = 12
ORGAN_DRAW_CAP = 12


def flow_id(source: str, target: str, relation: str) -> str:
    return f"flow:{source}|{target}|{relation}"


def portrait_id(part: PartV1) -> str:
    """Portrait subjects are ``host:<name>``. Atlas host parts are ``part:host:<name>``."""
    if part.name.startswith("host:"):
        return part.name
    if part.part_id.startswith("part:host:"):
        return part.part_id[len("part:"):]
    return f"host:{part.name}"


def _as_atlas(atlas: BodyAtlasV1 | dict[str, Any]) -> BodyAtlasV1:
    if isinstance(atlas, BodyAtlasV1):
        return atlas
    return BodyAtlasV1.model_validate(atlas)


def _strip_names(atlas: BodyAtlasV1) -> BodyAtlasV1:
    organs = [o.model_copy(update={"name": None, "named_by": None}) for o in atlas.organs]
    return atlas.model_copy(update={"organs": organs})


def _unread(atlas: BodyAtlasV1) -> list[dict[str, str]]:
    out = []
    for read in atlas.sources.reads:
        if read.status in ("unread", "partial"):
            out.append({"source": read.name, "detail": read.detail, "status": read.status})
    return out


def _part_map(atlas: BodyAtlasV1) -> dict[str, PartV1]:
    return {p.part_id: p for p in atlas.parts}


def _hosts(atlas: BodyAtlasV1) -> list[PartV1]:
    return [p for p in atlas.parts if p.kind == "host"]


def _node(ident: str, *, kind: str, status: str | None = None, rung: str,
          cites: list[str] | None = None, facts: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": ident,
        "label": ident,
        "kind": kind,
        "status": status,
        "rung": rung,
        "cites": list(cites or []),
        "facts": dict(facts or {}),
    }


def _edge(source: str, target: str, relation: str, weight: float = 1.0) -> dict[str, Any]:
    return {
        "id": flow_id(source, target, relation),
        "source": source,
        "target": target,
        "relation": relation,
        "weight": weight,
    }


def _s2_holder(reading: CapacityReadingV1, atlas: BodyAtlasV1) -> str | None:
    rules = [r.part_id for r in reading.roles if r.role == "S2" and r.strength == "rule"]
    if rules:
        return rules[0]
    claimed = [r.part_id for r in reading.roles if r.role == "S2"]
    if claimed:
        return claimed[0]
    # No S2 holder on this read: walk from the largest organ's hub, still a live id.
    if atlas.organs:
        return max(atlas.organs, key=lambda o: (len(o.members), o.organ_id)).hub
    return None


def _organ_of(atlas: BodyAtlasV1, part_id: str | None) -> OrganV1 | None:
    if not part_id:
        return None
    for organ in atlas.organs:
        if part_id in organ.members:
            return organ
    return None


def _runs_on(atlas: BodyAtlasV1, part_id: str | None) -> str | None:
    if not part_id:
        return None
    for flow in atlas.flows:
        if flow.source == part_id and flow.relation == "runs_on":
            return flow.target
    return None


def _frame(n: int, title: str, rung: str, projection: str, *, focus_id: str | None,
           nodes: list[dict[str, Any]], edges: list[dict[str, Any]], note: str,
           unread: list[dict[str, str]] | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    ids = [node["id"] for node in nodes]
    for edge in edges:
        if edge["id"] not in ids:
            ids.append(edge["id"])
    unread_list = list(unread or [])
    lens = {
        "nodes": nodes,
        "edges": edges,
        "note": note,
        "unread": unread_list,
        "ids": ids,
    }
    if extra:
        lens.update(extra)
    out = {
        "n": n,
        "title": title,
        "rung": rung,
        "projection": projection,
        "focus_id": focus_id,
        "nodes": nodes,
        "edges": edges,
        "note": note,
        "ids": ids,
        "unread": unread_list,
        "spec": {
            "rung": rung,
            "projection": projection,
            "focus_id": focus_id,
            "at": "now",
            "join_at": (extra or {}).get("join_at"),
        },
        "lens": lens,
    }
    if extra:
        out.update(extra)
    return out


def _holders_by_cap(reading: CapacityReadingV1) -> dict[str, list[str]]:
    held: dict[str, list[str]] = {cap: [] for cap in CAP_IDS}
    for role in reading.roles:
        cap = JOB_TO_CAP.get(role.role)
        if cap and role.part_id not in held[cap]:
            held[cap].append(role.part_id)
    return held


def build_voyage(
    atlas: BodyAtlasV1 | dict[str, Any],
    *,
    reading: CapacityReadingV1 | None = None,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project one live atlas into the eight voyage frames.

    ``snapshot`` is an optional earlier body snapshot: ``taken_at``, ``parts``,
    ``organs`` (id + members). Names on that snapshot are ignored.
    """
    atlas = _strip_names(_as_atlas(atlas))
    reading = reading or read_capacities(atlas)
    parts = _part_map(atlas)
    unread = _unread(atlas)
    hosts = _hosts(atlas)
    holder = _s2_holder(reading, atlas)
    organ = _organ_of(atlas, holder)
    host_part = _runs_on(atlas, holder)
    holders = _holders_by_cap(reading)

    # 1. Portrait / placement: whole + hosts as rooms. Hosts never join organs.
    portrait_nodes = [_node("whole", kind="whole", rung="portrait",
                            cites=[portrait_id(h) for h in hosts])]
    for host in hosts:
        portrait_nodes.append(_node(
            portrait_id(host), kind="host", status=host.status, rung="portrait",
            cites=[host.part_id],
            facts={"part_id": host.part_id, "live_members": host.facts.get("running", "")},
        ))
    frames = [_frame(
        1, "Portrait", "portrait", "placement", focus_id="whole",
        nodes=portrait_nodes, edges=[],
        note="Hosts are rooms. Hosts never join organs.",
        unread=unread,
    )]

    # 2. Capacities / VSM: cap ids and holder parts. A capacity cites parts, never an organ.
    cap_nodes = []
    cap_edges = []
    for cap in CAP_IDS:
        cap_nodes.append(_node(cap, kind="capacity", rung="capacities", cites=holders[cap],
                               facts={"job": cap.split(":", 1)[1]}))
        for part_id in holders[cap]:
            part = parts.get(part_id)
            cap_nodes.append(_node(part_id, kind=part.kind if part else "part",
                                   status=part.status if part else None, rung="capacities"))
            cap_edges.append(_edge(part_id, cap, "holds"))
    # unique nodes, keep first
    seen: set[str] = set()
    uniq_nodes = []
    for node in cap_nodes:
        if node["id"] not in seen:
            seen.add(node["id"])
            uniq_nodes.append(node)
    frames.append(_frame(
        2, "Capacity", "capacities", "vsm", focus_id="cap:s2",
        nodes=uniq_nodes, edges=cap_edges,
        note="A capacity cites holder parts, never an organ.",
        unread=unread,
    ))

    # 3. Holding part on its host.
    hold_nodes = []
    hold_edges = []
    if holder and holder in parts:
        p = parts[holder]
        hold_nodes.append(_node(holder, kind=p.kind, status=p.status, rung="parts",
                                facts={"kind": p.kind, "status": p.status}))
        if host_part:
            hp = parts.get(host_part)
            hold_nodes.append(_node(host_part, kind="host",
                                    status=hp.status if hp else None, rung="parts"))
            hold_edges.append(_edge(holder, host_part, "runs_on"))
    frames.append(_frame(
        3, "Holder", "parts", "placement", focus_id=holder,
        nodes=hold_nodes, edges=hold_edges,
        note="Placement is a separate axis from organ membership.",
        unread=unread,
    ))

    # 4. Organ reached by membership. Hosts stay outside.
    mem_nodes = []
    mem_edges = []
    if organ:
        shown = [m for m in organ.members if m in parts and parts[m].kind != "host"][:6]
        mem_nodes.append(_node(organ.organ_id, kind="organ", rung="organs", cites=list(organ.members),
                               facts={"member_count": len(organ.members), "hub": organ.hub,
                                      "member_hash": organ.member_hash}))
        for mid in shown:
            p = parts[mid]
            mem_nodes.append(_node(mid, kind=p.kind, status=p.status, rung="organs"))
            mem_edges.append(_edge(organ.organ_id, mid, "member"))
        for host in hosts:
            if host.status == "live":
                mem_nodes.append(_node(portrait_id(host), kind="host", status=host.status,
                                       rung="organs", facts={"not_a_member": True}))
    frames.append(_frame(
        4, "Organ", "organs", "structure", focus_id=organ.organ_id if organ else None,
        nodes=mem_nodes, edges=mem_edges,
        note="There is no capacity-to-organ cite. The next step is atlas membership.",
        unread=unread,
    ))

    # 5. Organ members as parts. Transient parts stay off the default lens.
    member_nodes = []
    if organ:
        visible = []
        for mid in organ.members:
            p = parts.get(mid)
            if p is None or p.kind == "host" or p.status == "transient":
                continue
            visible.append(p)
        for p in visible[:MEMBER_DRAW_CAP]:
            member_nodes.append(_node(p.part_id, kind=p.kind, status=p.status, rung="parts"))
    frames.append(_frame(
        5, "Members", "parts", "status", focus_id=organ.organ_id if organ else None,
        nodes=member_nodes, edges=[],
        note="Default parts lens hides transient parts. Live is brighter; dormant and declared_only are dimmer.",
        unread=unread,
        extra={"member_total": len(organ.members) if organ else 0,
               "drawn": len(member_nodes)},
    ))

    # 6. One part's flows.
    flow_nodes = []
    flow_edges = []
    if holder:
        related = [f for f in atlas.flows if f.source == holder or f.target == holder]
        related.sort(key=lambda f: (-f.weight, f.source, f.target, f.relation))
        ids_needed = {holder}
        for flow in related[:FLOW_DRAW_CAP]:
            ids_needed.add(flow.source)
            ids_needed.add(flow.target)
            flow_edges.append({
                "id": flow_id(flow.source, flow.target, flow.relation),
                "source": flow.source,
                "target": flow.target,
                "relation": flow.relation,
                "weight": flow.weight,
            })
        for ident in ids_needed:
            p = parts.get(ident)
            flow_nodes.append(_node(ident, kind=p.kind if p else "part",
                                    status=p.status if p else None, rung="flows"))
    frames.append(_frame(
        6, "Flows", "flows", "structure", focus_id=holder,
        nodes=flow_nodes, edges=flow_edges,
        note="Flows are directed paths. UNREAD sources are missing, not empty.",
        unread=unread,
        extra={"flow_total": sum(1 for f in atlas.flows if holder and (f.source == holder or f.target == holder))},
    ))

    # 7. Organs above host rooms.
    ranked = sorted(atlas.organs, key=lambda o: (-len(o.members), o.organ_id))
    place_nodes = []
    place_edges = []
    for o in ranked[:ORGAN_DRAW_CAP]:
        place_nodes.append(_node(o.organ_id, kind="organ", rung="organs", cites=list(o.members),
                                 facts={"member_count": len(o.members),
                                        "live_members": sum(1 for m in o.members
                                                            if m in parts and parts[m].status == "live")}))
    for flow in atlas.organ_flows:
        if flow.source in {n["id"] for n in place_nodes} and flow.target in {n["id"] for n in place_nodes}:
            place_edges.append(_edge(flow.source, flow.target, "organ_flow", flow.weight))
    for host in hosts:
        place_nodes.append(_node(portrait_id(host), kind="host", status=host.status, rung="organs"))
    frames.append(_frame(
        7, "Placement", "organs", "placement", focus_id=None,
        nodes=place_nodes, edges=place_edges,
        note="Organs are clusters. Hosts sit on a second layer.",
        unread=unread,
        extra={"organ_total": len(atlas.organs), "modularity": atlas.stats.modularity},
    ))

    # 8. Time: join by carried id. Snapshot names stay stripped.
    time_nodes = []
    born: list[str] = []
    gone: list[str] = []
    time_note = "4D here is the body across days, joined by id."
    then_at = None
    if snapshot and organ:
        then_at = snapshot.get("taken_at") or snapshot.get("atlas_as_of")
        then_organs = {o.get("organ_id"): o for o in snapshot.get("organs") or [] if o.get("organ_id")}
        then = then_organs.get(organ.organ_id)
        now_members = set(organ.members)
        if then is None:
            time_note = (f"{organ.organ_id} is not on the earlier snapshot as that carried id. "
                         "A missing snapshot id is not drawn as gone.")
        else:
            then_members = set(then.get("members") or [])
            born = sorted(now_members - then_members)
            gone = sorted(then_members - now_members)
            time_nodes.append(_node(organ.organ_id, kind="organ", rung="organs",
                                    facts={"then_members": len(then_members),
                                           "now_members": len(now_members),
                                           "id_space": "carried"}))
            for ident in born:
                p = parts.get(ident)
                time_nodes.append(_node(ident, kind=p.kind if p else "part",
                                        status=p.status if p else None, rung="parts",
                                        facts={"born": True}))
        time_extra = {
            "join_at": then_at,
            "born": born,
            "gone": gone,
            "flows_history": False,
            "snapshot_unread": False,
        }
    else:
        time_note = "No earlier body snapshot on this read. Time is UNREAD, not an empty history."
        time_extra = {
            "join_at": None,
            "born": [],
            "gone": [],
            "flows_history": False,
            "snapshot_unread": True,
        }
        if organ:
            time_nodes.append(_node(organ.organ_id, kind="organ", rung="organs",
                                    facts={"now_members": len(organ.members), "id_space": "carried"}))
    frames.append(_frame(
        8, "Time", "organs", "time", focus_id=organ.organ_id if organ else None,
        nodes=time_nodes, edges=[],
        note=time_note + " The flows rung has no history yet.",
        unread=unread,
        extra=time_extra,
    ))

    return {
        "schema_version": "body_voyage.v1",
        "atlas_as_of": atlas.as_of,
        "id_space": "carried",
        "focus": {
            "capacity": "cap:s2",
            "holder": holder,
            "organ": organ.organ_id if organ else None,
            "host": host_part,
        },
        "unread": unread,
        "stats": {
            "parts": atlas.stats.parts_total,
            "organs": atlas.stats.organs,
            "flows": atlas.stats.flows,
            "hosts": atlas.stats.hosts,
            "modularity": atlas.stats.modularity,
        },
        "frames": frames,
        "source": "live_atlas",
        "holder_part": holder,
        "holder_organ": organ.organ_id if organ else None,
        "hosts_never_in_organs": all(
            p.kind != "host" or all(p.part_id not in o.members for o in atlas.organs)
            for p in atlas.parts
        ),
    }


def _self_dir() -> Path:
    ledger = os.environ.get("REMINISCENCE_LEDGER_DIR")
    if ledger:
        return Path(ledger)
    return Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "self"


def latest_snapshot_ids() -> dict[str, Any] | None:
    """Newest daily body snapshot as ids and members. Names stay out. Missing is None."""
    snaps, _skipped = load_bodies(_self_dir() / "reminiscence_body.jsonl")
    if not snaps:
        return None
    snap = snaps[-1]
    return {
        "taken_at": snap.taken_at,
        "atlas_as_of": snap.atlas_as_of,
        "parts": dict(snap.parts),
        "organs": [{"organ_id": o.organ_id, "members": list(o.members)} for o in snap.organs],
    }
