"""Eight-lens body voyage over a live carried atlas.

A lens is a rung plus a projection. This module is pure: same atlas, same JSON.
Labels are the stable ids. Organ names, capacity sentences, portrait lines, and
reminiscence hop text stay out. Hosts never sit inside organs.

Voyage order: portrait placement → capacities VSM → holding part → organ
membership → members → part flows → organs placement → time/4D.
"""
from __future__ import annotations

from typing import Any

from orion.body_atlas.cache_read import CachedCapacitiesV1, CachedWordsV1
from orion.body_atlas.capacities import CapacityReadingV1, read_capacities
from orion.body_atlas.lenses import (
    CAP_IDS,
    CARRIED_CUTOVER_DATE,
    CountV1,
    DECLARED_ONLY,
    candidates_of,
    capacity_holders,
    flow_id,
    held_by,
    jaccard,
    pick_connected_members,
    role_rows,
    stale_rows,
    unchecked_rows,
    unworn_rows,
    word_for,
)
from orion.body_atlas.model import BodyAtlasV1, OrganV1, PartV1
from orion.body_atlas.names import CARRY_MIN_OVERLAP

MEMBER_DRAW_CAP = 24
FLOW_DRAW_CAP = 12
ORGAN_DRAW_CAP = 12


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


def _s2_holder(reading: CapacityReadingV1 | CachedCapacitiesV1, atlas: BodyAtlasV1) -> str | None:
    s2 = [r for r in role_rows(reading) if r.role == "S2" and r.strength != "candidate"]
    for strength in ("rule", "confirmed", "claimed"):
        for r in s2:
            if r.strength == strength:
                return r.part_id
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


def _count(what: str, shown: int, total: int, picked_by: str = "") -> dict[str, Any]:
    """How much of the body a frame holds, and the rule that picked it (``lenses.CountV1``)."""
    return CountV1(what=what, shown=shown, total=total, picked_by=picked_by).model_dump()


def _host_counts(atlas: BodyAtlasV1, parts: dict[str, PartV1]) -> dict[str, tuple[int, int]]:
    """Return ``host_part_id -> (placed_total, live_placed)`` from ``runs_on`` flows."""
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


def build_voyage(
    atlas: BodyAtlasV1 | dict[str, Any],
    *,
    reading: CapacityReadingV1 | CachedCapacitiesV1 | None = None,
    snapshot: dict[str, Any] | None = None,
    snapshots: list[dict[str, Any]] | None = None,
    snapshots_total: int | None = None,
    id_space: str = "carried",
    words: CachedWordsV1 | None = None,
) -> dict[str, Any]:
    """Project one live atlas into the eight voyage frames.

    ``snapshot`` is an optional earlier body snapshot: ``taken_at``, ``parts``,
    ``organs`` (id + members). ``snapshots`` is an optional chronological list
    of recent daily snapshots (newest last) used for the time scrubber. Names
    on snapshots are ignored. ``id_space`` is the live atlas's: a day in another
    id space is never joined to it.
    """
    atlas = _strip_names(_as_atlas(atlas))
    reading = reading or read_capacities(atlas)
    parts = _part_map(atlas)
    unread = _unread(atlas)
    hosts = _hosts(atlas)
    host_counts = _host_counts(atlas, parts)
    holder = _s2_holder(reading, atlas)
    organ = _organ_of(atlas, holder)
    host_part = _runs_on(atlas, holder)
    holders = capacity_holders(reading)
    said_by = held_by(reading)
    maybe = candidates_of(reading)

    # 1. Portrait / placement: whole + hosts as rooms. Hosts never join organs.
    portrait_nodes = [_node("whole", kind="whole", rung="portrait",
                            cites=[portrait_id(h) for h in hosts])]
    for host in hosts:
        placed_total, placed_live = host_counts.get(host.part_id, (0, 0))
        portrait_nodes.append(_node(
            portrait_id(host), kind="host", status=host.status, rung="portrait",
            cites=[host.part_id],
            facts={
                "part_id": host.part_id,
                "live_members": host.facts.get("running", "") or str(placed_live),
                "placed_parts": placed_total,
                "live_parts": placed_live,
            },
        ))
    frames = [_frame(
        1, "Portrait", "portrait", "placement", focus_id="whole",
        nodes=portrait_nodes, edges=[],
        note="Hosts are rooms. Hosts never join organs.",
        unread=unread,
        extra={"counts": [_count("hosts", len(hosts), len(hosts))]},
    )]

    # 2. Capacities / VSM: cap ids and holder parts. A capacity cites parts, never an organ.
    cap_nodes = []
    cap_edges = []
    for cap in CAP_IDS:
        cap_nodes.append(_node(cap, kind="capacity", rung="capacities", cites=holders[cap],
                               facts={"job": cap.split(":", 1)[1],
                                      **({"candidates": maybe[cap]} if cap in maybe else {})}))
        for part_id in holders[cap]:
            part = parts.get(part_id)
            cap_nodes.append(_node(part_id, kind=part.kind if part else "part",
                                   status=part.status if part else None, rung="capacities",
                                   facts={"held_by": said_by.get(part_id, "")}))
            cap_edges.append(_edge(part_id, cap, "holds"))
    # unique nodes, keep first
    seen: set[str] = set()
    uniq_nodes = []
    for node in cap_nodes:
        if node["id"] not in seen:
            seen.add(node["id"])
            uniq_nodes.append(node)
    all_holders = {h for hs in holders.values() for h in hs}
    frames.append(_frame(
        2, "Capacity", "capacities", "vsm", focus_id="cap:s2",
        nodes=uniq_nodes, edges=cap_edges,
        note="A capacity cites holder parts, never an organ.",
        unread=unread,
        extra={"counts": [_count("holding parts", len(all_holders), len(all_holders))]},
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
            hp_facts = {"host_id": portrait_id(hp)} if hp else {}
            hold_nodes.append(_node(host_part, kind="host",
                                    status=hp.status if hp else None, rung="parts",
                                    facts=hp_facts))
            hold_edges.append(_edge(holder, host_part, "runs_on"))
    frames.append(_frame(
        3, "Holder", "parts", "placement", focus_id=holder,
        nodes=hold_nodes, edges=hold_edges,
        note="Placement is a separate axis from organ membership.",
        unread=unread,
        extra={"counts": [_count("coordination (S2) holders", 1, len(holders["cap:s2"]), "a rule result first")]
               if holders["cap:s2"] and hold_nodes else []},
    ))

    # 4. Organ reached by membership. Hosts stay outside.
    mem_nodes = []
    mem_edges = []
    mem_counts = []
    live_hosts = [h for h in hosts if h.status == "live"]
    # With no live host read, the rooms drawn are only what the config declares: that must not look like quiet machines.
    hosts_note = "" if live_hosts or not hosts else (
        f" Hosts are declared, not observed: no source on this read saw any of the {len(hosts)} running.")
    if organ:
        non_hosts = [m for m in organ.members if m in parts and parts[m].kind != "host"]
        ordered = []
        if organ.hub in non_hosts:
            ordered.append(organ.hub)
        if holder and holder in non_hosts and holder not in ordered:
            ordered.append(holder)
        for m in non_hosts:
            if m not in ordered:
                ordered.append(m)
        shown = ordered[:6]
        shown_hosts = live_hosts if live_hosts else hosts
        hosts_rule = "live ones" if live_hosts else "declared hosts (no host read live)"
        named = ", then the S2 holder" if holder in shown and holder != organ.hub else ""
        mem_counts = [_count("members", len(shown), len(organ.members), f"hub{named}, then strongest first"),
                      _count("hosts", len(shown_hosts), len(hosts), hosts_rule)]
        mem_nodes.append(_node(organ.organ_id, kind="organ", rung="organs", cites=list(organ.members),
                               facts={"member_count": len(organ.members), "hub": organ.hub,
                                      "member_hash": organ.member_hash, "holder": holder}))
        for mid in shown:
            p = parts[mid]
            mem_nodes.append(_node(mid, kind=p.kind, status=p.status, rung="organs",
                                   facts={"is_hub": mid == organ.hub}))
            mem_edges.append(_edge(organ.organ_id, mid, "member"))
        for host in shown_hosts:
            mem_nodes.append(_node(portrait_id(host), kind="host", status=host.status,
                                   rung="organs", facts={"not_a_member": True}))
    frames.append(_frame(
        4, "Organ", "organs", "structure", focus_id=organ.organ_id if organ else None,
        nodes=mem_nodes, edges=mem_edges,
        note="There is no capacity-to-organ cite. The next step is atlas membership." + hosts_note,
        unread=unread,
        extra={"counts": mem_counts, "hosts_observed": bool(live_hosts)},
    ))

    # 5. Organ members as parts. Transient parts stay off the default lens.
    member_nodes = []
    member_edges = []
    member_counts = []
    if organ:
        visible = []
        for mid in organ.members:
            p = parts.get(mid)
            if p is None or p.kind == "host" or p.status == "transient":
                continue
            visible.append(p)
        live_v = [p for p in visible if p.status == "live"]
        dim_v = [p for p in visible if p.status != "live"]
        dim_quota = min(len(dim_v), 6)
        live_quota = MEMBER_DRAW_CAP - dim_quota
        drawn_parts = pick_connected_members(
            live_v, dim_v, atlas.flows,
            seeds=(organ.hub, holder),
            live_quota=live_quota,
            dim_quota=dim_quota,
        )
        drawn_ids = {p.part_id for p in drawn_parts}
        for p in drawn_parts:
            member_nodes.append(_node(p.part_id, kind=p.kind, status=p.status, rung="parts",
                                      facts={"is_hub": p.part_id == organ.hub,
                                             "is_holder": p.part_id == holder}))
        intra = [f for f in atlas.flows if f.source in drawn_ids and f.target in drawn_ids and f.source != f.target]
        intra.sort(key=lambda f: (-f.weight, f.source, f.target, f.relation))
        for f in intra[:32]:
            member_edges.append(_edge(f.source, f.target, f.relation, f.weight))
        member_counts = [
            _count("members", len(member_nodes), len(organ.members),
                   "hub and S2 holder, then strongest internal flows, plus up to 6 dim; transient left out"),
            _count("flows between them", len(member_edges), len(intra), "highest weight"),
        ]
    frames.append(_frame(
        5, "Members", "parts", "status", focus_id=organ.organ_id if organ else None,
        nodes=member_nodes, edges=member_edges,
        note="Default parts lens hides transient parts. Live is brighter; dormant and declared_only are dimmer.",
        unread=unread,
        extra={"member_total": len(organ.members) if organ else 0,
               "drawn": len(member_nodes), "counts": member_counts},
    ))

    # 6. One part's flows.
    flow_nodes = []
    flow_edges = []
    related: list[Any] = []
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
        for ident in sorted(ids_needed):
            p = parts.get(ident)
            flow_nodes.append(_node(ident, kind=p.kind if p else "part",
                                    status=p.status if p else None, rung="flows"))
    frames.append(_frame(
        6, "Flows", "flows", "structure", focus_id=holder,
        nodes=flow_nodes, edges=flow_edges,
        note="Flows are directed paths. UNREAD sources are missing, not empty.",
        unread=unread,
        extra={"flow_total": len(related),
               "counts": [_count("flows", len(flow_edges), len(related), "highest weight")]},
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
        placed_total, placed_live = host_counts.get(host.part_id, (0, 0))
        place_nodes.append(_node(portrait_id(host), kind="host", status=host.status, rung="organs",
                                 facts={"placed_parts": placed_total, "live_parts": placed_live}))
    frames.append(_frame(
        7, "Placement", "organs", "placement", focus_id=None,
        nodes=place_nodes, edges=place_edges,
        note="Organs are clusters. Hosts sit on a second layer.",
        unread=unread,
        extra={"organ_total": len(atlas.organs), "modularity": atlas.stats.modularity,
               "counts": [_count("organs", min(len(ranked), ORGAN_DRAW_CAP), len(ranked), "largest first"),
                          _count("hosts", len(hosts), len(hosts))]},
    ))

    # 8. Time: join by carried id. Snapshot names stay stripped.
    snap_list: list[dict[str, Any]] = []
    if snapshots:
        snap_list = [s for s in snapshots if isinstance(s, dict)]
    elif snapshot:
        snap_list = [snapshot]

    now_members = set(organ.members) if organ else set()
    timeline: list[dict[str, Any]] = []
    for s in snap_list:
        s_at = s.get("taken_at") or s.get("atlas_as_of") or ""
        s_space = s.get("id_space") or "carried"
        s_organs_list = [o for o in (s.get("organs") or []) if o.get("organ_id")]
        s_organs = {o["organ_id"]: o for o in s_organs_list}
        s_match = s_organs.get(organ.organ_id) if organ else None
        inferred = None
        if s_match is None and organ and s_space == id_space == "carried":
            best = None
            best_j = 0.0
            for cand in s_organs_list:
                j = jaccard(now_members, set(cand.get("members") or []))
                if j > best_j:
                    best_j, best = j, cand
            if best is not None and best_j >= CARRY_MIN_OVERLAP:
                s_match = best
                inferred = {"past_id": best["organ_id"], "now_id": organ.organ_id, "jaccard": round(best_j, 3)}
        if s_space != id_space:
            # A join across id spaces (a pre-cutover member_hash day, say) is refused for diffing; keep readable.
            timeline.append({
                "taken_at": s_at,
                "date": str(s_at)[:10],
                "id_space": s_space,
                "mixed_with_now": True,
                "has_organ": False,
                "then_members": 0,
                "now_members": len(now_members),
                "born": [],
                "gone": [],
                "inferred_match": None,
            })
        elif s_match is not None:
            s_members = set(s_match.get("members") or [])
            timeline.append({
                "taken_at": s_at,
                "date": str(s_at)[:10],
                "id_space": s_space,
                "mixed_with_now": False,
                "has_organ": True,
                "then_members": len(s_members),
                "now_members": len(now_members),
                "born": sorted(now_members - s_members),
                "gone": sorted(s_members - now_members),
                "inferred_match": inferred,
            })
        else:
            timeline.append({
                "taken_at": s_at,
                "date": str(s_at)[:10],
                "id_space": s_space,
                "mixed_with_now": False,
                "has_organ": False,
                "then_members": 0,
                "now_members": len(now_members),
                "born": [],
                "gone": [],
                "inferred_match": None,
            })

    # Prefer the newest day in the live id space as the default comparison; fall back to the newest snapshot.
    joinable = [t for t in timeline if not t["mixed_with_now"]]
    active_entry = joinable[-1] if joinable else (timeline[-1] if timeline else None)
    active_snap = snap_list[-1] if snap_list else None

    time_nodes = []
    born: list[str] = []
    gone: list[str] = []
    inferred_match = None
    time_note = "4D here is the body across days, joined by id."
    then_at = None
    if not active_snap:
        time_note = "No earlier body snapshot on this read. Time is UNREAD, not an empty history."
        time_extra = {
            "join_at": None,
            "born": [],
            "gone": [],
            "inferred_match": None,
            "timeline": [],
            "cutover_date": CARRIED_CUTOVER_DATE,
            "flows_history": False,
            "snapshot_unread": True,
        }
        if organ:
            time_nodes.append(_node(organ.organ_id, kind="organ", rung="organs",
                                    facts={"now_members": len(organ.members), "id_space": id_space}))
    elif not organ:
        then_at = active_entry["taken_at"] if active_entry else (active_snap.get("taken_at") or active_snap.get("atlas_as_of"))
        time_note = "No focus organ on this read."
        time_extra = {
            "join_at": then_at,
            "born": [],
            "gone": [],
            "inferred_match": None,
            "timeline": timeline,
            "cutover_date": CARRIED_CUTOVER_DATE,
            "flows_history": False,
            "snapshot_unread": False,
        }
    else:
        assert active_entry is not None
        then_at = active_entry["taken_at"]
        if active_entry["mixed_with_now"]:
            time_note = (
                f"Mixed id_space join refused ({then_at} is {active_entry['id_space']}; {atlas.as_of} is {id_space}). "
                "The earlier snapshots stay readable."
            )
            time_nodes.append(_node(organ.organ_id, kind="organ", rung="organs",
                                    facts={"then_members": 0, "now_members": len(now_members),
                                           "id_space": "mixed"}))
        elif not active_entry["has_organ"]:
            time_note = (f"{organ.organ_id} is not on the earlier snapshot under that id. "
                         "A missing snapshot id is not drawn as gone.")
            time_nodes.append(_node(organ.organ_id, kind="organ", rung="organs",
                                    facts={"then_members": 0, "now_members": len(now_members),
                                           "id_space": id_space}))
        else:
            born = list(active_entry["born"])
            gone = list(active_entry["gone"])
            inferred_match = active_entry["inferred_match"]
            if inferred_match:
                time_note = (
                    f"Inferred match {inferred_match['past_id']} -> {inferred_match['now_id']} "
                    f"(Jaccard {inferred_match['jaccard']:.3f}), not identity."
                )
            time_nodes.append(_node(organ.organ_id, kind="organ", rung="organs",
                                    facts={"then_members": active_entry["then_members"],
                                           "now_members": len(now_members),
                                           "id_space": active_entry["id_space"]}))
            for ident in born:
                p = parts.get(ident)
                time_nodes.append(_node(ident, kind=p.kind if p else "part",
                                        status=p.status if p else None, rung="parts",
                                        facts={"born": True}))
        time_extra = {
            "join_at": then_at,
            "born": born,
            "gone": gone,
            "inferred_match": inferred_match,
            "timeline": timeline,
            "cutover_date": CARRIED_CUTOVER_DATE,
            "flows_history": False,
            "snapshot_unread": False,
        }
    days_total = max(len(snap_list), snapshots_total or 0)
    if days_total > 0:
        time_extra["counts"] = [_count("days", len(snap_list), days_total, f"newest {len(snap_list)} days")]
    frames.append(_frame(
        8, "Time", "organs", "time", focus_id=organ.organ_id if organ else None,
        nodes=time_nodes, edges=[],
        note=time_note + " The flows rung has no history yet.",
        unread=unread,
        extra=time_extra,
    ))

    stale_all = stale_rows(words) if words is not None else []
    unchecked_all = unchecked_rows(words) if words is not None else []
    if words is not None and words.ledgers_status in ("read", "partial"):
        for frame in frames:
            frame_ids = {n["id"] for n in frame["nodes"]}
            worded = 0
            for n in frame["nodes"]:
                said = word_for(words, n["kind"], n["id"])
                if said:
                    n["label"] = said
                    worded += 1
                    if words.written_at.get(n["id"]):
                        n["facts"]["written_at"] = words.written_at[n["id"]]
                    if n["id"] in words.declared_only:
                        n["facts"]["evidence"] = DECLARED_ONLY
            frame["stale"] = [s for s in stale_all if s["id"] in frame_ids]
            frame["unchecked"] = [s for s in unchecked_all if s["id"] in frame_ids]
            frame["unworn_names"] = unworn_rows(words) if frame["rung"] == "organs" else []
            frame["words_shown"] = worded
            frame["wired_words"] = worded > 0  # words are on this frame, not merely switched on

    return {
        "schema_version": "body_voyage.v1",
        "atlas_as_of": atlas.as_of,
        "id_space": id_space,
        "words_status": words.ledgers_status if words is not None else "off",
        "stale": stale_all,
        "unchecked": unchecked_all,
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
