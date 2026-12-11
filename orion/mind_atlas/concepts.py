"""Concepts for one window, and the family tree between windows.

Louvain and modularity come from the body atlas. This file only decides the
two levels (concepts, then clouds) and the match from one window to the next.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from orion.body_atlas.organs import Graph, louvain_two_levels
from orion.mind_atlas.contacts import Contact

MATCH_AT = 0.3
GROW_RATIO = 1.1
SHRINK_RATIO = 0.9
_STOP = frozenset({"orion", "the", "and", "for"})


@dataclass
class Part:
    members: dict[str, float]
    mass: float
    level: int
    cloud_index: int | None = None


@dataclass
class StoredConcept:
    concept_id: str
    level: int
    name_terms: str
    name_from: str
    members: dict[str, float]
    mass: float
    parent_ids: list[str]
    event: str
    above_floor: bool | None = None


@dataclass
class Family:
    concepts: list[StoredConcept] = field(default_factory=list)
    events: dict[str, int] = field(default_factory=dict)
    contact_q: float | None = None


def graph_from_contacts(contacts: list[Contact], weight_of) -> Graph:
    """Undirected graph. `weight_of` picks the lens. Zero-weight edges are left out."""
    adj: Graph = {}
    for c in contacts:
        w = float(weight_of(c))
        if w <= 0 or c.src == c.dst:
            continue
        _add_undirected(adj, c.src, c.dst, w)
    return adj


def token_weight(contact: Contact) -> float:
    return contact.work_tokens


def hop_weight(contact: Contact) -> float:
    return float(contact.count) if contact.rail == "bus_hop" else 0.0


def partition_two_levels(adj: Graph) -> tuple[dict, dict, float | None]:
    """Return (node -> concept index, concept index -> cloud index, contact Q).

    The first pass is one Louvain level. The second pass runs on that
    community graph and is the cloud.
    """
    if not adj:
        return {}, {}, None
    concepts, clouds, q = louvain_two_levels(adj)
    return concepts, clouds, q


def parts_from_graph(adj: Graph) -> tuple[list[Part], float | None]:
    concepts, clouds, q = partition_two_levels(adj)
    if not concepts:
        return [], q
    # Each link is stored on both ends. Half of that is the link's own weight,
    # so a 10-token call has mass 10, not 20. Shares stay the same.
    strength = {node: sum(adj[node].values()) / 2.0 for node in adj}
    total = sum(strength.values()) or 1.0
    by_concept: dict[int, dict[str, float]] = defaultdict(dict)
    mass: dict[int, float] = defaultdict(float)
    for node, index in concepts.items():
        by_concept[index][node] = strength[node] / total
        mass[index] += strength[node]
    concept_parts = [
        Part(members=by_concept[index], mass=mass[index], level=0, cloud_index=clouds.get(index))
        for index in sorted(by_concept)
    ]
    return concept_parts, q


def match_family(
    previous: list[dict],
    parts: list[Part],
    *,
    grain: str,
    window_start_iso: str,
    channel_tokens: dict[str, dict[str, float]] | None = None,
) -> Family:
    """Match parts to the previous window's concepts. Jaccard of member shares, at 0.3.

    One parent and one child keeps the parent's id. A split or a merge gets a
    new id. A concept with no child is stored on this window as `died`.
    """
    prev = [p for p in previous if int(p.get("level") or 0) == 0 and p.get("event") != "died"]
    prev_members = {p["concept_id"]: dict(p.get("members") or {}) for p in prev}
    prev_mass = {p["concept_id"]: float(p.get("mass") or 0.0) for p in prev}
    parents = {
        i: [pid for pid, members in prev_members.items() if _jaccard(members, part.members) >= MATCH_AT]
        for i, part in enumerate(parts)
    }
    children: dict[str, list[int]] = defaultdict(list)
    for i, pids in parents.items():
        for pid in pids:
            children[pid].append(i)
    events: dict[str, int] = defaultdict(int)
    stored: list[StoredConcept] = []
    names = _names(parts, channel_tokens or {})
    for i, part in enumerate(parts):
        pids = parents[i]
        if not pids:
            event = "born"
            concept_id = _new_id(grain, window_start_iso, i)
            kept: list[str] = []
        elif len(pids) > 1:
            event = "merged"
            concept_id = _new_id(grain, window_start_iso, i)
            kept = list(pids)
        elif len(children[pids[0]]) > 1:
            event = "split"
            concept_id = _new_id(grain, window_start_iso, i)
            kept = list(pids)
        else:
            concept_id = pids[0]
            kept = list(pids)
            parent_mass = prev_mass.get(pids[0]) or 0.0
            ratio = (part.mass / parent_mass) if parent_mass else 1.0
            if ratio > GROW_RATIO:
                event = "grew"
            elif ratio < SHRINK_RATIO:
                event = "shrank"
            else:
                event = "continued"
        events[event] += 1
        name, source = names[i]
        stored.append(
            StoredConcept(
                concept_id=concept_id, level=0, name_terms=name, name_from=source,
                members=dict(part.members), mass=part.mass, parent_ids=kept, event=event,
            )
        )
    for pid, members in prev_members.items():
        if children.get(pid):
            continue
        events["died"] += 1
        stored.append(
            StoredConcept(
                concept_id=pid, level=0, name_terms="", name_from="members",
                members=members, mass=prev_mass.get(pid, 0.0), parent_ids=[], event="died",
            )
        )
    clouds = _cloud_rows(parts, stored, grain, window_start_iso)
    stored.extend(clouds)
    return Family(concepts=stored, events=dict(events))


def class_counts(events: dict[str, int]) -> dict[str, int]:
    return {
        "split_merge": int(events.get("split", 0)) + int(events.get("merged", 0)),
        "born_died": int(events.get("born", 0)) + int(events.get("died", 0)),
    }


def _cloud_rows(parts: list[Part], concepts: list[StoredConcept], grain: str, window_iso: str) -> list[StoredConcept]:
    by_cloud: dict[int, list[int]] = defaultdict(list)
    for i, part in enumerate(parts):
        if part.cloud_index is None:
            continue
        by_cloud[part.cloud_index].append(i)
    rows: list[StoredConcept] = []
    for n, (cloud, indexes) in enumerate(sorted(by_cloud.items())):
        members: dict[str, float] = defaultdict(float)
        mass = 0.0
        for i in indexes:
            mass += parts[i].mass
            for node, share in parts[i].members.items():
                members[node] += share
        concept_ids = [concepts[i].concept_id for i in indexes if concepts[i].event != "died"]
        rows.append(
            StoredConcept(
                concept_id=f"cloud:{grain}:{window_iso}:{n}",
                level=1,
                name_terms="",
                name_from="members",
                members=dict(members),
                mass=mass,
                parent_ids=concept_ids,
                event="born",
            )
        )
    return rows


def _names(parts: list[Part], channel_tokens: dict[str, dict[str, float]]) -> list[tuple[str, str]]:
    docs: list[dict[str, float]] = []
    sources: list[str] = []
    for part in parts:
        weights: dict[str, float] = defaultdict(float)
        for organ, share in part.members.items():
            for channel, tokens in (channel_tokens.get(organ) or {}).items():
                for term in _terms(channel):
                    weights[term] += tokens * share
        if weights:
            docs.append(dict(weights))
            sources.append("channels")
        else:
            docs.append({})
            sources.append("members")
    n_docs = len(docs)
    df: dict[str, int] = defaultdict(int)
    for doc in docs:
        for term in doc:
            df[term] += 1
    named: list[tuple[str, str]] = []
    for doc, source in zip(docs, sources):
        if source == "members":
            named.append(("", "members"))
            continue
        total = sum(doc.values()) or 1.0
        scored = []
        for term, weight in doc.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0
            scored.append((weight / total * idf, term))
        scored.sort(key=lambda item: (-item[0], item[1]))
        named.append((" · ".join(term for _, term in scored[:2]), "channels"))
    for i, (name, source) in enumerate(named):
        if name:
            continue
        top = sorted(parts[i].members, key=lambda node: (-parts[i].members[node], node))[:2]
        named[i] = (" · ".join(top), "members")
    return named


def _terms(channel: str) -> list[str]:
    raw = channel.lower().replace(":", " ").replace("-", " ").replace("_", " ").replace(".", " ")
    return [part for part in raw.split() if len(part) >= 3 and part not in _STOP]


def _jaccard(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    num = sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    den = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    return num / den if den else 0.0


def _add_undirected(adj: Graph, a: str, b: str, weight: float) -> None:
    adj.setdefault(a, {})
    adj.setdefault(b, {})
    adj[a][b] = adj[a].get(b, 0.0) + weight
    adj[b][a] = adj[b].get(a, 0.0) + weight


def _new_id(grain: str, window_iso: str, index: int) -> str:
    return f"ma:{grain}:{window_iso}:{index}"
