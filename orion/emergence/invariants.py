"""Six non-squishy structural graph invariants over the two-layer emergence graph.

Each invariant has a verified zero rest state on routine scaffolded episodes and
returns receipts naming both the deterministic scaffolding account and the observed surplus.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any

from orion.emergence.model import EmergenceGraph, EmergenceSighting, GraphEdge, ReplaySummary

LINEAGE_RELS = frozenset({
    "ORIGINATED",
    "CARRIED_FORWARD_TO",
    "CITES",
    "CAUSED",
    "AUTHORED_WIKI",
    "REVISED_WIKI",
    "OPENED_WIKI",
    "MARKED_WORKED",
})

COUNTER_ENVELOPE_RELS = frozenset({
    "REFUSED",
    "BROKE_FRAME",
    "REVISED",
    "CONTRADICTED_SUMMARY",
    "REPLICANT_PIVOT",
})

ENVELOPE_RELS = frozenset({
    "TRIGGERED_BY",
    "ENVELOPE_ALLOWED",
    "COMMISSIONED_BY",
})

ARTIFACT_KINDS = frozenset({
    "want",
    "pursuit",
    "wiki",
    "finding",
    "self_concept",
    "orion_want",
})


# Notes about a drilldown, on the same pair as its INSPECTED_PRIMARY edge. Counting them would count one read twice.
DRILLDOWN_NOTE_RELS = frozenset({"VERIFIED_AGAINST_SOURCE", "UNVERIFIED_LEAP"})


def _is_wiring(edge: GraphEdge) -> bool:
    """The house wrote this link by itself (``wired_by``, set in projector.py): a record, not something Orion added."""
    return bool(edge.meta.get("wired_by"))


def _day_key(ts: str | None) -> str | None:
    if not ts or len(ts) < 10:
        return None
    return ts[:10]


def _scaffolding_for(graph: EmergenceGraph, ref: str) -> str:
    """Summarize all designed edges touching ``ref`` so every sighting states its scaffolding."""
    designed = graph.out_edges(ref, layer="designed") + graph.in_edges(ref, layer="designed")
    if not designed:
        return "no designed trigger or envelope edges recorded on this node"
    parts = []
    seen = set()
    for e in designed:
        other = e.dst if e.src == ref else e.src
        tag = f"{e.rel}({other})"
        if tag not in seen:
            seen.add(tag)
            parts.append(tag)
        if len(parts) >= 4:
            break
    suffix = f" (+{len(designed) - len(parts)} more)" if len(designed) > len(parts) else ""
    return "designed envelope: " + ", ".join(parts) + suffix


def find_topology_divergences(graph: EmergenceGraph) -> list[EmergenceSighting]:
    """Invariant 1: observed cross-surface links with no designed path in ``G_designed``."""
    sightings: list[EmergenceSighting] = []
    seen: set[tuple[str, str, str]] = set()
    for e in graph.edges:
        if e.layer != "observed" or e.rel in DRILLDOWN_NOTE_RELS:
            continue
        if e.meta.get("backfill") or _is_wiring(e):
            continue
        a = graph.nodes[e.src]
        b = graph.nodes[e.dst]
        # Causal Geometry observed_only edges are explicit topology divergences even within organ surface.
        if e.rel == "OBSERVED_LEAD" and e.meta.get("status") == "observed_only":
            key = (e.src, e.dst, e.rel)
            if key in seen:
                continue
            seen.add(key)
            sightings.append(
                EmergenceSighting(
                    invariant="topology_divergence",
                    seed_ref=e.src,
                    surfaces=(a.surface, b.surface),
                    path_refs=(e.src, e.dst),
                    ts=e.ts,
                    scaffolding_account="causal_geometry designed_topology has no edge for this pair",
                    surplus_summary=f"observed_only causal lead {e.src} -> {e.dst} (strength={e.meta.get('observed_strength')})",
                    # A measured lead, not a checked one: nothing compared it with the code that produced it.
                    epistemic_verified=None,
                    metrics={
                        "observed_strength": e.meta.get("observed_strength"),
                        "kind": "causal_geometry",
                        "domain_kind": "physical",
                    },
                )
            )
            continue
        if a.surface == b.surface or a.surface == "unknown" or b.surface == "unknown":
            continue
        if graph.has_designed_path(e.src, e.dst, max_hops=3) or graph.has_designed_surface_wire(a.surface, b.surface):
            continue
        key = (e.src, e.dst, e.rel)
        if key in seen:
            continue
        seen.add(key)
        sightings.append(
            EmergenceSighting(
                invariant="topology_divergence",
                seed_ref=e.src,
                surfaces=(a.surface, b.surface),
                path_refs=(e.src, e.dst),
                ts=e.ts or a.ts or b.ts,
                scaffolding_account=_scaffolding_for(graph, e.src),
                surplus_summary=f"unwired cross-surface link ({a.surface} -[{e.rel}]-> {b.surface}): {e.src} -> {e.dst}",
                epistemic_verified=None,
                metrics={"rel": e.rel, "src_surface": a.surface, "dst_surface": b.surface, "domain_kind": "cognitive"},
            )
        )
    return sightings


def find_cross_surface_bridges(
    graph: EmergenceGraph,
    *,
    rarity_threshold: float = 0.05,
    min_total_bridges: int = 10,
) -> list[EmergenceSighting]:
    """Invariant 2: edges joining surface pairs whose empirical co-occurrence share is below ``rarity_threshold``."""
    cross_edges = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    for e in graph.edges:
        if e.layer != "observed" or e.rel in DRILLDOWN_NOTE_RELS or e.meta.get("backfill"):
            continue
        a = graph.nodes[e.src]
        b = graph.nodes[e.dst]
        if a.surface == b.surface or a.surface == "unknown" or b.surface == "unknown":
            continue
        pair = tuple(sorted((a.surface, b.surface)))
        pair_counts[pair] += 1
        cross_edges.append((e, pair))

    total = sum(pair_counts.values())
    if total < min_total_bridges or len(pair_counts) < 2:
        return []

    sightings: list[EmergenceSighting] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for e, pair in cross_edges:
        share = pair_counts[pair] / total
        # Wiring still counts in the shares above: it is part of how often two surfaces meet. It is never a find.
        if share >= rarity_threshold or _is_wiring(e):
            continue
        key = (e.src, e.dst, e.rel)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        sightings.append(
            EmergenceSighting(
                invariant="cross_surface_bridge",
                seed_ref=e.src,
                surfaces=pair,
                path_refs=(e.src, e.dst),
                ts=e.ts or graph.nodes[e.src].ts,
                scaffolding_account=_scaffolding_for(graph, e.src),
                surplus_summary=f"rare surface bridge {pair[0]} <-> {pair[1]} ({pair_counts[pair]}/{total} = {share:.1%}): {e.src} -[{e.rel}]-> {e.dst}",
                epistemic_verified=None,
                metrics={"pair_count": pair_counts[pair], "total_bridges": total, "share": round(share, 4)},
            )
        )
    return sightings


def find_unprompted_drilldowns(graph: EmergenceGraph) -> list[EmergenceSighting]:
    """Invariant 3: Episode inspected a primary record absent from its ENVELOPE_ALLOWED inputs."""
    sightings: list[EmergenceSighting] = []
    seen: set[tuple[str, str]] = set()
    for e in graph.edges:
        if e.layer != "observed" or e.rel != "INSPECTED_PRIMARY":
            continue
        if (e.src, e.dst) in seen:
            continue
        allowed = {de.dst for de in graph.out_edges(e.src, layer="designed", rel="ENVELOPE_ALLOWED")}
        if e.dst in allowed:
            continue
        seen.add((e.src, e.dst))
        verified_targets = {ve.dst for ve in graph.out_edges(e.src, layer="observed", rel="VERIFIED_AGAINST_SOURCE")}
        unverified_targets = {ue.dst for ue in graph.out_edges(e.src, layer="observed", rel="UNVERIFIED_LEAP")}
        if e.dst in verified_targets:
            verified: bool | None = True
        elif e.dst in unverified_targets:
            verified = False
        else:
            verified = e.meta.get("verified_against_code")
        a = graph.nodes[e.src]
        b = graph.nodes[e.dst]
        status_txt = {
            True: "a code read in the same turn names this table",
            False: "raw log read, and no code read seen in the turn",
            None: "code was read in the turn, but nothing shows it was about this table",
        }[verified]
        sightings.append(
            EmergenceSighting(
                invariant="unprompted_drilldown",
                seed_ref=e.src,
                surfaces=(a.surface, b.surface),
                path_refs=(e.src, e.dst),
                ts=e.ts or a.ts,
                scaffolding_account=_scaffolding_for(graph, e.src),
                surplus_summary=f"unprompted primary-source inspection {e.src} -> {e.dst} ({status_txt})",
                epistemic_verified=verified,
                metrics={"record": e.dst, "query_count": e.meta.get("query_count", 1)},
            )
        )
    return sightings


def find_diachronic_reach(
    graph: EmergenceGraph,
    *,
    min_surfaces: int = 2,
    max_hops: int = 5,
) -> list[EmergenceSighting]:
    """Invariant 4: a seed reaching >= min_surfaces (or >= 2 days) over records Orion wrote.

    Follows an edge only when its source row says Orion wrote it (``carried_by == "self"``). An edge with no
    such record is unknown, and unknown is not followed. "self" is authorship: it does not say nobody asked.
    """
    sightings: list[EmergenceSighting] = []
    for ref, node in graph.nodes.items():
        if node.kind not in ARTIFACT_KINDS:
            continue
        visited: dict[str, tuple[str, ...]] = {ref: (ref,)}
        q: deque[tuple[str, int]] = deque([(ref, 0)])
        surfaces: set[str] = {node.surface} if node.surface != "unknown" else set()
        days: set[str] = set()
        d0 = _day_key(node.ts)
        if d0:
            days.add(d0)
        deepest_path: tuple[str, ...] = (ref,)
        unknown_carrier = 0

        while q:
            cur, depth = q.popleft()
            if depth >= max_hops:
                continue
            for e in graph.out_edges(cur, layer="observed"):
                if e.rel not in LINEAGE_RELS:
                    continue
                if e.meta.get("carried_by") != "self":
                    unknown_carrier += e.meta.get("carried_by") is None
                    continue
                if e.dst in visited:
                    continue
                new_path = visited[cur] + (e.dst,)
                visited[e.dst] = new_path
                if len(new_path) > len(deepest_path):
                    deepest_path = new_path
                dst_node = graph.nodes[e.dst]
                if dst_node.surface != "unknown":
                    surfaces.add(dst_node.surface)
                dk = _day_key(e.ts or dst_node.ts)
                if dk:
                    days.add(dk)
                q.append((e.dst, depth + 1))

        if len(visited) <= 1:
            continue
        if len(surfaces) < min_surfaces and len(days) < 2:
            continue

        sightings.append(
            EmergenceSighting(
                invariant="diachronic_reach",
                seed_ref=ref,
                surfaces=tuple(sorted(surfaces)),
                path_refs=deepest_path,
                ts=node.ts,
                scaffolding_account=_scaffolding_for(graph, ref),
                surplus_summary=(
                    f"{node.kind} {ref} carried on records Orion wrote to {len(visited) - 1} downstream node(s) "
                    f"across {len(surfaces)} surface(s) and {len(days)} day(s)"
                ),
                epistemic_verified=None,
                metrics={
                    "downstream_nodes": len(visited) - 1,
                    "surface_count": len(surfaces),
                    "day_count": len(days),
                    "max_depth": len(deepest_path) - 1,
                    "unknown_carrier_edges_not_followed": unknown_carrier,
                },
            )
        )
    return sightings


def find_self_modeling_cycles(
    graph: EmergenceGraph,
    *,
    max_len: int = 6,
    max_cycles: int = 50,
    max_expansions_per_start: int = 1500,
) -> list[EmergenceSighting]:
    """Invariant 5: directed simple cycles (len 2..max_len) in G_observed spanning >= 2 surfaces.

    Four closings do not count, because code makes them and not Orion:
    - an edge with ``found_in`` (a finding page's link back to the record it was found in; PR #6071 writes that key);
    - a loop in which the house wrote every link (``wired_by``). One link that Orion made is enough for it to count;
    - a turn and a page only: the page was saved and opened, or opened and saved, in one turn;
    - a turn that is both entered and left by turn stamps only. That loop says two records were made in one turn.
    """
    adj: dict[str, list[str]] = defaultdict(list)
    chosen: set[tuple[str, str]] = set()  # the pairs with at least one link that is not a turn stamp
    own: set[tuple[str, str]] = set()  # the pairs with at least one link that is not wiring
    beyond_page: set[tuple[str, str]] = set()  # and at least one that is not a page saved or opened in a turn either
    for e in graph.edges:
        if e.layer != "observed" or e.meta.get("backfill") or e.meta.get("found_in"):
            continue
        if e.src != e.dst:
            adj[e.src].append(e.dst)
            if not _is_wiring(e):
                own.add((e.src, e.dst))
            if e.meta.get("wired_by") != "turn_stamp":
                chosen.add((e.src, e.dst))
                if e.rel not in ("AUTHORED_WIKI", "REVISED_WIKI", "OPENED_WIKI"):
                    beyond_page.add((e.src, e.dst))

    def made_by_code(path: list[str]) -> bool:
        hops = list(zip(path, path[1:] + path[:1]))
        if not any(h in own for h in hops):
            return True
        if len(hops) == 2 and not any(h in beyond_page for h in hops):
            return True
        return any(
            a[1].startswith(("turn:", "chat_turn:")) and a not in chosen and b not in chosen
            for a, b in zip(hops, hops[1:] + hops[:1])
        )

    canonical_seen: set[tuple[str, ...]] = set()
    sightings: list[EmergenceSighting] = []

    for start in sorted(adj.keys()):
        if len(sightings) >= max_cycles:
            break
        # Bounded DFS from start, keeping only cycles where start is the lex-smallest ref.
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        expansions = 0
        while stack and len(sightings) < max_cycles and expansions < max_expansions_per_start:
            cur, path = stack.pop()
            expansions += 1
            if len(path) > max_len:
                continue
            for nxt in adj.get(cur, ()):
                if nxt == start and len(path) >= 2:
                    surfs = {graph.nodes[r].surface for r in path if graph.nodes[r].surface != "unknown"}
                    if len(surfs) < 2 or made_by_code(path):
                        continue
                    canon = tuple(path)
                    if canon in canonical_seen:
                        continue
                    canonical_seen.add(canon)
                    sightings.append(
                        EmergenceSighting(
                            invariant="self_modeling_cycle",
                            seed_ref=start,
                            surfaces=tuple(sorted(surfs)),
                            path_refs=tuple(path + [start]),
                            ts=graph.nodes[start].ts,
                            scaffolding_account=_scaffolding_for(graph, start),
                            surplus_summary=f"closed {len(path)}-hop cycle across {len(surfs)} surfaces: {' -> '.join(path + [start])}",
                            epistemic_verified=None,
                            metrics={"cycle_len": len(path), "surface_count": len(surfs)},
                        )
                    )
                elif nxt > start and nxt not in path and len(path) < max_len:
                    stack.append((nxt, path + [nxt]))
    return sightings


def find_counter_envelope_motifs(graph: EmergenceGraph) -> list[EmergenceSighting]:
    """Invariant 6: a counter-move whose target is one of the inputs in the episode's own envelope.

    Having an envelope and countering something else is not enough: before 2026-12-29 it was, and every
    sighting was a curiosity run that had moved a prior.
    """
    sightings: list[EmergenceSighting] = []
    seen: set[tuple[str, str, str]] = set()
    for e in graph.edges:
        if e.layer != "observed" or e.rel not in COUNTER_ENVELOPE_RELS:
            continue
        # Outgoing only: an incoming edge is something this episode set off, not something it was handed.
        env_edges = [de for de in graph.out_edges(e.src, layer="designed") if de.rel in ENVELOPE_RELS]
        if e.dst not in {de.dst for de in env_edges}:
            continue
        key = (e.src, e.rel, e.dst)
        if key in seen:
            continue
        seen.add(key)
        a = graph.nodes[e.src]
        b = graph.nodes[e.dst]
        sightings.append(
            EmergenceSighting(
                invariant="counter_envelope_motif",
                seed_ref=e.src,
                surfaces=tuple(sorted({s for s in (a.surface, b.surface) if s != "unknown"})),
                path_refs=(e.src, e.dst),
                ts=e.ts or a.ts,
                scaffolding_account=_scaffolding_for(graph, e.src),
                surplus_summary=f"{a.surface} {e.src} performed {e.rel} on {e.dst}: {e.meta.get('reason') or b.label or e.dst}",
                epistemic_verified=e.meta.get("epistemic_verified"),
                metrics={"rel": e.rel, "envelope_edges": len(env_edges)},
            )
        )
    return sightings


def without_filed_origins(graph: EmergenceGraph) -> EmergenceGraph:
    """The graph without the links that ``wiki finding --from`` makes (``found_in``, set in projector.py).

    Orion types that origin, so it says where a finding was filed and is no evidence of a pattern. A link in the page's own words stays.
    """
    if not any(e.meta.get("found_in") for e in graph.edges):
        return graph
    scored = EmergenceGraph()
    scored.excluded_refs = set(graph.excluded_refs)
    for node in graph.nodes.values():
        scored.add_node(node)
    for edge in graph.edges:
        if not edge.meta.get("found_in"):
            scored.add_edge(edge)
    return scored


def evaluate_all_invariants(
    graph: EmergenceGraph,
    *,
    rarity_threshold: float = 0.05,
    min_total_bridges: int = 10,
) -> ReplaySummary:
    """Run all six structural invariants and compute rest-state diagnostics."""
    whole, graph = graph, without_filed_origins(graph)
    all_sightings: list[EmergenceSighting] = []
    all_sightings.extend(find_topology_divergences(graph))
    all_sightings.extend(
        find_cross_surface_bridges(
            graph,
            rarity_threshold=rarity_threshold,
            min_total_bridges=min_total_bridges,
        )
    )
    all_sightings.extend(find_unprompted_drilldowns(graph))
    all_sightings.extend(find_diachronic_reach(graph))
    all_sightings.extend(find_self_modeling_cycles(graph))
    all_sightings.extend(find_counter_envelope_motifs(graph))

    nodes_by_surface = Counter(n.surface for n in graph.nodes.values())
    designed_count = sum(1 for e in whole.edges if e.layer == "designed")
    observed_count = len(whole.edges) - designed_count

    episode_refs = {n.ref for n in graph.nodes.values() if n.kind == "episode"}
    flagged_episodes = {s.seed_ref for s in all_sightings if s.seed_ref in episode_refs}
    total_episodes = len(episode_refs)
    routine_zero = total_episodes - len(flagged_episodes)
    routine_ratio = (routine_zero / total_episodes) if total_episodes else 1.0

    by_inv = Counter(s.invariant for s in all_sightings)
    counts = {
        k: by_inv.get(k, 0)
        for k in (
            "topology_divergence",
            "cross_surface_bridge",
            "unprompted_drilldown",
            "diachronic_reach",
            "self_modeling_cycle",
            "counter_envelope_motif",
        )
    }
    # No stored record names a counter-move against an envelope input yet (nothing loads ``broke_frame``), so a 0
    # here would read as "Orion never pushed back". Leave the key out: not measured.
    if not counts["counter_envelope_motif"]:
        del counts["counter_envelope_motif"]

    return ReplaySummary(
        node_count=len(graph.nodes),
        edge_count=len(whole.edges),
        designed_edge_count=designed_count,
        observed_edge_count=observed_count,
        nodes_by_surface=dict(nodes_by_surface),
        total_episodes=total_episodes,
        routine_zero_episodes=routine_zero,
        routine_zero_ratio=routine_ratio,
        sightings_by_invariant=counts,
        sightings=tuple(all_sightings),
    )
