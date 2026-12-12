"""Named measures for one window. Each number says what changes when it moves.

Contact Q and concept events come from the same partition, so events are
counts, not a second score. Role is one reading (participation and within-region
degree together). None of these feeds a decision.
"""

from __future__ import annotations

from orion.mind_atlas.concepts import graph_from_contacts
from orion.mind_atlas.contacts import Contact

# Guimerà and Amaral (2005): a hub is z >= 2.5 inside its region.
# A connector sends more than about three fifths of its links outside (P > 0.62).
HUB_Z = 2.5
CONNECTOR_P = 0.62


def link_turnover(previous: set[tuple[str, str]], current: set[tuple[str, str]]) -> float | None:
    """Share of links that are new or gone. 0 means the links froze. It does not mean calm."""
    if not previous and not current:
        return None
    union = previous | current
    changed = len(previous - current) + len(current - previous)
    return changed / len(union) if union else 0.0


def edge_set(contacts: list[Contact], weight_of) -> set[tuple[str, str]]:
    adj = graph_from_contacts(contacts, weight_of)
    edges = set()
    for src, row in adj.items():
        for dst in row:
            if src < dst:
                edges.add((src, dst))
    return edges


def node_roles(adj: dict, partition: dict) -> dict[str, str]:
    """Map node -> hub, connector, peripheral, or lonely_island.

    Lonely island is a peripheral node with one neighbor, or it is reported
    by the caller for a concept with one member.
    """
    if not partition:
        return {}
    by_com: dict[int, list[str]] = {}
    for node, com in partition.items():
        by_com.setdefault(com, []).append(node)
    within: dict[str, float] = {}
    for node in partition:
        com = partition[node]
        within[node] = sum(w for other, w in adj[node].items() if partition.get(other) == com)
    mean_sd: dict[int, tuple[float, float]] = {}
    for com, nodes in by_com.items():
        vals = [within[n] for n in nodes]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        mean_sd[com] = (mean, var ** 0.5)
    roles: dict[str, str] = {}
    for node, com in partition.items():
        degree = sum(adj[node].values())
        if degree <= 0:
            roles[node] = "peripheral"
            continue
        outside: dict[int, float] = {}
        for other, weight in adj[node].items():
            outside[partition[other]] = outside.get(partition[other], 0.0) + weight
        participation = 1.0 - sum((w / degree) ** 2 for w in outside.values())
        mean, sd = mean_sd[com]
        z = 0.0 if sd <= 1e-12 else (within[node] - mean) / sd
        neighbors = sum(1 for other in adj[node] if other != node and adj[node][other] > 0)
        if z >= HUB_Z:
            roles[node] = "hub"
        elif participation > CONNECTOR_P:
            roles[node] = "connector"
        elif neighbors == 1:
            roles[node] = "lonely_island"
        else:
            roles[node] = "peripheral"
    return roles


def role_counts(roles: dict[str, str]) -> dict[str, int]:
    counts = {"hub": 0, "connector": 0, "peripheral": 0, "lonely_island": 0}
    for role in roles.values():
        counts[role] = counts.get(role, 0) + 1
    return counts


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[len(ordered) // 2])


def summarize_series(values: list[float], *, at_rest) -> dict:
    """Distribution, share at rest, and whether the series is pinned or flat.

    Fewer than four windows is too short to call pinned. A pinned or flat
    series is marked drop, for the replay gate. The function does not delete it.
    """
    if not values:
        return {
            "n": 0, "min": None, "p50": None, "p90": None, "max": None,
            "rest_share": None, "pinned": False, "flat": False, "drop": False,
            "present": False,
        }
    ordered = sorted(values)
    n = len(ordered)

    def at(q: float) -> float:
        return float(ordered[min(n - 1, max(0, int(round((n - 1) * q))))])

    rounded = [round(v, 3) for v in values]
    top = max(set(rounded), key=rounded.count)
    pinned = n >= 4 and rounded.count(top) / n >= 0.95
    flat = n >= 4 and (ordered[-1] - ordered[0]) <= 1e-6
    rest = sum(1 for v in values if at_rest(v)) / n
    return {
        "n": n,
        "min": ordered[0],
        "p50": at(0.5),
        "p90": at(0.9),
        "max": ordered[-1],
        "rest_share": rest,
        "pinned": pinned,
        "flat": flat,
        "drop": pinned or flat,
        "present": True,
    }
