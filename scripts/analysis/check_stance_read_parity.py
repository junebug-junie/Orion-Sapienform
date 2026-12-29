#!/usr/bin/env python3
"""Does the small graph read of a stance show what a full read shows? Read-only, on the live graph, with the code a container runs.

One command, both chat containers (run it in the repo):

    for c in orion-athena-cortex-exec orion-athena-cortex-exec-chat; do echo "$c"; docker exec -i "$c" python - < scripts/analysis/check_stance_read_parity.py; done

Each round reads with the container's own store, then every node of the scopes with no limit, then with the store again. It compares the
concepts a stance is given (the oldest six of a scope) and the ranked list for Mind (node, tier, scores, order). A round where the graph
itself changed between the two reads of the store does not count. Prints counts and node ids, never a label. The writer raises on any write.
Exit 0: every round that counts is the same. 1: one differs. 2: no round counts.
"""
from __future__ import annotations

import logging
import os
import sys
import warnings

ROUNDS = 5
PAGE = 5000


class NoWrite:
    def __getattr__(self, name: str):
        raise RuntimeError(f"this check never writes, and something asked for {name}")


def full_store(module, **kw):
    """The same store with a snapshot of every node of the scopes, read in pages: FalkorDB cuts one answer at 10,000 rows."""
    every = ("MATCH (n:SubstrateNode) WHERE n.anchor_scope IN $anchors AND n.payload_json IS NULL AND id(n) > $after "
             f"RETURN {module._return_clause('n', module.NATIVE_NODE_RETURN_FIELDS)}, id(n) AS object_id ORDER BY object_id LIMIT {PAGE}")

    class Full(module.FalkorAnchorStanceStore):
        def snapshot(self):
            nodes, after = {}, -1
            while True:
                rows = self._query(every, {"anchors": sorted(self.snapshot_anchor_scopes), "after": after},
                                   (*module.NATIVE_NODE_RETURN_FIELDS, "object_id"))
                for row in rows:
                    node = module.decode_node(row)
                    if node is not None:
                        nodes.setdefault(node.node_id, node)
                if len(rows) < PAGE:
                    return module.MaterializedSubstrateGraphState(nodes=nodes, edges={}, node_identity_index={}, edge_identity_index={})
                after = int(rows[-1]["object_id"])

    return Full(**kw)


def shown(store) -> dict[str, list]:
    from orion.cognition.projection import project_unified_beliefs_for_mind
    from orion.cognition.projection_builder import build_projection_unification_registry
    from orion.substrate.relational.layer import CognitiveUnificationLayer

    layer = CognitiveUnificationLayer(registry=build_projection_unification_registry(concept_store=store), store=store)
    beliefs = layer.beliefs_for_stance(ctx={}, timeout_sec=30.0)
    if beliefs.degraded_producers:
        raise SystemExit(f"a producer failed, nothing to compare: {beliefs.degraded_producers}")
    out = {f"mind {name}": [(i.node_id, i.tier_rank, round(i.salience, 3), round(i.confidence, 3)) for i in part.items if i.bucket == "concept"]
           for name, part in project_unified_beliefs_for_mind(beliefs).anchors.items()}
    for name, part in beliefs.anchors.items():
        first: dict[str, str] = {}
        for node in part.concepts:
            first.setdefault(" ".join(str(getattr(node, "label", "")).split())[:80], node.node_id)
        out[f"stance {name}"] = list(first.values())[:6]
    return out


def verdict(before: dict, full: dict, after: dict) -> str:
    if before != after:
        return "moved"
    return "same" if before == full else "differs"


def main() -> int:
    logging.basicConfig(level=logging.ERROR)
    warnings.filterwarnings("ignore")
    from orion.graph.falkor_client import RedisGraphQueryClient
    from orion.substrate import falkor_anchor_store as module

    client = lambda: RedisGraphQueryClient(  # noqa: E731
        uri=os.environ["FALKORDB_URI"], graph_name=os.getenv("FALKORDB_SUBSTRATE_GRAPH") or "orion_substrate", read_only=True)
    print("this container has the small read:", "yes" if hasattr(module, "BEST_CONCEPTS_CYPHER") else "NO, it still runs the old one")
    count = {"same": 0, "differs": 0, "moved": 0}
    for _ in range(ROUNDS):
        small = lambda: shown(module.FalkorAnchorStanceStore(read_client=client(), writer=NoWrite()))  # noqa: E731
        before, full, after = small(), shown(full_store(module, read_client=client(), writer=NoWrite())), small()
        said = verdict(before, full, after)
        count[said] += 1
        if said == "differs":
            for part in full:
                if before.get(part) != full[part]:
                    print("  differs in", part)
                    print("    small:", before.get(part))
                    print("    full: ", full[part])
    print("rounds the same:", count["same"], " different:", count["differs"], " graph changed meanwhile:", count["moved"])
    return 1 if count["differs"] else 0 if count["same"] else 2


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    raise SystemExit(main())
