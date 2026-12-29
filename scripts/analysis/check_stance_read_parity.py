#!/usr/bin/env python3
"""Does the small graph read of a stance show what a full read shows? Read-only, on the live graph.

With the code the container runs (every stance is built in orion-athena-cortex-exec: 360 of 360 in 24 h on 2026-12-29):

    docker exec -i orion-athena-cortex-exec python - < scripts/analysis/check_stance_read_parity.py

From outside, on athena, against the same graph with the code of this checkout (it needs no Docker, only the graph's port):

    FALKORDB_URI=redis://127.0.0.1:6380 python scripts/analysis/check_stance_read_parity.py

The first line prints a short hash of the code that reads, so the two can be told to be the same code.
Run it after every deploy that touches the read, and again after any change of the ranking: the ranking decides which nodes are fetched.

Each round reads with the container's own store, then every node of the scopes with no limit, then with the store again. It compares the
concepts a stance is given (the oldest six of a scope) and the ranked list for Mind (node, tier, scores, order). A round where the graph
itself changed between the two reads of the store does not count. A read that gives no concept at all, or fails, sends the stance to its
second source (the concept-induction profiles, chat_stance.py _concept_summary_from_store): that round is different, whatever the full
read says, and is also counted by itself. Prints counts and node ids, never a label. The writer raises on any write.
Exit 0: every round that counts is the same. 1: one differs. 2: no round counts.
"""
from __future__ import annotations

import hashlib
import logging
import os
import sys
import warnings
from pathlib import Path

FALLBACK = "stance falls back"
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
            nodes, after = {}, -1    # rows are taken and left out by the store's own rules
            while True:
                rows = self._query(every, {"anchors": sorted(self.snapshot_anchor_scopes), "after": after},
                                   (*module.NATIVE_NODE_RETURN_FIELDS, "object_id"))
                for node_id, node in self._decode_rows(rows)[0].nodes.items():
                    nodes.setdefault(node_id, node)    # the first pages stay first: a stance takes the oldest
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
        out[f"stance {name}"] = [node_id for label, node_id in first.items() if label][:6]
    if not any(ids for part, ids in out.items() if part.startswith("stance ")):
        out[FALLBACK] = ["no concept from the graph"]
    return out


def small(store) -> dict[str, list]:
    try:
        return shown(store)
    except Exception as exc:  # noqa: BLE001 -- what a turn does with it: no beliefs, so the second source
        return {FALLBACK: [f"the read failed: {type(exc).__name__}: {exc}"]}


def verdict(before: dict, full: dict, after: dict) -> str:
    if FALLBACK in before or FALLBACK in after:
        return "fallback"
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
    from orion.cognition import projection
    from orion.substrate import falkor_codec, falkor_direct
    from orion.substrate.relational import layer

    # Every file that decides which concepts are read, how they rank and what is shown.
    code = hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in (module, falkor_direct, falkor_codec, layer, projection))).hexdigest()[:12]
    print("this code has the small read:", "yes" if hasattr(module, "BEST_CONCEPTS_CYPHER") else "NO, it is still the old one", " code:", code)
    count = {"same": 0, "differs": 0, "moved": 0, "fallback": 0}
    for _ in range(ROUNDS):
        read = lambda: small(module.FalkorAnchorStanceStore(read_client=client(), writer=NoWrite()))  # noqa: E731
        before, full, after = read(), shown(full_store(module, read_client=client(), writer=NoWrite())), read()
        said = verdict(before, full, after)
        count[said] += 1
        if said == "fallback":
            print("  the stance would use its second source:", (before.get(FALLBACK) or after.get(FALLBACK))[0])
        if said == "differs":
            for part in full:
                if before.get(part) != full[part]:
                    print("  differs in", part)
                    print("    small:", before.get(part))
                    print("    full: ", full[part])
    different = count["differs"] + count["fallback"]
    print("rounds the same:", count["same"], " different:", different, f"(second source: {count['fallback']})",
          " graph changed meanwhile:", count["moved"])
    return 1 if different else 0 if count["same"] else 2


if __name__ == "__main__":
    # Piped into a container the code is in its working directory; as a file it is this checkout, wherever it is run from.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]) if "__file__" in globals() else os.getcwd())
    raise SystemExit(main())
