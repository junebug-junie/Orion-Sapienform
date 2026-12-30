"""FalkorDB sync for ``orion_emergence`` with graph-name, generation-prune, and memory guards.

Mirrors the safety discipline in ``orion/experience_graph/projection.py``:
- Explicit graph-name allowlist so a misconfigured env key can never clobber
  ``orion_bus_synapse``, ``orion_substrate``, ``self_atlas``, or ``orion_worldview``.
- Valid OpenCypher parameter encoding (unquoted map keys + control-char escaping).
- Fail-closed on empty graph (never wipes ``orion_emergence`` on a transient empty load).
- Per-batch Redis ``used_memory_rss`` (fallback ``used_memory``) growth ceiling checked
  before pruning.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from orion.emergence.model import EmergenceGraph

DEFAULT_EMERGENCE_GRAPH = "orion_emergence"
ALLOWED_EMERGENCE_GRAPHS = frozenset({
    DEFAULT_EMERGENCE_GRAPH,
    "orion_emergence_shadow",
    "orion_emergence_replay",
})
ALLOWED_EMERGENCE_PREFIXES = ("orion_emergence_shadow", "orion_emergence_replay")
# 256 MiB max growth per sync pass (well below FalkorDB host limits).
MAX_MEMORY_GROWTH_BYTES = 256 * 1024 * 1024
BATCH_SIZE = 250
_CYPHER_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class EmergenceFalkorSyncResult:
    graph_name: str
    sync_generation: str
    nodes_written: int
    edges_written: int
    pruned_stale: bool
    memory_before_bytes: Optional[int] = None
    memory_after_bytes: Optional[int] = None


def validate_emergence_graph_name(graph_name: str) -> str:
    name = str(graph_name or "").strip()
    if name in ALLOWED_EMERGENCE_GRAPHS or name.startswith(ALLOWED_EMERGENCE_PREFIXES):
        return name
    raise ValueError(
        f"refused target FalkorDB graph {name!r}: must be {DEFAULT_EMERGENCE_GRAPH!r} "
        f"or start with {ALLOWED_EMERGENCE_PREFIXES}"
    )


def sanitize_cypher_rel(rel: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(rel or "").upper()).strip("_")
    if not cleaned:
        return "RELATED"
    if not cleaned[0].isalpha():
        return "R_" + cleaned
    return cleaned


def format_cypher_value(val: Any) -> str:
    """Format a Python value as a valid FalkorDB OpenCypher parameter literal.

    Unlike ``json.dumps``, OpenCypher map literals require unquoted identifier keys
    (``{ref: "turn:1"}``, not ``{"ref": "turn:1"}``), and unlike ``redis-py``'s
    ``stringify_param_value``, control characters (``\\n``, ``\\r``, ``\\t``) are escaped.
    """
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, str):
        escaped = (
            val.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
            .replace("\x00", "")
        )
        return f'"{escaped}"'
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(format_cypher_value(x) for x in val) + "]"
    if isinstance(val, Mapping):
        parts = []
        for k, v in val.items():
            ks = str(k)
            key_expr = ks if _CYPHER_KEY_RE.match(ks) else f"`{ks.replace('`', '')}`"
            parts.append(f"{key_expr}: {format_cypher_value(v)}")
        return "{" + ", ".join(parts) + "}"
    return format_cypher_value(str(val))


def format_cypher_param_header(params: Mapping[str, Any]) -> str:
    """Build a valid ``CYPHER k=v ...`` prefix for FalkorDB ``GRAPH.QUERY``."""
    return "CYPHER " + " ".join(f"{k}={format_cypher_value(v)}" for k, v in params.items()) + " "


def falkor_memory_bytes_reader(client: Any) -> Callable[[], Optional[int]]:
    def _read() -> Optional[int]:
        try:
            info = client.info("memory")
            val = info.get("used_memory_rss")
            if val is None:
                val = info.get("used_memory")
            return int(val) if val is not None else None
        except Exception:
            return None

    return _read


def _check_memory_cap(
    mem_before: Optional[int],
    read_mem: Callable[[], Optional[int]],
    max_growth: int,
) -> Optional[int]:
    cur = read_mem()
    if mem_before is not None and cur is not None and (cur - mem_before) > max_growth:
        raise MemoryError(
            f"orion_emergence FalkorDB memory growth {cur - mem_before} exceeded cap {max_growth}"
        )
    return cur


def sync_emergence_graph_to_falkor(
    graph: EmergenceGraph,
    client: Any,
    *,
    graph_name: str = DEFAULT_EMERGENCE_GRAPH,
    prune_stale: bool = True,
    max_memory_growth_bytes: int = MAX_MEMORY_GROWTH_BYTES,
    memory_bytes_fn: Optional[Callable[[], Optional[int]]] = None,
    sync_generation: Optional[str] = None,
) -> EmergenceFalkorSyncResult:
    """Upsert all nodes and edges into ``orion_emergence`` using UNWIND batches and prune stale rows."""
    from orion.emergence.door import assert_no_blind_arm_properties

    target = validate_emergence_graph_name(graph_name)
    # Spec requirement #3: refuse any graph whose node or edge properties name a blind-test arm.
    assert_no_blind_arm_properties(graph)
    gen = sync_generation or f"gen_{uuid.uuid4().hex[:12]}"
    read_mem = memory_bytes_fn or falkor_memory_bytes_reader(client)
    mem_before = read_mem()

    node_rows = [
        {
            "ref": n.ref,
            "kind": n.kind,
            "surface": n.surface,
            "ts": n.ts or "",
            "label": n.label[:240],
            "source_table": n.source_table,
            "source_id": n.source_id,
        }
        for n in graph.nodes.values()
    ]
    # Fail closed: never wipe orion_emergence on an empty snapshot.
    if not node_rows:
        return EmergenceFalkorSyncResult(
            graph_name=target,
            sync_generation=gen,
            nodes_written=0,
            edges_written=0,
            pruned_stale=False,
            memory_before_bytes=mem_before,
            memory_after_bytes=mem_before,
        )

    # Ensure index on EmergenceNode(ref); ignore only already-indexed errors, propagate connection/ACL errors.
    try:
        client.execute_command("GRAPH.QUERY", target, "CREATE INDEX FOR (n:EmergenceNode) ON (n.ref)", "--compact")
    except Exception as exc:
        msg = str(exc).lower()
        if "already indexed" not in msg and "already exists" not in msg:
            raise

    for i in range(0, len(node_rows), BATCH_SIZE):
        batch = node_rows[i : i + BATCH_SIZE]
        q = (
            format_cypher_param_header({"rows": batch, "gen": gen})
            + "UNWIND $rows AS row "
            + "MERGE (n:EmergenceNode {ref: row.ref}) "
            + "SET n.kind = row.kind, n.surface = row.surface, n.ts = row.ts, "
            + "n.label = row.label, n.source_table = row.source_table, "
            + "n.source_id = row.source_id, n.sync_generation = $gen"
        )
        client.execute_command("GRAPH.QUERY", target, q, "--compact")
        _check_memory_cap(mem_before, read_mem, max_memory_growth_bytes)

    # Group edges by sanitized relationship type so each UNWIND uses one static Cypher rel type.
    by_rel: dict[str, list[dict[str, Any]]] = {}
    for e in graph.edges:
        rel_safe = sanitize_cypher_rel(e.rel)
        by_rel.setdefault(rel_safe, []).append(
            {
                "src": e.src,
                "dst": e.dst,
                "layer": e.layer,
                "source_id": e.source_id,
                "ts": e.ts or "",
                "source_table": e.source_table,
            }
        )

    edges_written = 0
    for rel_safe, rows in by_rel.items():
        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            q = (
                format_cypher_param_header({"rows": batch, "gen": gen})
                + "UNWIND $rows AS row "
                + "MATCH (a:EmergenceNode {ref: row.src}), (b:EmergenceNode {ref: row.dst}) "
                + f"MERGE (a)-[r:{rel_safe} {{layer: row.layer, source_id: row.source_id}}]->(b) "
                + "SET r.ts = row.ts, r.source_table = row.source_table, r.sync_generation = $gen"
            )
            client.execute_command("GRAPH.QUERY", target, q, "--compact")
            edges_written += len(batch)
            _check_memory_cap(mem_before, read_mem, max_memory_growth_bytes)

    pruned = False
    if prune_stale:
        client.execute_command(
            "GRAPH.QUERY",
            target,
            format_cypher_param_header({"gen": gen})
            + "MATCH ()-[r]->() WHERE r.sync_generation IS NULL OR r.sync_generation <> $gen DELETE r",
            "--compact",
        )
        client.execute_command(
            "GRAPH.QUERY",
            target,
            format_cypher_param_header({"gen": gen})
            + "MATCH (n:EmergenceNode) WHERE n.sync_generation IS NULL OR n.sync_generation <> $gen DETACH DELETE n",
            "--compact",
        )
        pruned = True

    mem_after = _check_memory_cap(mem_before, read_mem, max_memory_growth_bytes)
    return EmergenceFalkorSyncResult(
        graph_name=target,
        sync_generation=gen,
        nodes_written=len(node_rows),
        edges_written=edges_written,
        pruned_stale=pruned,
        memory_before_bytes=mem_before,
        memory_after_bytes=mem_after,
    )
