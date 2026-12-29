#!/usr/bin/env bash
# One line per graph: name, nodes, edges. Read-only. Exit 3: FalkorDB answers and holds no graphs.
# Usage: scripts/graph_counts.sh [container]
set -euo pipefail
CONTAINER="${1:-orion-athena-falkordb}"
# -e: an error reply (LOADING, after a crash) must fail here, not read as a list without our graphs.
list() { docker exec "$CONTAINER" redis-cli -e --raw GRAPH.LIST </dev/null | tr -d '\r'; }
GRAPHS="$(list)" || { echo "graph_counts: cannot list the graphs" >&2; exit 1; }
[ -n "$GRAPHS" ] || { echo "graph_counts: no graphs listed" >&2; exit 3; }
count() { docker exec "$CONTAINER" redis-cli --raw GRAPH.RO_QUERY "$1" "$2" </dev/null | tr -d '\r' | sed -n 2p; }
sort <<<"$GRAPHS" | while read -r graph; do
    nodes="$(count "$graph" 'MATCH (n) RETURN count(n)')"
    edges="$(count "$graph" 'MATCH ()-[e]->() RETURN count(e)')"
    [[ "$nodes" =~ ^[0-9]+$ && "$edges" =~ ^[0-9]+$ ]] || {
        # A test may drop its graph while we count. Only a graph that is really gone is skipped.
        NOW="$(list)" || { echo "graph_counts: cannot list the graphs" >&2; exit 1; }
        grep -qxF -- "$graph" <<<"$NOW" || continue
        echo "graph_counts: cannot count $graph" >&2; exit 1; }
    printf '%s\t%s\t%s\n' "$graph" "$nodes" "$edges"
done
