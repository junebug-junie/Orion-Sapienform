#!/usr/bin/env bash
# One line per graph: name, nodes, edges. Read-only.
# Usage: scripts/graph_counts.sh [container]
set -euo pipefail
CONTAINER="${1:-orion-athena-falkordb}"
GRAPHS="$(docker exec "$CONTAINER" redis-cli --raw GRAPH.LIST </dev/null | tr -d '\r' | sort)"
[ -n "$GRAPHS" ] || { echo "graph_counts: no graphs listed" >&2; exit 1; }
count() { docker exec "$CONTAINER" redis-cli --raw GRAPH.RO_QUERY "$1" "$2" </dev/null | tr -d '\r' | sed -n 2p; }
while read -r graph; do
    nodes="$(count "$graph" 'MATCH (n) RETURN count(n)')"
    edges="$(count "$graph" 'MATCH ()-[e]->() RETURN count(e)')"
    [[ "$nodes" =~ ^[0-9]+$ && "$edges" =~ ^[0-9]+$ ]] || {
        # A test may drop its graph while we count. Only a graph that is still listed is an error.
        docker exec "$CONTAINER" redis-cli --raw GRAPH.LIST </dev/null | tr -d '\r' | grep -qxF -- "$graph" || continue
        echo "graph_counts: cannot count $graph" >&2; exit 1; }
    printf '%s\t%s\t%s\n' "$graph" "$nodes" "$edges"
done <<<"$GRAPHS"
