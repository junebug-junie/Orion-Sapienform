#!/usr/bin/env bash
# After a post-pull rebuild: is every graph that was there before the restart still there?
# Compares with the counts scripts/pre_rebuild.sh saved beside its copy. A graph that is gone, or that
# had nodes and is now empty, fails the rebuild. Other changes are printed: services keep writing.
set -euo pipefail
cd "$(dirname "$0")/.."
NODE="$([ -f .env ] && sed -n 's/^NODE_NAME=//p' .env | tail -n 1 | tr -d "\"'" || true)"
CONTAINER="${FALKORDB_CONTAINER:-orion-${NODE:-athena}-falkordb}"
BACKUP_DIR="${FALKORDB_BACKUP_DIR:-${HOME}/.orion/falkordb-backups}"
WAIT="${FALKORDB_START_WAIT_SEC:-120}"

BEFORE="$(ls -1t "$BACKUP_DIR"/*.counts 2>/dev/null | head -n 1 || true)"
[ -n "$BEFORE" ] || { echo "post_rebuild: no counts from before the restart, nothing to compare"; exit 0; }
for ((i = 0; ; i++)); do
    [ "$(docker exec "$CONTAINER" redis-cli PING 2>/dev/null | tr -d '\r' || true)" = "PONG" ] && break
    [ "$i" -lt "$WAIT" ] || { echo "post_rebuild: FalkorDB does not answer after ${WAIT}s" >&2; exit 1; }
    sleep 1
done
AFTER="$(mktemp)"
trap 'rm -f "$AFTER"' EXIT
./scripts/graph_counts.sh "$CONTAINER" >"$AFTER"
echo "post_rebuild: graphs before ($(basename "$BEFORE")) and after"
awk -F '\t' '
    NR == FNR { nodes[$1] = $2; edges[$1] = $3; next }
    !($1 in nodes) { bad = 1; print "  LOST " $1 ": was " $2 " nodes"; next }
    { lost = ($2 > 0 && nodes[$1] == 0); if (lost) bad = 1
      printf "  %s %s: nodes %s -> %s, edges %s -> %s\n", (lost ? "LOST" : "ok"), $1, $2, nodes[$1], $3, edges[$1] }
    END { exit bad }' "$AFTER" "$BEFORE" || {
    echo "post_rebuild: a graph was lost. The copy to go back to: ${BEFORE%.counts}.rdb" >&2; exit 1; }
