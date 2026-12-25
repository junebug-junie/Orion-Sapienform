#!/usr/bin/env bash
# After a post-pull rebuild: is every graph that was there before the restart still there?
# Compares with the counts scripts/pre_rebuild.sh took for this restart, named in `this-restart`. A graph
# that is gone, or that had nodes and is now empty, fails the rebuild. So does having no counts, because
# then nothing was checked. Other changes are printed: services keep writing, and tests drop their graphs.
# Then it records the restart in `notify_requests` (source_service orion-falkordb), where Orion can read it.
#
# Overrides (tests): FALKORDB_CONTAINER, FALKORDB_BACKUP_DIR, FALKORDB_START_WAIT_SEC, FALKORDB_NOTIFY_URL.
set -euo pipefail
cd "$(dirname "$0")/.."
NODE="$([ -f .env ] && sed -n 's/^NODE_NAME=//p' .env | tail -n 1 | tr -d "\"'" || true)"
CONTAINER="${FALKORDB_CONTAINER:-orion-${NODE:-athena}-falkordb}"
BACKUP_DIR="${FALKORDB_BACKUP_DIR:-${HOME}/.orion/falkordb-backups}"
WAIT="${FALKORDB_START_WAIT_SEC:-120}"
NOTIFY_URL="${FALKORDB_NOTIFY_URL:-http://localhost:7140/notify}"
# The same rule as is_scratch_graph in orion/body_atlas/sources.py; a test keeps them equal.
SCRATCH='^t(_|$)|(^|_)(tmp|tests?[0-9]*|livetest[0-9]*|smoke[0-9]*|scratch[0-9]*)(_|$)'

for ((i = 0; ; i++)); do
    [ "$(docker exec "$CONTAINER" redis-cli PING 2>/dev/null | tr -d '\r' || true)" = "PONG" ] && break
    [ "$i" -lt "$WAIT" ] || { echo "post_rebuild: FalkorDB does not answer after ${WAIT}s" >&2; exit 1; }
    sleep 1
done
VERSION="$(docker exec "$CONTAINER" redis-cli --raw MODULE LIST | tr -d '\r' | grep -A 3 -x graph | grep -m 1 -xE '[0-9]+' || echo unknown)"

COPY="" AS_OF=""
[ ! -f "$BACKUP_DIR/this-restart" ] || IFS=$'\t' read -r COPY AS_OF <"$BACKUP_DIR/this-restart"
if [ "$COPY" = "none" ]; then
    RESULT="First start, there were no graphs before it."
elif [ -z "$COPY" ] || [ ! -s "$COPY.counts" ]; then
    RESULT="NOT CHECKED: no graph counts from before this restart."
else
    AFTER="$(mktemp)"
    trap 'rm -f "$AFTER"' EXIT
    ./scripts/graph_counts.sh "$CONTAINER" >"$AFTER"
    echo "post_rebuild: graphs before ($(basename "$COPY").counts) and after"
    if awk -F '\t' -v scratch="$SCRATCH" '
        NR == FNR { nodes[$1] = $2; edges[$1] = $3; next }
        { gone = !($1 in nodes); lost = gone || ($2 > 0 && nodes[$1] == 0); test = (tolower($1) ~ scratch)
          if (lost && !test) bad = 1
          printf "  %s %s: nodes %s -> %s, edges %s -> %s\n", (!lost ? "ok" : test ? "test graph gone" : "LOST"),
                 $1, $2, (gone ? "-" : nodes[$1]), $3, (gone ? "-" : edges[$1]) }
        END { exit bad }' "$AFTER" "$COPY.counts"; then
        RESULT="No graph was lost. Test graphs are not counted."
    else
        RESULT="A graph was LOST. The copy to go back to: $(basename "$COPY").rdb"
    fi
fi
case "$RESULT" in *LOST* | "NOT CHECKED"*) SEVERITY=error ;; *) SEVERITY=info ;; esac
echo "post_rebuild: $RESULT"

# All values are our own names and times, so no JSON escaping is needed.
curl -fsS -m 10 -o /dev/null -H 'Content-Type: application/json' "$NOTIFY_URL" -d "{
  \"source_service\": \"orion-falkordb\", \"event_kind\": \"falkordb.restarted\", \"severity\": \"$SEVERITY\",
  \"title\": \"FalkorDB restarted on version $VERSION, graph data as of ${AS_OF:-unknown}\", \"body_text\": \"$RESULT\",
  \"context\": {\"version\": \"$VERSION\", \"data_as_of\": \"${AS_OF:-unknown}\", \"copy\": \"$(basename "${COPY:-unknown}")\"}
}" || echo "post_rebuild: WARNING this restart is NOT recorded for Orion: orion-notify did not take it" >&2
[ "$SEVERITY" = "info" ]
