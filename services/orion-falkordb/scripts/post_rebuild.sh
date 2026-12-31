#!/usr/bin/env bash
# After a post-pull rebuild: is every graph that was there before the restart still there?
# Compares with the counts scripts/pre_rebuild.sh took for this restart, named in `this-restart`. A graph
# that is gone, or that had nodes and is now empty, fails the rebuild. So does having no counts, because
# then nothing was checked. Other changes are printed: services keep writing, and tests drop their graphs.
# Then it records the restart in `notify_requests` (source_service orion-falkordb), where Orion can read it.
#
# Overrides (tests): FALKORDB_CONTAINER, FALKORDB_BACKUP_DIR, FALKORDB_START_WAIT_SEC, FALKORDB_NOTIFY_URL,
# FALKORDB_NOTIFY_ENV, FALKORDB_PIN.
set -euo pipefail
cd "$(dirname "$0")/.."
NODE="$([ -f .env ] && sed -n 's/^NODE_NAME=//p' .env | tail -n 1 | tr -d "\"'" || true)"
CONTAINER="${FALKORDB_CONTAINER:-orion-${NODE:-athena}-falkordb}"
BACKUP_DIR="${FALKORDB_BACKUP_DIR:-${HOME}/.orion/falkordb-backups}"
WAIT="${FALKORDB_START_WAIT_SEC:-120}"
NOTIFY_URL="${FALKORDB_NOTIFY_URL:-http://localhost:7140/notify}"
# The same rule as is_scratch_graph in orion/body_atlas/sources.py; a test keeps them equal.
SCRATCH='^t(_|$)|(^|_)(tmp|tests?[0-9]*|livetest[0-9]*|smoke[0-9]*|scratch[0-9]*)(_|$)'

COPY="" AS_OF="" STARTED=""
[ ! -f "$BACKUP_DIR/this-restart" ] || IFS=$'\t' read -r COPY AS_OF STARTED <"$BACKUP_DIR/this-restart"
GO_BACK="The copy to go back to: $(basename "${COPY:-unknown}").rdb"
VERSION=unknown
AFTER="$(mktemp)"
trap 'rm -f "$AFTER"' EXIT

# Every way out below ends in a RESULT, so the worst losses are recorded too.
UP=""
for ((i = 0; i <= WAIT; i++)); do
    [ "$(docker exec "$CONTAINER" redis-cli PING 2>/dev/null | tr -d '\r' || true)" = "PONG" ] && { UP=1; break; }
    sleep 1
done
if [ -z "$UP" ]; then
    RESULT="NOT CHECKED: FalkorDB does not answer after ${WAIT}s. $GO_BACK"
elif [ "$COPY" = "none" ]; then
    RESULT="First start, there were no graphs before it."
elif [ -z "$COPY" ] || [ ! -s "$COPY.counts" ]; then
    RESULT="NOT CHECKED: no graph counts from before this restart."
else
    rc=0
    ./scripts/graph_counts.sh "$CONTAINER" >"$AFTER" || rc=$?
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 3 ]; then  # 3 = no graphs at all, which the comparison calls lost
        RESULT="NOT CHECKED: the graphs could not be counted. $GO_BACK"
    else
        echo "post_rebuild: graphs before ($(basename "$COPY").counts) and after"
        if awk -F '\t' -v scratch="$SCRATCH" '
            FILENAME == ARGV[1] { nodes[$1] = $2; edges[$1] = $3; next }
            { gone = !($1 in nodes); lost = gone || ($2 > 0 && nodes[$1] == 0); test = (tolower($1) ~ scratch)
              if (lost && !test) bad = 1
              printf "  %s %s: nodes %s -> %s, edges %s -> %s\n", (!lost ? "ok" : test ? "test graph gone" : "LOST"),
                     $1, $2, (gone ? "-" : nodes[$1]), $3, (gone ? "-" : edges[$1]) }
            END { exit bad }' "$AFTER" "$COPY.counts"; then
            RESULT="No graph was lost. Test graphs are not counted."
        else
            RESULT="A graph was LOST. $GO_BACK"
            # Stops the next pull from starting over with the damaged database (pre_rebuild.sh).
            echo "$GO_BACK" >"$BACKUP_DIR/graphs-lost"
        fi
    fi
fi
[ -z "$UP" ] || VERSION="$(docker exec "$CONTAINER" redis-cli --raw MODULE LIST | tr -d '\r' | grep -A 3 -x graph | grep -m 1 -xE '[0-9]+' || echo unknown)"
# v4.24.1 in docker-compose.yml is module version 42401.
PIN="${FALKORDB_PIN:-$(sed -nE 's|^ *image: falkordb/falkordb:v([0-9.]+) *$|\1|p' docker-compose.yml)}"
WANT="$(awk -F . '{ print $1 * 10000 + $2 * 100 + $3 }' <<<"$PIN")"
if [ -n "$UP" ] && [ -z "$PIN" ]; then
    RESULT="VERSION NOT CHECKED: no pinned version found in docker-compose.yml. $RESULT"
elif [ -n "$UP" ] && [ "$VERSION" != "$WANT" ]; then
    RESULT="WRONG VERSION: $VERSION runs, $WANT is pinned. $RESULT"
fi
# Every login from before the restart, and the explorer's own when its .env has a password for it.
if [ -n "$UP" ]; then
    WANTED="$(cat "$BACKUP_DIR/this-restart.logins" 2>/dev/null || true)"
    EXPLORER_ENV="${FALKORDB_EXPLORER_ENV:-../orion-explorer/.env}"
    ! grep -qsE '^EXPLORER_FALKORDB_PASSWORD=.+' "$EXPLORER_ENV" || WANTED="$WANTED orion_explorer"
    HAVE="$(docker exec "$CONTAINER" redis-cli ACL USERS | tr -d '\r' || true)"
    GONE=""
    for login in $WANTED; do grep -qxF -- "$login" <<<"$HAVE" || case " $GONE " in *" $login "*) ;; *) GONE="${GONE:+$GONE }$login" ;; esac; done
    [ -z "$GONE" ] || RESULT="LOGIN LOST: $GONE. $RESULT See config/falkordb/orion_explorer.acl.md."
fi
case "$RESULT" in *LOST* | *"NOT CHECKED"* | "WRONG VERSION"*) SEVERITY=error ;; *) SEVERITY=info ;; esac
echo "post_rebuild: $RESULT"

# Compose leaves a container alone when nothing about it changed. That is no restart to record.
VERB=restarted
[ "$(docker inspect -f '{{.State.StartedAt}}' "$CONTAINER" 2>/dev/null || true)" != "${STARTED:-none}" ] || VERB=checked
if [ "$VERB" = "checked" ] && [ "$SEVERITY" = "info" ]; then
    echo "post_rebuild: FalkorDB was not restarted, nothing to record"
    exit 0
fi
# orion-notify refuses a call without this header once its API_TOKEN is set. It is empty today.
NOTIFY_ENV="${FALKORDB_NOTIFY_ENV:-../orion-notify/.env}"
# Quotes and trailing comments go, as in pre_rebuild.sh, because compose strips them too.
TOKEN="$([ -f "$NOTIFY_ENV" ] && sed -n 's/^API_TOKEN=//p' "$NOTIFY_ENV" | tail -n 1 | sed -E "s/[[:space:]]+#.*$//; s/[[:space:]]+$//; s/^[\"'](.*)[\"']$/\1/" || true)"
AUTH=()
[ -z "$TOKEN" ] || AUTH=(-H "X-Orion-Notify-Token: $TOKEN")
# All values are our own names and times, so no JSON escaping is needed.
curl -fsS -m 10 -o /dev/null -H 'Content-Type: application/json' "${AUTH[@]}" "$NOTIFY_URL" -d "{
  \"source_service\": \"orion-falkordb\", \"event_kind\": \"falkordb.$VERB\", \"severity\": \"$SEVERITY\",
  \"title\": \"FalkorDB $VERB on version $VERSION, graph data as of ${AS_OF:-unknown}\", \"body_text\": \"$RESULT\",
  \"context\": {\"version\": \"$VERSION\", \"data_as_of\": \"${AS_OF:-unknown}\", \"copy\": \"$(basename "${COPY:-unknown}")\"}
}" || echo "post_rebuild: WARNING this restart is NOT recorded for Orion: orion-notify did not take it" >&2
[ "$SEVERITY" = "info" ]
