#!/usr/bin/env bash
# Copies the graph data before every post-pull rebuild of orion-falkordb
# (scripts/rebuild_services_from_git_diff.sh runs this first; exit != 0 skips the stack).
# A newer FalkorDB writes a file the older one cannot read (4.18.11 refuses 4.24.1's: "Can't handle
# RDB format version 15"), so this copy is the only way back after an upgrade.
#
# Writes `this-restart` in the backup folder: which copy and counts belong to this restart, for
# post_rebuild.sh. Cleared first, so a run that fails or is skipped leaves nothing to compare with.
#
# Overrides (tests): FALKORDB_CONTAINER, FALKORDB_DATA_DIR, FALKORDB_BACKUP_DIR, FALKORDB_SAVE_WAIT_SEC.
set -euo pipefail
cd "$(dirname "$0")/.."

# Compose strips quotes and trailing comments, so this does too.
env_value() {
    [ -f .env ] || return 0
    sed -n "s/^$1=//p" .env | tail -n 1 | sed -E "s/[[:space:]]+#.*$//; s/[[:space:]]+$//; s/^[\"'](.*)[\"']$/\1/"
}

NODE="$(env_value NODE_NAME)"
CONTAINER="${FALKORDB_CONTAINER:-orion-${NODE:-athena}-falkordb}"
BACKUP_DIR="${FALKORDB_BACKUP_DIR:-${HOME}/.orion/falkordb-backups}"
WAIT="${FALKORDB_SAVE_WAIT_SEC:-120}"

fail() { echo "pre_rebuild: $* -- FalkorDB is left as it is" >&2; exit 1; }
note() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >"$BACKUP_DIR/this-restart"; }
started() { local at; at="$(docker inspect -f '{{.State.StartedAt}}' "$CONTAINER" 2>/dev/null)" || at=none; echo "$at"; }
cli() { docker exec "$CONTAINER" redis-cli "$@" | tr -d '\r'; }

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"
rm -f -- "$BACKUP_DIR/this-restart" "$BACKUP_DIR/this-restart.logins"
# Going on would count the damaged database as the new "before", pass, and push out the good copy.
[ ! -e "$BACKUP_DIR/graphs-lost" ] || fail "graphs were lost at an earlier restart: $(cat "$BACKUP_DIR/graphs-lost"). See README, Version"

# The folder comes from the container itself when there is one. Only a container docker says does not
# exist counts as absent: any other error must not read as "nothing to copy".
VERSION=stopped
RUNNING=""
if STATE="$(docker inspect -f '{{.State.Running}} {{range .Mounts}}{{if eq .Destination "/var/lib/falkordb/data"}}{{.Source}}{{end}}{{end}}' "$CONTAINER" 2>&1)"; then
    RUNNING="${STATE%% *}"
    DATA_DIR="${STATE#* }"
    [ -n "$DATA_DIR" ] || fail "$CONTAINER has no data folder mounted"
elif grep -qi "no such" <<<"$STATE"; then
    DATA_DIR="${FALKORDB_DATA_DIR:-$(env_value FALKORDB_DATA_DIR)}"
    DATA_DIR="${DATA_DIR:-/mnt/graphdb/falkordb}"
else
    fail "cannot look at $CONTAINER: $STATE"
fi
DUMP="$DATA_DIR/dump.rdb"

if [ "$RUNNING" = "true" ]; then
    VERSION="$(cli --raw MODULE LIST | grep -A 3 -x graph | grep -m 1 -xE '[0-9]+' || true)"
    [ -n "$VERSION" ] || fail "cannot read the running version of $CONTAINER"
    # Redis refuses a save while another runs, and that other one may miss the latest writes. So wait
    # until ours is accepted, then until it ends.
    BEFORE=""
    for ((i = 0; ; i++)); do
        [ "$i" -lt "$WAIT" ] || fail "no finished save within ${WAIT}s"
        if [ -z "$BEFORE" ]; then
            NOW="$(cli TIME | head -n 1)"
            case "$(cli BGSAVE)" in *"saving started"*) BEFORE="$NOW" ;; esac
        else
            INFO="$(cli INFO persistence)"
            if grep -qx "rdb_bgsave_in_progress:0" <<<"$INFO"; then
                grep -qx "rdb_last_bgsave_status:ok" <<<"$INFO" || fail "the save failed"
                SAVED="$(sed -n 's/^rdb_last_save_time://p' <<<"$INFO")"
                [ "$SAVED" -ge "$BEFORE" ] || fail "the save did not finish"
                break
            fi
        fi
        sleep 1
    done
elif [ -z "$RUNNING" ] && [ ! -e "$DUMP" ]; then
    echo "pre_rebuild: no FalkorDB container and no $DUMP, nothing to copy"
    note none none none
    exit 0
fi

[ -s "$DUMP" ] || fail "no data file at $DUMP"
# The logins as they are now, into the file FalkorDB reads when it starts (docker-compose.yml). Hashes, no passwords.
if [ "$RUNNING" = "true" ]; then
    LOGINS="$(cli ACL LIST)" || fail "cannot read the logins"
    grep -q '^user default ' <<<"$LOGINS" || fail "cannot read the logins"
    # The size is checked first: FalkorDB does not start with a cut-off file.
    docker exec -i "$CONTAINER" sh -c 'umask 077; cd /var/lib/falkordb/data && cat >users.acl.new && [ "$(wc -c <users.acl.new)" -eq "$1" ] && mv users.acl.new users.acl' \
        sh "$(wc -c <<<"$LOGINS")" <<<"$LOGINS" || fail "cannot save the logins"
    awk '{ print $2 }' <<<"$LOGINS" >"$BACKUP_DIR/this-restart.logins"
fi
# Nothing can say which version last ran here, but the file says which format it is.
[ "$VERSION" != "stopped" ] || VERSION="stopped-rdb$(head -c 9 "$DUMP" | tr -dc '0-9')"
COUNTS=""
if [ "$RUNNING" = "true" ]; then
    COUNTS="$(./scripts/graph_counts.sh "$CONTAINER")" || fail "cannot count the graphs"
else
    # A stopped database cannot be counted. After a rollback its file is one of our own copies, and
    # that copy was counted when it was made.
    for old in "$BACKUP_DIR"/dump-*.rdb; do
        [ -s "${old%.rdb}.counts" ] && cmp -s -- "$old" "$DUMP" && COUNTS="$(cat "${old%.rdb}.counts")"
    done
fi
AS_OF="$(date -u -r "$DUMP" +%Y-%m-%dT%H:%M:%SZ)"
COPY="$BACKUP_DIR/dump-$VERSION-$(date -u +%Y%m%dT%H%M%SZ).rdb"
(umask 077 && cp --preserve=timestamps -- "$DUMP" "$COPY.partial")
mv -- "$COPY.partial" "$COPY"
[ -z "$COUNTS" ] || printf '%s\n' "$COUNTS" >"${COPY%.rdb}.counts"
# The newest 3 of each version, so later pulls never push out the copy from before an upgrade.
ls -1 "$BACKUP_DIR/dump-$VERSION-"*.rdb | sort -r | tail -n +4 | while read -r old; do rm -f -- "$old" "${old%.rdb}.counts"; done
note "${COPY%.rdb}" "$AS_OF" "$(started)"
echo "pre_rebuild: graph data as of $AS_OF copied to $COPY"
