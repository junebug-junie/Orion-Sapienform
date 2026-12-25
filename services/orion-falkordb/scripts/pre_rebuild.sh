#!/usr/bin/env bash
# Copies the graph data before every post-pull rebuild of orion-falkordb
# (scripts/rebuild_services_from_git_diff.sh runs this first; exit != 0 skips the stack).
# A newer FalkorDB writes a file the older one cannot read (4.18.11 refuses 4.24.1's: "Can't handle
# RDB format version 15"), so this copy is the only way back after an upgrade.
#
# Overrides (tests): FALKORDB_CONTAINER, FALKORDB_DATA_DIR, FALKORDB_BACKUP_DIR, FALKORDB_SAVE_WAIT_SEC.
set -euo pipefail
cd "$(dirname "$0")/.."

env_value() { [ -f .env ] && sed -n "s/^$1=//p" .env | tail -n 1 || true; }

NODE="$(env_value NODE_NAME)"
CONTAINER="${FALKORDB_CONTAINER:-orion-${NODE:-athena}-falkordb}"
DATA_DIR="${FALKORDB_DATA_DIR:-$(env_value FALKORDB_DATA_DIR)}"
DUMP="${DATA_DIR:-/mnt/graphdb/falkordb}/dump.rdb"
BACKUP_DIR="${FALKORDB_BACKUP_DIR:-${HOME}/.orion/falkordb-backups}"
WAIT="${FALKORDB_SAVE_WAIT_SEC:-120}"

fail() { echo "pre_rebuild: $* -- FalkorDB is left as it is" >&2; exit 1; }
cli() { docker exec "$CONTAINER" redis-cli "$@" | tr -d '\r'; }
persistence() { cli INFO persistence | sed -n "s/^$1://p"; }

VERSION=stopped
if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)" = "true" ]; then
    VERSION="$(cli --raw MODULE LIST | grep -A 3 -x graph | grep -m 1 -xE '[0-9]+' || true)"
    [ -n "$VERSION" ] || fail "cannot read the running version of $CONTAINER"
    BEFORE="$(cli TIME | head -n 1)"
    cli BGSAVE SCHEDULE >/dev/null
    for ((i = 0; ; i++)); do
        [ "$(persistence rdb_last_save_time)" -ge "$BEFORE" ] && break
        [ "$i" -lt "$WAIT" ] || fail "no finished save within ${WAIT}s"
        sleep 1
    done
    [ "$(persistence rdb_last_bgsave_status)" = "ok" ] || fail "the last save failed"
elif [ ! -e "$DUMP" ]; then
    echo "pre_rebuild: no running FalkorDB and no $DUMP, nothing to copy"
    exit 0
fi

[ -s "$DUMP" ] || fail "no data file at $DUMP"
mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"
COPY="$BACKUP_DIR/dump-$VERSION-$(date -u +%Y%m%dT%H%M%SZ).rdb"
(umask 077 && cp -- "$DUMP" "$COPY.partial")
mv -- "$COPY.partial" "$COPY"
# The newest 3 of each version, so later pulls never push out the copy from before an upgrade.
ls -1 "$BACKUP_DIR/dump-$VERSION-"*.rdb | sort -r | tail -n +4 | while read -r old; do rm -- "$old"; done
echo "pre_rebuild: graph data copied to $COPY"
