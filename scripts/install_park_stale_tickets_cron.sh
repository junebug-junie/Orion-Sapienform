#!/usr/bin/env bash
# Install (or refresh) the cron line that parks stale tickets once a day, from the primary main
# checkout. Idempotent: an older line with this marker is replaced, never doubled.
#   scripts/install_park_stale_tickets_cron.sh
#   scripts/install_park_stale_tickets_cron.sh --remove
set -euo pipefail
REPO="${ORION_PRIMARY_CHECKOUT:-/mnt/scripts/Orion-Sapienform}"
MARK="# orion-park-stale-tickets"
LINE="41 13 * * * PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin python3 $REPO/scripts/park_stale_tickets.py >> $REPO/logs/orion-park-stale-tickets.log 2>&1 $MARK"
# Only "no crontab for <user>" means empty. Any other read error must stop here: writing now would erase every line.
if ! current="$(LC_ALL=C crontab -l 2>&1)"; then
  case "$current" in
    *"no crontab for"*) current="" ;;
    *) echo "could not read the crontab, so nothing was changed: $current" >&2; exit 1 ;;
  esac
fi
kept="$(printf '%s\n' "$current" | grep -vF "$MARK" || true)"
if [ "${1:-}" = "--remove" ]; then
  printf '%s\n' "$kept" | sed '/^$/N;/^\n$/D' | crontab -
  echo "removed the stale-ticket cron line"
  exit 0
fi
[ -f "$REPO/scripts/park_stale_tickets.py" ] || { echo "no $REPO/scripts/park_stale_tickets.py: merge first, then pull main" >&2; exit 2; }
mkdir -p "$REPO/logs"
printf '%s\n%s\n' "$kept" "$LINE" | sed '/^$/N;/^\n$/D' | crontab -
echo "installed: $LINE"
