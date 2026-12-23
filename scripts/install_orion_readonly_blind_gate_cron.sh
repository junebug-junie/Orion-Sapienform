#!/usr/bin/env bash
# Install (or refresh) the cron line that runs the live blind gate every two hours, from the
# primary main checkout. Idempotent: an older line with this marker is replaced, never doubled.
# The gate reads about 200 JSON columns, so two hours is inside the four-hour gap an unrecorded
# grant once sat in, and a run still going is skipped by the script's own lock.
#   scripts/install_orion_readonly_blind_gate_cron.sh
#   scripts/install_orion_readonly_blind_gate_cron.sh --remove
set -euo pipefail
REPO="${ORION_PRIMARY_CHECKOUT:-/mnt/scripts/Orion-Sapienform}"
MARK="# orion-readonly-blind-gate"
LINE="17 */2 * * * PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin python3 $REPO/scripts/run_orion_readonly_blind_between_deploys.py >> $REPO/logs/orion-readonly-blind-gate.log 2>&1 $MARK"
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
  echo "removed the blind-gate cron line"
  exit 0
fi
[ -f "$REPO/scripts/run_orion_readonly_blind_between_deploys.py" ] || { echo "no $REPO/scripts/run_orion_readonly_blind_between_deploys.py: merge first, then pull main" >&2; exit 2; }
mkdir -p "$REPO/logs"
printf '%s\n%s\n' "$kept" "$LINE" | sed '/^$/N;/^\n$/D' | crontab -
echo "installed: $LINE"
