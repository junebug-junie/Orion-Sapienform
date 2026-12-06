#!/usr/bin/env bash
# Install (or refresh) the cron line that runs scripts/orion_review_keepup.py every 5 minutes, from the
# primary main checkout. Idempotent: an older keep-up line is replaced, never doubled.
#   scripts/install_orion_review_keepup_cron.sh            # install
#   scripts/install_orion_review_keepup_cron.sh --remove   # take it out
set -euo pipefail
REPO="${ORION_PRIMARY_CHECKOUT:-/mnt/scripts/Orion-Sapienform}"
MARK="# orion-review-keepup"
LINE="*/5 * * * * PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin python3 $REPO/scripts/orion_review_keepup.py >> $REPO/logs/orion-review-keepup.log 2>&1 $MARK"
current="$(crontab -l 2>/dev/null || true)"
kept="$(printf '%s\n' "$current" | grep -vF "$MARK" || true)"
if [ "${1:-}" = "--remove" ]; then
  printf '%s\n' "$kept" | sed '/^$/N;/^\n$/D' | crontab -
  echo "removed the keep-up cron line"
  exit 0
fi
[ -f "$REPO/scripts/orion_review_keepup.py" ] || { echo "no $REPO/scripts/orion_review_keepup.py: merge first, then pull main" >&2; exit 2; }
mkdir -p "$REPO/logs"
printf '%s\n%s\n' "$kept" "$LINE" | sed '/^$/N;/^\n$/D' | crontab -
echo "installed: $LINE"
