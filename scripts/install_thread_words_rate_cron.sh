#!/usr/bin/env bash
# Install (or refresh) the cron line that measures how often the words of conversation threads would stop a harmless post of
# Orion's (orion/memory/evals/thread_words_refusal_eval.py). A step of switching the threads on, not before. From the primary main
# checkout. Idempotent: an older line with this marker is replaced, never doubled.
#   scripts/install_thread_words_rate_cron.sh
#   scripts/install_thread_words_rate_cron.sh --remove
set -euo pipefail
REPO="${ORION_PRIMARY_CHECKOUT:-/mnt/scripts/Orion-Sapienform}"
MARK="# orion-thread-words-rate"
LINE="23 13 * * * cd $REPO && PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=. .venv/bin/python -m orion.memory.evals.thread_words_refusal_eval --live --if-grown --notify >> $REPO/logs/orion-thread-words-rate.log 2>&1 $MARK"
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
  echo "removed the thread-words cron line"
  exit 0
fi
[ -f "$REPO/orion/memory/evals/thread_words_refusal_eval.py" ] || { echo "no $REPO/orion/memory/evals/thread_words_refusal_eval.py: merge first, then pull main" >&2; exit 2; }
mkdir -p "$REPO/logs"
printf '%s\n%s\n' "$kept" "$LINE" | sed '/^$/N;/^\n$/D' | crontab -
echo "installed: $LINE"
